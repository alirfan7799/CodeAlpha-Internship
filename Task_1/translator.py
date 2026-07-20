"""
Core translation engine — loads NLLB-200 once and reuses it for every request.
"""

from __future__ import annotations

import functools
import logging
from dataclasses import dataclass

from languages import iso_to_flores

logger = logging.getLogger("translation_engine")

MODEL_NAME = "facebook/nllb-200-distilled-600M"
MAX_INPUT_CHARS = 2000


class TranslationError(Exception):
    """Raised when a translation request can't be completed."""


@dataclass
class TranslationResult:
    translated_text: str
    source_lang: str
    target_lang: str


class NLLBTranslator:
    """Wraps the NLLB-200 model. Loads lazily, once, on first use."""

    def __init__(self, model_name: str = MODEL_NAME):
        self.model_name = model_name
        self._model = None
        self._tokenizer = None
        self._device = None

    def _ensure_loaded(self):
        if self._model is not None:
            return

        # Imported here so the rest of the codebase can be imported/tested
        # without requiring torch/transformers to be installed.
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info("Loading %s on %s (first call only)...", self.model_name, self._device)

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name).to(self._device)
        self._model.eval()

    def translate(self, text: str, source_iso: str, target_iso: str) -> str:
        self._ensure_loaded()
        import torch

        src_flores = iso_to_flores(source_iso)
        tgt_flores = iso_to_flores(target_iso)

        # NLLB needs the source language set on the tokenizer, and the target
        # language forced as the first generated token.
        self._tokenizer.src_lang = src_flores
        inputs = self._tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(
            self._device
        )
        forced_bos_token_id = self._tokenizer.convert_tokens_to_ids(tgt_flores)

        with torch.no_grad():
            generated = self._model.generate(
                **inputs,
                forced_bos_token_id=forced_bos_token_id,
                max_length=512,
                num_beams=4,
            )

        return self._tokenizer.batch_decode(generated, skip_special_tokens=True)[0]


class Translator:
    """Validates a request, then hands it to the NLLB model."""

    def __init__(self):
        self.model = NLLBTranslator()

    def translate(self, text: str, source_iso: str, target_iso: str) -> TranslationResult:
        text = (text or "").strip()
        if not text:
            raise TranslationError("Input text is empty.")
        if len(text) > MAX_INPUT_CHARS:
            raise TranslationError(
                f"Input text exceeds {MAX_INPUT_CHARS} characters ({len(text)} given)."
            )
        if source_iso == target_iso:
            raise TranslationError("Source and target languages must differ.")

        try:
            translated = self.model.translate(text, source_iso, target_iso)
        except Exception as exc:  # noqa: BLE001
            raise TranslationError(f"Translation failed: {exc}") from exc

        return TranslationResult(translated, source_iso, target_iso)


@functools.lru_cache(maxsize=1)
def get_translator() -> Translator:
    """One shared Translator per process, so the model loads only once."""
    return Translator()
