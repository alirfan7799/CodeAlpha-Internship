"""
Tests for the parts that don't need the model downloaded, so they run
instantly. Run with: pytest test_core.py -v
"""

from unittest.mock import patch

import pytest

from languages import get_by_iso, get_by_flores, iso_to_flores, choices_for_ui, language_count
from translator import Translator, TranslationError, TranslationResult


def test_get_by_iso_known_code():
    lang = get_by_iso("en")
    assert lang.flores == "eng_Latn"
    assert lang.name == "English"


def test_get_by_iso_unknown_code_raises():
    with pytest.raises(KeyError):
        get_by_iso("xx")


def test_iso_to_flores_roundtrip():
    flores = iso_to_flores("fr")
    lang = get_by_flores(flores)
    assert lang.iso == "fr"


def test_choices_for_ui_sorted_and_non_empty():
    choices = choices_for_ui()
    names = [name for _, name in choices]
    assert names == sorted(names)
    assert len(choices) > 10


def test_language_count_matches_choices():
    assert language_count() == len(choices_for_ui())


def test_translate_rejects_empty_text():
    translator = Translator()
    with pytest.raises(TranslationError, match="empty"):
        translator.translate("", "en", "fr")


def test_translate_rejects_same_source_and_target():
    translator = Translator()
    with pytest.raises(TranslationError, match="must differ"):
        translator.translate("hello", "en", "en")


def test_translate_rejects_overly_long_text():
    translator = Translator()
    huge_text = "a " * 2000
    with pytest.raises(TranslationError, match="exceeds"):
        translator.translate(huge_text, "en", "fr")


def test_translate_returns_model_output():
    translator = Translator()
    with patch.object(translator.model, "translate", return_value="Bonjour") as mocked:
        result = translator.translate("Hello", "en", "fr")
        assert isinstance(result, TranslationResult)
        assert result.translated_text == "Bonjour"
        mocked.assert_called_once()


def test_translate_wraps_model_errors():
    translator = Translator()
    with patch.object(translator.model, "translate", side_effect=RuntimeError("model exploded")):
        with pytest.raises(TranslationError, match="Translation failed"):
            translator.translate("Hello", "en", "fr")
