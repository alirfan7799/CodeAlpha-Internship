"""
Scores the translator against reference translations using BLEU, so
translation quality is measured rather than just assumed.

Usage:
    python evaluate.py                        # runs the built-in sample sentences
    python evaluate.py --pairs my_pairs.json  # runs your own test set
"""

from __future__ import annotations

import argparse
import json
from translator import get_translator

import sacrebleu

SAMPLE_PAIRS = [
    {
        "source_text": "Good morning, how are you today?",
        "source_lang": "en",
        "target_lang": "fr",
        "reference": "Bonjour, comment allez-vous aujourd'hui ?",
    },
    {
        "source_text": "The weather is beautiful this afternoon.",
        "source_lang": "en",
        "target_lang": "es",
        "reference": "El clima es hermoso esta tarde.",
    },
    {
        "source_text": "I would like to learn a new language.",
        "source_lang": "en",
        "target_lang": "de",
        "reference": "Ich möchte eine neue Sprache lernen.",
    },
]


def compute_bleu(candidate: str, reference: str) -> float:
    return sacrebleu.sentence_bleu(candidate, [reference]).score


def run_evaluation(pairs: list[dict]) -> list[dict]:
    translator = get_translator()
    results = []

    for i, pair in enumerate(pairs, start=1):
        try:
            outcome = translator.translate(
                pair["source_text"], pair["source_lang"], pair["target_lang"]
            )
            score = compute_bleu(outcome.translated_text, pair["reference"])
            results.append(
                {
                    "index": i,
                    "source_text": pair["source_text"],
                    "model_output": outcome.translated_text,
                    "reference": pair["reference"],
                    "bleu": round(score, 2),
                }
            )
        except Exception as exc:  # noqa: BLE001
            results.append({"index": i, "source_text": pair["source_text"], "error": str(exc)})

    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate the translator with BLEU.")
    parser.add_argument("--pairs", type=str, default=None, help="Path to a JSON eval-pairs file.")
    args = parser.parse_args()

    if args.pairs:
        with open(args.pairs, encoding="utf-8") as f:
            pairs = json.load(f)
    else:
        print("No --pairs file given, running the built-in sample sentences.\n")
        pairs = SAMPLE_PAIRS

    results = run_evaluation(pairs)

    scored = [r for r in results if "bleu" in r]
    for r in results:
        if "error" in r:
            print(f"[{r['index']}] ERROR: {r['error']}")
        else:
            print(f"[{r['index']}] BLEU={r['bleu']:5.2f}")
            print(f"      source : {r['source_text']}")
            print(f"      model  : {r['model_output']}")
            print(f"      ref    : {r['reference']}\n")

    if scored:
        avg = sum(r["bleu"] for r in scored) / len(scored)
        print(f"Average BLEU over {len(scored)} sentence(s): {avg:.2f}")

    return results


if __name__ == "__main__":
    main()
