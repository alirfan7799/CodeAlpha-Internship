# Language Translation Tool

Self-hosted neural machine translation using Meta's open-source **NLLB-200**
model. No API key, no billing account, no internet dependency once the model
is downloaded — everything runs locally.

## Files

```
languages.py         ISO <-> FLORES-200 language code registry
translator.py         NLLB-200 model wrapper + input validation
evaluate.py             Scores translation quality with BLEU
streamlit_app.py         The UI — run this
test_core.py              Tests for validation logic (no model download needed)
requirements.txt
```

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

The first translation you run downloads the NLLB-200 model (~2.4GB) from
Hugging Face automatically. This happens once; it's cached afterward.

## Tests and evaluation

```bash
pytest test_core.py -v
python evaluate.py
```

## Why NLLB-200

Meta's NLLB-200 is a real, pretrained neural machine translation model
covering 200 languages in a single model — no per-language-pair juggling,
no API key, no cost. The engineering work here is in owning the inference
pipeline around it: tokenization, forced decoding into the target language,
device handling (CPU/GPU), input validation, and BLEU evaluation — not in
training a model from scratch, which is out of scope for a project like this.

## Known limitations

- The distilled 600M model trades some accuracy for a size that runs
  comfortably on CPU. The full 3.3B model is stronger but much heavier.
