# AI Music Composer — Generating Bach-Style Chorales with an LSTM

A complete, end-to-end pipeline that collects symbolic music data, preprocesses
it into note sequences with `music21`, trains an LSTM to model musical
structure, and generates brand-new chorale-style pieces — saved as both MIDI
and rendered audio.

This isn't a toy notebook. It's a config-driven, checkpointed, reproducible
pipeline, built the way a small production system would be: every stage is a
standalone script, every hyperparameter lives in one YAML file, and every
design decision below is one I can defend rather than one that happened to
work in a tutorial.

---

## Why these choices

**Dataset — J.S. Bach's four-part chorales, via `music21`'s built-in corpus.**
Rather than scraping MIDI files from the web (broken links, unclear licensing,
inconsistent quality), this project uses the ~430 Bach chorales that ship
*inside* the `music21` library itself. This is the same benchmark dataset used
in well-known symbolic music research (DeepBach, BachBot, Coconet) and it
means the entire pipeline is 100% reproducible for anyone who clones this
repo and runs `pip install -r requirements.txt` — no external downloads,
no dead links.

**Architecture — a next-token LSTM, not a GAN.**
Symbolic music generation is a sequence modeling problem: predict the next
musical event given the events so far. That's exactly what an autoregressive
LSTM does well, with a stable cross-entropy training signal. A GAN would need
extra machinery (Gumbel-softmax, policy gradients) just to make discrete
token sampling differentiable — complexity that wouldn't be earning its
keep here.

**Representation — chordify + fused pitch/duration tokens.**
Bach chorales have four independent voices (soprano/alto/tenor/bass).
`chordify()` collapses them into one vertical sequence of chord/note slices,
which is what a single sequence model needs, while still preserving the
harmony (all 4 notes at each moment travel together as one event instead of
being split across four unsynchronized streams). Each slice is encoded as one
token that fuses pitch content *and* duration (e.g. `60.64.67.72_1.0`) —
keeping this a single-headed classification problem instead of needing two
prediction heads.

---

## Architecture diagram

```mermaid
flowchart LR
    A[music21 corpus\n433 Bach chorales] -->|transpose to\ncommon key| B[data/raw/*.mid]
    B -->|chordify +\ntokenize| C[Vocabulary +\nencoded sequences]
    C -->|sliding windows,\nsplit by piece| D[Train / Val\nDataLoaders]
    D --> E[2-layer LSTM\nembedding -> LSTM -> linear]
    E -->|cross-entropy,\nearly stopping| F[best_model.pt]
    F -->|seed + autoregressive\nsampling, temperature/top-k| G[Generated token\nsequence]
    G -->|decode tokens| H[generated_piece.mid]
    H -->|fluidsynth render| I[generated_piece.wav]
```

---

## Results — including a real bug I found and fixed

Training produced a clean, honest loss curve (`assets/loss_curve.png`):

| Metric | Value |
|---|---|
| Pieces collected (music21 → MIDI) | 367 |
| Pieces usable after preprocessing | 364 |
| Total training events | 34,719 |
| Final vocabulary size | 1,566 |
| Model parameters | ~1.52M |
| Best epoch (early-stopped at 12) | 2 |
| Best validation loss | 4.53 |

**The interesting part:** the first version of this pipeline used a naive
vocabulary (fuse the exact chord voicing + duration into one token, no
filtering). That produced **7,704** unique tokens over the same 34,719
events — and validation loss diverged almost immediately (climbing past 8
within a few epochs) even though training loss dropped fast. Diagnosis showed
the corpus has only **9** distinct note durations but **5,483** distinct raw
chord voicings — most voicings appear only a handful of times in the whole
corpus, so the model had no way to learn a useful embedding for most of the
vocabulary, and held-out chorales were full of voicings it had never seen.

The fix: collapse any token occurring fewer than `min_token_freq` (default 5)
times across the corpus into a shared `<RARE>_<duration>` token — the same
idea as an `<UNK>` token in NLP. This keeps every common, structurally
important chord as its own token while merging the long tail, preserving
exact rhythm even for rare events. Vocabulary dropped to 1,566, model size
dropped from ~3.9M to ~1.5M parameters, and validation loss now genuinely
improves for the first two epochs before overfitting sets in — a normal,
expected curve for a dataset this size, rather than a broken one.

## Limitations & honest next steps

- With ~365 pieces, the model overfits after a couple of epochs. More data
  (e.g. incorporating `music21`'s other bundled composers, or a larger corpus
  like GiantMIDI-Piano) would let a larger model generalize further before
  early stopping kicks in.
- The `<RARE>` collapsing trades voicing precision for generalization. A
  richer fix would give pitch and duration separate prediction heads, or
  encode pitch relative to a chord's root, shrinking the vocabulary without
  discarding voicing information outright.
- Chordify flattens four real independent melodic lines into vertical slices.
  A model with four synchronized output streams (one per voice) would better
  capture Bach's melodic voice-leading rather than only harmonic blocks.

---

## Project structure

```
ai-music-composer/
├── config.yaml              # every hyperparameter - nothing hardcoded in source
├── requirements.txt
├── src/
│   ├── utils.py             # config loading, seeding, path resolution
│   ├── collect_data.py      # Step 1: pull + transpose the MIDI corpus
│   ├── preprocess.py        # Step 2: music21 -> tokenized note sequences
│   ├── dataset.py           # sliding-window PyTorch Dataset (split by piece)
│   ├── model.py             # the LSTM architecture
│   ├── train.py             # training loop, checkpointing, loss curve
│   └── generate.py          # autoregressive generation -> MIDI (+ WAV)
├── data/
│   ├── raw/                 # collected MIDI files (generated, gitignored)
│   └── processed/           # vocab.json + encoded_pieces.pkl (generated)
├── outputs/
│   ├── checkpoints/         # best_model.pt
│   └── generated_samples/   # generated_piece.mid / .wav
└── assets/
    └── loss_curve.png
```

## Setup

```bash
git clone <this-repo>
cd ai-music-composer
pip install -r requirements.txt
```

Audio rendering (optional, generation still works without it — you just get
MIDI only) needs `fluidsynth` and a General MIDI soundfont:

```bash
# Debian/Ubuntu
apt-get install fluidsynth fluid-soundfont-gm
```

## Usage

Run the full pipeline from the repo root, in order:

```bash
# 1. Collect & transpose the MIDI corpus
python src/collect_data.py --config config.yaml

# 2. Preprocess into note sequences with music21
python src/preprocess.py --config config.yaml

# 3. Train the LSTM
python src/train.py --config config.yaml

# 4. Generate a new piece
python src/generate.py --config config.yaml \
    --length 200 --temperature 0.95 --top_k 15
```

Every hyperparameter above (sequence length, model size, learning rate,
generation temperature, etc.) is declared in `config.yaml` and can be
overridden per-run via CLI flags without touching source code.

Outputs land in `outputs/generated_samples/generated_piece.mid` (and `.wav`
if fluidsynth is installed).

## License

MIT — see `LICENSE`. The Bach chorale corpus is bundled with `music21` under
its own license (public-domain source material); see the `music21` project
for details.
