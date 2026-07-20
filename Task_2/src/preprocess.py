"""
Step 2: PREPROCESS MIDI -> NOTE SEQUENCES (using music21).

For each collected MIDI file we:
  1. Parse it with music21.
  2. `chordify()` it - this collapses the four separate voices (S/A/T/B)
     down into a single vertical stream of chord/note slices. We do this
     deliberately: it turns four parallel monophonic streams into ONE
     sequence, which is what a standard sequence model (LSTM) needs, while
     still preserving Bach's harmony (all 4 notes sounding at each moment
     are kept together as one "chord" event instead of being thrown away).
  3. Encode every slice as a single string token that fuses **pitch content
     + duration** into one symbol, e.g. "60.64.67.72_1.0". Fusing them into
     one token keeps this a single-headed next-token classification problem
     (one softmax) instead of needing two prediction heads - simpler model,
     same expressive power, less that can go wrong in training.
  4. Collapse rare chord voicings into a shared "<RARE>_<duration>" token.
     Rhythm in these chorales only takes 9 distinct duration values, but raw
     chord voicings are extremely long-tailed - most exact voicings appear
     only once or twice in the whole corpus. Left alone, that turns most of
     the vocabulary into near-unique tokens the model can never learn a
     useful embedding for, and validation loss blows up almost immediately
     because held-out pieces are full of voicings the model has never seen.
     Thresholding by frequency keeps every common, structurally important
     chord/note as its own token while merging the long tail - the model
     still gets the exact rhythm of a rare event, just not its exact
     voicing. This is a standard, well-known fix for long-tailed token
     distributions (the same idea as an <UNK> token in NLP).

Output: a vocabulary (token <-> id) and every piece encoded as a list of
integer ids, saved to data/processed/ so training never has to touch
music21 again.
"""
import argparse
import json
import pickle
from pathlib import Path

from collections import Counter

from music21 import converter, note, chord
from tqdm import tqdm

from utils import load_config, resolve_path


def encode_piece(path: Path) -> list[str]:
    """Turn one MIDI file into a list of string tokens."""
    score = converter.parse(str(path))
    chordified = score.chordify()

    tokens = []
    for element in chordified.flatten().notesAndRests:
        duration = round(float(element.quarterLength), 3)
        if isinstance(element, chord.Chord):
            pitches = ".".join(str(p.midi) for p in sorted(element.pitches, key=lambda p: p.midi))
        elif isinstance(element, note.Note):
            pitches = str(element.pitch.midi)
        else:  # Rest
            pitches = "R"
        tokens.append(f"{pitches}_{duration}")
    return tokens


def build_vocab(all_pieces: list[list[str]], min_freq: int) -> tuple[dict, dict, dict]:
    """Build the vocabulary, collapsing tokens seen fewer than `min_freq`
    times across the whole corpus into a shared RARE_<duration> token."""
    counts = Counter(tok for piece in all_pieces for tok in piece)

    def canonical(tok: str) -> str:
        if counts[tok] >= min_freq:
            return tok
        _, dur = tok.rsplit("_", 1)
        return f"<RARE>_{dur}"

    remap = {tok: canonical(tok) for tok in counts}
    vocab = sorted(set(remap.values()))
    token_to_id = {tok: i for i, tok in enumerate(vocab)}
    id_to_token = {i: tok for tok, i in token_to_id.items()}
    return token_to_id, id_to_token, remap


def run(cfg: dict) -> dict:
    raw_dir = resolve_path(cfg["data"]["raw_midi_dir"])
    processed_dir = resolve_path(cfg["data"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    midi_files = sorted(raw_dir.glob("*.mid"))
    if not midi_files:
        raise RuntimeError(f"No MIDI files found in {raw_dir}. Run collect_data.py first.")

    all_pieces, kept_files = [], []
    for path in tqdm(midi_files, desc="Preprocessing with music21"):
        tokens = encode_piece(path)
        if len(tokens) >= cfg["data"]["sequence_length"] + 1:
            all_pieces.append(tokens)
            kept_files.append(path.name)

    raw_vocab_size = len({tok for piece in all_pieces for tok in piece})
    min_freq = cfg["data"].get("min_token_freq", 5)
    token_to_id, id_to_token, remap = build_vocab(all_pieces, min_freq)
    encoded_pieces = [[token_to_id[remap[t]] for t in piece] for piece in all_pieces]

    with open(processed_dir / "vocab.json", "w") as f:
        json.dump({"token_to_id": token_to_id, "id_to_token": id_to_token}, f)

    with open(processed_dir / "encoded_pieces.pkl", "wb") as f:
        pickle.dump({"pieces": encoded_pieces, "files": kept_files}, f)

    total_events = sum(len(p) for p in encoded_pieces)
    print(f"Preprocessed {len(encoded_pieces)} pieces | {total_events} total events | "
          f"vocab size = {len(token_to_id)} (reduced from {raw_vocab_size} raw tokens "
          f"via min_freq={min_freq})")

    return {"num_pieces": len(encoded_pieces), "vocab_size": len(token_to_id),
            "raw_vocab_size": raw_vocab_size, "total_events": total_events}


def run_generator(cfg: dict):
    raw_dir = resolve_path(cfg["data"]["raw_midi_dir"])
    processed_dir = resolve_path(cfg["data"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    midi_files = sorted(raw_dir.glob("*.mid"))
    if not midi_files:
        raise RuntimeError(f"No MIDI files found in {raw_dir}. Run collect_data.py first.")

    all_pieces, kept_files = [], []
    total = len(midi_files)

    for idx, path in enumerate(midi_files):
        try:
            tokens = encode_piece(path)
            if len(tokens) >= cfg["data"]["sequence_length"] + 1:
                all_pieces.append(tokens)
                kept_files.append(path.name)
            yield idx + 1, total, f"Tokenized {path.name}"
        except Exception:
            yield idx + 1, total, f"Failed to preprocess {path.name}"

    raw_vocab_size = len({tok for piece in all_pieces for tok in piece})
    min_freq = cfg["data"].get("min_token_freq", 5)
    token_to_id, id_to_token, remap = build_vocab(all_pieces, min_freq)
    encoded_pieces = [[token_to_id[remap[t]] for t in piece] for piece in all_pieces]

    with open(processed_dir / "vocab.json", "w") as f:
        json.dump({"token_to_id": token_to_id, "id_to_token": id_to_token}, f)

    with open(processed_dir / "encoded_pieces.pkl", "wb") as f:
        pickle.dump({"pieces": encoded_pieces, "files": kept_files}, f)

    total_events = sum(len(p) for p in encoded_pieces)
    yield total, total, {
        "num_pieces": len(encoded_pieces),
        "vocab_size": len(token_to_id),
        "raw_vocab_size": raw_vocab_size,
        "total_events": total_events
    }





if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess MIDI files into note sequences")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    run(cfg)
