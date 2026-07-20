"""
Generate a brand-new chorale-style piece from the trained LSTM and
save it as both MIDI and (if fluidsynth is available) WAV audio.

Run:
    python generate.py --checkpoint ../outputs/checkpoints/best_model.pt \
                        --length 200 --temperature 0.95
"""
import argparse
import json
import random
import subprocess
import shutil
from pathlib import Path

import torch
from music21 import stream, note, chord, duration

from dataset import load_processed
from model import MusicLSTM
from utils import load_config, get_device, resolve_path


def sample_next_token(logits: torch.Tensor, temperature: float, top_k: int) -> int:
    """Temperature-scaled, top-k sampling. Greedy argmax generation produces
    repetitive, robotic output - sampling from a shaped distribution gives
    real musical variation while temperature keeps it from becoming noise."""
    logits = logits / max(temperature, 1e-5)
    top_values, top_indices = torch.topk(logits, top_k)
    probs = torch.softmax(top_values, dim=-1)
    choice = torch.multinomial(probs, num_samples=1).item()
    return top_indices[choice].item()


@torch.no_grad()
def generate_tokens(model, seed_tokens: list[int], length: int, temperature: float,
                     top_k: int, device) -> list[int]:
    model.eval()
    generated = list(seed_tokens)
    hidden = None

    # Warm up the hidden state on the seed sequence.
    x = torch.tensor([seed_tokens], dtype=torch.long, device=device)
    logits, hidden = model(x, hidden)
    next_token = sample_next_token(logits[0, -1], temperature, top_k)
    generated.append(next_token)

    for _ in range(length - 1):
        x = torch.tensor([[next_token]], dtype=torch.long, device=device)
        logits, hidden = model(x, hidden)
        next_token = sample_next_token(logits[0, -1], temperature, top_k)
        generated.append(next_token)

    return generated


def tokens_to_midi(tokens: list[str], out_path: Path) -> None:
    """Decode 'pitch.pitch.pitch_duration' style tokens back into a
    music21 Stream and write it out as a real MIDI file."""
    s = stream.Stream()
    for tok in tokens:
        pitch_part, dur_part = tok.rsplit("_", 1)
        d = duration.Duration(float(dur_part))

        if pitch_part in ("R", "<RARE>"):
            # <RARE> stands in for a long-tail chord voicing that was
            # collapsed during preprocessing (see preprocess.py). We don't
            # know its exact pitches, so we preserve the rhythm with a rest
            # rather than guessing a pitch that was never actually there.
            s.append(note.Rest(duration=d))
        elif "." in pitch_part:
            midi_notes = [int(p) for p in pitch_part.split(".")]
            c = chord.Chord(midi_notes, duration=d)
            s.append(c)
        else:
            n = note.Note(int(pitch_part), duration=d)
            s.append(n)

    s.write("midi", fp=str(out_path))


def render_audio(midi_path: Path, wav_path: Path, soundfont_path: str) -> bool:
    """Best-effort MIDI -> WAV render via fluidsynth. Returns False (and
    leaves the MIDI as the only output) if fluidsynth isn't installed,
    rather than crashing the whole generation run over an optional step."""
    if shutil.which("fluidsynth") is None or not Path(soundfont_path).exists():
        return False
    try:
        subprocess.run(
            ["fluidsynth", "-ni", soundfont_path, str(midi_path),
             "-F", str(wav_path), "-r", "44100"],
            check=True, capture_output=True,
        )
        return True
    except subprocess.CalledProcessError:
        return False


def load_model_and_vocab(cfg: dict, checkpoint_path: str, device):
    """Load model and vocabulary from a checkpoint file for external APIs."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    vocab_path = resolve_path(cfg["data"]["processed_dir"]) / "vocab.json"
    with open(vocab_path) as f:
        vocab = json.load(f)
    token_to_id = vocab["token_to_id"]
    id_to_token = {int(k): v for k, v in vocab["id_to_token"].items()}

    model = MusicLSTM(
        vocab_size=checkpoint["vocab_size"],
        embedding_dim=cfg["model"]["embedding_dim"],
        hidden_dim=cfg["model"]["hidden_dim"],
        num_layers=cfg["model"]["num_layers"],
        dropout=cfg["model"]["dropout"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    return model, token_to_id, id_to_token


def main(cfg: dict, checkpoint_path: str, length: int, temperature: float,
          top_k: int, seed: int | None):
    device = get_device()
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    with open(resolve_path(cfg["data"]["processed_dir"]) / "vocab.json") as f:
        vocab = json.load(f)
    token_to_id = vocab["token_to_id"]
    id_to_token = {int(k): v for k, v in vocab["id_to_token"].items()}

    model = MusicLSTM(
        vocab_size=checkpoint["vocab_size"],
        embedding_dim=cfg["model"]["embedding_dim"],
        hidden_dim=cfg["model"]["hidden_dim"],
        num_layers=cfg["model"]["num_layers"],
        dropout=cfg["model"]["dropout"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    print(f"Loaded checkpoint from epoch {checkpoint['epoch']} "
          f"(val_loss={checkpoint['val_loss']:.4f})")

    # Seed the generation with a real short excerpt from a random piece,
    # so the model starts from a musically valid context rather than noise.
    pieces, files = load_processed(cfg["data"]["processed_dir"])
    if seed is not None:
        random.seed(seed)
    seed_piece = random.choice(pieces)
    seq_len = cfg["data"]["sequence_length"]
    start = random.randint(0, max(0, len(seed_piece) - seq_len))
    seed_tokens = seed_piece[start:start + seq_len]

    generated_ids = generate_tokens(model, seed_tokens, length, temperature, top_k, device)
    generated_str_tokens = [id_to_token[i] for i in generated_ids]

    out_dir = resolve_path(cfg["generate"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    midi_path = out_dir / "generated_piece.mid"
    wav_path = out_dir / "generated_piece.wav"

    tokens_to_midi(generated_str_tokens, midi_path)
    print(f"Saved MIDI -> {midi_path}")

    rendered = render_audio(midi_path, wav_path, cfg["generate"]["soundfont_path"])
    if rendered:
        print(f"Saved audio -> {wav_path}")
    else:
        print("fluidsynth/soundfont not available - MIDI-only output.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a new piece from the trained model")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--checkpoint", default=None,
                         help="Defaults to <checkpoint_dir>/best_model.pt from config")
    parser.add_argument("--length", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top_k", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None, help="RNG seed for reproducible generation")
    args = parser.parse_args()

    cfg = load_config(args.config)
    checkpoint_path = args.checkpoint or str(resolve_path(cfg["train"]["checkpoint_dir"]) / "best_model.pt")

    main(
        cfg,
        checkpoint_path=checkpoint_path,
        length=args.length or cfg["generate"]["default_length"],
        temperature=args.temperature or cfg["generate"]["temperature"],
        top_k=args.top_k or cfg["generate"]["top_k"],
        seed=args.seed,
    )
