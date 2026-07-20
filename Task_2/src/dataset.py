"""
Turns the encoded pieces (lists of token-ids) into fixed-length training
windows for the LSTM.

Design note on the train/val split: we split by PIECE first, then window.
If we split by window instead, overlapping windows from the same chorale
would end up on both sides of the split - the model would effectively be
validated on data it already memorized. Splitting by piece guarantees the
validation chorales are entirely unseen during training.
"""
import pickle

import torch
from torch.utils.data import Dataset

from utils import resolve_path


class MusicSequenceDataset(Dataset):
    def __init__(self, pieces: list[list[int]], sequence_length: int):
        self.sequence_length = sequence_length
        self.windows = []
        for piece in pieces:
            # Sliding window with stride 1: every (input, target) pair is
            # "sequence_length tokens -> the token that comes next".
            for i in range(len(piece) - sequence_length):
                x = piece[i:i + sequence_length]
                y = piece[i + 1:i + sequence_length + 1]
                self.windows.append((x, y))

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        x, y = self.windows[idx]
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)


def load_processed(processed_dir: str):
    processed_dir = resolve_path(processed_dir)
    with open(processed_dir / "encoded_pieces.pkl", "rb") as f:
        data = pickle.load(f)
    return data["pieces"], data["files"]


def make_train_val_datasets(cfg: dict):
    pieces, _ = load_processed(cfg["data"]["processed_dir"])

    split_idx = int(len(pieces) * cfg["data"]["train_split"])
    train_pieces = pieces[:split_idx]
    val_pieces = pieces[split_idx:]

    seq_len = cfg["data"]["sequence_length"]
    train_ds = MusicSequenceDataset(train_pieces, seq_len)
    val_ds = MusicSequenceDataset(val_pieces, seq_len)
    return train_ds, val_ds
