"""
Small, shared utilities used across the pipeline. Kept in one place so that
`train.py` and `generate.py` don't duplicate boilerplate.
"""
import random
from pathlib import Path

import yaml
import numpy as np
import torch

# Repo root, resolved from this file's location (src/utils.py -> repo root).
# This means every script behaves identically no matter which directory the
# user happens to run it from - a common source of "works on my machine"
# bugs in student projects.
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def resolve_path(relative_path: str) -> Path:
    """Resolve a config-declared path (e.g. 'data/raw') against the repo
    root, regardless of the caller's current working directory."""
    return PROJECT_ROOT / relative_path


def load_config(path: str = "config.yaml") -> dict:
    """Load the single source-of-truth YAML config. Accepts either an
    absolute path or one relative to the repo root."""
    config_path = Path(path)
    if not config_path.is_absolute() and not config_path.exists():
        config_path = PROJECT_ROOT / path
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    """Fix every RNG we touch so training/generation runs are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Pick the best available device without the caller needing to care."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():  # Apple Silicon
        return torch.device("mps")
    return torch.device("cpu")
