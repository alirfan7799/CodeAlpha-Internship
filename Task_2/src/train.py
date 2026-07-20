"""
Train the LSTM on the preprocessed Bach chorale token sequences.

Run:
    python train.py --config ../config.yaml
"""
import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import make_train_val_datasets
from model import MusicLSTM
from utils import load_config, set_seed, get_device, resolve_path


def run_epoch(model, loader, criterion, device, optimizer=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss, total_tokens = 0.0, 0
    with torch.set_grad_enabled(is_train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits, _ = model(x)

            loss = criterion(logits.reshape(-1, logits.size(-1)), y.reshape(-1))

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg_grad_clip)
                optimizer.step()

            total_loss += loss.item() * x.numel()
            total_tokens += x.numel()

    return total_loss / total_tokens


def main(cfg: dict):
    global cfg_grad_clip
    cfg_grad_clip = cfg["train"]["grad_clip"]

    set_seed(cfg["train"]["seed"])
    device = get_device()
    print(f"Using device: {device}")

    train_ds, val_ds = make_train_val_datasets(cfg)
    print(f"Train windows: {len(train_ds)} | Val windows: {len(val_ds)}")

    with open(resolve_path(cfg["data"]["processed_dir"]) / "vocab.json") as f:
        vocab = json.load(f)
    vocab_size = len(vocab["token_to_id"])

    train_loader = DataLoader(train_ds, batch_size=cfg["train"]["batch_size"], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg["train"]["batch_size"], shuffle=False)

    model = MusicLSTM(
        vocab_size=vocab_size,
        embedding_dim=cfg["model"]["embedding_dim"],
        hidden_dim=cfg["model"]["hidden_dim"],
        num_layers=cfg["model"]["num_layers"],
        dropout=cfg["model"]["dropout"],
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,} | Vocab size: {vocab_size}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg["train"]["learning_rate"],
        weight_decay=cfg["train"].get("weight_decay", 0.0),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=cfg["train"]["lr_patience"]
    )

    checkpoint_dir = resolve_path(cfg["train"]["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    epochs_without_improvement = 0
    history = {"train_loss": [], "val_loss": []}

    progress_path = resolve_path("outputs/training_progress.json")
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    with open(progress_path, "w") as f:
        json.dump({
            "current_epoch": 0,
            "total_epochs": cfg["train"]["epochs"],
            "train_loss": [],
            "val_loss": [],
            "best_val_loss": 999.0,
            "epochs_without_improvement": 0,
            "done": False
        }, f)

    for epoch in range(1, cfg["train"]["epochs"] + 1):
        start = time.time()
        train_loss = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss = run_epoch(model, val_loader, criterion, device, optimizer=None)
        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        elapsed = time.time() - start
        print(f"Epoch {epoch:3d}/{cfg['train']['epochs']} | "
              f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
              f"{elapsed:.1f}s")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            torch.save({
                "model_state": model.state_dict(),
                "config": cfg,
                "vocab_size": vocab_size,
                "epoch": epoch,
                "val_loss": val_loss,
            }, checkpoint_dir / "best_model.pt")
        else:
            epochs_without_improvement += 1

        # Save training progress to JSON for Streamlit to read
        with open(progress_path, "w") as f:
            json.dump({
                "current_epoch": epoch,
                "total_epochs": cfg["train"]["epochs"],
                "train_loss": history["train_loss"],
                "val_loss": history["val_loss"],
                "best_val_loss": best_val_loss if best_val_loss != float("inf") else 999.0,
                "epochs_without_improvement": epochs_without_improvement,
                "done": False
            }, f)

        if epochs_without_improvement >= cfg["train"]["early_stop_patience"]:
            print(f"Early stopping at epoch {epoch} "
                  f"(no improvement for {cfg['train']['early_stop_patience']} epochs)")
            break

    # Mark progress as done
    with open(progress_path, "w") as f:
        json.dump({
            "current_epoch": epoch,
            "total_epochs": cfg["train"]["epochs"],
            "train_loss": history["train_loss"],
            "val_loss": history["val_loss"],
            "best_val_loss": best_val_loss if best_val_loss != float("inf") else 999.0,
            "epochs_without_improvement": epochs_without_improvement,
            "done": True
        }, f)


    # Save the loss curve - this is the evidence the model actually learned.
    plt.figure(figsize=(8, 5))
    plt.plot(history["train_loss"], label="Train loss")
    plt.plot(history["val_loss"], label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-entropy loss")
    plt.title("Training progress")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    loss_curve_path = resolve_path("assets/loss_curve.png")
    plt.savefig(loss_curve_path, dpi=150)
    print(f"Saved loss curve -> {loss_curve_path}")
    print(f"Best validation loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the music LSTM")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    main(cfg)
