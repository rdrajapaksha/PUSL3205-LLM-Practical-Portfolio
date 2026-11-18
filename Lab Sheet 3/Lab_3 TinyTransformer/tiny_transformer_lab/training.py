from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import LabConfig
from .model import TinyTransformerLanguageModel, count_parameters


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def evaluate(
    model: TinyTransformerLanguageModel,
    data_loader: DataLoader,
    device: torch.device,
    max_batches: int | None = None,
) -> float:
    model.eval()
    losses: list[float] = []
    with torch.no_grad():
        for batch_index, (x, y) in enumerate(data_loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            x, y = x.to(device), y.to(device)
            _, loss = model(x, y)
            if loss is not None:
                losses.append(float(loss.item()))
    if not losses:
        raise RuntimeError("Validation loader produced no batches.")
    return sum(losses) / len(losses)


def save_history(history: list[dict], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "training_history.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["epoch", "train_loss", "validation_loss", "epoch_seconds"])
        writer.writeheader()
        writer.writerows(history)

    epochs = [row["epoch"] for row in history]
    train_losses = [row["train_loss"] for row in history]
    val_losses = [row["validation_loss"] for row in history]
    plt.figure(figsize=(9, 5))
    plt.plot(epochs, train_losses, marker="o", label="Training loss")
    plt.plot(epochs, val_losses, marker="o", label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-entropy loss")
    plt.title("Tiny Transformer Training and Validation Loss")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "training_loss.png", dpi=160)
    plt.close()


def train_model(
    model: TinyTransformerLanguageModel,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    config: LabConfig,
    device: torch.device,
    output_dir: str | Path,
    vocab: dict[str, int],
) -> list[dict]:
    output = Path(output_dir)
    model_dir = output / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    best_validation_loss = float("inf")
    history: list[dict] = []

    print(f"Training on {device}; trainable parameters: {count_parameters(model):,}")
    for epoch in range(1, config.epochs + 1):
        model.train()
        batch_losses: list[float] = []
        start_time = time.time()
        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{config.epochs}", leave=True)
        for batch_index, (x, y) in enumerate(progress):
            if config.max_train_batches_per_epoch is not None and batch_index >= config.max_train_batches_per_epoch:
                break
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            _, loss = model(x, y)
            if loss is None:
                raise RuntimeError("Model did not return a training loss.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
            optimizer.step()
            batch_losses.append(float(loss.item()))
            progress.set_postfix(loss=f"{loss.item():.4f}")

        if not batch_losses:
            raise RuntimeError("Training loader produced no batches. Increase training samples or reduce block_size.")
        train_loss = sum(batch_losses) / len(batch_losses)
        validation_loss = evaluate(
            model,
            validation_loader,
            device,
            max_batches=config.max_validation_batches,
        )
        elapsed = time.time() - start_time
        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "validation_loss": round(validation_loss, 6),
            "epoch_seconds": round(elapsed, 2),
        }
        history.append(row)
        print(
            f"Epoch {epoch}: train_loss={train_loss:.4f}, "
            f"validation_loss={validation_loss:.4f}, time={elapsed:.1f}s"
        )

        checkpoint = {
            "model_state_dict": model.state_dict(),
            "model_config": {
                "vocab_size": len(vocab),
                "block_size": config.block_size,
                "n_embd": config.n_embd,
                "n_head": config.n_head,
                "n_layer": config.n_layer,
                "dropout": config.dropout,
            },
            "lab_config": config.to_dict(),
            "vocabulary": vocab,
            "epoch": epoch,
            "validation_loss": validation_loss,
        }
        torch.save(checkpoint, model_dir / "last_model.pt")
        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            torch.save(checkpoint, model_dir / "best_model.pt")

    save_history(history, output)
    config.save_json(model_dir / "config.json")
    with (model_dir / "vocab.json").open("w", encoding="utf-8") as file:
        json.dump(vocab, file, ensure_ascii=False, indent=2)
    return history


def calculate_metrics(
    model: TinyTransformerLanguageModel,
    validation_loader: DataLoader,
    device: torch.device,
    config: LabConfig,
) -> dict:
    validation_loss = evaluate(
        model,
        validation_loader,
        device,
        max_batches=config.max_validation_batches,
    )
    perplexity = math.exp(validation_loss) if validation_loss < 700 else float("inf")
    return {
        "validation_cross_entropy_loss": round(validation_loss, 6),
        "validation_perplexity": round(perplexity, 6) if math.isfinite(perplexity) else "infinity",
        "interpretation": "Lower validation loss and perplexity indicate better next-token prediction on the validation subset.",
    }
