from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from tiny_transformer_lab.config import LabConfig
from tiny_transformer_lab.data import (
    NextTokenDataset,
    build_character_vocabulary,
    collect_stories,
    encode_stories,
    save_dataset_exploration,
    save_vocabulary,
)
from tiny_transformer_lab.experiments import run_setting_experiments
from tiny_transformer_lab.generation import save_generated_stories
from tiny_transformer_lab.model import TinyTransformerLanguageModel, count_parameters
from tiny_transformer_lab.training import calculate_metrics, select_device, train_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Complete PUSL 3205 Lab Sheet: Developing a Tiny Transformer Language Model."
    )
    parser.add_argument("--config", default="config.json", help="Path to the JSON configuration file.")
    parser.add_argument("--skip-experiments", action="store_true", help="Skip the additional layer/head/epoch settings experiments.")
    parser.add_argument("--train-samples", type=int, help="Override the number of training stories to load.")
    parser.add_argument("--validation-samples", type=int, help="Override the number of validation stories to load.")
    parser.add_argument("--epochs", type=int, help="Override the number of training epochs.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = LabConfig.from_json(args.config)
    if args.train_samples is not None:
        config.train_samples = args.train_samples
    if args.validation_samples is not None:
        config.validation_samples = args.validation_samples
    if args.epochs is not None:
        config.epochs = args.epochs
    config.validate()

    set_seed(config.seed)
    root = Path(__file__).resolve().parent
    results_dir = root / "Results"
    model_dir = results_dir / "model"
    results_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 76)
    print("PUSL 3205 - Developing a Tiny Transformer Language Model")
    print("=" * 76)
    print(f"PyTorch version: {torch.__version__}")
    device = select_device()
    print(f"Selected device: {device}")

    # 1. Load and explore the Hugging Face TinyStories dataset.
    train_stories = collect_stories(config.dataset_name, "train", config.train_samples)
    try:
        validation_stories = collect_stories(config.dataset_name, "validation", config.validation_samples)
    except RuntimeError as exc:
        raise RuntimeError(
            "The lab requires a separate validation split for validation loss and perplexity. "
            "The expected TinyStories validation split could not be loaded. "
            "Please check the dataset availability rather than silently using training data."
        ) from exc
    save_dataset_exploration(train_stories, validation_stories, results_dir, config.dataset_name)

    # 2. Character-level text preprocessing and vocabulary construction.
    vocabulary = build_character_vocabulary(train_stories)
    save_vocabulary(vocabulary, model_dir / "vocab.json")
    print(f"Character vocabulary size (including special tokens): {len(vocabulary)}")

    # 3. Input/target sequences: x contains characters t...t+n and y contains t+1...t+n+1.
    train_tokens = encode_stories(train_stories, vocabulary)
    validation_tokens = encode_stories(validation_stories, vocabulary)
    train_dataset = NextTokenDataset(train_tokens, config.block_size)
    validation_dataset = NextTokenDataset(validation_tokens, config.block_size)
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, drop_last=True)
    validation_loader = DataLoader(validation_dataset, batch_size=config.batch_size, shuffle=False, drop_last=False)
    if len(train_loader) == 0:
        raise RuntimeError(
            "No full training batch was created. Increase train_samples or lower batch_size/block_size in config.json."
        )
    if len(validation_loader) == 0:
        raise RuntimeError("No validation batches were created. Increase validation_samples or lower batch_size.")
    print(f"Training windows: {len(train_dataset):,}; validation windows: {len(validation_dataset):,}")

    # 4-5. Define and initialize the decoder-only Transformer, loss and optimizer.
    model = TinyTransformerLanguageModel(
        vocab_size=len(vocabulary),
        block_size=config.block_size,
        n_embd=config.n_embd,
        n_head=config.n_head,
        n_layer=config.n_layer,
        dropout=config.dropout,
    )
    print(f"Model parameters: {count_parameters(model):,}")

    # 6-7. Train, monitor train/validation losses, and save the loss curve.
    history = train_model(
        model, train_loader, validation_loader, config, device, results_dir, vocabulary
    )

    # Continue with the best validation-loss checkpoint rather than simply the last epoch.
    best_checkpoint_path = model_dir / "best_model.pt"
    try:
        best_checkpoint = torch.load(best_checkpoint_path, map_location=device, weights_only=False)
    except TypeError:  # Compatibility with older PyTorch releases.
        best_checkpoint = torch.load(best_checkpoint_path, map_location=device)
    model.load_state_dict(best_checkpoint["model_state_dict"])
    model.to(device)

    # 8. Evaluate the best checkpoint on the held-out validation subset.
    metrics = calculate_metrics(model, validation_loader, device, config)
    metrics.update(
        {
            "dataset": config.dataset_name,
            "train_stories": len(train_stories),
            "validation_stories": len(validation_stories),
            "vocabulary_size": len(vocabulary),
            "trainable_parameters": count_parameters(model),
            "device": str(device),
            "epochs_completed": len(history),
        }
    )
    with (results_dir / "evaluation_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2, ensure_ascii=False)
    print("Evaluation:", json.dumps(metrics, indent=2, ensure_ascii=False))

    # 9. Generate stories from starting prompts and save them.
    save_generated_stories(
        model,
        vocabulary,
        config,
        device,
        results_dir / "generated_stories.txt",
    )

    # Save a concise run summary for the lab report.
    summary = {
        "project": "Developing a Tiny Transformer Language Model",
        "dataset": config.dataset_name,
        "configuration": config.to_dict(),
        "final_training_loss": history[-1]["train_loss"],
        "final_validation_loss": metrics["validation_cross_entropy_loss"],
        "validation_perplexity": metrics["validation_perplexity"],
        "model_parameters": count_parameters(model),
        "best_checkpoint": "model/best_model.pt",
        "last_checkpoint": "model/last_model.pt",
    }
    with (results_dir / "run_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)

    # 10. Optional controlled settings experiments.
    if not args.skip_experiments:
        run_setting_experiments(
            config, train_dataset, validation_dataset, vocabulary, results_dir,
            baseline_model=model, baseline_history=history, baseline_metrics=metrics,
        )
    else:
        print("Settings experiments were skipped by request (--skip-experiments).")

    print("\nAll main outputs have been saved under:", results_dir.resolve())
    print("Best model checkpoint:", (model_dir / "best_model.pt").resolve())
    print("To start the optional Gradio interface, run:")
    print("  python chat_app.py")


if __name__ == "__main__":
    main()
