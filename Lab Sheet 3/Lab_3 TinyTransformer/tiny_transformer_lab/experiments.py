from __future__ import annotations

import csv
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .config import LabConfig
from .generation import generate_text
from .model import TinyTransformerLanguageModel, count_parameters
from .training import calculate_metrics, select_device, train_model


def run_setting_experiments(
    base_config: LabConfig,
    train_dataset,
    validation_dataset,
    vocabulary: dict[str, int],
    output_dir: str | Path,
    baseline_model: TinyTransformerLanguageModel | None = None,
    baseline_history: list[dict] | None = None,
    baseline_metrics: dict | None = None,
) -> list[dict]:
    """Run compact, controlled settings experiments for layers, heads and epochs."""
    root = Path(output_dir) / "experiments"
    root.mkdir(parents=True, exist_ok=True)
    device = select_device()
    experiments = [
        ("fewer_layers", {"n_layer": max(1, base_config.n_layer - 1)}),
        ("fewer_attention_heads", {"n_head": max(1, base_config.n_head // 2)}),
        ("more_epochs", {"epochs": max(base_config.epochs + 1, base_config.experiment_epochs)}),
    ]
    summary: list[dict] = []

    if baseline_model is not None and baseline_history and baseline_metrics is not None:
        baseline_text = generate_text(
            baseline_model, "Once upon a time", vocabulary, base_config, device, max_new_tokens=160
        )
        summary.append({
            "experiment": "baseline",
            "changed_setting": "default configuration",
            "n_layer": base_config.n_layer,
            "n_head": base_config.n_head,
            "epochs": base_config.epochs,
            "trainable_parameters": count_parameters(baseline_model),
            "final_train_loss": baseline_history[-1]["train_loss"],
            "final_validation_loss": baseline_metrics["validation_cross_entropy_loss"],
            "validation_perplexity": baseline_metrics["validation_perplexity"],
            "generated_sample": baseline_text.replace("\n", " ")[:300],
        })

    for name, changes in experiments:
        # Reuse the same seed for each variant to reduce avoidable random variation.
        torch.manual_seed(base_config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(base_config.seed)
        config = LabConfig(**base_config.to_dict())
        for key, value in changes.items():
            setattr(config, key, value)
        config.max_train_batches_per_epoch = base_config.experiment_max_batches
        config.max_validation_batches = base_config.experiment_max_batches
        config.validate()

        train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, drop_last=True)
        validation_loader = DataLoader(validation_dataset, batch_size=config.batch_size, shuffle=False, drop_last=False)
        model = TinyTransformerLanguageModel(
            vocab_size=len(vocabulary),
            block_size=config.block_size,
            n_embd=config.n_embd,
            n_head=config.n_head,
            n_layer=config.n_layer,
            dropout=config.dropout,
        )
        experiment_dir = root / name
        history = train_model(
            model, train_loader, validation_loader, config, device, experiment_dir, vocabulary
        )
        best_checkpoint_path = experiment_dir / "model" / "best_model.pt"
        try:
            best_checkpoint = torch.load(best_checkpoint_path, map_location=device, weights_only=False)
        except TypeError:
            best_checkpoint = torch.load(best_checkpoint_path, map_location=device)
        model.load_state_dict(best_checkpoint["model_state_dict"])
        model.to(device)
        metrics = calculate_metrics(model, validation_loader, device, config)
        generated = generate_text(
            model, "Once upon a time", vocabulary, config, device, max_new_tokens=160
        )
        result = {
            "experiment": name,
            "changed_setting": ", ".join(f"{key}={value}" for key, value in changes.items()),
            "n_layer": config.n_layer,
            "n_head": config.n_head,
            "epochs": config.epochs,
            "trainable_parameters": count_parameters(model),
            "final_train_loss": history[-1]["train_loss"],
            "final_validation_loss": metrics["validation_cross_entropy_loss"],
            "validation_perplexity": metrics["validation_perplexity"],
            "generated_sample": generated.replace("\n", " ")[:300],
        }
        summary.append(result)
        with (experiment_dir / "experiment_result.json").open("w", encoding="utf-8") as file:
            json.dump(result, file, indent=2, ensure_ascii=False)
        print(f"Experiment '{name}' completed: validation loss={result['final_validation_loss']}")

    comparison_path = Path(output_dir) / "experiment_comparison.csv"
    with comparison_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    with (Path(output_dir) / "experiment_comparison.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)
    return summary
