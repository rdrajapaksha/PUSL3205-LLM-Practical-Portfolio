from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class LabConfig:
    dataset_name: str = "roneneldan/TinyStories"
    train_samples: int = 1500
    validation_samples: int = 200
    block_size: int = 128
    batch_size: int = 64
    epochs: int = 5
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    n_embd: int = 128
    n_head: int = 4
    n_layer: int = 3
    dropout: float = 0.1
    gradient_clip: float = 1.0
    seed: int = 42
    max_train_batches_per_epoch: int | None = None
    max_validation_batches: int | None = None
    generation_max_new_tokens: int = 400
    generation_temperature: float = 0.8
    generation_top_k: int = 40
    experiment_epochs: int = 2
    experiment_max_batches: int = 12

    @classmethod
    def from_json(cls, path: str | Path) -> "LabConfig":
        with Path(path).open("r", encoding="utf-8") as file:
            raw: dict[str, Any] = json.load(file)
        known = {field for field in cls.__dataclass_fields__}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"Unknown configuration key(s): {', '.join(sorted(unknown))}")
        config = cls(**raw)
        config.validate()
        return config

    def validate(self) -> None:
        positive_ints = {
            "train_samples": self.train_samples,
            "validation_samples": self.validation_samples,
            "block_size": self.block_size,
            "batch_size": self.batch_size,
            "epochs": self.epochs,
            "n_embd": self.n_embd,
            "n_head": self.n_head,
            "n_layer": self.n_layer,
            "generation_max_new_tokens": self.generation_max_new_tokens,
            "experiment_epochs": self.experiment_epochs,
            "experiment_max_batches": self.experiment_max_batches,
        }
        for name, value in positive_ints.items():
            if not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer; got {value!r}")
        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1).")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if self.generation_temperature <= 0:
            raise ValueError("generation_temperature must be positive.")
        for name in ("max_train_batches_per_epoch", "max_validation_batches"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, int) or value <= 0):
                raise ValueError(f"{name} must be null or a positive integer.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str | Path) -> None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8") as file:
            json.dump(self.to_dict(), file, indent=2, ensure_ascii=False)
