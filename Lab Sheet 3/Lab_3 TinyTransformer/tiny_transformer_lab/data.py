from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path
from typing import Iterable

import torch
from torch.utils.data import Dataset

SPECIAL_TOKENS = ["<PAD>", "<UNK>", "<BOS>", "<EOS>"]


def _get_text(record: dict) -> str:
    """Extract the story text from a Hugging Face dataset record."""
    value = record.get("text")
    if isinstance(value, str):
        return value.strip()
    # Fallback for a dataset revision with a differently named text column.
    for candidate in record.values():
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return ""


def collect_stories(dataset_name: str, split: str, limit: int) -> list[str]:
    """Load only a small streaming subset so the complete dataset is not downloaded."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "The 'datasets' package is missing. Install dependencies with: pip install -r requirements.txt"
        ) from exc

    print(f"Loading {dataset_name!r} split={split!r} (streaming, limit={limit}) ...")
    try:
        dataset = load_dataset(dataset_name, split=split, streaming=True)
    except Exception as exc:
        raise RuntimeError(
            f"Could not load Hugging Face dataset '{dataset_name}' split '{split}'. "
            "Check your internet connection and the dataset ID, then try again. "
            f"Original error: {exc}"
        ) from exc

    stories: list[str] = []
    for record in dataset:
        text = _get_text(record)
        if text:
            stories.append(text)
        if len(stories) >= limit:
            break

    if not stories:
        raise RuntimeError(
            f"No text stories were loaded from split '{split}'. Check the dataset schema or dataset availability."
        )
    if len(stories) < limit:
        print(f"Note: requested {limit} stories, but only {len(stories)} non-empty stories were available.")
    print(f"Loaded {len(stories)} stories from {split}.")
    return stories


def save_dataset_exploration(
    train_stories: list[str], validation_stories: list[str], output_dir: str | Path,
    dataset_name: str = "roneneldan/TinyStories",
) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    lengths = [len(story) for story in train_stories]
    overview = {
        "dataset": dataset_name,
        "train_stories_loaded": len(train_stories),
        "validation_stories_loaded": len(validation_stories),
        "train_total_characters": sum(lengths),
        "train_average_story_length_characters": round(statistics.mean(lengths), 2),
        "train_median_story_length_characters": round(statistics.median(lengths), 2),
        "train_min_story_length_characters": min(lengths),
        "train_max_story_length_characters": max(lengths),
        "validation_total_characters": sum(len(s) for s in validation_stories),
        "text_field": "text",
        "tokenization": "character-level with PAD, UNK, BOS and EOS special tokens",
    }
    with (output / "dataset_overview.json").open("w", encoding="utf-8") as file:
        json.dump(overview, file, indent=2, ensure_ascii=False)

    with (output / "sample_stories.txt").open("w", encoding="utf-8") as file:
        for index, story in enumerate(train_stories[:5], start=1):
            file.write(f"{'=' * 24} STORY {index} {'=' * 24}\n")
            file.write(story + "\n\n")

    with (output / "text_length_analysis.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["story_index", "split", "character_length"])
        for index, story in enumerate(train_stories, start=1):
            writer.writerow([index, "train", len(story)])
        for index, story in enumerate(validation_stories, start=1):
            writer.writerow([index, "validation", len(story)])
    print(f"Dataset exploration saved in: {output.resolve()}")


def build_character_vocabulary(train_stories: Iterable[str]) -> dict[str, int]:
    characters = sorted({character for story in train_stories for character in story})
    tokens = SPECIAL_TOKENS + characters
    return {token: index for index, token in enumerate(tokens)}


def encode_story(story: str, vocabulary: dict[str, int]) -> list[int]:
    unknown_id = vocabulary["<UNK>"]
    return [vocabulary["<BOS>"]] + [vocabulary.get(char, unknown_id) for char in story] + [vocabulary["<EOS>"]]


def encode_stories(stories: Iterable[str], vocabulary: dict[str, int]) -> torch.Tensor:
    ids: list[int] = []
    for story in stories:
        ids.extend(encode_story(story, vocabulary))
    if len(ids) < 3:
        raise ValueError("Not enough encoded text to create next-token training sequences.")
    return torch.tensor(ids, dtype=torch.long)


def save_vocabulary(vocabulary: dict[str, int], path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as file:
        json.dump(vocabulary, file, ensure_ascii=False, indent=2)


class NextTokenDataset(Dataset):
    """Non-overlapping context windows for next-character prediction."""

    def __init__(self, token_ids: torch.Tensor, block_size: int):
        if token_ids.ndim != 1:
            raise ValueError("token_ids must be a one-dimensional tensor")
        if len(token_ids) <= block_size:
            raise ValueError(
                f"Encoded split has {len(token_ids)} tokens, but block_size is {block_size}. "
                "Increase the sample count or reduce block_size."
            )
        self.tokens = token_ids
        self.block_size = block_size
        self.number_of_windows = (len(token_ids) - 1) // block_size

    def __len__(self) -> int:
        return self.number_of_windows

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if index < 0 or index >= len(self):
            raise IndexError(index)
        start = index * self.block_size
        chunk = self.tokens[start : start + self.block_size + 1]
        x = chunk[:-1]
        y = chunk[1:]
        return x, y
