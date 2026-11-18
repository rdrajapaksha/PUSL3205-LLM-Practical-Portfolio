from __future__ import annotations

from pathlib import Path

import torch

from .config import LabConfig
from .model import TinyTransformerLanguageModel


def decode_ids(token_ids: list[int], vocabulary: dict[str, int]) -> str:
    reverse_vocab = {index: token for token, index in vocabulary.items()}
    output: list[str] = []
    ignored = {"<PAD>", "<BOS>", "<EOS>"}
    for token_id in token_ids:
        token = reverse_vocab.get(int(token_id), "<UNK>")
        if token in ignored:
            continue
        output.append("�" if token == "<UNK>" else token)
    return "".join(output)


def generate_text(
    model: TinyTransformerLanguageModel,
    prompt: str,
    vocabulary: dict[str, int],
    config: LabConfig,
    device: torch.device,
    max_new_tokens: int | None = None,
) -> str:
    unknown_id = vocabulary["<UNK>"]
    prompt_ids = [vocabulary["<BOS>"]] + [vocabulary.get(char, unknown_id) for char in prompt]
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    output = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens or config.generation_max_new_tokens,
        temperature=config.generation_temperature,
        top_k=config.generation_top_k,
        eos_token_id=vocabulary["<EOS>"],
    )
    return decode_ids(output[0].tolist(), vocabulary)


def save_generated_stories(
    model: TinyTransformerLanguageModel,
    vocabulary: dict[str, int],
    config: LabConfig,
    device: torch.device,
    output_path: str | Path,
) -> list[tuple[str, str]]:
    prompts = ["Once upon a time", "One day, a little girl", "In a small forest"]
    results: list[tuple[str, str]] = []
    model.eval()
    for prompt in prompts:
        generated = generate_text(model, prompt, vocabulary, config, device)
        results.append((prompt, generated))
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for index, (prompt, story) in enumerate(results, start=1):
            file.write(f"PROMPT {index}: {prompt}\n")
            file.write("-" * 70 + "\n")
            file.write(story.strip() + "\n\n")
    return results


def load_model_from_checkpoint(
    checkpoint_path: str | Path, device: torch.device
) -> tuple[TinyTransformerLanguageModel, dict[str, int], LabConfig]:
    # weights_only=False is required because this project checkpoint also stores
    # simple configuration/vocabulary dictionaries in addition to tensor weights.
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:  # Compatibility with older PyTorch releases.
        checkpoint = torch.load(checkpoint_path, map_location=device)
    model_config = checkpoint["model_config"]
    model = TinyTransformerLanguageModel(**model_config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    vocabulary = checkpoint["vocabulary"]
    config = LabConfig(**checkpoint["lab_config"])
    return model, vocabulary, config
