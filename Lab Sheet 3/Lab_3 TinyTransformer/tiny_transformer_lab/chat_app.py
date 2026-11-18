from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .generation import generate_text, load_model_from_checkpoint
from .training import select_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the optional Gradio Tiny Transformer chat/story interface.")
    parser.add_argument(
        "--checkpoint",
        default="Results/model/best_model.pt",
        help="Path to the trained best_model.pt checkpoint.",
    )
    parser.add_argument("--share", action="store_true", help="Create a public Gradio sharing link. Use carefully.")
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint)
    if not checkpoint.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint}. Run 'python main.py' first to train and save the model."
        )
    try:
        import gradio as gr
    except ImportError as exc:
        raise ImportError("Gradio is optional. Install it with: pip install -r requirements-chat.txt") from exc

    device = select_device()
    model, vocabulary, config = load_model_from_checkpoint(checkpoint, device)

    def respond(message: str, history):
        prompt = (message or "").strip()
        if not prompt:
            return "Please enter a story prompt."
        try:
            return generate_text(model, prompt, vocabulary, config, device)
        except Exception as exc:  # Return a readable UI error rather than crashing the interface.
            return f"Generation error: {exc}"

    app = gr.ChatInterface(
        fn=respond,
        title="Tiny Transformer Story Generator",
        description="Enter a short prompt. This locally trained character-level Transformer will continue the story.",
        examples=["Once upon a time", "A little rabbit lived", "In a small forest"],
    )
    app.launch(share=args.share)


if __name__ == "__main__":
    main()
