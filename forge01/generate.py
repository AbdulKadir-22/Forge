"""Generate text from a trained character-level bigram language model."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from forge01.model import BigramLM
from tokenizer import CharTokenizer

CHECKPOINT_DIR = Path("checkpoints")
MODEL_PATH = CHECKPOINT_DIR / "bigram.pt"
TOKENIZER_PATH = CHECKPOINT_DIR / "tokenizer.json"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for text generation."""
    parser = argparse.ArgumentParser(
        description="Sample text from a trained BigramLM checkpoint."
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="\n",
        help="Initial text used to seed generation (default: newline).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=500,
        help="Number of new characters to generate (default: 500).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Sampling temperature (default: 1.0).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Optional top-k cutoff for sampling (default: None).",
    )
    return parser.parse_args()


def load_model(model_path: Path, vocab_size: int) -> BigramLM:
    """Instantiate and load a saved BigramLM checkpoint."""
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    model = BigramLM(checkpoint.get("vocab_size", vocab_size))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def main() -> None:
    """Load the saved model and tokenizer, then print generated text."""
    torch.manual_seed(1337)
    args = parse_args()

    if not args.prompt:
        raise ValueError("--prompt must be a non-empty string.")

    tokenizer = CharTokenizer.load(TOKENIZER_PATH)
    model = load_model(MODEL_PATH, tokenizer.vocab_size)

    prompt_ids = tokenizer.encode(args.prompt)
    idx = torch.tensor([prompt_ids], dtype=torch.long)

    output_ids = model.generate(
        idx,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
    )
    print(tokenizer.decode(output_ids[0].tolist()))


if __name__ == "__main__":
    main()
