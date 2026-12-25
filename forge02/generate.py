"""Generate text from a trained Forge 0.2 checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from forge02.model import BLOCK_SIZE, EMBED_DIM, HIDDEN_DIM, Forge02
from tokenizer import CharTokenizer

CHECKPOINT_DIR = Path("checkpoints")
MODEL_PATH = CHECKPOINT_DIR / "forge02.pt"
TOKENIZER_PATH = CHECKPOINT_DIR / "forge02_tokenizer.json"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for text generation."""
    parser = argparse.ArgumentParser(
        description="Sample text from a trained Forge 0.2 checkpoint."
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
        default=300,
        help="Number of new characters to generate (default: 300).",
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


def load_model(model_path: Path, vocab_size: int) -> Forge02:
    """Instantiate and load a saved Forge 0.2 checkpoint."""
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    model = Forge02(
        vocab_size=checkpoint.get("vocab_size", vocab_size),
        block_size=checkpoint.get("block_size", BLOCK_SIZE),
        embed_dim=checkpoint.get("embed_dim", EMBED_DIM),
        hidden_dim=checkpoint.get("hidden_dim", HIDDEN_DIM),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def pad_prompt(prompt: str, block_size: int) -> str:
    """Left-pad a short prompt with newlines so it meets ``block_size``."""
    # Choice: left-pad with '\n' to represent a clean line-start boundary.
    if len(prompt) < block_size:
        return "\n" * (block_size - len(prompt)) + prompt
    return prompt


def main() -> None:
    """Load Forge 0.2 and its tokenizer, then print generated text."""
    torch.manual_seed(1337)
    args = parse_args()

    if not args.prompt:
        raise ValueError("--prompt must be a non-empty string.")

    tokenizer = CharTokenizer.load(TOKENIZER_PATH)
    model = load_model(MODEL_PATH, tokenizer.vocab_size)

    seeded_prompt = pad_prompt(args.prompt, model.block_size)
    prompt_ids = tokenizer.encode(seeded_prompt)
    idx = torch.tensor([prompt_ids], dtype=torch.long)

    output_ids = model.generate(
        idx,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
    )
    # Strip the left-padding characters added before the original prompt.
    pad_len = len(seeded_prompt) - len(args.prompt)
    print(tokenizer.decode(output_ids[0, pad_len:].tolist()))


if __name__ == "__main__":
    main()
