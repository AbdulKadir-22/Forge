"""Data loading, tokenizer reuse, and next-token batching for Forge 0.3."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tokenizer import CharTokenizer

DATA_PATH = REPO_ROOT / "datasets" / "tinyshakespeare.txt"
EXISTING_TOKENIZER_PATH = REPO_ROOT / "checkpoints" / "forge02_tokenizer.json"
DEFAULT_CONTEXT_LENGTH = 128
DEFAULT_TRAIN_FRACTION = 0.9


def load_tokenizer(
    data_path: Path = DATA_PATH,
    tokenizer_path: Path | None = EXISTING_TOKENIZER_PATH,
) -> CharTokenizer:
    """Reuse the existing v0.2 CharTokenizer if available, else build from text."""
    if tokenizer_path is not None and tokenizer_path.exists():
        return CharTokenizer.load(tokenizer_path)
    return CharTokenizer.from_file(data_path)


def load_splits(
    data_path: Path = DATA_PATH,
    train_fraction: float = DEFAULT_TRAIN_FRACTION,
    tokenizer: CharTokenizer | None = None,
) -> Tuple[CharTokenizer, torch.Tensor, torch.Tensor]:
    """Load corpus, encode with CharTokenizer, and split into train/val tensors."""
    if tokenizer is None:
        tokenizer = load_tokenizer(data_path=data_path)
    text = Path(data_path).read_text(encoding="utf-8")
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    split_idx = int(train_fraction * len(data))
    train_data = data[:split_idx]
    val_data = data[split_idx:]
    return tokenizer, train_data, val_data


def get_batch(
    data: torch.Tensor,
    batch_size: int,
    context_length: int = DEFAULT_CONTEXT_LENGTH,
    device: str | torch.device = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample a random batch of (x, y) where y is x shifted right by 1 token.

    Returns:
        x: LongTensor of shape (batch_size, context_length)
        y: LongTensor of shape (batch_size, context_length)
    """
    if len(data) <= context_length:
        raise ValueError(
            f"Data length ({len(data)}) must exceed context_length ({context_length})."
        )
    idx = torch.randint(0, len(data) - context_length, (batch_size,))
    x = torch.stack([data[i : i + context_length] for i in idx])
    y = torch.stack([data[i + 1 : i + context_length + 1] for i in idx])
    return x.to(device), y.to(device)


def main() -> None:
    """Phase 1 sanity check for tokenizer, splits, and shifted batching."""
    torch.manual_seed(1337)
    tokenizer, train_data, val_data = load_splits()

    batch_size = 4
    context_length = DEFAULT_CONTEXT_LENGTH
    x, y = get_batch(train_data, batch_size=batch_size, context_length=context_length)

    print(f"Tokenizer: {tokenizer} (reused from {EXISTING_TOKENIZER_PATH.name})")
    print(f"Corpus tokens: total={len(train_data) + len(val_data):,}, "
          f"train={len(train_data):,}, val={len(val_data):,}")
    print(f"Batch shapes: x={tuple(x.shape)}, y={tuple(y.shape)}, dtype={x.dtype}")
    print(f"Token range: x=[{int(x.min())}, {int(x.max())}], "
          f"y=[{int(y.min())}, {int(y.max())}], vocab_size={tokenizer.vocab_size}")

    assert x.shape == (batch_size, context_length)
    assert y.shape == (batch_size, context_length)
    assert 0 <= int(x.min()) and int(x.max()) < tokenizer.vocab_size
    assert 0 <= int(y.min()) and int(y.max()) < tokenizer.vocab_size
    assert torch.equal(x[:, 1:], y[:, :-1]), "y must be x shifted by 1 position!"

    print("Shift check: torch.equal(x[:, 1:], y[:, :-1]) -> True")
    print(f"Sample x[0][:40]: {tokenizer.decode(x[0, :40].tolist())!r}")
    print(f"Sample y[0][:40]: {tokenizer.decode(y[0, :40].tolist())!r}")
    print("Phase 1 sanity check PASSED.")


if __name__ == "__main__":
    main()
