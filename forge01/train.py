"""Train a character-level bigram language model on TinyShakespeare."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn

from forge01.model import BigramLM
from tokenizer import CharTokenizer

DATA_PATH = Path("datasets/tinyshakespeare.txt")
CHECKPOINT_DIR = Path("checkpoints")
MODEL_PATH = CHECKPOINT_DIR / "bigram.pt"
TOKENIZER_PATH = CHECKPOINT_DIR / "tokenizer.json"

TRAIN_FRACTION = 0.9
BATCH_SIZE = 4096
LEARNING_RATE = 1e-2
MAX_STEPS = 3000
EVAL_INTERVAL = 300


def get_batch(
    x: torch.Tensor, y: torch.Tensor, batch_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a random mini-batch of bigram (current, next) pairs."""
    indices = torch.randint(0, x.size(0), (batch_size,))
    return x[indices], y[indices]


@torch.no_grad()
def evaluate_loss(
    model: BigramLM,
    x: torch.Tensor,
    y: torch.Tensor,
    criterion: nn.Module,
) -> float:
    """Compute cross-entropy loss over an entire split."""
    model.eval()
    logits = model(x)
    loss = criterion(logits, y)
    model.train()
    return float(loss.item())


def main() -> None:
    """Load data, train BigramLM, and save model and tokenizer."""
    torch.manual_seed(1337)

    tokenizer = CharTokenizer.from_file(DATA_PATH)
    text = DATA_PATH.read_text(encoding="utf-8")
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)

    split_idx = int(TRAIN_FRACTION * len(data))
    train_data = data[:split_idx]
    val_data = data[split_idx:]

    train_x, train_y = train_data[:-1], train_data[1:]
    val_x, val_y = val_data[:-1], val_data[1:]

    model = BigramLM(tokenizer.vocab_size)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print(
        f"Loaded {DATA_PATH} | vocab_size={tokenizer.vocab_size} | "
        f"train_pairs={len(train_x)} | val_pairs={len(val_x)}"
    )

    for step in range(1, MAX_STEPS + 1):
        xb, yb = get_batch(train_x, train_y, BATCH_SIZE)
        logits = model(xb)
        loss = criterion(logits, yb)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step == 1 or step % EVAL_INTERVAL == 0 or step == MAX_STEPS:
            train_loss = evaluate_loss(model, train_x, train_y, criterion)
            val_loss = evaluate_loss(model, val_x, val_y, criterion)
            print(
                f"step {step:4d}/{MAX_STEPS} | "
                f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f}"
            )

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "vocab_size": tokenizer.vocab_size,
        },
        MODEL_PATH,
    )
    tokenizer.save(TOKENIZER_PATH)
    print(f"Saved model to {MODEL_PATH} and tokenizer to {TOKENIZER_PATH}")


if __name__ == "__main__":
    main()
