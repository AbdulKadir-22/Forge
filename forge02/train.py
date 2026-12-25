"""Train Forge 0.2 (context-aware character-level MLP language model)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn

from forge02.model import BLOCK_SIZE, EMBED_DIM, HIDDEN_DIM, Forge02
from tokenizer import CharTokenizer

DATA_PATH = Path("datasets/tinyshakespeare.txt")
CHECKPOINT_DIR = Path("checkpoints")
MODEL_PATH = CHECKPOINT_DIR / "forge02.pt"
TOKENIZER_PATH = CHECKPOINT_DIR / "forge02_tokenizer.json"
LOSSES_PATH = CHECKPOINT_DIR / "forge02_losses.json"

TRAIN_FRACTION = 0.9
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
MAX_STEPS = 5000
EVAL_INTERVAL = 250
EVAL_BATCHES = 50


def get_batch(
    data: torch.Tensor, block_size: int, batch_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a random mini-batch of ``(context, target)`` pairs."""
    idx = torch.randint(0, len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in idx])
    y = torch.stack([data[i + block_size] for i in idx])
    return x, y


@torch.no_grad()
def estimate_loss(
    model: Forge02,
    data: torch.Tensor,
    criterion: nn.Module,
    block_size: int = BLOCK_SIZE,
    batch_size: int = BATCH_SIZE,
    eval_batches: int = EVAL_BATCHES,
) -> float:
    """Estimate average cross-entropy loss over several random batches."""
    model.eval()
    losses: list[float] = []
    for _ in range(eval_batches):
        xb, yb = get_batch(data, block_size, batch_size)
        logits = model(xb)
        losses.append(float(criterion(logits, yb).item()))
    model.train()
    return sum(losses) / len(losses)


def main() -> None:
    """Load data, train Forge02, and save weights, tokenizer, and loss history."""
    torch.manual_seed(1337)

    tokenizer = CharTokenizer.from_file(DATA_PATH)
    text = DATA_PATH.read_text(encoding="utf-8")
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)

    split_idx = int(TRAIN_FRACTION * len(data))
    train_data = data[:split_idx]
    val_data = data[split_idx:]

    model = Forge02(
        vocab_size=tokenizer.vocab_size,
        block_size=BLOCK_SIZE,
        embed_dim=EMBED_DIM,
        hidden_dim=HIDDEN_DIM,
    )
    param_count = sum(p.numel() for p in model.parameters())
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print(
        f"Loaded {DATA_PATH} | vocab_size={tokenizer.vocab_size} | "
        f"block_size={BLOCK_SIZE} | params={param_count:,}"
    )

    loss_history: list[dict[str, float | int]] = []

    for step in range(1, MAX_STEPS + 1):
        xb, yb = get_batch(train_data, BLOCK_SIZE, BATCH_SIZE)
        logits = model(xb)
        loss = criterion(logits, yb)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step == 1 or step % EVAL_INTERVAL == 0 or step == MAX_STEPS:
            train_loss = estimate_loss(model, train_data, criterion)
            val_loss = estimate_loss(model, val_data, criterion)
            loss_history.append(
                {
                    "step": step,
                    "train_loss": round(train_loss, 6),
                    "val_loss": round(val_loss, 6),
                }
            )
            print(
                f"step {step:4d}/{MAX_STEPS} | "
                f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f}"
            )

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "vocab_size": tokenizer.vocab_size,
            "block_size": BLOCK_SIZE,
            "embed_dim": EMBED_DIM,
            "hidden_dim": HIDDEN_DIM,
        },
        MODEL_PATH,
    )
    tokenizer.save(TOKENIZER_PATH)
    LOSSES_PATH.write_text(json.dumps(loss_history, indent=2), encoding="utf-8")
    print(
        f"Saved model to {MODEL_PATH}, tokenizer to {TOKENIZER_PATH}, "
        f"and losses to {LOSSES_PATH}"
    )


if __name__ == "__main__":
    main()
