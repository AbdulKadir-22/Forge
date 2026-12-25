"""Compare Forge 0.1 (bigram) and Forge 0.2 (context-aware MLP) on loss and size."""

from __future__ import annotations

import json
import sys
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn

from forge02.model import BLOCK_SIZE, EMBED_DIM, HIDDEN_DIM, Forge02
from forge01.model import BigramLM
from tokenizer import CharTokenizer

DATA_PATH = Path("datasets/tinyshakespeare.txt")
CHECKPOINT_DIR = Path("checkpoints")
BIGRAM_PATH = CHECKPOINT_DIR / "bigram.pt"
BIGRAM_TOKENIZER_PATH = CHECKPOINT_DIR / "tokenizer.json"
FORGE02_PATH = CHECKPOINT_DIR / "forge02.pt"
FORGE02_LOSSES_PATH = CHECKPOINT_DIR / "forge02_losses.json"
COMPARISON_PATH = CHECKPOINT_DIR / "comparison.json"

TRAIN_FRACTION = 0.9


@torch.no_grad()
def evaluate_bigram(model: BigramLM, data: torch.Tensor) -> float:
    """Compute exact cross-entropy loss of Forge 0.1 on a 1-D token tensor."""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    logits = model(data[:-1])
    return float(criterion(logits, data[1:]).item())


def main() -> None:
    """Load both models' metrics, print a comparison table, and save JSON."""
    torch.manual_seed(1337)

    if not BIGRAM_PATH.exists():
        print(
            f"Missing Forge 0.1 checkpoint at {BIGRAM_PATH}. "
            "Run `python train.py` first."
        )
        sys.exit(0)

    if not FORGE02_LOSSES_PATH.exists():
        print(
            f"Missing Forge 0.2 loss log at {FORGE02_LOSSES_PATH}. "
            "Run `python forge02_train.py` first."
        )
        sys.exit(0)

    tokenizer = CharTokenizer.load(BIGRAM_TOKENIZER_PATH)
    text = DATA_PATH.read_text(encoding="utf-8")
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)

    split_idx = int(TRAIN_FRACTION * len(data))
    train_data = data[:split_idx]
    val_data = data[split_idx:]

    bigram_ckpt = torch.load(BIGRAM_PATH, map_location="cpu", weights_only=True)
    bigram_model = BigramLM(bigram_ckpt.get("vocab_size", tokenizer.vocab_size))
    bigram_model.load_state_dict(bigram_ckpt["model_state_dict"])
    bigram_params = sum(p.numel() for p in bigram_model.parameters())
    bigram_train_loss = evaluate_bigram(bigram_model, train_data)
    bigram_val_loss = evaluate_bigram(bigram_model, val_data)

    losses_log = json.loads(FORGE02_LOSSES_PATH.read_text(encoding="utf-8"))
    final_entry = losses_log[-1]
    forge02_train_loss = float(final_entry["train_loss"])
    forge02_val_loss = float(final_entry["val_loss"])

    if FORGE02_PATH.exists():
        f02_ckpt = torch.load(FORGE02_PATH, map_location="cpu", weights_only=True)
        forge02_model = Forge02(
            vocab_size=f02_ckpt.get("vocab_size", tokenizer.vocab_size),
            block_size=f02_ckpt.get("block_size", BLOCK_SIZE),
            embed_dim=f02_ckpt.get("embed_dim", EMBED_DIM),
            hidden_dim=f02_ckpt.get("hidden_dim", HIDDEN_DIM),
        )
    else:
        forge02_model = Forge02(vocab_size=tokenizer.vocab_size)
    forge02_params = sum(p.numel() for p in forge02_model.parameters())

    print(f"{'Model':<10} | {'Final Train Loss':>16} | {'Final Val Loss':>14} | {'Params':>8}")
    print("-" * 57)
    print(
        f"{'Forge 0.1':<10} | {bigram_train_loss:>16.4f} | "
        f"{bigram_val_loss:>14.4f} | {bigram_params:>8,}"
    )
    print(
        f"{'Forge 0.2':<10} | {forge02_train_loss:>16.4f} | "
        f"{forge02_val_loss:>14.4f} | {forge02_params:>8,}"
    )

    comparison = {
        "forge_0_1": {
            "final_train_loss": round(bigram_train_loss, 6),
            "final_val_loss": round(bigram_val_loss, 6),
            "params": bigram_params,
        },
        "forge_0_2": {
            "final_train_loss": round(forge02_train_loss, 6),
            "final_val_loss": round(forge02_val_loss, 6),
            "params": forge02_params,
        },
        "val_loss_improvement": round(bigram_val_loss - forge02_val_loss, 6),
    }
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    COMPARISON_PATH.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    print(f"\nSaved comparison to {COMPARISON_PATH}")


if __name__ == "__main__":
    main()
