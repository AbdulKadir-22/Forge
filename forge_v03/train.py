"""Training loop, overfit test, evaluation, checkpointing, and loss curve for Forge 0.3."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F

from forge_v03.data import (
    DATA_PATH,
    DEFAULT_CONTEXT_LENGTH,
    DEFAULT_TRAIN_FRACTION,
    get_batch,
    load_splits,
)
from forge_v03.model import Forge03, Forge03Config

OUTPUT_DIR = Path(__file__).resolve().parent / "checkpoints"
BEST_MODEL_PATH = OUTPUT_DIR / "forge03_best.pt"
TOKENIZER_PATH = OUTPUT_DIR / "tokenizer.json"
LOSSES_PATH = OUTPUT_DIR / "losses.json"
LOSS_CURVE_PATH = OUTPUT_DIR / "loss_curve.png"


def get_lr(
    step: int,
    max_steps: int,
    max_lr: float,
    min_lr: float,
    warmup_steps: int,
) -> float:
    """Linear warmup followed by cosine decay to min_lr."""
    if warmup_steps > 0 and step <= warmup_steps:
        return max_lr * step / warmup_steps
    if step >= max_steps:
        return min_lr
    decay_steps = max(1, max_steps - warmup_steps)
    progress = (step - warmup_steps) / decay_steps
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + cosine * (max_lr - min_lr)


@torch.no_grad()
def estimate_loss(
    model: Forge03,
    data: torch.Tensor,
    batch_size: int,
    context_length: int,
    eval_batches: int,
    device: torch.device,
) -> float:
    """Estimate mean cross-entropy loss over random batches."""
    model.eval()
    losses: list[float] = []
    vocab_size = model.config.vocab_size
    for _ in range(eval_batches):
        xb, yb = get_batch(data, batch_size, context_length, device=device)
        logits = model(xb)
        loss = F.cross_entropy(logits.view(-1, vocab_size), yb.view(-1))
        losses.append(float(loss.item()))
    model.train()
    return sum(losses) / len(losses)


def save_loss_curve(history: list[dict[str, float | int]], out_path: Path) -> None:
    """Plot and save train/validation loss curves."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = [entry["step"] for entry in history]
    train_losses = [entry["train_loss"] for entry in history]
    val_losses = [entry["val_loss"] for entry in history]

    plt.figure(figsize=(8, 4.5))
    plt.plot(steps, train_losses, label="Train loss", linewidth=1.8)
    plt.plot(steps, val_losses, label="Val loss", linewidth=1.8)
    plt.axhline(2.0, color="gray", linestyle="--", linewidth=1.0, label="Target (< 2.0)")
    plt.xlabel("Step")
    plt.ylabel("Cross-entropy loss")
    plt.title("Forge 0.3 Training & Validation Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def build_optimizer(
    model: nn.Module, lr: float, weight_decay: float
) -> torch.optim.AdamW:
    """Create AdamW optimizer, excluding biases/LayerNorm weights from decay."""
    decay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() >= 2]
    nodecay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() < 2]
    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(param_groups, lr=lr)


def run_overfit_test(
    steps: int = 200,
    batch_size: int = 4,
    lr: float = 3e-3,
    seed: int = 1337,
    device_str: str = "auto",
) -> None:
    """Phase 3: overfit a tiny fixed batch of 4 sequences."""
    torch.manual_seed(seed)
    device = select_device(device_str)
    tokenizer, train_data, _ = load_splits()

    config = Forge03Config(
        vocab_size=tokenizer.vocab_size,
        context_length=DEFAULT_CONTEXT_LENGTH,
        dropout=0.0,  # disable dropout for pure memorization check
    )
    model = Forge03(config).to(device)
    optimizer = build_optimizer(model, lr=lr, weight_decay=0.0)

    xb, yb = get_batch(train_data, batch_size=batch_size, context_length=config.context_length, device=device)
    print(
        f"[Overfit test] device={device} | params={model.count_parameters():,} | "
        f"batch={tuple(xb.shape)} | steps={steps} | lr={lr}"
    )

    t0 = time.perf_counter()
    model.train()
    for step in range(1, steps + 1):
        logits = model(xb)
        loss = F.cross_entropy(logits.view(-1, config.vocab_size), yb.view(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % 25 == 0 or step == steps:
            print(f"  step {step:3d}/{steps} | loss={loss.item():.4f}")

    elapsed = time.perf_counter() - t0
    print(f"[Overfit test] finished in {elapsed:.2f}s (final loss={loss.item():.4f})")


def select_device(device_str: str) -> torch.device:
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = select_device(args.device)
    tokenizer, train_data, val_data = load_splits(
        data_path=Path(args.data_path),
        train_fraction=DEFAULT_TRAIN_FRACTION,
    )

    config = Forge03Config(
        vocab_size=tokenizer.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        dropout=args.dropout,
    )
    model = Forge03(config).to(device)
    optimizer = build_optimizer(model, lr=args.lr, weight_decay=args.weight_decay)

    min_lr = args.min_lr if args.min_lr is not None else args.lr * 0.1
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = out_dir / "forge03_best.pt"
    tokenizer_path = out_dir / "tokenizer.json"
    losses_path = out_dir / "losses.json"
    loss_curve_path = out_dir / "loss_curve.png"

    print(
        f"Forge 0.3 training | device={device} | params={model.count_parameters():,}\n"
        f"  config={config.to_dict()}\n"
        f"  steps={args.max_steps}, batch_size={args.batch_size}, lr={args.lr}, "
        f"min_lr={min_lr:.2e}, warmup={args.warmup_steps}, weight_decay={args.weight_decay}, "
        f"grad_clip={args.grad_clip}"
    )

    history: list[dict[str, float | int]] = []
    best_val_loss = float("inf")
    best_step = 0
    t_start = time.perf_counter()

    model.train()
    for step in range(1, args.max_steps + 1):
        lr = get_lr(step, args.max_steps, args.lr, min_lr, args.warmup_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr

        xb, yb = get_batch(train_data, args.batch_size, config.context_length, device=device)
        logits = model(xb)
        loss = F.cross_entropy(logits.view(-1, config.vocab_size), yb.view(-1))

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        if step == 1 or step % args.eval_interval == 0 or step == args.max_steps:
            elapsed = time.perf_counter() - t_start
            ms_per_step = 1000.0 * elapsed / step
            train_loss = estimate_loss(
                model, train_data, args.batch_size, config.context_length, args.eval_batches, device
            )
            val_loss = estimate_loss(
                model, val_data, args.batch_size, config.context_length, args.eval_batches, device
            )
            is_best = val_loss < best_val_loss
            if is_best:
                best_val_loss = val_loss
                best_step = step
                if not args.no_save:
                    torch.save(
                        {
                            "model_state_dict": model.state_dict(),
                            "config": config.to_dict(),
                            "step": step,
                            "train_loss": train_loss,
                            "val_loss": val_loss,
                        },
                        best_model_path,
                    )
                    tokenizer.save(tokenizer_path)

            history.append(
                {
                    "step": step,
                    "lr": round(lr, 8),
                    "train_loss": round(train_loss, 6),
                    "val_loss": round(val_loss, 6),
                }
            )
            marker = " *best*" if is_best else ""
            print(
                f"step {step:4d}/{args.max_steps} | lr={lr:.2e} | "
                f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                f"{ms_per_step:.1f} ms/step{marker}"
            )

    total_time = time.perf_counter() - t_start
    print(
        f"Done in {total_time:.2f}s ({total_time / args.max_steps * 1000:.1f} ms/step avg). "
        f"Best val_loss={best_val_loss:.4f} at step {best_step}."
    )

    if not args.no_save:
        losses_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        save_loss_curve(history, loss_curve_path)
        print(
            f"Saved best checkpoint to {best_model_path}, tokenizer to {tokenizer_path}, "
            f"losses to {losses_path}, curve to {loss_curve_path}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Forge 0.3.")
    parser.add_argument("--data-path", type=str, default=str(DATA_PATH))
    parser.add_argument("--out-dir", type=str, default=str(OUTPUT_DIR))
    parser.add_argument("--context-length", type=int, default=DEFAULT_CONTEXT_LENGTH)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--d-ff", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-steps", type=int, default=3000)
    parser.add_argument("--eval-interval", type=int, default=200)
    parser.add_argument("--eval-batches", type=int, default=40)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=None)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--overfit", action="store_true", help="Run Phase 3 overfit test.")
    parser.add_argument("--overfit-lr", type=float, default=3e-3)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.overfit:
        run_overfit_test(
            steps=args.max_steps if args.max_steps != 3000 else 200,
            batch_size=4,
            lr=args.overfit_lr,
            seed=args.seed,
            device_str=args.device,
        )
    else:
        train(args)
