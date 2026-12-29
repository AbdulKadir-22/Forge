"""Autoregressive text generation for Forge 0.3."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn.functional as F

from forge_v03.model import Forge03, Forge03Config
from tokenizer import CharTokenizer

CHECKPOINT_DIR = Path(__file__).resolve().parent / "checkpoints"
MODEL_PATH = CHECKPOINT_DIR / "forge03_best.pt"
TOKENIZER_PATH = CHECKPOINT_DIR / "tokenizer.json"


def load_model(
    model_path: Path = MODEL_PATH,
    device: str | torch.device = "cpu",
) -> tuple[Forge03, dict]:
    """Load a saved Forge 0.3 checkpoint."""
    ckpt = torch.load(model_path, map_location=device, weights_only=True)
    config = Forge03Config(**ckpt["config"])
    model = Forge03(config).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def generate_tokens(
    model: Forge03,
    idx: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 0.8,
    top_k: int | None = 10,
) -> torch.Tensor:
    """Autoregressively sample max_new_tokens tokens with temperature and top-k."""
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    model.eval()
    context_length = model.config.context_length
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_length:]
        logits = model(idx_cond)[:, -1, :] / temperature
        if top_k is not None:
            k = min(max(top_k, 1), logits.size(-1))
            values, _ = torch.topk(logits, k)
            threshold = values[:, [-1]]
            logits = logits.masked_fill(logits < threshold, float("-inf"))
        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        idx = torch.cat((idx, next_token), dim=1)
    return idx


def generate_text(
    model: Forge03,
    tokenizer: CharTokenizer,
    prompt: str,
    max_new_tokens: int = 300,
    temperature: float = 0.8,
    top_k: int | None = 10,
    device: str | torch.device = "cpu",
) -> str:
    """Encode prompt, generate continuation, and decode back to string."""
    if not prompt:
        prompt = "\n"
    prompt_ids = tokenizer.encode(prompt)
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    out = generate_tokens(
        model,
        idx,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
    )
    return tokenizer.decode(out[0].tolist())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate text with Forge 0.3.")
    parser.add_argument("--checkpoint", type=str, default=str(MODEL_PATH))
    parser.add_argument("--tokenizer", type=str, default=str(TOKENIZER_PATH))
    parser.add_argument("--prompt", type=str, default="ROMEO:")
    parser.add_argument("--max-new-tokens", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    tokenizer = CharTokenizer.load(Path(args.tokenizer))
    model, ckpt = load_model(Path(args.checkpoint), device=device)
    print(
        f"[Forge 0.3 | step={ckpt.get('step')} | val_loss={ckpt.get('val_loss', float('nan')):.4f} | "
        f"temp={args.temperature} | top_k={args.top_k}]"
    )
    print("-" * 60)
    print(
        generate_text(
            model,
            tokenizer,
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            device=device,
        )
    )


if __name__ == "__main__":
    main()
