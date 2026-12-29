"""Benchmark and compare Forge 0.1, Forge 0.2, and Forge 0.3.

Evaluates all available checkpoints on:
  - Parameter count, checkpoint size, and context length
  - Exact validation cross-entropy loss, perplexity (exp(loss)), and BPC (loss / ln 2)
  - Forward-pass throughput (tokens/sec) and autoregressive generation speed (tokens/sec)
  - Side-by-side generated samples with shared prompt, temperature, top-k, and seed

Usage:
    python3 -m forge_v03.benchmark
    python3 -m forge_v03.benchmark --prompt "ROMEO:" --gen-tokens 250 --device cuda
    python3 -m forge_v03.benchmark --device cpu --no-save
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F

from forge01.model import BigramLM
from forge02.model import (
    BLOCK_SIZE as F02_BLOCK_SIZE,
    EMBED_DIM as F02_EMBED_DIM,
    HIDDEN_DIM as F02_HIDDEN_DIM,
    Forge02,
)
from forge_v03.data import DATA_PATH, DEFAULT_TRAIN_FRACTION
from forge_v03.generate import generate_tokens
from forge_v03.model import Forge03, Forge03Config
from tokenizer import CharTokenizer

CHECKPOINTS_DIR = REPO_ROOT / "checkpoints"
FORGE03_DIR = Path(__file__).resolve().parent / "checkpoints"

DEFAULT_BIGRAM_CKPT = CHECKPOINTS_DIR / "bigram.pt"
DEFAULT_BIGRAM_TOK = CHECKPOINTS_DIR / "tokenizer.json"
DEFAULT_FORGE02_CKPT = CHECKPOINTS_DIR / "forge02.pt"
DEFAULT_FORGE02_TOK = CHECKPOINTS_DIR / "forge02_tokenizer.json"
DEFAULT_FORGE02_LOSSES = CHECKPOINTS_DIR / "forge02_losses.json"
DEFAULT_FORGE03_CKPT = FORGE03_DIR / "forge03_best.pt"
DEFAULT_FORGE03_TOK = FORGE03_DIR / "tokenizer.json"
DEFAULT_OUTPUT_JSON = FORGE03_DIR / "benchmark.json"


@dataclass
class ModelResult:
    name: str
    architecture: str
    params: int
    ckpt_bytes: int
    context_length: int
    train_loss_ckpt: float | None
    val_loss_ckpt: float | None
    ckpt_step: int | None
    val_loss: float
    val_perplexity: float
    val_bpc: float
    val_tokens_eval: int
    fwd_tokens_per_sec: float
    gen_tokens_per_sec: float
    gen_ms_per_token: float
    samples: dict[str, str]


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def select_device(device_str: str) -> torch.device:
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def encode_split(
    data_path: Path, tokenizer: CharTokenizer, train_fraction: float
) -> tuple[torch.Tensor, torch.Tensor]:
    text = data_path.read_text(encoding="utf-8")
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    split_idx = int(train_fraction * len(data))
    return data[:split_idx], data[split_idx:]


def left_pad_prompt(prompt: str, min_len: int) -> tuple[str, int]:
    """Left-pad short prompts with newline so fixed-window models can sample."""
    if len(prompt) < min_len:
        pad = min_len - len(prompt)
        return "\n" * pad + prompt, pad
    return prompt, 0


def format_bytes(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.2f} MB"
    return f"{num_bytes / 1024:.1f} KB"


def format_delta(old: float, new: float) -> str:
    diff = old - new
    pct = (diff / old * 100.0) if old > 0 else 0.0
    return f"{diff:+.4f} ({pct:+.1f}%)"


# --------------------------------------------------------------------------- #
# Per-model evaluation & benchmarking
# --------------------------------------------------------------------------- #
@torch.no_grad()
def eval_bigram(
    model: BigramLM, val_data: torch.Tensor, device: torch.device
) -> tuple[float, int, float]:
    model.eval()
    x = val_data[:-1].to(device)
    y = val_data[1:].to(device)

    logits = model(x)
    loss = float(F.cross_entropy(logits, y).item())

    # Forward throughput benchmark
    sync_device(device)
    t0 = time.perf_counter()
    for _ in range(10):
        _ = model(x)
    sync_device(device)
    elapsed = time.perf_counter() - t0
    fwd_tps = (10 * x.numel()) / max(elapsed, 1e-9)
    return loss, int(y.numel()), fwd_tps


@torch.no_grad()
def eval_forge02(
    model: Forge02,
    val_data: torch.Tensor,
    device: torch.device,
    batch_size: int = 2048,
) -> tuple[float, int, float]:
    model.eval()
    T = model.block_size
    windows = val_data.unfold(0, T, 1)[:-1]  # (N, T)
    targets = val_data[T:]  # (N,)
    n_total = targets.numel()

    total_nll = 0.0
    for start in range(0, n_total, batch_size):
        xb = windows[start : start + batch_size].to(device)
        yb = targets[start : start + batch_size].to(device)
        logits = model(xb)
        total_nll += float(F.cross_entropy(logits, yb, reduction="sum").item())

    loss = total_nll / n_total

    # Forward throughput benchmark (single full pass)
    sync_device(device)
    t0 = time.perf_counter()
    for start in range(0, n_total, batch_size):
        xb = windows[start : start + batch_size].to(device)
        _ = model(xb)
    sync_device(device)
    elapsed = time.perf_counter() - t0
    fwd_tps = n_total / max(elapsed, 1e-9)
    return loss, int(n_total), fwd_tps


@torch.no_grad()
def eval_forge03(
    model: Forge03,
    val_data: torch.Tensor,
    device: torch.device,
    batch_size: int = 64,
    max_seq_batches: int | None = None,
) -> tuple[float, int, float]:
    model.eval()
    T = model.config.context_length
    V = model.config.vocab_size

    starts = list(range(0, len(val_data) - T, T))
    x_all = torch.stack([val_data[i : i + T] for i in starts])
    y_all = torch.stack([val_data[i + 1 : i + T + 1] for i in starts])

    n_seqs = x_all.size(0)
    if max_seq_batches is not None:
        n_seqs = min(n_seqs, max_seq_batches * batch_size)
        x_all = x_all[:n_seqs]
        y_all = y_all[:n_seqs]

    total_nll = 0.0
    total_tokens = 0
    for start in range(0, n_seqs, batch_size):
        xb = x_all[start : start + batch_size].to(device)
        yb = y_all[start : start + batch_size].to(device)
        logits = model(xb)
        total_nll += float(
            F.cross_entropy(logits.view(-1, V), yb.view(-1), reduction="sum").item()
        )
        total_tokens += yb.numel()

    loss = total_nll / total_tokens

    # Warmup + timed forward pass
    xb_warm = x_all[: min(batch_size, n_seqs)].to(device)
    _ = model(xb_warm)
    sync_device(device)
    t0 = time.perf_counter()
    for start in range(0, n_seqs, batch_size):
        xb = x_all[start : start + batch_size].to(device)
        _ = model(xb)
    sync_device(device)
    elapsed = time.perf_counter() - t0
    fwd_tps = total_tokens / max(elapsed, 1e-9)
    return loss, int(total_tokens), fwd_tps


@torch.no_grad()
def benchmark_generation(
    generate_fn,
    tokenizer: CharTokenizer,
    prompts: list[str],
    gen_tokens: int,
    temperature: float,
    top_k: int | None,
    seed: int,
    device: torch.device,
    min_context: int = 1,
) -> tuple[float, float, dict[str, str]]:
    """Measure autoregressive generation throughput and collect samples."""
    # Warmup (excluded from timing)
    warm_prompt, _ = left_pad_prompt(prompts[0], min_context)
    warm_idx = torch.tensor([tokenizer.encode(warm_prompt)], dtype=torch.long, device=device)
    _ = generate_fn(warm_idx, 16, temperature, top_k)
    sync_device(device)

    samples: dict[str, str] = {}
    total_elapsed = 0.0
    total_new = 0

    for prompt in prompts:
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        seeded, pad_len = left_pad_prompt(prompt, min_context)
        idx = torch.tensor([tokenizer.encode(seeded)], dtype=torch.long, device=device)

        sync_device(device)
        t0 = time.perf_counter()
        out = generate_fn(idx, gen_tokens, temperature, top_k)
        sync_device(device)
        total_elapsed += time.perf_counter() - t0
        total_new += gen_tokens

        samples[prompt] = tokenizer.decode(out[0, pad_len:].tolist())

    tps = total_new / max(total_elapsed, 1e-9)
    ms_per_tok = 1000.0 * total_elapsed / max(total_new, 1)
    return tps, ms_per_tok, samples


# --------------------------------------------------------------------------- #
# Model loaders & runners
# --------------------------------------------------------------------------- #
def run_bigram(
    ckpt_path: Path,
    tok_path: Path,
    data_path: Path,
    prompts: list[str],
    args: argparse.Namespace,
    device: torch.device,
) -> ModelResult | None:
    if not ckpt_path.exists():
        print(f"[skip] Forge 0.1 checkpoint not found: {ckpt_path}")
        return None
    if not tok_path.exists():
        print(f"[skip] Forge 0.1 tokenizer not found: {tok_path}")
        return None

    tok = CharTokenizer.load(tok_path)
    _, val_data = encode_split(data_path, tok, DEFAULT_TRAIN_FRACTION)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = BigramLM(ckpt.get("vocab_size", tok.vocab_size)).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    val_loss, n_tok, fwd_tps = eval_bigram(model, val_data, device)
    gen_tps, gen_ms, samples = benchmark_generation(
        generate_fn=lambda idx, n, temp, k: model.generate(idx, n, temp, k),
        tokenizer=tok,
        prompts=prompts,
        gen_tokens=args.gen_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        seed=args.seed,
        device=device,
        min_context=1,
    )
    return ModelResult(
        name="Forge 0.1",
        architecture="Bigram",
        params=count_params(model),
        ckpt_bytes=ckpt_path.stat().st_size,
        context_length=1,
        train_loss_ckpt=None,
        val_loss_ckpt=None,
        ckpt_step=None,
        val_loss=val_loss,
        val_perplexity=math.exp(val_loss),
        val_bpc=val_loss / math.log(2),
        val_tokens_eval=n_tok,
        fwd_tokens_per_sec=fwd_tps,
        gen_tokens_per_sec=gen_tps,
        gen_ms_per_token=gen_ms,
        samples=samples,
    )


def run_forge02(
    ckpt_path: Path,
    tok_path: Path,
    losses_path: Path,
    data_path: Path,
    prompts: list[str],
    args: argparse.Namespace,
    device: torch.device,
) -> ModelResult | None:
    if not ckpt_path.exists():
        print(f"[skip] Forge 0.2 checkpoint not found: {ckpt_path}")
        return None
    if not tok_path.exists():
        print(f"[skip] Forge 0.2 tokenizer not found: {tok_path}")
        return None

    tok = CharTokenizer.load(tok_path)
    _, val_data = encode_split(data_path, tok, DEFAULT_TRAIN_FRACTION)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = Forge02(
        vocab_size=ckpt.get("vocab_size", tok.vocab_size),
        block_size=ckpt.get("block_size", F02_BLOCK_SIZE),
        embed_dim=ckpt.get("embed_dim", F02_EMBED_DIM),
        hidden_dim=ckpt.get("hidden_dim", F02_HIDDEN_DIM),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    train_loss_ckpt = val_loss_ckpt = ckpt_step = None
    if losses_path.exists():
        log = json.loads(losses_path.read_text(encoding="utf-8"))
        if log:
            last = log[-1]
            train_loss_ckpt = float(last["train_loss"])
            val_loss_ckpt = float(last["val_loss"])
            ckpt_step = int(last["step"])

    val_loss, n_tok, fwd_tps = eval_forge02(model, val_data, device)
    gen_tps, gen_ms, samples = benchmark_generation(
        generate_fn=lambda idx, n, temp, k: model.generate(idx, n, temp, k),
        tokenizer=tok,
        prompts=prompts,
        gen_tokens=args.gen_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        seed=args.seed,
        device=device,
        min_context=model.block_size,
    )
    return ModelResult(
        name="Forge 0.2",
        architecture="MLP (ReLU)",
        params=count_params(model),
        ckpt_bytes=ckpt_path.stat().st_size,
        context_length=model.block_size,
        train_loss_ckpt=train_loss_ckpt,
        val_loss_ckpt=val_loss_ckpt,
        ckpt_step=ckpt_step,
        val_loss=val_loss,
        val_perplexity=math.exp(val_loss),
        val_bpc=val_loss / math.log(2),
        val_tokens_eval=n_tok,
        fwd_tokens_per_sec=fwd_tps,
        gen_tokens_per_sec=gen_tps,
        gen_ms_per_token=gen_ms,
        samples=samples,
    )


def run_forge03(
    ckpt_path: Path,
    tok_path: Path,
    data_path: Path,
    prompts: list[str],
    args: argparse.Namespace,
    device: torch.device,
) -> ModelResult | None:
    if not ckpt_path.exists():
        print(f"[skip] Forge 0.3 checkpoint not found: {ckpt_path}")
        return None
    if not tok_path.exists():
        tok_path = DEFAULT_FORGE02_TOK
        if not tok_path.exists():
            print(f"[skip] Forge 0.3 tokenizer not found: {tok_path}")
            return None

    tok = CharTokenizer.load(tok_path)
    _, val_data = encode_split(data_path, tok, DEFAULT_TRAIN_FRACTION)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    cfg = Forge03Config(**ckpt["config"])
    model = Forge03(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    val_loss, n_tok, fwd_tps = eval_forge03(
        model, val_data, device, batch_size=args.f03_eval_batch_size
    )
    gen_tps, gen_ms, samples = benchmark_generation(
        generate_fn=lambda idx, n, temp, k: generate_tokens(model, idx, n, temp, k),
        tokenizer=tok,
        prompts=prompts,
        gen_tokens=args.gen_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        seed=args.seed,
        device=device,
        min_context=1,
    )
    return ModelResult(
        name="Forge 0.3",
        architecture=f"GPT ({cfg.num_layers}L/{cfg.num_heads}H/d{cfg.d_model})",
        params=model.count_parameters(),
        ckpt_bytes=ckpt_path.stat().st_size,
        context_length=cfg.context_length,
        train_loss_ckpt=ckpt.get("train_loss"),
        val_loss_ckpt=ckpt.get("val_loss"),
        ckpt_step=ckpt.get("step"),
        val_loss=val_loss,
        val_perplexity=math.exp(val_loss),
        val_bpc=val_loss / math.log(2),
        val_tokens_eval=n_tok,
        fwd_tokens_per_sec=fwd_tps,
        gen_tokens_per_sec=gen_tps,
        gen_ms_per_token=gen_ms,
        samples=samples,
    )


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def print_report(
    results: list[ModelResult],
    device: torch.device,
    args: argparse.Namespace,
    prompts: list[str],
) -> None:
    print(f"\n=== Forge Benchmark (device={device}, temp={args.temperature}, top_k={args.top_k}, seed={args.seed}) ===\n")

    header = (
        f"{'Model':<10} | {'Architecture':<18} | {'Params':>9} | {'Ctx':>3} | "
        f"{'Ckpt':>8} | {'Val Loss':>8} | {'PPL':>6} | {'BPC':>5} | {'Step':>6}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        step_str = str(r.ckpt_step) if r.ckpt_step is not None else "-"
        print(
            f"{r.name:<10} | {r.architecture:<18} | {r.params:>9,} | {r.context_length:>3} | "
            f"{format_bytes(r.ckpt_bytes):>8} | {r.val_loss:>8.4f} | {r.val_perplexity:>6.2f} | "
            f"{r.val_bpc:>5.3f} | {step_str:>6}"
        )

    print()
    spd_header = (
        f"{'Model':<10} | {'Val Toks':>10} | {'Fwd (tok/s)':>13} | "
        f"{'Gen (tok/s)':>12} | {'Gen (ms/tok)':>12}"
    )
    print(spd_header)
    print("-" * len(spd_header))
    for r in results:
        print(
            f"{r.name:<10} | {r.val_tokens_eval:>10,} | {r.fwd_tokens_per_sec:>13,.0f} | "
            f"{r.gen_tokens_per_sec:>12,.1f} | {r.gen_ms_per_token:>12.2f}"
        )

    by_name = {r.name: r for r in results}
    if "Forge 0.3" in by_name:
        r3 = by_name["Forge 0.3"]
        print("\n--- Quality Improvements (Forge 0.3) ---")
        for prev in ("Forge 0.1", "Forge 0.2"):
            if prev in by_name:
                rp = by_name[prev]
                print(
                    f"  vs {prev}: val_loss {format_delta(rp.val_loss, r3.val_loss)} | "
                    f"PPL {format_delta(rp.val_perplexity, r3.val_perplexity)} | "
                    f"params {r3.params / rp.params:.1f}x"
                )
        if r3.val_loss_ckpt is not None:
            print(
                f"  (saved ckpt logged val_loss={r3.val_loss_ckpt:.4f}, "
                f"train_loss={r3.train_loss_ckpt:.4f} at step {r3.ckpt_step})"
            )

    if not args.no_samples:
        print("\n=== Side-by-Side Generated Samples ===")
        for prompt in prompts:
            print(f"\n>>> Prompt: {prompt!r}")
            for r in results:
                print(f"\n[{r.name} | val_loss={r.val_loss:.4f}]")
                print(r.samples[prompt])
                print("-" * 60)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark Forge 0.1, Forge 0.2, and Forge 0.3."
    )
    parser.add_argument("--data-path", type=str, default=str(DATA_PATH))
    parser.add_argument("--bigram-ckpt", type=str, default=str(DEFAULT_BIGRAM_CKPT))
    parser.add_argument("--bigram-tok", type=str, default=str(DEFAULT_BIGRAM_TOK))
    parser.add_argument("--forge02-ckpt", type=str, default=str(DEFAULT_FORGE02_CKPT))
    parser.add_argument("--forge02-tok", type=str, default=str(DEFAULT_FORGE02_TOK))
    parser.add_argument("--forge02-losses", type=str, default=str(DEFAULT_FORGE02_LOSSES))
    parser.add_argument("--forge03-ckpt", type=str, default=str(DEFAULT_FORGE03_CKPT))
    parser.add_argument("--forge03-tok", type=str, default=str(DEFAULT_FORGE03_TOK))
    parser.add_argument(
        "--prompt",
        type=str,
        action="append",
        dest="prompts",
        help="Prompt(s) for sample generation (repeatable).",
    )
    parser.add_argument("--gen-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--f03-eval-batch-size", type=int, default=64)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--out-json", type=str, default=str(DEFAULT_OUTPUT_JSON))
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--no-samples", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = select_device(args.device)
    data_path = Path(args.data_path)
    prompts = args.prompts or ["ROMEO:", "First Citizen:\n"]

    results: list[ModelResult] = []
    for res in (
        run_bigram(Path(args.bigram_ckpt), Path(args.bigram_tok), data_path, prompts, args, device),
        run_forge02(
            Path(args.forge02_ckpt),
            Path(args.forge02_tok),
            Path(args.forge02_losses),
            data_path,
            prompts,
            args,
            device,
        ),
        run_forge03(
            Path(args.forge03_ckpt),
            Path(args.forge03_tok),
            data_path,
            prompts,
            args,
            device,
        ),
    ):
        if res is not None:
            results.append(res)

    if not results:
        print("No checkpoints found to benchmark.")
        sys.exit(1)

    print_report(results, device, args, prompts)

    if not args.no_save:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "device": str(device),
            "temperature": args.temperature,
            "top_k": args.top_k,
            "gen_tokens": args.gen_tokens,
            "seed": args.seed,
            "prompts": prompts,
            "models": [asdict(r) for r in results],
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved benchmark results to {out_path}")


if __name__ == "__main__":
    main()
