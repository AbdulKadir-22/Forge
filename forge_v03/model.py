"""Forge 0.3: decoder-only Transformer language model (GPT-style)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Forge03Config:
    """Hyperparameters for Forge 0.3 (defaults match spec)."""

    vocab_size: int = 65
    context_length: int = 128
    d_model: int = 128
    num_layers: int = 4
    num_heads: int = 4
    d_ff: int = 512
    dropout: float = 0.1

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


class Embedding(nn.Module):
    """Token embedding + learnable positional embedding + dropout."""

    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        d_model: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.context_length = context_length
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(context_length, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """Embed token IDs of shape (B, T) -> (B, T, d_model)."""
        _, T = idx.shape
        if T > self.context_length:
            raise ValueError(
                f"Sequence length {T} exceeds context_length {self.context_length}."
            )
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        return self.dropout(self.token_emb(idx) + self.pos_emb(pos))


def causal_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor,
    attn_dropout: nn.Dropout | None = None,
) -> torch.Tensor:
    """Scaled dot-product causal self-attention.

    Args:
        q, k, v: Tensors of shape (B, num_heads, T, head_dim).
        mask: Causal mask broadcastable to (1, 1, T, T) with 1 for allowed
            positions and 0 for masked (future) positions.
        attn_dropout: Optional dropout module applied to attention weights.

    Returns:
        Context tensor of shape (B, num_heads, T, head_dim).
    """
    head_dim = q.size(-1)
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(head_dim)
    scores = scores.masked_fill(mask == 0, float("-inf"))
    weights = F.softmax(scores, dim=-1)
    if attn_dropout is not None:
        weights = attn_dropout(weights)
    return torch.matmul(weights, v)


class MultiHeadAttention(nn.Module):
    """Causal multi-head self-attention."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        context_length: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by num_heads ({num_heads})."
            )
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        causal_mask = torch.tril(torch.ones(context_length, context_length))
        self.register_buffer(
            "causal_mask", causal_mask.view(1, 1, context_length, context_length)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply causal multi-head self-attention: (B, T, d_model) -> (B, T, d_model)."""
        B, T, C = x.shape
        qkv = self.qkv_proj(x)
        q, k, v = qkv.split(self.d_model, dim=-1)

        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        mask = self.causal_mask[:, :, :T, :T]
        out = causal_attention(q, k, v, mask=mask, attn_dropout=self.attn_dropout)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.out_proj(out))


class FFN(nn.Module):
    """Position-wise feed-forward network with GELU activation."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, T, d_model) -> (B, T, d_model)."""
        return self.dropout(self.fc2(self.act(self.fc1(x))))


class TransformerBlock(nn.Module):
    """Pre-LayerNorm Transformer block with residual connections."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        context_length: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(
            d_model=d_model,
            num_heads=num_heads,
            context_length=context_length,
            dropout=dropout,
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FFN(d_model=d_model, d_ff=d_ff, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, T, d_model) -> (B, T, d_model)."""
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class Forge03(nn.Module):
    """GPT-style decoder-only Transformer language model with weight tying."""

    def __init__(self, config: Forge03Config | None = None) -> None:
        super().__init__()
        if config is None:
            config = Forge03Config()
        self.config = config

        self.embedding = Embedding(
            vocab_size=config.vocab_size,
            context_length=config.context_length,
            d_model=config.d_model,
            dropout=config.dropout,
        )
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=config.d_model,
                    num_heads=config.num_heads,
                    d_ff=config.d_ff,
                    context_length=config.context_length,
                    dropout=config.dropout,
                )
                for _ in range(config.num_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        self.apply(self._init_weights)
        # Weight tying: share token embedding weights with the output projection.
        self.lm_head.weight = self.embedding.token_emb.weight

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """Return next-token logits of shape (B, T, vocab_size)."""
        x = self.embedding(idx)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        return self.lm_head(x)

    def count_parameters(self) -> int:
        """Return number of unique trainable parameters (respects weight tying)."""
        return sum(p.numel() for p in self.parameters())

    def parameter_breakdown(self) -> dict[str, int]:
        """Return parameter count grouped by top-level component."""
        tok_emb = self.embedding.token_emb.weight.numel()
        pos_emb = self.embedding.pos_emb.weight.numel()
        blocks = sum(p.numel() for p in self.blocks.parameters())
        ln_f = sum(p.numel() for p in self.ln_f.parameters())
        return {
            "token_emb (tied w/ lm_head)": tok_emb,
            "pos_emb": pos_emb,
            "blocks": blocks,
            "ln_f": ln_f,
            "total_unique": self.count_parameters(),
        }


def run_sanity_checks() -> None:
    """Phase 2 checks: param count, forward shapes, weight tying, causal mask."""
    torch.manual_seed(42)
    cfg = Forge03Config()
    model = Forge03(cfg)
    model.eval()

    # 1. Parameter count & weight tying
    breakdown = model.parameter_breakdown()
    total = breakdown["total_unique"]
    print("Forge 0.3 config:", cfg)
    print("Parameter breakdown:")
    for k, v in breakdown.items():
        print(f"  {k:<28s}: {v:>9,}")
    assert model.lm_head.weight is model.embedding.token_emb.weight, "Weight tying failed!"
    assert model.lm_head.weight.data_ptr() == model.embedding.token_emb.weight.data_ptr()
    print("Weight tying check: PASSED (lm_head.weight is token_emb.weight)")

    # 2. Forward pass shape checks (full context and shorter context)
    for B, T in [(4, cfg.context_length), (2, 17)]:
        x = torch.randint(0, cfg.vocab_size, (B, T))
        with torch.no_grad():
            logits = model(x)
        expected = (B, T, cfg.vocab_size)
        assert logits.shape == expected, f"Expected {expected}, got {logits.shape}"
        assert torch.isfinite(logits).all(), "Non-finite logits!"
        print(f"Forward shape check ({B}, {T}) -> {tuple(logits.shape)}: PASSED")

    # 3. Initial cross-entropy loss check (should be close to ln(65) ~= 4.174)
    x = torch.randint(0, cfg.vocab_size, (4, cfg.context_length))
    y = torch.randint(0, cfg.vocab_size, (4, cfg.context_length))
    with torch.no_grad():
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, cfg.vocab_size), y.view(-1))
    print(f"Initial random-batch loss: {loss.item():.4f} (ln({cfg.vocab_size})={math.log(cfg.vocab_size):.4f})")

    # 4. Causal mask sanity check: mutating a future token must NOT change earlier logits
    x1 = torch.randint(0, cfg.vocab_size, (2, 32))
    x2 = x1.clone()
    cutoff = 15
    x2[:, cutoff + 1 :] = (x2[:, cutoff + 1 :] + 1) % cfg.vocab_size
    with torch.no_grad():
        logits1 = model(x1)
        logits2 = model(x2)
    earlier_diff = (logits1[:, : cutoff + 1, :] - logits2[:, : cutoff + 1, :]).abs().max().item()
    later_diff = (logits1[:, cutoff + 1 :, :] - logits2[:, cutoff + 1 :, :]).abs().max().item()
    assert earlier_diff == 0.0, f"Causal leak detected! max diff={earlier_diff}"
    assert later_diff > 0.0, "Mutated future tokens had no effect on future logits!"
    print(
        f"Causal mask check: PASSED (earlier max diff={earlier_diff:.2e}, "
        f"future max diff={later_diff:.4f})"
    )

    if not (400_000 <= total <= 700_000):
        print(
            f"NOTE: total unique params ({total:,}) is outside the 400K-700K estimate "
            "because the exact default architecture (4L, d=128, d_ff=512) has ~818K params."
        )


if __name__ == "__main__":
    run_sanity_checks()
