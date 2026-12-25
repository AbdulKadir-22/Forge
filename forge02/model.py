"""Forge 0.2: context-aware character-level neural language model."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB_SIZE = 65
BLOCK_SIZE = 8
EMBED_DIM = 16
HIDDEN_DIM = 128


class Forge02(nn.Module):
    """MLP language model predicting the next character from a fixed context window."""

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        block_size: int = BLOCK_SIZE,
        embed_dim: int = EMBED_DIM,
        hidden_dim: int = HIDDEN_DIM,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim

        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.net = nn.Sequential(
            nn.Linear(block_size * embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, vocab_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw next-character logits with shape ``(B, vocab_size)``.

        Args:
            x: LongTensor of shape ``(B, block_size)``.
        """
        emb = self.embedding(x)  # (B, block_size, embed_dim)
        flat = emb.view(emb.size(0), -1)  # (B, block_size * embed_dim)
        return self.net(flat)

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        """Autoregressively sample ``max_new_tokens`` new token IDs.

        Args:
            idx: Seed token IDs of shape ``(1, T)`` with ``T >= block_size``.
            max_new_tokens: Number of tokens to append.
            temperature: Sampling temperature (> 0). Lower is sharper.
            top_k: If set, restrict sampling to the top-k highest logits.
        """
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        if idx.size(1) < self.block_size:
            raise ValueError(
                f"Seed length ({idx.size(1)}) must be >= block_size ({self.block_size})."
            )

        self.eval()
        for _ in range(max_new_tokens):
            context = idx[:, -self.block_size :]
            logits = self(context)[-1] / temperature
            if top_k is not None:
                k = min(max(top_k, 1), logits.size(-1))
                threshold = torch.topk(logits, k).values[-1]
                logits = logits.masked_fill(logits < threshold, float("-inf"))
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1).unsqueeze(0)
            idx = torch.cat((idx, next_token), dim=1)
        return idx
