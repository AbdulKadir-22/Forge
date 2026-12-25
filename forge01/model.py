"""Character-level bigram language model."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BigramLM(nn.Module):
    """Predicts the next character distribution from the current character."""

    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return next-character logits with shape ``(..., vocab_size)``."""
        return self.table(x)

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
            idx: Conditioning token IDs of shape ``(batch_size, seq_len)``.
            max_new_tokens: Number of tokens to append.
            temperature: Sampling temperature (> 0). Lower is sharper.
            top_k: If set, restrict sampling to the top-k highest logits.
        """
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")

        self.eval()
        for _ in range(max_new_tokens):
            logits = self(idx[:, -1]) / temperature
            if top_k is not None:
                k = min(max(top_k, 1), logits.size(-1))
                threshold = torch.topk(logits, k, dim=-1).values[:, -1:]
                logits = logits.masked_fill(logits < threshold, float("-inf"))
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_token), dim=1)
        return idx
