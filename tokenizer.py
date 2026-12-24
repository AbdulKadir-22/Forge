"""
Character-level tokenizer for the TinyShakespeare dataset.

Usage:
    from tokenizer import CharTokenizer

    tok = CharTokenizer.from_file("dataset/tinyshakespeare.txt")
    ids = tok.encode("To be or not to be")
    text = tok.decode(ids)
    print(tok.vocab_size)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List


class CharTokenizer:
    """Maps characters <-> integer IDs. One token per character."""

    def __init__(self, chars: List[str]):
        # `chars` must be the sorted unique characters in the corpus.
        # Sorting makes the mapping deterministic across runs/machines.
        self.chars: List[str] = list(chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}

    # ------------------------------------------------------------------ #
    # Construction
    # ------------------------------------------------------------------ #
    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        """Build a tokenizer from a raw text string."""
        chars = sorted(set(text))
        return cls(chars)

    @classmethod
    def from_file(cls, path: str | Path) -> "CharTokenizer":
        """Build a tokenizer from a text file (UTF-8)."""
        text = Path(path).read_text(encoding="utf-8")
        return cls.from_text(text)

    # ------------------------------------------------------------------ #
    # Core API
    # ------------------------------------------------------------------ #
    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> List[int]:
        """Convert a string into a list of integer IDs."""
        # Raise a clear error instead of a bare KeyError so you can see
        # exactly which character is missing from the vocabulary.
        out: List[int] = []
        for ch in text:
            if ch not in self.stoi:
                raise ValueError(
                    f"Character {ch!r} not in vocabulary. "
                    f"Did you build the tokenizer on the same corpus?"
                )
            out.append(self.stoi[ch])
        return out

    def decode(self, ids: Iterable[int]) -> str:
        """Convert a sequence of integer IDs back into a string."""
        return "".join(self.itos[int(i)] for i in ids)

    # ------------------------------------------------------------------ #
    # Persistence (so training and generation share the exact same vocab)
    # ------------------------------------------------------------------ #
    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps({"chars": self.chars}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "CharTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["chars"])

    # ------------------------------------------------------------------ #
    # Niceties
    # ------------------------------------------------------------------ #
    def __len__(self) -> int:
        return self.vocab_size

    def __repr__(self) -> str:
        return f"CharTokenizer(vocab_size={self.vocab_size})"


if __name__ == "__main__":
    # Quick smoke test: python tokenizer.py
    tok = CharTokenizer.from_file("dataset/tinyshakespeare.txt")
    print(tok)
    sample = "First Citizen:\nBefore we proceed any further, hear me speak."
    ids = tok.encode(sample)
    print("encoded:", ids[:20], "...")
    print("decoded:", repr(tok.decode(ids)))
    assert tok.decode(ids) == sample
    print("round-trip OK")