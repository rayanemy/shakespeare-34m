"""Thin dataset wrapper around a tokenized text corpus."""

from __future__ import annotations

from pathlib import Path

import torch


class TextDataset(torch.utils.data.Dataset):
    """A minimal dataset exposing fixed-length autoregressive examples."""

    def __init__(self, filepath: str, tokenizer, seq_len: int) -> None:
        raw_text = Path(filepath).read_text(encoding="utf-8")
        self.tokens = tokenizer.encode(raw_text) # We tokenize the entire corpus once during initialization
        self.seq_len = seq_len

    def __len__(self) -> int:
        if len(self.tokens) < 2:
            return 0
        return (len(self.tokens) - 1) // self.seq_len

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns a tuple (x, y) where x is a sequence of tokens and y is the same sequence shifted by one token."""
        start = idx * self.seq_len
        x = torch.tensor(self.tokens[start : start + self.seq_len], dtype=torch.long)
        y = torch.tensor(self.tokens[start + 1 : start + self.seq_len + 1], dtype=torch.long)
        return x, y
    
    # We shift the target sequence by one token to create input-target pairs for autoregressive training.
