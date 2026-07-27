"""Token sources for training: random windows drawn from one or more token files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


def load_tokens(path: str | Path) -> np.ndarray:
    """Token files hold uint16 ids back to back. memmap reads them lazily instead of loading gigabytes."""
    return np.memmap(path, dtype=np.uint16, mode="r")


@dataclass
class Source:
    tokens: np.ndarray
    weight: float


class TokenStream:
    """Batches of random windows, each taken from a source chosen with probability proportional to its weight."""

    def __init__(self, sources: list[Source], seq_len: int, seed: int = 0) -> None:
        sources = [source for source in sources if len(source.tokens) > seq_len]
        if not sources:
            raise ValueError(f"Every source is shorter than seq_len={seq_len}.")
        self.sources = sources
        self.seq_len = seq_len
        weights = np.array([source.weight for source in sources], dtype=np.float64)
        self.probabilities = weights / weights.sum()
        self.rng = np.random.default_rng(seed)

    def batch(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        choices = self.rng.choice(len(self.sources), size=batch_size, p=self.probabilities)
        windows = []
        for choice in choices:
            tokens = self.sources[choice].tokens
            start = int(self.rng.integers(0, len(tokens) - self.seq_len - 1))
            windows.append(np.asarray(tokens[start : start + self.seq_len + 1], dtype=np.int64))
        block = torch.from_numpy(np.stack(windows))
        if device.type == "cuda":
            block = block.pin_memory().to(device, non_blocking=True)
        else:
            block = block.to(device)
        # the target of each position is the token that follows it
        return block[:, :-1], block[:, 1:]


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
