"""Custom batching utilities for autoregressive language modeling."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Iterator

import torch


@dataclass
class Batch:
    """A single training batch with token IDs, targets, and a causal mask."""

    input_ids: torch.Tensor
    targets: torch.Tensor
    mask: torch.Tensor
    lengths: torch.Tensor


class SequenceBatcher:
    """Chunk a token stream into padded next-token prediction batches."""

    def __init__(
        self,
        tokens: list[int],
        seq_len: int,
        batch_size: int,
        *,
        pad_token_id: int = 0,
        shuffle: bool = True,
        stride: int | None = None,
    ) -> None:
        
        if seq_len <= 0:
            raise ValueError("seq_len must be positive.")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        
        self.tokens = tokens
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.pad_token_id = pad_token_id
        self.shuffle = shuffle
        self.stride = stride or seq_len
        self.sequences = self._chunk(tokens)

    def _chunk(self, tokens: list[int]) -> list[tuple[list[int], list[int]]]:
        """Split a token stream into aligned input/target windows."""

        windows: list[tuple[list[int], list[int]]] = []
        if len(tokens) < 2:
            return windows

        for start in range(0, len(tokens) - 1, self.stride):
            input_seq = tokens[start : start + self.seq_len]
            target_seq = tokens[start + 1 : start + self.seq_len + 1]
            usable = min(len(input_seq), len(target_seq))
            if usable == 0:
                continue
            windows.append((input_seq[:usable], target_seq[:usable]))
        return windows

    @staticmethod
    def create_causal_mask(seq_len: int) -> torch.Tensor:

        """Lower-triangular boolean mask that hides future tokens."""
        return torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool))

    def _collate(self, examples: list[tuple[list[int], list[int]]]) -> Batch:
        """Pad a list of input/target pairs into a Batch."""

        lengths = torch.tensor([len(input_ids) for input_ids, _ in examples], dtype=torch.long)
        max_len = int(lengths.max().item())
        input_ids = torch.full(
            (len(examples), max_len),
            fill_value=self.pad_token_id,
            dtype=torch.long,
        )
        targets = torch.full(
            (len(examples), max_len),
            fill_value=self.pad_token_id,
            dtype=torch.long,
        )

        for row, (source, target) in enumerate(examples):
            input_ids[row, : len(source)] = torch.tensor(source, dtype=torch.long)
            targets[row, : len(target)] = torch.tensor(target, dtype=torch.long)

        return Batch(
            input_ids=input_ids,
            targets=targets,
            mask=self.create_causal_mask(max_len),
            lengths=lengths,
        )

    def __iter__(self) -> Iterator[Batch]:
        indices = list(range(len(self.sequences)))
        if self.shuffle:
            random.shuffle(indices)

        for start in range(0, len(indices), self.batch_size):
            batch_indices = indices[start : start + self.batch_size]
            if not batch_indices:
                continue
            examples = [self.sequences[index] for index in batch_indices]
            yield self._collate(examples)

    def __len__(self) -> int:
        if not self.sequences:
            return 0
        return math.ceil(len(self.sequences) / self.batch_size) # Number of batches per epoch
