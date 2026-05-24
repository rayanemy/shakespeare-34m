"""Custom tokenizers implemented from scratch."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable


SPECIAL_TOKENS = ("<pad>", "<bos>", "<eos>", "<unk>")


class CharTokenizer:
    """Character-level tokenizer with deterministic vocabulary building."""

    def __init__(self) -> None:
        self.special_tokens = list(SPECIAL_TOKENS)
        self.char_to_idx: dict[str, int] = {}
        self.idx_to_char: dict[int, str] = {}
        self.special_token_to_id: dict[str, int] = {}
        self.special_id_to_token: dict[int, str] = {}
        self.vocab_size: int = 0
        self.total_vocab_size: int = 0
        self._refresh_special_tokens()

    def _refresh_special_tokens(self) -> None:
        offset = self.vocab_size
        self.special_token_to_id = {
            token: offset + i for i, token in enumerate(self.special_tokens)
        }
        self.special_id_to_token = {
            token_id: token for token, token_id in self.special_token_to_id.items()
        }
        self.total_vocab_size = self.vocab_size + len(self.special_tokens)

    @property
    def pad_token_id(self) -> int:
        return self.special_token_to_id["<pad>"]
    # <pad>: Padding token used to fill in sequences to a fixed length.

    @property
    def bos_token_id(self) -> int:
        return self.special_token_to_id["<bos>"]
    # <bos>: Beginning-of-sequence token (start of a text input).

    @property
    def eos_token_id(self) -> int:
        return self.special_token_to_id["<eos>"]
    # <eos>: End-of-sequence token (end of a text input).

    @property
    def unk_token_id(self) -> int:
        return self.special_token_to_id["<unk>"]
    # <unk>: Unknown token used for characters not in the vocabulary.

    def build_vocab(self, text: str) -> None:
        """Build the base character vocabulary from a corpus."""
        unique_chars = sorted(set(text))
        self.char_to_idx = {char: idx for idx, char in enumerate(unique_chars)}
        self.idx_to_char = {idx: char for char, idx in self.char_to_idx.items()}
        self.vocab_size = len(unique_chars)
        self._refresh_special_tokens()

    def encode(self, text: str, *, add_bos: bool = False, add_eos: bool = False,) -> list[int]:
        """Converts: text -> token IDs."""

        if not self.char_to_idx:
            raise ValueError("Vocabulary has not been built yet.")
        token_ids: list[int] = []
        if add_bos:
            token_ids.append(self.bos_token_id)
        token_ids.extend(self.char_to_idx.get(char, self.unk_token_id) for char in text)
        if add_eos:
            token_ids.append(self.eos_token_id)
        return token_ids

    def decode(self, ids: Iterable[int], *, skip_special_tokens: bool = True) -> str:
        """Converts: token IDs -> text."""

        pieces: list[str] = []
        for token_id in ids:
            if token_id in self.idx_to_char:
                pieces.append(self.idx_to_char[token_id])
                continue
            special = self.special_id_to_token.get(token_id)
            if special is None:
                continue
            if skip_special_tokens:
                continue
            pieces.append(special)
        return "".join(pieces)

    def to_dict(self) -> dict[str, object]:
        return {
            "type": self.__class__.__name__,
            "special_tokens": self.special_tokens,
            "char_to_idx": self.char_to_idx,
        }

    @classmethod
    def from_dict(cls, state: dict[str, object]) -> "CharTokenizer":
        """Reconstruct a CharTokenizer from a state dictionary."""

        tokenizer = cls() # We create an empty tokenizer and then populate its state from the dictionary.
        tokenizer.special_tokens = list(state.get("special_tokens", SPECIAL_TOKENS))
        raw_char_to_idx = state.get("char_to_idx", {})
        tokenizer.char_to_idx = {str(char): int(idx) for char, idx in dict(raw_char_to_idx).items()}
        tokenizer.idx_to_char = {
            idx: char for char, idx in tokenizer.char_to_idx.items()
        }
        tokenizer.vocab_size = len(tokenizer.char_to_idx)
        tokenizer._refresh_special_tokens()
        return tokenizer

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "CharTokenizer":
        state = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(state)


class BPETokenizer:
    """Byte-Pair Encoding tokenizer built from scratch."""
    # Reference implementation inspired by :
    # https://huggingface.co/docs/tokenizers/python/latest/quicktour.html#train-a-bpe-tokenizer-from-scratch

    _segment_pattern = re.compile(r"\S+|\s")

    def __init__(self, vocab_size: int = 5000) -> None:
        self.target_vocab_size = vocab_size
        self.special_tokens = list(SPECIAL_TOKENS)
        self.merges: list[tuple[str, str]] = []
        self.vocab: dict[str, int] = {}
        self.id_to_token: dict[int, str] = {}
        self.initial_characters: list[str] = []
        self.special_token_to_id: dict[str, int] = {}
        self.special_id_to_token: dict[int, str] = {}
        self.total_vocab_size: int = len(self.special_tokens)
        self._refresh_special_tokens()

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @property
    def pad_token_id(self) -> int:
        return self.special_token_to_id["<pad>"]

    @property
    def bos_token_id(self) -> int:
        return self.special_token_to_id["<bos>"]

    @property
    def eos_token_id(self) -> int:
        return self.special_token_to_id["<eos>"]

    @property
    def unk_token_id(self) -> int:
        return self.special_token_to_id["<unk>"]

    def _refresh_special_tokens(self) -> None:
        offset = len(self.vocab)
        self.special_token_to_id = {
            token: offset + i for i, token in enumerate(self.special_tokens)
        }
        self.special_id_to_token = {
            token_id: token for token, token_id in self.special_token_to_id.items()
        }
        self.total_vocab_size = len(self.vocab) + len(self.special_tokens)

    def _segment(self, text: str) -> list[str]:
        return self._segment_pattern.findall(text)

    @staticmethod
    def _merge_pair_in_sequence(
        symbols: list[str],
        pair: tuple[str, str],
        merged_symbol: str,
    ) -> list[str]:
        merged: list[str] = []
        i = 0
        while i < len(symbols):
            if i < len(symbols) - 1 and symbols[i] == pair[0] and symbols[i + 1] == pair[1]:
                merged.append(merged_symbol)
                i += 2
            else:
                merged.append(symbols[i])
                i += 1
        return merged

    @classmethod
    def _merge_pair_in_tuple(
        cls,
        symbols: tuple[str, ...],
        pair: tuple[str, str],
        merged_symbol: str,
    ) -> tuple[str, ...]:
        return tuple(cls._merge_pair_in_sequence(list(symbols), pair, merged_symbol))

    def train(self, text: str) -> None:
        """Learn merge rules by repeatedly collapsing the most frequent pair."""
        segments = self._segment(text)
        if not segments:
            raise ValueError("Cannot train BPE tokenizer on empty text.")

        word_frequencies = Counter(tuple(segment) for segment in segments)
        charset = sorted({char for segment in segments for char in segment})
        self.initial_characters = charset
        symbols = set(charset)
        self.merges = []

        max_merges = max(self.target_vocab_size - len(symbols), 0)
        for _ in range(max_merges):
            pair_counts: Counter[tuple[str, str]] = Counter()
            for word, frequency in word_frequencies.items():
                for pair in zip(word, word[1:]):
                    pair_counts[pair] += frequency

            if not pair_counts:
                break

            best_pair = min(pair_counts.items(), key=lambda item: (-item[1], item[0]))[0]
            # Each merge invents one new symbol, so common character pairs slowly
            # become reusable subword chunks.
            merged_symbol = "".join(best_pair)

            updated_frequencies: Counter[tuple[str, ...]] = Counter()
            for word, frequency in word_frequencies.items():
                merged_word = self._merge_pair_in_tuple(word, best_pair, merged_symbol)
                updated_frequencies[merged_word] += frequency

            word_frequencies = updated_frequencies
            self.merges.append(best_pair)
            symbols.add(merged_symbol)

        self.vocab = {token: idx for idx, token in enumerate(sorted(symbols))}
        self.id_to_token = {idx: token for token, idx in self.vocab.items()}
        self._refresh_special_tokens()

    def encode(self, text: str, *, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        """Apply learned merges and convert the resulting symbols to IDs."""
        if not self.vocab:
            raise ValueError("Tokenizer has not been trained yet.")

        token_ids: list[int] = []
        if add_bos:
            token_ids.append(self.bos_token_id)

        for segment in self._segment(text):
            symbols = list(segment)
            for pair in self.merges:
                merged_symbol = "".join(pair)
                symbols = self._merge_pair_in_sequence(symbols, pair, merged_symbol)
            token_ids.extend(self.vocab.get(symbol, self.unk_token_id) for symbol in symbols)

        if add_eos:
            token_ids.append(self.eos_token_id)
        return token_ids

    def decode(self, ids: Iterable[int], *, skip_special_tokens: bool = True) -> str:
        """Convert token IDs back into the merged string representation."""
        pieces: list[str] = []
        for token_id in ids:
            if token_id in self.id_to_token:
                pieces.append(self.id_to_token[token_id])
                continue
            special = self.special_id_to_token.get(token_id)
            if special is None:
                continue
            if skip_special_tokens:
                continue
            pieces.append(special)
        return "".join(pieces)

    def to_dict(self) -> dict[str, object]:
        return {
            "type": self.__class__.__name__,
            "target_vocab_size": self.target_vocab_size,
            "special_tokens": self.special_tokens,
            "merges": [list(pair) for pair in self.merges],
            "vocab": self.vocab,
            "initial_characters": self.initial_characters,
        }

    @classmethod
    def from_dict(cls, state: dict[str, object]) -> "BPETokenizer":
        tokenizer = cls(vocab_size=int(state.get("target_vocab_size", 5000)))
        tokenizer.special_tokens = list(state.get("special_tokens", SPECIAL_TOKENS))
        tokenizer.merges = [tuple(pair) for pair in state.get("merges", [])]
        tokenizer.vocab = {
            str(token): int(idx) for token, idx in dict(state.get("vocab", {})).items()
        }
        tokenizer.id_to_token = {
            idx: token for token, idx in tokenizer.vocab.items()
        }
        tokenizer.initial_characters = [str(token) for token in state.get("initial_characters", [])]
        tokenizer._refresh_special_tokens()
        return tokenizer

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        state = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(state)
