"""Custom tokenizers implemented from scratch."""

from __future__ import annotations

import heapq
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import regex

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
    """Byte-Pair Encoding over characters, the first version. ByteBPETokenizer below is the one to use."""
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


# gpt-2's pre-tokenization: words, numbers and punctuation are never merged with each other
GPT2_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


def merge_pair(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace every occurrence of pair in ids, from left to right."""
    merged, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            merged.append(new_id)
            i += 2
        else:
            merged.append(ids[i])
            i += 1
    return merged


class ByteBPETokenizer:
    """Byte-level BPE, as in GPT-2: any text can be encoded, with no unknown token.

    Training keeps a count of every adjacent pair and, for each pair, the words where it appears.
    A merge then only revisits those words, instead of recounting the whole corpus every time.
    """

    def __init__(self, vocab_size: int = 16384, pattern: str = GPT2_PATTERN) -> None:
        if vocab_size < 256:
            raise ValueError("A byte-level vocabulary needs at least the 256 bytes.")
        self.target_vocab_size = vocab_size
        self.pattern = pattern
        self.special_tokens = list(SPECIAL_TOKENS)
        self.merges: list[tuple[int, int]] = []
        self._splitter = regex.compile(pattern)
        self._ranks: dict[tuple[int, int], int] = {}
        self._token_bytes: list[bytes] = [bytes([byte]) for byte in range(256)]
        self._cache: dict[str, tuple[int, ...]] = {}

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges)

    @property
    def total_vocab_size(self) -> int:
        return self.vocab_size + len(self.special_tokens)

    def _special_id(self, token: str) -> int:
        return self.vocab_size + self.special_tokens.index(token)

    @property
    def pad_token_id(self) -> int:
        return self._special_id("<pad>")

    @property
    def bos_token_id(self) -> int:
        return self._special_id("<bos>")

    @property
    def eos_token_id(self) -> int:
        return self._special_id("<eos>")

    @property
    def unk_token_id(self) -> int:
        return self._special_id("<unk>")

    def count_words(self, text: str) -> Counter[str]:
        """Frequency of each pre-tokenized piece, which is all that training needs."""
        return Counter(self._splitter.findall(text))

    def train(self, text: str | None = None, *, word_counts: Counter[str] | None = None) -> None:
        """Learn merges from text, or from word counts gathered beforehand (e.g. in parallel)."""
        counts = word_counts if word_counts is not None else self.count_words(text or "")
        if not counts:
            raise ValueError("Cannot train BPE tokenizer on empty text.")
        words = [list(word.encode("utf-8")) for word in counts]
        frequencies = list(counts.values())

        pair_counts: dict[tuple[int, int], int] = defaultdict(int)
        where: dict[tuple[int, int], set[int]] = defaultdict(set)
        for index, (word, frequency) in enumerate(zip(words, frequencies)):
            for pair in zip(word, word[1:]):
                pair_counts[pair] += frequency
                where[pair].add(index)
        # max-heap of (count, pair): entries go stale when counts change, and are fixed when popped
        heap = [(-count, pair) for pair, count in pair_counts.items()]
        heapq.heapify(heap)

        self.merges = []
        while len(self.merges) < self.target_vocab_size - 256 and heap:
            negative_count, pair = heapq.heappop(heap)
            current = pair_counts.get(pair, 0)
            if current <= 0:
                continue
            if -negative_count != current:
                heapq.heappush(heap, (-current, pair))
                continue
            new_id = 256 + len(self.merges)
            self.merges.append(pair)
            touched: set[tuple[int, int]] = set()
            for index in where.pop(pair):
                word = words[index]
                merged = merge_pair(word, pair, new_id)
                if len(merged) == len(word):
                    continue  # this word lost the pair in an earlier merge
                frequency = frequencies[index]
                for old in zip(word, word[1:]):
                    pair_counts[old] -= frequency
                    touched.add(old)
                for new in zip(merged, merged[1:]):
                    pair_counts[new] += frequency
                    where[new].add(index)
                    touched.add(new)
                words[index] = merged
            pair_counts.pop(pair, None)
            for changed in touched:
                if changed != pair and pair_counts.get(changed, 0) > 0:
                    heapq.heappush(heap, (-pair_counts[changed], changed))
        self._rebuild()

    def _rebuild(self) -> None:
        self._ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        self._token_bytes = [bytes([byte]) for byte in range(256)]
        for left, right in self.merges:
            self._token_bytes.append(self._token_bytes[left] + self._token_bytes[right])
        self._cache = {}

    def _encode_piece(self, piece: str) -> tuple[int, ...]:
        cached = self._cache.get(piece)
        if cached is not None:
            return cached
        ids = list(piece.encode("utf-8"))
        while len(ids) > 1:
            # apply the merge that was learned first, exactly as during training
            ranks = [self._ranks.get(pair) for pair in zip(ids, ids[1:])]
            known = [rank for rank in ranks if rank is not None]
            if not known:
                break
            rank = min(known)
            ids = merge_pair(ids, self.merges[rank], 256 + rank)
        if len(self._cache) > 500_000:
            self._cache.clear()
        self._cache[piece] = result = tuple(ids)
        return result

    def encode(self, text: str, *, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        token_ids = [self.bos_token_id] if add_bos else []
        for piece in self._splitter.findall(text):
            token_ids.extend(self._encode_piece(piece))
        if add_eos:
            token_ids.append(self.eos_token_id)
        return token_ids

    def decode(self, ids: Iterable[int], *, skip_special_tokens: bool = True) -> str:
        pieces: list[bytes] = []
        for token_id in ids:
            if token_id < self.vocab_size:
                pieces.append(self._token_bytes[token_id])
            elif not skip_special_tokens and token_id < self.total_vocab_size:
                pieces.append(self.special_tokens[token_id - self.vocab_size].encode("utf-8"))
        return b"".join(pieces).decode("utf-8", errors="replace")

    def to_dict(self) -> dict[str, object]:
        return {
            "type": self.__class__.__name__,
            "target_vocab_size": self.target_vocab_size,
            "pattern": self.pattern,
            "special_tokens": self.special_tokens,
            "merges": [list(pair) for pair in self.merges],
        }

    @classmethod
    def from_dict(cls, state: dict[str, object]) -> "ByteBPETokenizer":
        tokenizer = cls(int(state["target_vocab_size"]), str(state.get("pattern", GPT2_PATTERN)))
        tokenizer.special_tokens = list(state.get("special_tokens", SPECIAL_TOKENS))
        tokenizer.merges = [(int(left), int(right)) for left, right in state["merges"]]
        tokenizer._rebuild()
        return tokenizer

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict()), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ByteBPETokenizer":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


TOKENIZERS = {cls.__name__: cls for cls in (CharTokenizer, BPETokenizer, ByteBPETokenizer)}


def tokenizer_from_dict(class_name: str, state: dict[str, object]):
    """Rebuild any saved tokenizer from the class name stored next to it."""
    if class_name not in TOKENIZERS:
        raise ValueError(f"Unsupported tokenizer class: {class_name}")
    return TOKENIZERS[class_name].from_dict(state)
