"""Build the training data: web text, Early Modern English, and the TinyShakespeare splits.

    python data/download.py --all
    python data/prepare.py

Nothing from the validation and test plays may reach training. The Taming of the Shrew and The
Tempest are cut from Shakespeare's complete works, and any paragraph or web page that shares 13
consecutive words with the validation or test text is dropped (the check used for GPT-3).
Duplicate web pages are dropped too.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.tokenizer import ByteBPETokenizer  # noqa: E402

HELD_OUT_PLAYS = ("THE TAMING OF THE SHREW", "THE TEMPEST")
NGRAM = 13
COMPLETE_WORKS = "100"
QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2014": "--", "\ufeff": ""})


def split_shakespeare(text: str) -> dict[str, str]:
    """The original 90/5/5 split of TinyShakespeare, by characters."""
    train_end, val_end = int(len(text) * 0.90), int(len(text) * 0.95)
    return {"train": text[:train_end], "val": text[train_end:val_end], "test": text[val_end:]}


def ngrams(text: str) -> set[int]:
    """Every run of 13 consecutive words, hashed to save memory."""
    words = re.findall(r"[a-z']+", text.lower())
    return {hash(" ".join(words[i : i + NGRAM])) for i in range(len(words) - NGRAM + 1)}


def strip_gutenberg(text: str) -> str:
    start, end = text.find("*** START OF"), text.find("*** END OF")
    if start != -1:
        text = text[text.index("\n", start) + 1 : end if end != -1 else None]
    return text.translate(QUOTES).replace("\r\n", "\n")


def drop_held_out_plays(works: str) -> str:
    """Cut each held-out play, from its title to the title of the next work."""
    titles = re.findall(r"^ {4}(\S.*)$", works[: works.index("\n\n\n\n\n", works.index("Contents"))], flags=re.M)
    for play in HELD_OUT_PLAYS:
        following = titles[titles.index(play) + 1]
        start = [m.start() for m in re.finditer(rf"^{re.escape(play)}\s*$", works, flags=re.M)][-1]
        end = [m.start() for m in re.finditer(rf"^{re.escape(following)}\s*$", works, flags=re.M)][-1]
        works = works[:start] + works[end:]
    return works


def tidy_play(text: str) -> str:
    """Write speaker names the way TinyShakespeare does: 'ROMEO.' becomes 'ROMEO:'."""
    return re.sub(r"^([A-Z][A-Z' ,-]{1,40})\.$", r"\1:", text, flags=re.M)


def is_boilerplate(paragraph: str) -> bool:
    """Notes added by Project Gutenberg or its transcribers, not part of the works."""
    lowered = paragraph.lower()
    return "gutenberg" in lowered or lowered.lstrip("[ ").startswith("transcriber")


def early_modern(gutenberg_dir: Path, sources: Path, forbidden: set[int]) -> tuple[dict[str, str], dict]:
    """One cleaned text per book, by gutenberg id."""
    books, report = {}, Counter()
    for line in sources.read_text(encoding="utf-8").splitlines()[1:]:
        book = line.split(",")[0]
        path = gutenberg_dir / f"pg{book}.txt"
        if not path.exists():
            report["missing books"] += 1
            continue
        text = strip_gutenberg(path.read_text(encoding="utf-8", errors="replace"))
        if book == COMPLETE_WORKS:
            text = drop_held_out_plays(text)
        kept = []
        for paragraph in re.split(r"\n\s*\n", tidy_play(text)):
            if is_boilerplate(paragraph):
                report["notes dropped"] += 1
            elif ngrams(paragraph) & forbidden:
                report["paragraphs dropped for overlap"] += 1
            else:
                kept.append(paragraph.strip("\n"))
        books[book] = "\n\n".join(kept)
        report["books"] += 1
    return books, dict(report)

