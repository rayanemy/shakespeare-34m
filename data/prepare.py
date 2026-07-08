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





def strip_gutenberg(text: str) -> str:
    start, end = text.find("*** START OF"), text.find("*** END OF")
    if start != -1:
        text = text[text.index("\n", start) + 1 : end if end != -1 else None]
    return text.translate(QUOTES).replace("\r\n", "\n")





def tidy_play(text: str) -> str:
    """Write speaker names the way TinyShakespeare does: 'ROMEO.' becomes 'ROMEO:'."""
    return re.sub(r"^([A-Z][A-Z' ,-]{1,40})\.$", r"\1:", text, flags=re.M)


def is_boilerplate(paragraph: str) -> bool:
    """Notes added by Project Gutenberg or its transcribers, not part of the works."""
    lowered = paragraph.lower()
    return "gutenberg" in lowered or lowered.lstrip("[ ").startswith("transcriber")




