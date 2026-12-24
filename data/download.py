"""Download the training data.

    python data/download.py          # TinyShakespeare only, enough for the small configs
    python data/download.py --all    # plus web text and Early Modern English, for pretraining

Project Gutenberg asks automated tools to go slowly, so books are fetched one every two seconds.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from urllib.request import Request, urlopen

SHAKESPEARE_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
WEB_URL = "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT/000_00000.parquet"
GUTENBERG_URL = "https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt"
CORPUS = Path("data/corpus")


def fetch(url: str, target: Path) -> None:
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    request = Request(url, headers={"User-Agent": "generative-transformers data download"})
    partial = target.with_suffix(".part")
    with urlopen(request, timeout=120) as response, partial.open("wb") as handle:
        while chunk := response.read(1 << 20):
            handle.write(chunk)
    partial.replace(target)
    print(f"Downloaded {target}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--all", action="store_true", help="Also download the pretraining data (about 2.3 GB).")
    args = parser.parse_args()

    fetch(SHAKESPEARE_URL, CORPUS / "shakespeare.txt")
    if not args.all:
        return
    fetch(WEB_URL, CORPUS / "web" / "000_00000.parquet")
    with open("data/early_modern_sources.csv", encoding="utf-8", newline="") as handle:
        books = [row["gutenberg_id"] for row in csv.DictReader(handle)]
    for book in books:
        target = CORPUS / "gutenberg" / f"pg{book}.txt"
        if not target.exists():
            fetch(GUTENBERG_URL.format(id=book), target)
            time.sleep(2)


if __name__ == "__main__":
    main()
