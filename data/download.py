"""Cross-platform downloader for the training corpus used by the repo configs."""

from __future__ import annotations

from pathlib import Path
from urllib.request import urlretrieve


SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/"
    "data/tinyshakespeare/input.txt"
) # A small but non-trivial corpus for training and testing.


def main() -> None:
    corpus_dir = Path("data/corpus")
    corpus_dir.mkdir(parents=True, exist_ok=True)
    target = corpus_dir / "shakespeare.txt"
    urlretrieve(SHAKESPEARE_URL, target)
    print(f"Successfully downloaded {target}!")


if __name__ == "__main__":
    main()
