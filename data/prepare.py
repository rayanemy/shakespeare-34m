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


def ngrams(text: str) -> set[str]:
    """Every run of 13 consecutive words.

    The strings themselves are kept, not their hash(): python salts string hashes differently in
    each process, so hashes from the main process never match those of the worker processes.
    """
    words = re.findall(r"[a-z']+", text.lower())
    return {" ".join(words[i : i + NGRAM]) for i in range(len(words) - NGRAM + 1)}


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


def early_modern(gutenberg_dir: Path, sources: Path, forbidden: set[str]) -> tuple[dict[str, str], dict]:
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


def web_documents(parquet_files: list[Path], report: Counter):
    """Batches of web pages, without exact duplicates."""
    import pyarrow.parquet as pq

    seen: set[bytes] = set()
    for path in parquet_files:
        for batch in pq.ParquetFile(path).iter_batches(columns=["text"], batch_size=2000):
            documents = []
            for document in batch.column(0).to_pylist():
                digest = hashlib.md5(document.encode("utf-8")).digest()
                if digest in seen:
                    report["duplicate web pages dropped"] += 1
                    continue
                seen.add(digest)
                documents.append(document.translate(QUOTES))
            yield documents


# set in each worker process by _start_worker
_tokenizer: ByteBPETokenizer | None = None
_forbidden: set[str] = set()


def _start_worker(tokenizer_path: str, forbidden: set[str]) -> None:
    global _tokenizer, _forbidden
    _tokenizer = ByteBPETokenizer.load(tokenizer_path)
    _forbidden = forbidden


def _encode_documents(documents: list[str]) -> tuple[np.ndarray, int]:
    """Drop the documents that overlap the held-out text, encode the others with an end token after each."""
    ids: list[int] = []
    dropped = 0
    for document in documents:
        if ngrams(document) & _forbidden:
            dropped += 1
            continue
        ids.extend(_tokenizer.encode(document))
        ids.append(_tokenizer.eos_token_id)
    return np.array(ids, dtype=np.uint16), dropped


def _count_words(texts: list[str]) -> Counter:
    counter = ByteBPETokenizer()
    total: Counter = Counter()
    for text in texts:
        total.update(counter.count_words(text))
    return total


def chunks(text: str, size: int = 1_000_000) -> list[str]:
    """Split on paragraph breaks so that no word is cut in half."""
    parts, start = [], 0
    while start < len(text):
        end = text.find("\n\n", start + size)
        end = len(text) if end == -1 else end
        parts.append(text[start:end])
        start = end
    return parts


def train_tokenizer(texts: list[str], vocab_size: int, workers: int) -> ByteBPETokenizer:
    """Count the words in parallel, then learn the merges from the counts."""
    counts: Counter = Counter()
    with Pool(workers) as pool:
        for partial in pool.imap_unordered(_count_words, [texts[i::workers] for i in range(workers)]):
            counts.update(partial)
    tokenizer = ByteBPETokenizer(vocab_size)
    tokenizer.train(word_counts=counts)
    return tokenizer


def web_sample(web_files: list[Path], forbidden: set[str], megabytes: int) -> list[str]:
    """The first web pages, up to the given size, grouped into chunks of 500 pages."""
    pages, size = [], 0
    for documents in web_documents(web_files, Counter()):
        documents = [document for document in documents if not ngrams(document) & forbidden]
        pages += documents
        size += sum(map(len, documents))
        if size > megabytes * 1_000_000:
            break
    return ["\n\n".join(pages[i : i + 500]) for i in range(0, len(pages), 500)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", type=Path, default=Path("data/corpus"))
    parser.add_argument("--vocab-size", type=int, default=16384)
    parser.add_argument("--tokenizer-web-mb", type=int, default=150, help="Web text used to learn the merges.")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--rebuild", nargs="*", default=[], help="Outputs to rebuild even if they exist, e.g. web.")
    args = parser.parse_args()
    out = args.corpus / "tokens"
    out.mkdir(parents=True, exist_ok=True)

    splits = split_shakespeare((args.corpus / "shakespeare.txt").read_text(encoding="utf-8"))
    forbidden = ngrams(splits["val"]) | ngrams(splits["test"])
    books, cleaning = early_modern(args.corpus / "gutenberg", Path("data/early_modern_sources.csv"), forbidden)
    web_files = sorted((args.corpus / "web").glob("*.parquet"))
    meta_path = out / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    meta["early_modern_cleaning"] = cleaning

    def needs_building(name: str) -> bool:
        return name in args.rebuild or not (out / f"{name}.bin").exists()

    tokenizer_path = out / "tokenizer.json"
    if not tokenizer_path.exists():
        texts = list(books.values()) + chunks(splits["train"]) + web_sample(web_files, forbidden, args.tokenizer_web_mb)
        train_tokenizer(texts, args.vocab_size, args.workers).save(tokenizer_path)

    # the shakespeare splits are encoded without the overlap check: they are the reference it uses
    worker_setup = (str(tokenizer_path), set())
    with Pool(args.workers, initializer=_start_worker, initargs=worker_setup) as pool:
        for name, documents in (
            ("shakespeare_train", [splits["train"]]),
            ("shakespeare_val", [splits["val"]]),
            ("shakespeare_test", [splits["test"]]),
            ("early_modern", list(books.values())),
            # shakespeare's other plays and poems, so that they can be given more weight
            ("shakespeare_works", [books[COMPLETE_WORKS]]),
        ):
            if not needs_building(name):
                continue
            ids = np.concatenate([ids for ids, _ in pool.imap(_encode_documents, [[d] for d in documents])])
            ids.tofile(out / f"{name}.bin")
            meta[name] = {"tokens": int(len(ids)), "characters": sum(map(len, documents))}
            print(name, meta[name], flush=True)

    if needs_building("web"):
        web_report: Counter = Counter()
        tokens = 0
        with Pool(args.workers, initializer=_start_worker, initargs=(str(tokenizer_path), forbidden)) as pool:
            with (out / "web.bin").open("wb") as handle:
                for ids, dropped in pool.imap(_encode_documents, web_documents(web_files, web_report)):
                    ids.tofile(handle)
                    tokens += len(ids)
                    web_report["web pages dropped for overlap"] += dropped
        meta["web"] = {"tokens": tokens, **web_report}
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
