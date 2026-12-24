"""Measure the speedups claimed in the README.

    python scripts/benchmark.py --model checkpoints/early_modern_best.pt

1. Tokenizer: the original BPE against the byte-level one, learning the same number of merges.
2. Generation: time to produce one new token after a given number of tokens, with and without the KV cache.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from data.tokenizer import BPETokenizer, ByteBPETokenizer  # noqa: E402
from generate import load_artifacts  # noqa: E402
from train import read_corpus, split_corpus  # noqa: E402


def time_it(function) -> tuple[float, object]:
    start = time.perf_counter()
    result = function()
    return time.perf_counter() - start, result


def benchmark_tokenizers(train_text: str, test_text: str, merges: int) -> dict[str, float]:
    original = BPETokenizer(vocab_size=len(set(train_text)) + merges)
    original_train, _ = time_it(lambda: original.train(train_text))
    byte_level = ByteBPETokenizer(vocab_size=256 + merges)
    byte_train, _ = time_it(lambda: byte_level.train(train_text))
    original_encode, _ = time_it(lambda: original.encode(test_text))
    byte_encode, _ = time_it(lambda: byte_level.encode(test_text))
    return {
        "merges": merges,
        "original_train_seconds": original_train,
        "byte_level_train_seconds": byte_train,
        "train_speedup": original_train / byte_train,
        "original_encode_seconds": original_encode,
        "byte_level_encode_seconds": byte_encode,
        "encode_speedup": original_encode / byte_encode,
    }


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def seconds_per_token(model, context: int, use_cache: bool, repeats: int) -> float:
    """Median time to produce one new token after `context` tokens."""
    device = next(model.parameters()).device
    tokens = torch.randint(0, model.config.vocab_size, (1, context + 1), device=device)
    times = []
    for _ in range(repeats + 1):
        if use_cache:
            caches = model.new_caches()
            model(tokens[:, :context], caches=caches)
        synchronize(device)
        start = time.perf_counter()
        if use_cache:
            model(tokens[:, context:], caches=caches)
        else:
            model(tokens)
        synchronize(device)
        times.append(time.perf_counter() - start)
    return statistics.median(times[1:])  # the first run is a warm-up


def benchmark_generation(checkpoint: str, device: torch.device, contexts: list[int], repeats: int) -> list[dict]:
    model, _, _ = load_artifacts(checkpoint, device)
    results = []
    for context in contexts:
        without_cache = seconds_per_token(model, context, use_cache=False, repeats=repeats)
        with_cache = seconds_per_token(model, context, use_cache=True, repeats=repeats)
        results.append({
            "context": context,
            "without_cache_ms": without_cache * 1000,
            "with_cache_ms": with_cache * 1000,
            "speedup": without_cache / with_cache,
        })
        print(f"{device.type}, {context} tokens of context: {without_cache * 1000:.1f} -> {with_cache * 1000:.1f} ms")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="checkpoints/early_modern_best.pt")
    parser.add_argument("--merges", type=int, default=500)
    parser.add_argument("--contexts", type=int, nargs="+", default=[128, 512, 1023])
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--output", type=Path, default=Path("results/benchmarks.json"))
    args = parser.parse_args()

    text = read_corpus("data/corpus/shakespeare.txt")
    train_text, _, test_text = split_corpus(text, val_fraction=0.05, test_fraction=0.05)
    tokenizers = benchmark_tokenizers(train_text, test_text, args.merges)
    speedups = tokenizers["train_speedup"], tokenizers["encode_speedup"]
    print("tokenizer: training %.0fx faster, encoding %.0fx faster" % speedups)

    devices = [torch.device("cpu")] + ([torch.device("cuda")] if torch.cuda.is_available() else [])
    generation = {
        device.type: benchmark_generation(args.model, device, args.contexts, args.repeats) for device in devices
    }

    report = {"gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None}
    report |= {"tokenizer": tokenizers, "generation": generation}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
