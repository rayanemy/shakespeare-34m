"""Measure the speedups claimed in the README.

    python scripts/benchmark.py --model checkpoints/early_modern_best.pt

1. Tokenizer: the original BPE against the byte-level one, learning the same number of merges.
2. Generation: tokens per second with and without the KV cache.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from data.tokenizer import BPETokenizer, ByteBPETokenizer  # noqa: E402
from generate import generate_token_ids, load_artifacts  # noqa: E402
from train import detect_device, read_corpus, split_corpus  # noqa: E402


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


def benchmark_generation(model, prompt: list[int], lengths: list[int], device: torch.device) -> list[dict]:
    results = []
    for length in lengths:
        speeds = {}
        for use_cache in (False, True):
            generate_token_ids(model, prompt, max_tokens=8, strategy="greedy", use_cache=use_cache)  # warm-up
            if device.type == "cuda":
                torch.cuda.synchronize()
            seconds, _ = time_it(
                lambda: generate_token_ids(model, prompt, max_tokens=length, strategy="greedy", use_cache=use_cache)
            )
            speeds["with_cache" if use_cache else "without_cache"] = length / seconds
        speeds["speedup"] = speeds["with_cache"] / speeds["without_cache"]
        results.append({"new_tokens": length, **speeds})
        print(f"{length} tokens: {speeds['without_cache']:.0f} -> {speeds['with_cache']:.0f} tokens/s")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="checkpoints/early_modern_best.pt")
    parser.add_argument("--merges", type=int, default=500)
    parser.add_argument("--lengths", type=int, nargs="+", default=[128, 512, 2048])
    parser.add_argument("--output", type=Path, default=Path("results/benchmarks.json"))
    args = parser.parse_args()

    text = read_corpus("data/corpus/shakespeare.txt")
    train_text, _, test_text = split_corpus(text, val_fraction=0.05, test_fraction=0.05)
    tokenizers = benchmark_tokenizers(train_text, test_text, args.merges)
    speedups = tokenizers["train_speedup"], tokenizers["encode_speedup"]
    print("tokenizer: training %.0fx faster, encoding %.0fx faster" % speedups)

    device = detect_device()
    model, tokenizer, _ = load_artifacts(args.model, device)
    prompt = tokenizer.encode("PROSPERO:\nNow does my project gather to a head;")
    generation = benchmark_generation(model, prompt, args.lengths, device)

    report = {"device": torch.cuda.get_device_name() if device.type == "cuda" else str(device)}
    report |= {"tokenizer": tokenizers, "generation": generation}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
