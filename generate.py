"""Generate text from a trained decoder-only transformer checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from data.tokenizer import tokenizer_from_dict
from model.config import TransformerConfig
from model.transformer import DecoderTransformer
from train import detect_device, load_checkpoint_file


def parse_args() -> argparse.Namespace:
    """Read the generation settings supplied on the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Path to a checkpoint.")
    parser.add_argument("--prompt", required=True, help="Prompt used to seed generation.")
    parser.add_argument("--max_tokens", type=int, default=200, help="Number of tokens to sample.")
    parser.add_argument(
        "--strategy",
        choices=["greedy", "temperature", "top_k", "top_p"],
        default="top_k",
        help="Sampling strategy.",
    )
    parser.add_argument("--temperature", type=float, default=0.8, help="Softmax temperature.")
    parser.add_argument("--k", type=int, default=40, help="Top-k cutoff.")
    parser.add_argument("--p", type=float, default=0.9, help="Top-p cumulative probability.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling.")
    return parser.parse_args()


def load_artifacts(path: str | Path, device: torch.device):
    """Load the model, tokenizer, and checkpoint metadata needed for generation."""
    checkpoint = load_checkpoint_file(path, device)
    tokenizer = tokenizer_from_dict(checkpoint["tokenizer_class"], checkpoint["tokenizer_state"])
    config = TransformerConfig.from_dict(checkpoint["model_config"])
    model = DecoderTransformer(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, tokenizer, checkpoint

def _make_generator(device: torch.device, seed: int) -> torch.Generator:
    """Create a seeded torch generator so sampling is repeatable."""
    if device.type == "cuda":
        generator = torch.Generator(device="cuda")
    else:
        generator = torch.Generator()
    generator.manual_seed(seed)
    return generator

def sample_next_token(
    logits: torch.Tensor,
    *,
    strategy: str,
    temperature: float = 1.0,
    k: int = 40,
    p: float = 0.9,
    generator: torch.Generator | None = None,
    return_candidates: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
    """Choose the next token according to the requested sampling strategy."""
    if temperature == 0.0 or strategy == "greedy":
        token = torch.argmax(logits, dim=-1)
        if return_candidates:
            return token, None
        return token

    scaled_logits = logits / max(temperature, 1e-8)

    if strategy == "temperature":
        # temperature : Sample from the full distribution, but with a temperature scaling factor applied to the logits.

        probabilities = F.softmax(scaled_logits, dim=-1)
        token = torch.multinomial(probabilities, num_samples=1, generator=generator).squeeze(-1)
        if return_candidates:
            return token, None
        return token

    if strategy == "top_k":
        # top_k : Keep only the k most likely tokens and renormalize the probabilities.

        k = max(1, min(k, scaled_logits.size(-1)))
        topk_logits, topk_indices = torch.topk(scaled_logits, k=k, dim=-1)
        probabilities = F.softmax(topk_logits, dim=-1)
        sampled = torch.multinomial(probabilities, num_samples=1, generator=generator)
        token = topk_indices.gather(-1, sampled).squeeze(-1)
        if return_candidates:
            return token, topk_indices
        return token

    if strategy == "top_p":
        # top_p : Keep the smallest set of tokens whose cumulative probability exceeds p, and renormalize.

        sorted_logits, sorted_indices = torch.sort(scaled_logits, descending=True, dim=-1)
        sorted_probabilities = F.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(sorted_probabilities, dim=-1)
        filtered = cumulative > p
        filtered[..., 1:] = filtered[..., :-1].clone()
        filtered[..., 0] = False
        pruned_logits = sorted_logits.masked_fill(filtered, torch.finfo(sorted_logits.dtype).min)
        pruned_probabilities = F.softmax(pruned_logits, dim=-1)
        sampled = torch.multinomial(pruned_probabilities, num_samples=1, generator=generator)
        token = sorted_indices.gather(-1, sampled).squeeze(-1)
        if return_candidates:
            return token, sorted_indices.masked_fill(filtered, -1)
        return token

    raise ValueError(f"Unsupported sampling strategy: {strategy}")

@torch.no_grad()
def generate_token_ids(
    model: DecoderTransformer,
    prompt_ids: list[int],
    *,
    max_tokens: int = 200,
    strategy: str = "top_k",
    temperature: float = 0.8,
    k: int = 40,
    p: float = 0.9,
    seed: int = 42,
    use_cache: bool = True,
) -> list[int]:
    """Extend the prompt token by token using the model's next-token predictions.

    With the cache, each step runs the model on the newest token only, reusing the keys and values
    of all the previous ones. Without it, every step reprocesses the whole context.
    """
    device = next(model.parameters()).device
    generator = _make_generator(device, seed)
    context_size = model.config.seq_len
    tokens = list(prompt_ids) or [model.config.pad_token_id]

    caches = None
    for _ in range(max_tokens):
        if not use_cache:
            logits, _ = model(torch.tensor([tokens[-context_size:]], device=device))
        elif caches is None or len(caches[0]) == context_size:
            # the cache starts empty, or is full: restart it from the last half of the context
            caches = model.new_caches()
            logits, _ = model(torch.tensor([tokens[-(context_size // 2) :]], device=device), caches=caches)
        else:
            logits, _ = model(torch.tensor([tokens[-1:]], device=device), caches=caches)
        next_token = sample_next_token(
            logits[:, -1, :],
            strategy=strategy,
            temperature=temperature,
            k=k,
            p=p,
            generator=generator,
        )
        tokens.append(int(next_token))
    return tokens

@torch.no_grad()
def generate(
    model: DecoderTransformer,
    tokenizer,
    prompt: str,
    *,
    max_tokens: int = 200,
    strategy: str = "top_k",
    temperature: float = 0.8,
    k: int = 40,
    p: float = 0.9,
    seed: int = 42,
) -> str:
    """Turn a text prompt into generated text by encoding, sampling, and decoding."""
    prompt_ids = tokenizer.encode(prompt)
    token_ids = generate_token_ids(
        model,
        prompt_ids,
        max_tokens=max_tokens,
        strategy=strategy,
        temperature=temperature,
        k=k,
        p=p,
        seed=seed,
    )
    return tokenizer.decode(token_ids)

def main() -> None:
    """Load a checkpoint, generate text from the prompt, and print the result."""
    args = parse_args()
    device = detect_device()
    model, tokenizer, _ = load_artifacts(args.model, device)
    text = generate(
        model,
        tokenizer,
        args.prompt,
        max_tokens=args.max_tokens,
        strategy=args.strategy,
        temperature=args.temperature,
        k=args.k,
        p=args.p,
        seed=args.seed,
    )
    print(text)

if __name__ == "__main__":
    main()
