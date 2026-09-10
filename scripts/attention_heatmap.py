"""Draw what one attention head looks at, in a few layers, for GitHub's light and dark modes.

    python scripts/attention_heatmap.py --model checkpoints/early_modern_best.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from charts import THEMES  # noqa: E402

from generate import load_artifacts  # noqa: E402
from train import detect_device  # noqa: E402

# one blue, from barely visible to strongest; future tokens are left as the background
RAMPS = {
    "light": ["#f1f6fd", "#9cc3f2", "#257de0", "#0c3b7a"],
    "dark": ["#161d29", "#1d4677", "#338ced", "#c4e0ff"],
}


def token_labels(token_ids: list[int], tokenizer) -> list[str]:
    """Each token on its own, with spaces and line breaks made visible."""
    labels = []
    for token_id in token_ids:
        text = tokenizer.decode([token_id], skip_special_tokens=False)
        labels.append(text.replace(" ", "·").replace("\n", "\\n"))
    return labels


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="checkpoints/early_modern_best.pt")
    parser.add_argument("--prompt", default="ROMEO:\nBut soft, what light through yonder window breaks?")
    parser.add_argument("--head", type=int, default=0)
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 3, 7], help="Layers to draw, from 0.")
    parser.add_argument("--output-dir", type=Path, default=Path("docs"))
    args = parser.parse_args()

    device = detect_device()
    model, tokenizer, _ = load_artifacts(args.model, device)
    token_ids = tokenizer.encode(args.prompt)
    _, _, attentions = model(torch.tensor([token_ids], device=device), return_attentions=True)
    labels = token_labels(token_ids, tokenizer)

    weights = [attentions[layer][0, args.head].float().cpu().numpy() for layer in args.layers]
    future = np.triu(np.ones_like(weights[0], dtype=bool), k=1)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, theme in THEMES.items():
        colors = LinearSegmentedColormap.from_list(f"attention_{name}", RAMPS[name])
        colors.set_bad(theme["surface"])
        figure, axes = plt.subplots(1, len(args.layers), figsize=(4.6 * len(args.layers), 4.9))
        figure.set_facecolor(theme["surface"])
        for axis, layer, layer_weights in zip(axes, args.layers, weights):
            axis.imshow(np.ma.masked_array(layer_weights, future), cmap=colors, vmin=0, vmax=layer_weights.max())
            axis.set_xticks(range(len(labels)), labels, rotation=90, fontsize=9)
            axis.set_yticks(range(len(labels)), labels, fontsize=9)
            axis.tick_params(colors=theme["text"], length=0)
            for side in axis.spines.values():
                side.set_visible(False)
            axis.set_title(f"Layer {layer + 1}, head {args.head + 1}", color=theme["text"], fontsize=12, pad=10)
        figure.tight_layout()
        figure.savefig(args.output_dir / f"attention_heatmap_{name}.png", dpi=160, bbox_inches="tight",
                       facecolor=theme["surface"])
        plt.close(figure)


if __name__ == "__main__":
    main()
