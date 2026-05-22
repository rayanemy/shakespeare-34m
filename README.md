# Generative Transformer Models

> Decoder-only transformer language models implemented from scratch in PyTorch.  
> No `nn.Transformer`, no `nn.MultiheadAttention`, and no HuggingFace inside the core model stack.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_GITHUB_USERNAME_OR_ORG/generative-transformers/blob/main/notebooks/train_colab.ipynb)

## Why from scratch?

This project is intentionally built at the tensor-and-module level to demonstrate a real understanding of transformer internals rather than API usage. The goal is to make every important moving part inspectable: tokenization, batching, masking, attention, training, evaluation, and sampling.

## Architecture

The model follows a GPT-style decoder-only layout:

`Embedding -> N x (LayerNorm -> Masked Multi-Head Attention -> residual -> LayerNorm -> FeedForward -> residual) -> LayerNorm -> Linear head`

The implementation uses:

- Learned token embeddings and learned positional embeddings
- Pre-norm decoder blocks
- Causal self-attention built from scaled dot-product attention
- Weight tying between the token embedding table and output projection head

## Key Components

- **Custom character tokenizer** in [data/tokenizer.py](data/tokenizer.py)
- **Custom BPE tokenizer** with an explicit merge-learning loop in [data/tokenizer.py](data/tokenizer.py)
- **Custom batching data structure** in [data/batcher.py](data/batcher.py)
- **From-scratch multi-head attention** in [model/attention.py](model/attention.py)
- **Manual training loop** with AdamW, warmup, cosine decay, gradient clipping, and checkpointing in [train.py](train.py)
- **Multiple decoding strategies** in [generate.py](generate.py)
- **HuggingFace baseline comparison** in [baseline_hf.py](baseline_hf.py)

## Results

### Architecture Comparison

All three configs below were trained on the same TinyShakespeare corpus so the
architecture sweep is a clean apples-to-apples comparison of tokenizer choice,
capacity, and optimization behavior.

| Config | Params | Final Train Loss | Best Val Loss | Best Val Perplexity | Test Perplexity | Time | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Small (4L / 4H / 256d) | 3.23M | 1.656 | 1.676 | 5.34 | 6.03 | 3.0 min | Char tokenizer on TinyShakespeare |
| Medium (6L / 6H / 384d) | 10.92M | 2.506 | 2.577 | 13.16 | 16.73 | 5.6 min | BPE tokenizer, 512-symbol vocab |
| Large (8L / 8H / 512d) | 25.97M | 3.151 | 3.267 | 26.24 | 30.38 | 11.8 min | BPE tokenizer, 1024-symbol vocab |
| GPT-2 (HuggingFace) | 124M | N/A | N/A | N/A | 50.68 | 2.5 min download + eval | Rough context only: tokenization differs, so perplexity is not directly comparable |

The main takeaway is useful: on a tiny corpus, the smallest model wins. The
larger BPE models have far more capacity, but TinyShakespeare is too small to
fully reward that extra depth and width.

### Training Curves

![TensorBoard loss curves](docs/tensorboard_loss.png)

![TensorBoard perplexity curves](docs/tensorboard_perplexity.png)

### Sample Generations

Sample outputs for the trained checkpoints are collected in [docs/sample_generations.md](docs/sample_generations.md).

### Attention Visualization

![Attention heatmap](docs/attention_heatmap.png)

## Quick Start

Install dependencies:

```bash
pip install -r requirements.txt
```

Download the training corpus:

```bash
python data/download.py
```

Train the small configuration:

```bash
python train.py --config configs/small.yaml
```

Generate text:

```bash
python generate.py --model checkpoints/small_best.pt --prompt "To be or not to" --strategy top_k --k 40 --temperature 0.8 --max_tokens 200
```

Evaluate perplexity on the held-out split:

```bash
python evaluate.py --model checkpoints/small_best.pt
```

Evaluate the GPT-2 baseline:

```bash
python baseline_hf.py --checkpoint checkpoints/small_best.pt
```

## Project Structure

```text
generative-transformers/
|-- README.md
|-- LICENSE
|-- .gitignore
|-- requirements.txt
|-- Makefile
|-- data/
|   |-- tokenizer.py
|   |-- batcher.py
|   |-- dataset.py
|   |-- download.py
|   `-- download.sh
|-- model/
|   |-- attention.py
|   |-- feedforward.py
|   |-- embedding.py
|   |-- transformer_block.py
|   |-- transformer.py
|   `-- config.py
|-- configs/
|   |-- small.yaml
|   |-- medium.yaml
|   `-- large.yaml
|-- notebooks/
|   |-- train_colab.ipynb
|   `-- attention_visualization.ipynb
|-- tests/
|   |-- test_tokenizer.py
|   |-- test_attention.py
|   |-- test_transformer.py
|   `-- test_generation.py
|-- docs/
|   |-- architecture.png
|   |-- tensorboard_loss.png
|   |-- tensorboard_perplexity.png
|   |-- attention_heatmap.png
|   `-- sample_generations.md
|-- train.py
|-- evaluate.py
|-- generate.py
`-- baseline_hf.py
```

## References

- Vaswani et al., *Attention Is All You Need* (2017)
- Radford et al., *Language Models are Unsupervised Multitask Learners* (2019)
- Karpathy, *nanoGPT* (minimal implementation inspiration)

## License

MIT
