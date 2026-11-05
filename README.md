# Generative Transformers

> A small language model I wrote and pretrained from scratch in PyTorch. It predicts Shakespeare better than every GPT-2 model.

[![CI](https://github.com/rayanemy/generative-transformers/actions/workflows/ci.yml/badge.svg)](https://github.com/rayanemy/generative-transformers/actions/workflows/ci.yml)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

On Shakespeare it never saw, the model needs 1.44 bits per character (lower is better). GPT-2 Medium, the best GPT-2 model on this text, needs 1.55 with 10 times more parameters.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/results_dark.png"><img alt="Bits per character on held-out Shakespeare: this model 1.44 after specialization and 1.50 after pretraining, GPT-2 Medium 1.55, GPT-2 Large 1.63, GPT-2 1.81, and the first version's models between 2.40 and 2.70" src="docs/results_light.png" width="680"></picture>

## Dataset credits

The model learned from three public sources. Many thanks to the people who made them available.

| Source | What it is | Used for |
|---|---|---|
| [TinyShakespeare](https://github.com/karpathy/char-rnn) (Andrej Karpathy) | 40,000 lines from Shakespeare's plays | training, except the last 10%, kept to test the model |
| [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) (Hugging Face, ODC-By 1.0) | web pages chosen for their educational value | 812M tokens of modern English |
| [Project Gutenberg](https://www.gutenberg.org/) | public domain books | 174 books from Shakespeare's time, 27M tokens |

The last 10% of TinyShakespeare runs from the middle of *The Taming of the Shrew* to the end of *The Tempest*. Its first half picks the best checkpoint, and its second half tests the model. I removed both plays from the books, and dropped anything that shares 13 words in a row with this held-out text.

The books are listed in [`data/early_modern_sources.csv`](data/early_modern_sources.csv): Shakespeare's other plays and poems, the King James Bible, plays by Marlowe, Jonson, Fletcher, Middleton and others, and the books Shakespeare drew on, such as Holinshed's *Chronicles*. None of the data is stored here. A script downloads it (see [Quick Start](#quick-start)).

## Where the Project Comes From

My first version trained three small models on TinyShakespeare and compared them with GPT-2 using perplexity. Its numbers looked good: 6.03 for my smallest model, 50.68 for GPT-2. But perplexity depends on the tokenizer. A model that guesses one character at a time has far fewer options than one guessing whole words, so the two numbers couldn't be compared. GPT-2 had also only been scored on the first 1,024 tokens of the text.

Once I scored every model in bits per character, on the same text and in the same way, GPT-2 was clearly ahead: 1.81 against 2.40 for my best model. And the best of my three was the middle one, not the smallest, as I had concluded.

So I rebuilt the project to beat GPT-2 for real. I modernized the architecture, wrote a much faster tokenizer, cleaned 840M tokens of training data, and added a second training stage on English from Shakespeare's time.

## How It Works

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/pipeline_dark.png"><img alt="Web pages, old books and TinyShakespeare's training plays go through cleaning, then the tokenizer, then pretraining of a 34M-parameter model on 642M tokens, then specialization on Early Modern English" src="docs/pipeline_light.png"></picture>

- **Cleaning:** any web page or paragraph that shares 13 words in a row with the held-out text is dropped. Shakespeare's Complete Works shared 13,903 such sequences with it before I cut the two plays out, and none after. The check also removed 27 web pages, and 1,489 duplicate pages went too.
- **Tokenizer:** a byte-level BPE, like GPT-2's, learned on 209 MB of the data. It has 16,388 tokens, about 3 characters each on Shakespeare.
- **Pretraining:** 642M tokens, 80% web pages and 20% old books, in 3.5 hours on a laptop GPU (RTX 5060, 8 GB).
- **Specialization:** 52M more tokens of old books and Shakespeare, in 20 minutes.

### The model

It has 34M parameters: 8 layers, 8 attention heads, a width of 512 and a context of 1,024 tokens. Compared with my first version:

| Part | First version | Now |
|---|---|---|
| Positions | learned, one vector per position | rotary (RoPE): attention sees how far apart two tokens are |
| Normalization | LayerNorm | RMSNorm |
| Feed-forward | GELU | SwiGLU |
| Attention | my own implementation | PyTorch's fused attention kernel |
| Generation | reprocesses the whole text for each new token | KV cache: only the new token is processed |
| Tokenizer | characters, or a BPE learned in plain Python | byte-level BPE, 58 times faster to learn |

The first version's settings are still the defaults, so its configs and checkpoints work as before.

## Results

Bits per character is the average number of yes-or-no questions a model needs to guess the next character. It doesn't depend on the tokenizer, so models with different tokenizers can be compared. GPT-2 is scored by the same code as my model, on the whole text.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/training_dark.png"><img alt="Validation score while training: the model passes GPT-2 after 66M tokens, GPT-2 Large after 210M and GPT-2 Medium after 315M, ends pretraining at 1.44 and specialization at 1.37" src="docs/training_light.png" width="680"></picture>

- Pretraining alone is enough to beat every GPT-2 model (1.50 on the test text). Shakespeare's other plays and the old books matter more here than size.
- Specialization brings the model down to 1.44.
- GPT-2 Large (774M) does worse than GPT-2 Medium (355M) on this text.

### Speed

| Tokenizer, 500 merges on TinyShakespeare | First version | Byte-level BPE |
|---|---:|---:|
| Learning the merges | 17.2 s | 0.30 s (58×) |
| Encoding the test text | 2.0 s | 0.016 s (127×) |

| Time for one new token | CPU, without cache | CPU, with cache | GPU, without cache | GPU, with cache |
|---|---:|---:|---:|---:|
| after 128 tokens | 30.8 ms | 5.9 ms | 5.4 ms | 5.6 ms |
| after 512 tokens | 101.0 ms | 7.8 ms | 10.9 ms | 5.6 ms |
| after 1,023 tokens | 202.5 ms | **7.4 ms (27×)** | 19.3 ms | 6.3 ms (3×) |

With the cache, a new token costs about the same at any length. The GPU gains less: with a single text, most of each step goes into launching operations, not computing.

### What the model looks at

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/attention_heatmap_dark.png"><img alt="Attention of the first head in layers 1, 4 and 8 for the prompt ROMEO: But soft, what light through yonder window breaks?" src="docs/attention_heatmap_light.png"></picture>

In layer 8, each token mostly looks at the one just before it. In layer 4, the words of the line look back at the line break after the speaker's name. The [notebook](notebooks/attention_visualization.ipynb) shows every head.

### Sample

Prospero is from *The Tempest*, a play the model never saw:

```text
PROSPERO:
I am very sorry, sir, when I take my leave of you.

LEONTES:
I pray you, sir, do you think there is no remedy.

LEONTES:
I am very sorry to be sorry for you.

LEONTES:
I'll help you to the grave.

LEONTES:
I'll help you to the grave; but if it be so,
I may be glad to see you.

LEONTES:
I do beseech you, sir,
How I have found you in the
```

More samples, and the first version's for comparison, are in [`docs/sample_generations.md`](docs/sample_generations.md).

## Design Decisions

- I compare models in bits per character, never in perplexity (that's how my first version seemed to beat GPT-2).
- GPT-2 goes through the same function as my model, with the same sliding windows of 1,024 tokens.
- The held-out text is kept out of the tokenizer's data too. The overlap check works on 13 words in a row, so that common phrases like "I pray you, sir" don't count.
- I chose 34M parameters for the 3.5 hours I had on my GPU. That's about 19 tokens per parameter, close to the 20 the Chinchilla paper found best. A 49M model would have seen 40% fewer tokens.
- I kept my own attention code next to PyTorch's fused version. The heatmaps need its weights, and a test checks that both give the same result.
- The checkpoint used for generation leaves out the optimizer's state, which is twice the size of the model: 137 MB instead of 409.

## Quick Start

The trained model is in the [latest release](https://github.com/rayanemy/generative-transformers/releases/latest). Put `early_modern_best.pt` in `checkpoints/`, then:

```bash
pip install -r requirements.txt
python generate.py --model checkpoints/early_modern_best.pt --prompt "PROSPERO:"
```

Train it yourself:

```bash
python data/download.py --all                        # TinyShakespeare, FineWeb-Edu and the books, about 2.3 GB
python data/prepare.py                               # cleaning, tokenizer and token files
python train.py --config configs/pretrain.yaml       # 3.5 hours on an 8 GB GPU
python train.py --config configs/early_modern.yaml   # 20 minutes
python evaluate.py --model checkpoints/early_modern_best.pt --split test
```

Reproduce the comparison and the figures:

```bash
python baseline_hf.py --split test     # downloads the three GPT-2 models, about 5 GB
python scripts/benchmark.py
python scripts/charts.py
python scripts/attention_heatmap.py
```

The [Makefile](Makefile) has a shortcut for each step. The first version's three models still train with `python train.py --config configs/small.yaml` (or medium, large), also in [Colab](https://colab.research.google.com/github/rayanemy/generative-transformers/blob/main/notebooks/train_colab.ipynb).

## Project Structure

```text
generative-transformers/
|-- model/
|   |-- transformer.py            # embeddings, decoder blocks, output head
|   |-- transformer_block.py      # attention and feed-forward, each with a residual
|   |-- attention.py              # multi-head attention and the KV cache
|   |-- rope.py                   # rotary positions
|   |-- norm.py                   # RMSNorm
|   |-- feedforward.py            # SwiGLU, and the first version's GELU
|   |-- embedding.py
|   `-- config.py
|-- data/
|   |-- download.py               # TinyShakespeare, and with --all the pretraining data
|   |-- prepare.py                # cleaning, overlap check, tokenizer, token files
|   |-- early_modern_sources.csv  # the 174 books
|   |-- tokenizer.py              # character, BPE and byte-level BPE tokenizers
|   |-- dataset.py                # random windows from the token files
|   `-- batcher.py                # batches for the first version
|-- configs/                      # pretrain, early_modern, and the first version's three
|-- scripts/                      # benchmark, charts, attention heatmap
|-- results/                      # every score and learning curve, as JSON
|-- notebooks/                    # Colab training, attention
|-- tests/
|-- docs/                         # README images and sample generations
|-- train.py
|-- evaluate.py                   # bits per character on held-out text
|-- generate.py                   # sampling, with the KV cache
`-- baseline_hf.py                # GPT-2, scored the same way
```

## Known Limitations

- The comparison plays to my model's strengths. It learned from old books and Shakespeare's other plays, while GPT-2 learned from modern web pages. It shows that the right data can beat size, not that my model is better than GPT-2 in general: on modern text, GPT-2 would win easily.
- I kept TinyShakespeare's usual split, so the model saw the opening scenes of *The Taming of the Shrew*, which come just before the held-out text.
- The test text is small (55,770 characters), and each stage was trained once, with a single seed.
- Pretraining used an earlier list of books that included 20 later ones, picked up by author name (John Gould Fletcher, a 1920s poet, for John Fletcher, for example). They were about 1% of pretraining, and I removed them before the specialization stage.
- The samples sound right line by line, but scenes don't hold together, and the same character sometimes speaks twice in a row.
- On the GPU, the KV cache only pays off for long texts (see [Speed](#speed)).

## References

- Vaswani et al., *Attention Is All You Need* (2017)
- Radford et al., *Language Models are Unsupervised Multitask Learners* (2019)
- Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding* (2021)
- Zhang & Sennrich, *Root Mean Square Layer Normalization* (2019)
- Shazeer, *GLU Variants Improve Transformer* (2020)
- Hoffmann et al., *Training Compute-Optimal Large Language Models* (2022)
- Penedo et al., *The FineWeb Datasets* (2024)
- Karpathy, *char-rnn* and *nanoGPT*

## License

MIT. See [LICENSE](LICENSE).
