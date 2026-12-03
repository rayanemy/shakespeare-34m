# Generative Transformers

> A small language model I wrote and pretrained from scratch in PyTorch. It predicts Shakespeare better than every GPT-2 model.

[![CI](https://github.com/rayanemy/generative-transformers/actions/workflows/ci.yml/badge.svg)](https://github.com/rayanemy/generative-transformers/actions/workflows/ci.yml)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

On Shakespeare it never saw, the model needs 1.44 bits per character (lower is better). GPT-2 Medium, the best GPT-2 model on this text, needs 1.55 with 10 times more parameters.

<img alt="Bits per character on held-out Shakespeare: this model 1.44 after specialization and 1.50 after pretraining, GPT-2 Medium 1.55, GPT-2 Large 1.63, GPT-2 XL 1.71, GPT-2 1.81, and the first version's models between 2.40 and 2.70" src="docs/results.png" width="680">

## Dataset credits

The model learned from three public sources. Many thanks to the people who made them available.

| Source | What it is | Used for |
|---|---|---|
| [TinyShakespeare](https://github.com/karpathy/char-rnn) (Andrej Karpathy) | 40,000 lines from Shakespeare's plays | training, except the last 10%, kept to test the model |
| [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) (Hugging Face, ODC-By 1.0) | web pages chosen for their educational value | 812M tokens of modern English |
| [Project Gutenberg](https://www.gutenberg.org/) | public domain books | 174 books from Shakespeare's time, 27M tokens |

The last 10% of TinyShakespeare runs from the middle of *The Taming of the Shrew* to the end of *The Tempest*. Its first half picks the best checkpoint, and its second half tests the model. I removed both plays from the books, and dropped anything that shares 13 words in a row with this held-out text.

The books are listed in [`data/early_modern_sources.csv`](data/early_modern_sources.csv): Shakespeare's other plays and poems, the King James Bible, plays by Marlowe, Jonson, Fletcher, Middleton and others, and the books Shakespeare drew on, such as Holinshed's *Chronicles*. None of the data is stored here. A script downloads it (see [Quick Start](#quick-start)).

## How It Works

<img alt="Web pages, old books and TinyShakespeare's training plays go through cleaning, then the tokenizer, then pretraining of a 34M-parameter model on 642M tokens, then specialization on Early Modern English" src="docs/pipeline.png">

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

<img alt="Validation loss while training: the model passes GPT-2 after 66M tokens, GPT-2 XL after 105M, GPT-2 Large after 210M and GPT-2 Medium after 315M, ends pretraining at 1.44 and specialization at 1.37" src="docs/training.png" width="680">

- Pretraining alone is enough to beat every GPT-2 model (1.50 on the test text). Shakespeare's other plays and the old books matter more here than size.
- Specialization brings the model down to 1.44.
- GPT-2 Large (774M) and XL (1.5B) do worse than GPT-2 Medium (355M) on this text.
- GPT-2 learned from modern web pages, so on modern text it would win easily.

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

<img alt="Attention of the first head in layers 1, 4 and 8 for the prompt ROMEO: But soft, what light through yonder window breaks?" src="docs/attention_heatmap.png">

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
python baseline_hf.py --split test     # downloads the four GPT-2 models, about 11 GB
python scripts/benchmark.py
python scripts/charts.py
python scripts/attention_heatmap.py
```

The [Makefile](Makefile) has a shortcut for each step. The first version's three models still train with `python train.py --config configs/small.yaml` (or medium, large), also in [Colab](https://colab.research.google.com/github/rayanemy/generative-transformers/blob/main/notebooks/train_colab.ipynb).

## Where the Project Comes From

My first version trained three small models on TinyShakespeare and compared them with GPT-2 using perplexity. Its numbers looked good: 6.03 for my smallest model, 50.68 for GPT-2. But perplexity depends on the tokenizer. A model that guesses one character at a time has far fewer options than one guessing whole words, so the two numbers couldn't be compared. GPT-2 had also only been scored on the first 1,024 tokens of the text.

Once I scored every model in bits per character, on the same text and in the same way, GPT-2 was clearly ahead: 1.81 against 2.40 for my best model. And the best of my three was the middle one, not the smallest, as I had concluded.

So I rebuilt the project to beat GPT-2 for real. I modernized the architecture, wrote a much faster tokenizer, cleaned 840M tokens of training data, and added a second training stage on English from Shakespeare's time.

## Project Structure

```text
generative-transformers/
|-- model/                        # transformer, attention and KV cache, RoPE, RMSNorm, SwiGLU
|-- data/
|   |-- download.py
|   |-- prepare.py                # cleaning, overlap check, tokenizer, token files
|   |-- early_modern_sources.csv  # the 174 books
|   `-- tokenizer.py              # character, BPE and byte-level BPE
|-- configs/
|-- scripts/                      # benchmark and charts
|-- results/                      # every score and learning curve
|-- notebooks/
|-- tests/
|-- train.py
|-- evaluate.py
|-- generate.py
`-- baseline_hf.py                # GPT-2, scored the same way
```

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
