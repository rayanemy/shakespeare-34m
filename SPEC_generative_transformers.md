# Generative Transformer Models — Project Specification

> **Goal**: A from-scratch PyTorch implementation of decoder-only transformer architectures for text generation, demonstrating deep understanding of attention mechanisms, custom data structures, and disciplined experiment tracking. This repo proves you can build the thing, not just call it.

---

## 1. Resume Claims to Substantiate

| Resume claim | Where it must be proven |
|---|---|
| "Implemented transformer architectures from scratch" | `model/` — no `nn.Transformer`, no HuggingFace, hand-written layers |
| "custom data structures for tokenization/batching" | `data/tokenizer.py`, `data/batcher.py` — your own classes |
| "multi-head attention" | `model/attention.py` — from matrix math, not a library call |
| "training loops" | `train.py` — manual loop, not HuggingFace Trainer |
| "Monitored runs (loss, perplexity) with TensorBoard" | TensorBoard logging code + committed screenshots |
| "hyperparameter tuning across architectures" | Multiple configs, comparison table in README |
| "GPU training via Colab" | `notebooks/train_colab.ipynb` with Colab badge |

### What this project is NOT

This is not a wrapper around HuggingFace or `torch.nn.Transformer`. Every core component — embedding, positional encoding, multi-head attention, feed-forward block, layer norm, decoder stack — is written by hand using only `torch.nn.Module`, `torch.nn.Linear`, `torch.nn.Parameter`, and basic tensor operations. That's the whole point: proving you understand the internals.

---

## 2. Repository Structure

```
generative-transformers/
├── README.md
├── LICENSE                            # MIT
├── .gitignore
├── requirements.txt
├── Makefile
│
├── data/
│   ├── __init__.py
│   ├── tokenizer.py                   # Custom BPE or character-level tokenizer
│   ├── batcher.py                     # Batching data structure with padding/masking
│   ├── dataset.py                     # PyTorch Dataset for text corpus
│   └── download.sh                    # Fetch training corpus
│
├── model/
│   ├── __init__.py
│   ├── attention.py                   # Scaled dot-product + multi-head attention
│   ├── feedforward.py                 # Position-wise feed-forward network
│   ├── embedding.py                   # Token + positional embeddings
│   ├── transformer_block.py           # Single decoder block (attn + ff + norm + residual)
│   ├── transformer.py                 # Full decoder-only transformer (stacked blocks + head)
│   └── config.py                      # Model config dataclass
│
├── train.py                           # Training loop with TensorBoard + checkpointing
├── generate.py                        # Text generation with sampling strategies
├── evaluate.py                        # Perplexity evaluation on held-out set
├── baseline_hf.py                     # HuggingFace GPT-2 baseline for perplexity comparison
│
├── configs/
│   ├── small.yaml                     # ~5M params  (4 layers, 4 heads, d=256)
│   ├── medium.yaml                    # ~20M params (6 layers, 6 heads, d=384)
│   └── large.yaml                     # ~50M params (8 layers, 8 heads, d=512)
│
├── notebooks/
│   ├── train_colab.ipynb              # One-click Colab training notebook
│   └── attention_visualization.ipynb  # Visualize attention weights on sample text
│
├── tests/
│   ├── test_tokenizer.py
│   ├── test_attention.py
│   ├── test_transformer.py
│   └── test_generation.py
│
├── runs/                              # TensorBoard logs (gitignored, screenshots committed)
│
└── docs/
    ├── architecture.png               # Model architecture diagram
    ├── tensorboard_loss.png            # Loss curves across configs
    ├── tensorboard_perplexity.png      # Perplexity curves across configs
    ├── attention_heatmap.png           # Attention weight visualization
    └── sample_generations.md          # Generated text samples per config
```

---

## 3. Dataset

Use a **single, clean, publicly available** text corpus. Good options:

| Corpus | Size | Why |
|---|---|---|
| **TinyShakespeare** | ~1MB | Classic for char-level transformers, fast iteration |
| **WikiText-2** | ~10MB | Standard LM benchmark, word-level, more realistic |
| **OpenWebText subset** | ~50MB | Closer to GPT training data, good for BPE |

**Recommendation**: Start with TinyShakespeare for the character-level model, then WikiText-2 for the BPE model. Having two datasets shows range.

### `data/download.sh`

```bash
#!/bin/bash
mkdir -p data/corpus

# TinyShakespeare
curl -o data/corpus/shakespeare.txt \
  https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt

# WikiText-2
curl -L -o data/corpus/wikitext2.zip \
  https://s3.amazonaws.com/research.metamind.io/wikitext/wikitext-2-v1.zip
unzip -o data/corpus/wikitext2.zip -d data/corpus/
```

---

## 4. Custom Data Structures (`data/`)

This section proves the "custom data structures for tokenization and batching" claim. Each class must be your own implementation, not a library wrapper.

### 4.1 Tokenizer (`data/tokenizer.py`)

Implement **two** tokenizers to show range:

**Character-level tokenizer** (simple, for Shakespeare):

```python
class CharTokenizer:
    """Character-level tokenizer with encode/decode, vocab building, and special tokens."""
    
    def __init__(self):
        self.char_to_idx: dict[str, int] = {}
        self.idx_to_char: dict[int, str] = {}
        self.vocab_size: int = 0
    
    def build_vocab(self, text: str) -> None:
        """Build vocabulary from corpus. Sorted for determinism."""
        ...
    
    def encode(self, text: str) -> list[int]:
        """Text → list of token IDs."""
        ...
    
    def decode(self, ids: list[int]) -> str:
        """List of token IDs → text."""
        ...
    
    def save(self, path: str) -> None: ...
    
    @classmethod
    def load(cls, path: str) -> "CharTokenizer": ...
```

**Byte-Pair Encoding tokenizer** (for WikiText — implement the BPE merge algorithm):

```python
class BPETokenizer:
    """Byte-Pair Encoding tokenizer built from scratch.
    
    Implements the BPE algorithm: iteratively merges the most frequent 
    adjacent token pair until target vocab size is reached.
    """
    
    def __init__(self, vocab_size: int = 5000):
        self.target_vocab_size = vocab_size
        self.merges: list[tuple[str, str]] = []  # ordered merge rules
        self.vocab: dict[str, int] = {}
    
    def train(self, text: str) -> None:
        """Learn BPE merges from corpus."""
        # 1. Initialize vocab with individual characters
        # 2. Count pair frequencies
        # 3. Merge most frequent pair
        # 4. Repeat until vocab_size reached
        ...
    
    def encode(self, text: str) -> list[int]:
        """Apply learned merges, then map to IDs."""
        ...
    
    def decode(self, ids: list[int]) -> str: ...
```

**Why this matters**: Writing BPE from scratch is a strong signal. It directly proves "data structures implementation" (a Basic Qualification in the JD) and shows algorithmic thinking. Most candidates just call `tiktoken` or `sentencepiece`.

### 4.2 Batcher (`data/batcher.py`)

A custom data structure that handles sequence chunking, padding, and causal mask generation:

```python
@dataclass
class Batch:
    """A single training batch with input tokens, targets, and attention mask.
    
    Attributes:
        input_ids:  (batch_size, seq_len) - input token IDs
        targets:    (batch_size, seq_len) - shifted targets for next-token prediction
        mask:       (seq_len, seq_len) - causal attention mask (upper triangular)
        lengths:    (batch_size,) - original sequence lengths before padding
    """
    input_ids: torch.Tensor
    targets: torch.Tensor
    mask: torch.Tensor
    lengths: torch.Tensor


class SequenceBatcher:
    """Chunks a token stream into fixed-length sequences and produces Batch objects.
    
    Handles:
    - Splitting a long token stream into (input, target) pairs with stride
    - Padding shorter sequences in the last batch
    - Generating causal masks
    - Shuffling between epochs
    """
    
    def __init__(self, tokens: list[int], seq_len: int, batch_size: int):
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.sequences = self._chunk(tokens)
    
    def _chunk(self, tokens: list[int]) -> list[tuple[list[int], list[int]]]:
        """Split token stream into (input, target) pairs.
        input = tokens[i : i+seq_len], target = tokens[i+1 : i+seq_len+1]"""
        ...
    
    @staticmethod
    def create_causal_mask(seq_len: int) -> torch.Tensor:
        """Upper-triangular boolean mask preventing attention to future tokens."""
        ...
    
    def __iter__(self) -> Iterator[Batch]:
        """Yield Batch objects, shuffled each epoch."""
        ...
    
    def __len__(self) -> int:
        """Number of batches per epoch."""
        ...
```

### 4.3 Dataset (`data/dataset.py`)

A thin `torch.utils.data.Dataset` wrapper that uses the tokenizer and batcher:

```python
class TextDataset(torch.utils.data.Dataset):
    def __init__(self, filepath: str, tokenizer, seq_len: int):
        raw_text = open(filepath).read()
        self.tokens = tokenizer.encode(raw_text)
        self.seq_len = seq_len
    
    def __len__(self):
        return (len(self.tokens) - 1) // self.seq_len
    
    def __getitem__(self, idx):
        start = idx * self.seq_len
        x = torch.tensor(self.tokens[start : start + self.seq_len], dtype=torch.long)
        y = torch.tensor(self.tokens[start + 1 : start + self.seq_len + 1], dtype=torch.long)
        return x, y
```

---

## 5. Model Architecture (`model/`)

Every module is a `torch.nn.Module` subclass. **No `torch.nn.Transformer`, no `torch.nn.MultiheadAttention`.**

### 5.1 Config (`model/config.py`)

```python
@dataclass
class TransformerConfig:
    vocab_size: int = 5000
    d_model: int = 256          # embedding dimension
    n_heads: int = 4            # number of attention heads
    n_layers: int = 4           # number of decoder blocks
    d_ff: int = 1024            # feed-forward hidden dim (typically 4 * d_model)
    seq_len: int = 256          # maximum sequence length
    dropout: float = 0.1
    bias: bool = False          # use bias in linear layers (GPT-2 style: False)
```

### 5.2 Attention (`model/attention.py`)

This is the centerpiece. Write it from the math.

```python
class ScaledDotProductAttention(nn.Module):
    """Computes attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V
    
    Implements the exact formula from Vaswani et al. (2017), Section 3.2.1.
    """
    
    def forward(self, q, k, v, mask=None):
        d_k = q.size(-1)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        weights = F.softmax(scores, dim=-1)
        weights = self.dropout(weights)
        return torch.matmul(weights, v), weights  # return weights for visualization


class MultiHeadAttention(nn.Module):
    """Multi-head attention from scratch.
    
    Splits d_model into n_heads parallel attention computations,
    each operating on d_k = d_model // n_heads dimensions.
    """
    
    def __init__(self, config: TransformerConfig):
        super().__init__()
        assert config.d_model % config.n_heads == 0
        self.n_heads = config.n_heads
        self.d_k = config.d_model // config.n_heads
        
        # Separate Q, K, V projections (not combined — clearer to read)
        self.W_q = nn.Linear(config.d_model, config.d_model, bias=config.bias)
        self.W_k = nn.Linear(config.d_model, config.d_model, bias=config.bias)
        self.W_v = nn.Linear(config.d_model, config.d_model, bias=config.bias)
        self.W_o = nn.Linear(config.d_model, config.d_model, bias=config.bias)
        self.attn = ScaledDotProductAttention()
    
    def forward(self, x, mask=None):
        B, T, C = x.shape
        
        # Project and reshape: (B, T, C) → (B, n_heads, T, d_k)
        q = self.W_q(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        k = self.W_k(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        v = self.W_v(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        
        # Apply attention
        out, attn_weights = self.attn(q, k, v, mask)
        
        # Concatenate heads: (B, n_heads, T, d_k) → (B, T, C)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.W_o(out)
```

**Important**: Include comments referencing the paper section/equation. This signals you understand the theory, not just the code.

### 5.3 Feed-Forward Network (`model/feedforward.py`)

```python
class FeedForward(nn.Module):
    """Position-wise feed-forward network: FFN(x) = GELU(xW1 + b1)W2 + b2
    
    Two variants implemented:
    - Standard (Vaswani): Linear → ReLU → Linear
    - GPT-2 style: Linear → GELU → Linear (default)
    """
    
    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.d_model, config.d_ff, bias=config.bias),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_ff, config.d_model, bias=config.bias),
            nn.Dropout(config.dropout),
        )
    
    def forward(self, x):
        return self.net(x)
```

### 5.4 Embeddings (`model/embedding.py`)

```python
class TransformerEmbedding(nn.Module):
    """Token embedding + learnable positional embedding.
    
    Uses learned positional embeddings (GPT-2 style) rather than
    sinusoidal (Vaswani). Both are valid; learned is simpler.
    """
    
    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_emb = nn.Embedding(config.seq_len, config.d_model)
        self.dropout = nn.Dropout(config.dropout)
    
    def forward(self, x):
        B, T = x.shape
        tok = self.token_emb(x)
        pos = self.pos_emb(torch.arange(T, device=x.device))
        return self.dropout(tok + pos)
```

### 5.5 Decoder Block (`model/transformer_block.py`)

```python
class DecoderBlock(nn.Module):
    """Single transformer decoder block: masked self-attention + feed-forward.
    
    Uses pre-norm architecture (LayerNorm before attention/FF, GPT-2 style)
    with residual connections.
    """
    
    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.d_model)
        self.attn = MultiHeadAttention(config)
        self.ln2 = nn.LayerNorm(config.d_model)
        self.ff = FeedForward(config)
    
    def forward(self, x, mask=None):
        x = x + self.attn(self.ln1(x), mask)     # residual + pre-norm
        x = x + self.ff(self.ln2(x))              # residual + pre-norm
        return x
```

### 5.6 Full Transformer (`model/transformer.py`)

```python
class DecoderTransformer(nn.Module):
    """Decoder-only transformer for autoregressive language modeling.
    
    Architecture: Embedding → N x DecoderBlock → LayerNorm → Linear head
    
    Follows GPT-2 conventions: pre-norm, learned positional embeddings,
    weight tying between token embedding and output head.
    """
    
    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.config = config
        self.embedding = TransformerEmbedding(config)
        self.blocks = nn.ModuleList([DecoderBlock(config) for _ in range(config.n_layers)])
        self.ln_f = nn.LayerNorm(config.d_model)
        self.head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        
        # Weight tying (Vaswani §3.4, Press & Wolf 2017)
        self.head.weight = self.embedding.token_emb.weight
        
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        """Xavier/Kaiming initialization."""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def forward(self, x, targets=None):
        B, T = x.shape
        mask = torch.tril(torch.ones(T, T, device=x.device)).unsqueeze(0).unsqueeze(0)
        
        x = self.embedding(x)
        for block in self.blocks:
            x = block(x, mask)
        x = self.ln_f(x)
        logits = self.head(x)
        
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        
        return logits, loss
    
    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
```

---

## 6. Training Loop (`train.py`)

A hand-written training loop — not HuggingFace Trainer, not PyTorch Lightning. This proves you understand the mechanics.

### Requirements

- Load config from YAML
- Initialize model, optimizer (AdamW), and LR scheduler (cosine annealing with warmup)
- Training loop with:
  - Forward pass, loss computation, backward pass, gradient clipping
  - TensorBoard logging every N steps
  - Validation loss + perplexity computation every epoch
  - Checkpoint saving (best model by val loss)
  - Early stopping based on val loss patience
- Device handling (CPU/CUDA/MPS auto-detect)
- Reproducibility: seed everything (`torch.manual_seed`, `torch.cuda.manual_seed_all`)
- Progress bar (`tqdm`)
- Structured logging (`logging` module, not print statements)

### TensorBoard metrics to log

```python
from torch.utils.tensorboard import SummaryWriter

writer = SummaryWriter(log_dir=f"runs/{config_name}")

# Per step (every 50 steps):
writer.add_scalar("train/loss", loss.item(), global_step)
writer.add_scalar("train/learning_rate", lr, global_step)
writer.add_scalar("train/grad_norm", grad_norm, global_step)

# Per epoch:
writer.add_scalar("val/loss", val_loss, epoch)
writer.add_scalar("val/perplexity", math.exp(val_loss), epoch)
writer.add_scalar("train/epoch_loss", avg_train_loss, epoch)
writer.add_scalar("train/epoch_perplexity", math.exp(avg_train_loss), epoch)

# Model info (once):
writer.add_scalar("model/parameters", model.count_parameters(), 0)
```

### Learning rate schedule

Implement cosine annealing with linear warmup — standard for transformer training:

```python
def get_lr(step, warmup_steps, max_steps, max_lr, min_lr):
    """Cosine annealing with linear warmup."""
    if step < warmup_steps:
        return max_lr * step / warmup_steps
    progress = (step - warmup_steps) / (max_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))
```

### Gradient clipping

```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

---

## 7. Text Generation (`generate.py`)

Implement multiple decoding strategies to show breadth:

```python
@torch.no_grad()
def generate(model, tokenizer, prompt, max_tokens=200, strategy="top_k", **kwargs):
    """Autoregressive text generation with configurable sampling strategy.
    
    Strategies:
    - greedy: argmax at each step
    - temperature: softmax with temperature scaling
    - top_k: sample from top-k tokens (default k=40)
    - top_p (nucleus): sample from smallest set with cumulative prob >= p
    """
    ...
```

Include a CLI interface:

```bash
python generate.py --model checkpoints/small_best.pt --prompt "To be or not to" \
    --strategy top_k --k 40 --temperature 0.8 --max_tokens 200
```

---

## 8. Hyperparameter Tuning Across Architectures

This is the "hyperparameter tuning across architectures" resume claim. You need to train **at least 3 configurations** and compare them.

### Config files (`configs/`)

```yaml
# configs/small.yaml
model:
  d_model: 256
  n_heads: 4
  n_layers: 4
  d_ff: 1024
  seq_len: 256
  dropout: 0.1

training:
  epochs: 30
  batch_size: 64
  max_lr: 3e-4
  min_lr: 3e-5
  warmup_steps: 200
  grad_clip: 1.0
  patience: 5

data:
  corpus: data/corpus/shakespeare.txt
  tokenizer: char    # or bpe
  seed: 42
```

```yaml
# configs/medium.yaml
model:
  d_model: 384
  n_heads: 6
  n_layers: 6
  d_ff: 1536
  seq_len: 256
  dropout: 0.15

training:
  epochs: 30
  batch_size: 32
  max_lr: 2e-4
  ...
```

```yaml
# configs/large.yaml
model:
  d_model: 512
  n_heads: 8
  n_layers: 8
  d_ff: 2048
  seq_len: 512
  dropout: 0.2

training:
  epochs: 30
  batch_size: 16
  max_lr: 1e-4
  ...
```

### Comparison table (in README)

| Config | Params | Train Loss | Val Loss | Val Perplexity | Time (Colab T4) |
|---|---|---|---|---|---|
| Small (4L/4H/256d) | ~5M | ... | ... | ... | ~X min |
| Medium (6L/6H/384d) | ~20M | ... | ... | ... | ~X min |
| Large (8L/8H/512d) | ~50M | ... | ... | ... | ~X min |

This table is what makes "hyperparameter tuning across architectures" tangible. A recruiter can see you didn't just train once.

### HuggingFace baseline comparison (`baseline_hf.py`)

This file substantiates "HuggingFace Transformers" in the Skills section. Load a pretrained GPT-2 (small, 124M params) via `transformers`, evaluate its perplexity on the same held-out test set, and add the row to the comparison table. The point is context — your from-scratch models are smaller and trained on less data, so GPT-2 should win on perplexity, but the comparison shows you understand how to use the library and how your models relate to production baselines.

```python
"""Evaluate pretrained GPT-2 perplexity on the same test set as from-scratch models."""
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch, math

def evaluate_hf_baseline(test_text: str, model_name: str = "gpt2") -> float:
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    model = GPT2LMHeadModel.from_pretrained(model_name)
    model.eval()
    
    encodings = tokenizer(test_text, return_tensors="pt", truncation=True, max_length=1024)
    with torch.no_grad():
        outputs = model(**encodings, labels=encodings["input_ids"])
    
    perplexity = math.exp(outputs.loss.item())
    print(f"{model_name}: perplexity = {perplexity:.2f} ({model.num_parameters()/1e6:.0f}M params)")
    return perplexity
```

Updated comparison table for README:

| Config | Params | Val Perplexity | Notes |
|---|---|---|---|
| Small (4L/4H/256d) | ~5M | ... | From scratch |
| Medium (6L/6H/384d) | ~20M | ... | From scratch |
| Large (8L/8H/512d) | ~50M | ... | From scratch |
| GPT-2 (HuggingFace) | 124M | ... | Pretrained baseline |

---

## 9. Colab Notebook (`notebooks/train_colab.ipynb`)

This proves "GPU training via Colab" on the resume. Add a Colab badge to the README.

### Structure

```
Cell 1: Badge + title
Cell 2: !git clone + !pip install -r requirements.txt
Cell 3: Verify GPU — torch.cuda.is_available(), print device name
Cell 4: Download data — !bash data/download.sh
Cell 5: Train small config — !python train.py --config configs/small.yaml
Cell 6: Show TensorBoard inline — %load_ext tensorboard / %tensorboard --logdir runs/
Cell 7: Generate sample text — !python generate.py --model checkpoints/small_best.pt ...
Cell 8: Train medium config (optional, longer)
Cell 9: Compare runs in TensorBoard
```

Badge for README:
```markdown
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USER/generative-transformers/blob/main/notebooks/train_colab.ipynb)
```

---

## 10. Attention Visualization (`notebooks/attention_visualization.ipynb`)

A bonus notebook that visually proves the attention mechanism works correctly. High visual impact in a GitHub repo.

### What to show

1. **Heatmap of attention weights** for a single head on a sample sentence — should show causal masking (upper triangle is zero) and meaningful token-to-token patterns
2. **Multi-head comparison** — 4 heads side by side, showing each head learns different patterns
3. **Layer-by-layer comparison** — how attention sharpens across depth

Use `matplotlib` or `seaborn` heatmaps. Commit one as `docs/attention_heatmap.png`.

Requires a small modification: save attention weights from `ScaledDotProductAttention.forward` (already returns `weights` in the spec above).

---

## 11. Tests (`tests/`)

### `test_tokenizer.py`
- `CharTokenizer`: encode→decode round-trip is identity
- `CharTokenizer`: vocab size equals unique characters in corpus
- `BPETokenizer`: train on small corpus, verify merge count equals `vocab_size - initial_chars`
- `BPETokenizer`: encode→decode round-trip is identity
- `BPETokenizer`: encoding produces fewer tokens than character-level (compression test)

### `test_attention.py`
- Output shape: `(B, T, d_model)` for input `(B, T, d_model)`
- Causal mask: output at position `t` is identical whether or not future tokens are present (verify by comparing outputs with different sequence lengths)
- Attention weights sum to 1 along the key dimension
- Attention weights are zero above the diagonal (causal masking)

### `test_transformer.py`
- Full model forward pass produces correct logit shape: `(B, T, vocab_size)`
- Loss is computed correctly when targets provided
- `count_parameters()` matches manual calculation for a given config
- Model is deterministic with fixed seed

### `test_generation.py`
- Greedy decoding on a trained model produces deterministic output
- Top-k: output tokens are always within the top-k logits
- Generated sequence length matches `max_tokens`
- Temperature=0 produces same output as greedy

---

## 12. README.md Structure

```markdown
# 🔤 Generative Transformer Models

> Decoder-only transformer language models implemented from scratch in PyTorch.
> No nn.Transformer, no HuggingFace — every layer hand-written.

[![Open In Colab](colab-badge)](link)

## Why from scratch?
[1-2 sentences: understanding internals, not just API calls]

## Architecture
[Diagram showing: Embedding → N × (LayerNorm → MHA → LayerNorm → FFN) → LayerNorm → Linear]

## Key Components
- **Custom BPE tokenizer**: Byte-pair encoding implemented from the merge algorithm
- **Multi-head attention**: Scaled dot-product attention from matrix operations
- **Cosine LR schedule**: Linear warmup + cosine annealing
- **Multiple decoding strategies**: Greedy, temperature, top-k, nucleus sampling

## Results

### Architecture Comparison
[Table: small/medium/large configs with params, val loss, perplexity + GPT-2 HuggingFace baseline row]

### Training Curves
![TensorBoard](docs/tensorboard_loss.png)

### Sample Generations
[2-3 cherry-picked examples from each model size]

### Attention Visualization
![Attention](docs/attention_heatmap.png)

## Quick Start
[pip install, download data, train, generate]

## Project Structure
[Tree with one-line descriptions]

## References
- Vaswani et al., "Attention Is All You Need" (2017)
- Radford et al., "Language Models are Unsupervised Multitask Learners" (GPT-2, 2019)
- Karpathy, "nanoGPT" (inspiration for minimal implementation)

## License
MIT
```

---

## 13. JD Keyword Checklist

| JD keyword | Where in this project |
|---|---|
| PyTorch | Entire implementation |
| Neural Networks | Transformer architecture |
| data structures implementation | BPE tokenizer, Batch dataclass, SequenceBatcher |
| basic algorithm development | BPE merge algorithm, attention computation, LR schedule |
| object-oriented design principles | Every module is an nn.Module subclass, clean inheritance, config dataclass |
| design patterns | Strategy pattern (decoding), factory (config → model), singleton-ish (tokenizer) |
| OOP | Module hierarchy, dataclass configs, clean interfaces |
| debugging | Structured logging, shape assertions, deterministic seeds |
| unit testing | pytest suite covering all core components |
| HuggingFace Transformers | `baseline_hf.py` — GPT-2 baseline perplexity comparison |

---

## 14. Implementation Priority Order

| Priority | What to build | Time estimate | What it proves |
|---|---|---|---|
| **P0** | `model/` — all modules, forward pass works | 3-4 hours | From-scratch transformer, multi-head attention, OOP |
| **P1** | `data/tokenizer.py` — CharTokenizer + BPETokenizer | 2-3 hours | Custom data structures, algorithm implementation |
| **P2** | `data/batcher.py` + `data/dataset.py` | 1-2 hours | Batching, masking, PyTorch Dataset |
| **P3** | `train.py` with TensorBoard | 2-3 hours | Training loop, experiment monitoring |
| **P4** | Train all 3 configs, collect metrics | 2-4 hours (GPU) | Hyperparameter tuning across architectures |
| **P5** | `generate.py` with sampling strategies | 1-2 hours | Generation, decoding algorithms |
| **P6** | `notebooks/train_colab.ipynb` | 1 hour | GPU training via Colab |
| **P7** | Tests + attention visualization notebook | 2-3 hours | Unit testing, interpretability |
| **P8** | README + docs/ screenshots | 1-2 hours | Documentation, presentation |

**Total estimate: 2-3 focused days.**

At P3 you have a trainable model with monitoring. P5 makes it demo-ready with text generation. Everything after adds polish.

---

## 15. Common Pitfalls to Avoid

1. **Don't use `torch.nn.Transformer` or `torch.nn.MultiheadAttention`** — the entire point is from-scratch. A reviewer who sees these imports will dismiss the project instantly.
2. **Don't skip weight initialization** — uninitialized transformers don't train well. Use `N(0, 0.02)`.
3. **Don't forget the causal mask** — without it, the model cheats by looking at future tokens. Validation loss will be suspiciously low.
4. **Don't train only one config** — the resume says "hyperparameter tuning across architectures." Train at least 3.
5. **Don't hardcode hyperparameters** — use YAML configs. Hardcoded values signal inexperience.
6. **Don't forget gradient clipping** — transformers are prone to gradient explosions early in training.
7. **Don't print, log** — use Python's `logging` module. `print()` in a training script looks amateur.
