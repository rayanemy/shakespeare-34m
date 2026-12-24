import torch

from model.attention import MultiHeadAttention
from model.config import TransformerConfig
from model.norm import RMSNorm
from model.rope import RotaryEmbedding
from model.transformer import DecoderTransformer


def modern_config(**overrides) -> TransformerConfig:
    values = dict(
        vocab_size=40,
        d_model=32,
        n_heads=4,
        n_layers=2,
        d_ff=64,
        seq_len=16,
        dropout=0.0,
        norm="rmsnorm",
        positions="rope",
        ffn="swiglu",
    )
    return TransformerConfig(**{**values, **overrides})


def test_fused_attention_matches_the_reference_equations():
    torch.manual_seed(0)
    reference = MultiHeadAttention(modern_config(fused_attention=False)).eval()
    fused = MultiHeadAttention(modern_config(fused_attention=True)).eval()
    fused.load_state_dict(reference.state_dict())
    x = torch.randn(2, 10, 32)

    assert torch.allclose(fused(x), reference(x), atol=1e-5)


def test_kv_cache_gives_the_same_logits_as_a_full_pass():
    torch.manual_seed(0)
    model = DecoderTransformer(modern_config()).eval()
    tokens = torch.randint(0, 40, (1, 12))
    full_logits, _ = model(tokens)

    caches = model.new_caches()
    prompt_logits, _ = model(tokens[:, :5], caches=caches)
    step_logits = [model(tokens[:, i : i + 1], caches=caches)[0] for i in range(5, 12)]
    cached_logits = torch.cat([prompt_logits] + step_logits, dim=1)

    assert torch.allclose(cached_logits, full_logits, atol=1e-5)


def test_rope_attention_scores_depend_only_on_the_distance():
    rope = RotaryEmbedding(head_dim=8, max_seq_len=32)
    q, k = torch.randn(1, 1, 1, 8), torch.randn(1, 1, 1, 8)

    def score(query_position: int, key_position: int) -> torch.Tensor:
        return (rope(q, query_position) * rope(k, key_position)).sum()

    assert torch.allclose(score(5, 2), score(20, 17), atol=1e-5)
    assert not torch.allclose(score(5, 2), score(5, 4), atol=1e-3)


def test_rmsnorm_rescales_to_unit_root_mean_square():
    x = torch.randn(3, 7, 16) * 5

    output = RMSNorm(16)(x)

    assert torch.allclose(output.pow(2).mean(dim=-1), torch.ones(3, 7), atol=1e-4)


def test_the_original_architecture_is_still_the_default():
    old_checkpoint_config = {"vocab_size": 40, "d_model": 32, "n_heads": 4, "n_layers": 1, "d_ff": 64, "seq_len": 16}

    model = DecoderTransformer(TransformerConfig.from_dict(old_checkpoint_config))
    names = set(model.state_dict())

    assert {"embedding.pos_emb.weight", "blocks.0.ff.net.0.weight", "blocks.0.ln1.bias"} <= names
