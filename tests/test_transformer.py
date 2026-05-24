import torch
import torch.nn.functional as F

from model.config import TransformerConfig
from model.transformer import DecoderTransformer

# This file contains the following tests: 
# 1. The forward pass produces logits of the correct shape and a non-None loss when targets are provided.
# 2. The loss computed by the model matches a manual cross-entropy calculation, ignoring the pad token.
# 3. The count_parameters method returns the expected number of parameters based on the model configuration.
# 4. Two models initialized with the same random seed produce the same outputs for the same input, ensuring determinism.

def make_config() -> TransformerConfig:
    return TransformerConfig(
        vocab_size=31,
        d_model=16,
        n_heads=4,
        n_layers=2,
        d_ff=64,
        seq_len=8,
        dropout=0.0,
        bias=False,
        pad_token_id=30,
    )


def test_transformer_forward_shape_and_loss():
    config = make_config()
    model = DecoderTransformer(config)
    x = torch.randint(0, 30, (2, 8))
    targets = torch.randint(0, 30, (2, 8))

    logits, loss = model(x, targets=targets)

    assert logits.shape == (2, 8, 31)
    assert loss is not None


def test_transformer_loss_matches_manual_cross_entropy():
    config = make_config()
    model = DecoderTransformer(config)
    x = torch.randint(0, 30, (2, 8))
    targets = torch.randint(0, 30, (2, 8))
    targets[0, -1] = config.pad_token_id

    logits, loss = model(x, targets=targets)
    manual_loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        ignore_index=config.pad_token_id,
    )

    assert torch.allclose(loss, manual_loss)


def test_count_parameters_matches_manual_calculation():
    config = make_config()
    model = DecoderTransformer(config)

    embedding_params = (config.vocab_size * config.d_model) + (config.seq_len * config.d_model)
    attention_params = 4 * config.d_model * config.d_model
    feedforward_params = 2 * config.d_model * config.d_ff
    layer_norm_params_per_block = 4 * config.d_model
    final_layer_norm_params = 2 * config.d_model

    expected = embedding_params
    expected += config.n_layers * (
        attention_params + feedforward_params + layer_norm_params_per_block
    )
    expected += final_layer_norm_params

    assert model.count_parameters() == expected


def test_model_is_deterministic_with_fixed_seed():
    config = make_config()
    torch.manual_seed(123)
    model_a = DecoderTransformer(config)
    torch.manual_seed(123)
    model_b = DecoderTransformer(config)
    x = torch.randint(0, 30, (2, 8))

    logits_a, _ = model_a(x)
    logits_b, _ = model_b(x)

    assert torch.allclose(logits_a, logits_b)

