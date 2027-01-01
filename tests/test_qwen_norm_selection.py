from types import SimpleNamespace
from unittest.mock import patch

import pytest

from nanotron.models import qwen


@pytest.mark.parametrize("fused", [True, False])
def test_qwen_decoder_norm_selection(fused):
    config = qwen.Qwen2Config(
        hidden_size=128,
        intermediate_size=256,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_hidden_layers=1,
        vocab_size=64,
        max_position_embeddings=32,
        _fused_rms_norm=fused,
    )
    with patch.object(qwen, "Qwen2Attention"), patch.object(qwen, "Qwen2MLP"):
        layer = qwen.Qwen2DecoderLayer(config, SimpleNamespace(recompute_layer=False), None, None, 0)
    expected = qwen.TritonRMSNorm if fused else qwen.RMSNorm
    assert isinstance(layer.input_layernorm, expected)
    assert isinstance(layer.post_attention_layernorm, expected)
    assert layer.input_layernorm.weight is not layer.post_attention_layernorm.weight
    assert layer.input_layernorm.eps == layer.post_attention_layernorm.eps == config.rms_norm_eps
