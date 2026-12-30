from unittest.mock import Mock

import pytest

from nanotron.config.models_config import Qwen2Config
from nanotron.models.qwen import Qwen2Attention


@pytest.mark.parametrize("backend", ["sdpa", "flex_attention", "ring", "ring_flash_triton", None])
def test_reject_silent_flash_fallback(backend):
    with pytest.raises(ValueError, match="Unsupported Qwen2 attention backend"):
        Qwen2Config(_attn_implementation=backend)


def test_reject_unpacked_qkv():
    with pytest.raises(ValueError, match="_use_qkv_packed=True"):
        Qwen2Config(_use_qkv_packed=False)


def test_reject_ignored_flex_mask():
    with pytest.raises(ValueError, match="flex_attention_mask"):
        Qwen2Config(flex_attention_mask="document")


def test_reject_local_attention_for_sharded_context():
    tp, cp = Mock(), Mock()
    tp.size.return_value = 1
    cp.size.return_value = 2
    with pytest.raises(ValueError, match="context_parallel_size"):
        Qwen2Attention(Qwen2Config(), None, tp, cp, layer_idx=0)


def test_supported_packed_configs():
    assert Qwen2Config()._attn_implementation == "flash_attention_2"
    config = Qwen2Config(_attn_implementation="llama3_ring_attention", ring_attn_heads_k_stride=1)
    assert config._use_qkv_packed
