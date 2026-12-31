import pytest
import torch

from nanotron.models.starcoder2 import StarcoderRotaryEmbedding


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("offset", [0, 5, 4097])
@pytest.mark.parametrize("conversion", ["inputs", "module", "roundtrip"])
def test_rotary_cache_precision(dtype, offset, conversion):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("Requires BF16 support")
    rotary = StarcoderRotaryEmbedding(head_dim=32, base=10000).cuda()
    warmup = torch.randn(2, 8, 2, 32, device="cuda")
    rotary(warmup, warmup)
    if conversion != "inputs":
        rotary.to(dtype=dtype)
    if conversion == "roundtrip":
        rotary.float()
    query = torch.randn(2, 3, 2, 32, device="cuda", dtype=dtype, requires_grad=True)
    key = torch.randn(2, 3, 1, 32, device="cuda", dtype=dtype, requires_grad=True)
    reference = StarcoderRotaryEmbedding(head_dim=32, base=10000).cuda()
    expected = reference(query, key, offset)
    actual = rotary(query, key, offset)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    cache = rotary.cos_cached
    torch.testing.assert_close(rotary(query, key, offset), expected, rtol=0, atol=0)
    assert rotary.cos_cached is cache

    def gradients(outputs):
        return torch.autograd.grad(sum(t.float().sum() for t in outputs), (query, key))

    torch.testing.assert_close(gradients(actual), gradients(expected), rtol=0, atol=0)
