import pytest
import torch

from nanotron.models.llama import RotaryEmbedding


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("positions", [[[4], [1]], [[1], [4]], [[17], [2]], [[-1, 0], [0, 1]], None])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_rotary_cache_range(positions, dtype):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("Requires BF16 support")
    ids = None if positions is None else torch.tensor(positions, device="cuda", dtype=torch.int32)
    length = 5 if ids is None else ids.size(1)
    x = torch.randn(2, length, 2, 8, device="cuda", dtype=dtype)
    rotary = RotaryEmbedding(dim=8, end=4)
    rotary.init_rotary_embeddings()
    expected = RotaryEmbedding(dim=8, end=32)(x, ids)
    actual = rotary(x, ids)
    if ids is None:
        torch.testing.assert_close(actual, expected)
    else:
        # Left padding has position -1 and is removed before attention.
        torch.testing.assert_close(actual[ids >= 0], expected[ids >= 0])
    cache = rotary.freqs_cis
    torch.testing.assert_close(rotary(x, ids), actual)
    assert rotary.freqs_cis is cache
