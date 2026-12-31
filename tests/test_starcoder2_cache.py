import pytest
import torch
import torch.distributed as dist

from nanotron.config import ParallelismArgs
from nanotron.generation.generate_store import Store, attach_store
from nanotron.models.starcoder2 import CausalSelfGQA, CausalSelfMQA, Starcoder2Config


@pytest.fixture(scope="module")
def tp_group(tmp_path_factory):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Requires CUDA FlashAttention 2")
    initialize = not dist.is_initialized()
    if initialize:
        path = tmp_path_factory.mktemp("starcoder_cache") / "init"
        dist.init_process_group("nccl", init_method=path.as_uri(), rank=0, world_size=1)
    try:
        if dist.get_world_size() != 1:
            pytest.skip("Single-rank cache test")
        yield dist.group.WORLD
    finally:
        if initialize:
            dist.destroy_process_group()


@pytest.mark.parametrize("attention", [CausalSelfMQA, CausalSelfGQA])
@pytest.mark.parametrize("window,global_layers", [(None, []), (3, []), (3, [0])])
@pytest.mark.parametrize("prefix,padding", [(1, 0), (6, 0), (6, 2)])
@torch.inference_mode()
def test_cached_starcoder_attention(tp_group, attention, window, global_layers, prefix, padding):
    config = Starcoder2Config(
        hidden_size=128,
        intermediate_size=256,
        num_attention_heads=4,
        grouped_query=attention is CausalSelfGQA,
        num_kv_heads=2,
        num_hidden_layers=1,
        vocab_size=64,
        max_position_embeddings=32,
        sliding_window_size=window,
        global_attn_layers=global_layers,
        attn_pdrop=0.0,
    )
    layer = attention(config, ParallelismArgs(dp=1, pp=1, tp=1), tp_group, layer_idx=0).cuda().half().eval()
    generator = torch.Generator(device="cuda").manual_seed(17)
    for param in layer.parameters():
        param.normal_(0, 0.05, generator=generator)
    x = torch.randn(10, 2, 128, device="cuda", dtype=torch.float16, generator=generator)
    mask = torch.ones(2, 10, device="cuda", dtype=torch.bool)
    mask[0, :padding] = False

    # Compare each row with an independent, unpadded causal forward.
    expected = []
    for row, start in enumerate((padding, 0)):
        values = x[start:, row : row + 1].contiguous()
        expected.append(layer(values, mask[row : row + 1, start:])["hidden_states"])

    with attach_store(layer, Store()):
        outputs = [layer(x[:prefix], mask[:, :prefix])["hidden_states"]]
        for i in range(prefix, len(x)):
            outputs.append(layer(x[i : i + 1], mask[:, i : i + 1])["hidden_states"])
    actual = torch.cat(outputs)
    for row, start in enumerate((padding, 0)):
        torch.testing.assert_close(actual[start:, row : row + 1], expected[row], atol=0.002, rtol=0.002)
