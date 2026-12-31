import pytest
import torch
import torch.distributed as dist

from nanotron.config import ParallelismArgs
from nanotron.generation.generate_store import Store, attach_store
from nanotron.models.base import init_on_device_and_dtype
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
@pytest.mark.parametrize("mode", ["train", "eval", "cache"])
def test_attention_without_rotary_embeddings(tp_group, attention, mode):
    config = Starcoder2Config(
        hidden_size=128,
        intermediate_size=256,
        num_attention_heads=4,
        grouped_query=attention is CausalSelfGQA,
        num_kv_heads=2,
        num_hidden_layers=1,
        vocab_size=64,
        max_position_embeddings=32,
        use_rotary_embeddings=False,
        attn_pdrop=0.0,
    )
    with init_on_device_and_dtype(device=torch.device("cuda"), dtype=torch.float16):
        layer = attention(config, ParallelismArgs(dp=1, pp=1, tp=1), tp_group, layer_idx=0)
    generator = torch.Generator(device="cuda").manual_seed(41)
    with torch.no_grad():
        for param in layer.parameters():
            param.normal_(0, 0.05, generator=generator)
    x = torch.randn(8, 2, 128, device="cuda", dtype=torch.float16, generator=generator)
    mask = torch.ones(2, 8, device="cuda", dtype=torch.bool)
    if mode == "train":
        output = layer(x.requires_grad_(), mask)["hidden_states"]
        output.float().square().sum().backward()
        assert torch.isfinite(x.grad).all() and x.grad.abs().max() > 0
        for param in layer.parameters():
            assert param.grad is not None and torch.isfinite(param.grad).all()
        return

    layer.eval()
    with torch.inference_mode():
        if mode == "cache":
            with attach_store(layer, Store()):
                prefill = layer(x[:-1], mask[:, :-1])["hidden_states"]
                decoded = layer(x[-1:], mask[:, -1:])["hidden_states"]
            expected = layer(x, mask)["hidden_states"]
            torch.testing.assert_close(torch.cat((prefill, decoded)), expected, atol=0.002, rtol=0.002)
        else:
            output = layer(x, mask)["hidden_states"]
            assert output.shape == x.shape and torch.isfinite(output).all()
