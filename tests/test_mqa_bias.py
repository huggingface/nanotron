import pytest
import torch
import torch.distributed as dist

from nanotron.models.starcoder2 import MQAColumnLinears
from nanotron.parallel.tensor_parallel.enum import TensorParallelLinearMode


@pytest.fixture(scope="module")
def tp_group(tmp_path_factory):
    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA")
    initialize = not dist.is_initialized()
    if initialize:
        path = tmp_path_factory.mktemp("mqa_conversion") / "init"
        dist.init_process_group("nccl", init_method=path.as_uri(), rank=0, world_size=1)
    try:
        if dist.get_world_size() != 1:
            pytest.skip("Single-rank projection test")
        yield dist.group.WORLD
    finally:
        if initialize:
            dist.destroy_process_group()


@pytest.mark.parametrize("bias", [False, True])
def test_async_mqa_bias(tp_group, bias):
    layer = MQAColumnLinears(
        16, 16, 8, tp_group, TensorParallelLinearMode.REDUCE_SCATTER,
        bias=bias, device="cuda", dtype=torch.float16, async_communication=True,
    )
    ref = torch.nn.Linear(16, 24, bias=bias, device="cuda", dtype=torch.float16)
    with torch.no_grad():
        for name, param in ref.named_parameters():
            param.copy_(torch.cat((layer.q[name], layer.kv[name])))

    x = torch.randn(4, 2, 16, device="cuda", dtype=torch.float16, requires_grad=True)
    x_ref = x.detach().requires_grad_()
    out = torch.cat(layer(x), dim=-1)
    expected = ref(x_ref)
    torch.testing.assert_close(out, expected)
    upstream = torch.randn_like(out)
    out.backward(upstream)
    expected.backward(upstream)
    torch.testing.assert_close(x.grad, x_ref.grad)
    for name, param in ref.named_parameters():
        torch.testing.assert_close(torch.cat((layer.q[name].grad, layer.kv[name].grad)), param.grad)
