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


@pytest.mark.parametrize("bias,async_comm", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("conversion", ["cuda", "half", "both", "round_trip"])
def test_mqa_conversion(tp_group, bias, async_comm, conversion):
    mode = TensorParallelLinearMode.REDUCE_SCATTER if async_comm else TensorParallelLinearMode.ALL_REDUCE
    layer = MQAColumnLinears(
        16, 16, 8, tp_group, mode, bias=bias, device="cuda" if conversion == "half" else "cpu",
        async_communication=async_comm,
    )
    if conversion == "cuda":
        layer.cuda()
    elif conversion == "half":
        layer.half()
    elif conversion == "both":
        layer.cuda().half()
    else:
        layer.cuda().half().float().cpu().cuda()
    assert layer.q.weight.is_sharded
    dtype = layer.q.weight.dtype
    ref = torch.nn.Linear(16, 24, bias=bias, device="cuda", dtype=dtype)
    with torch.no_grad():
        for name, param in ref.named_parameters():
            param.copy_(torch.cat((layer.q[name], layer.kv[name])))

    optimizer = torch.optim.SGD([*layer.parameters(), *ref.parameters()], lr=0.05)
    generator = torch.Generator(device="cuda").manual_seed(793)
    for step in range(2):
        optimizer.zero_grad(set_to_none=step == 0)
        x = torch.randn(4, 2, 16, device="cuda", dtype=dtype, generator=generator, requires_grad=True)
        x_ref = x.detach().requires_grad_()
        out = torch.cat(layer(x), dim=-1)
        expected = ref(x_ref)
        torch.testing.assert_close(out, expected)
        upstream = torch.randn(out.shape, device="cuda", dtype=dtype, generator=generator)
        out.backward(upstream)
        expected.backward(upstream)
        torch.testing.assert_close(x.grad, x_ref.grad)
        for name, param in ref.named_parameters():
            torch.testing.assert_close(torch.cat((layer.q[name].grad, layer.kv[name].grad)), param.grad)
        optimizer.step()
        for name, param in ref.named_parameters():
            torch.testing.assert_close(getattr(layer, "_qkv_" + name), param)


def test_convert_with_accumulated_gradients(tp_group):
    layer = MQAColumnLinears(16, 16, 8, tp_group, TensorParallelLinearMode.ALL_REDUCE, device="cuda")
    x = torch.ones(4, 2, 16, device="cuda")
    torch.cat(layer(x), dim=-1).sum().backward()
    layer.half()
    torch.cat(layer(x.half()), dim=-1).sum().backward()
    for param in layer.parameters():
        torch.testing.assert_close(param.grad, torch.full_like(param, 16))
