import pytest
import torch
import torch.distributed as dist
from torch.nn import functional as F

from nanotron.parallel.tensor_parallel.enum import TensorParallelLinearMode
from nanotron.parallel.tensor_parallel.functional import row_linear


@pytest.fixture(scope="module")
def single_rank(tmp_path_factory):
    initialize = not dist.is_initialized()
    if initialize:
        path = tmp_path_factory.mktemp("row_linear") / "init"
        dist.init_process_group("gloo", init_method=path.as_uri(), rank=0, world_size=1)
    try:
        if dist.get_world_size() != 1:
            pytest.skip("Requires one tensor-parallel rank")
        yield dist.group.WORLD
    finally:
        if initialize:
            dist.destroy_process_group()


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("layout", ["contiguous", "transpose", "expand"])
def test_row_linear_backward_layout(single_rank, device, bias, layout):
    x = torch.randn(4, 2, 8, device=device, requires_grad=True)
    w = torch.randn(6, 8, device=device, requires_grad=True)
    b = torch.randn(6, device=device, requires_grad=True) if bias else None
    inputs = (x, w, b) if bias else (x, w)
    expected = F.linear(x, w, b)
    actual = row_linear(x, w, b, single_rank, TensorParallelLinearMode.REDUCE_SCATTER, async_communication=True)
    if layout == "transpose":
        upstream = torch.randn(2, 4, 6, device=device).transpose(0, 1)
    elif layout == "expand":
        upstream = torch.randn(1, 2, 6, device=device).expand_as(expected)
    else:
        upstream = torch.randn_like(expected)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, upstream),
        torch.autograd.grad(expected, inputs, upstream),
    )
