from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from nanotron.optim.clip_grads import clip_grad_norm
from nanotron.parallel.parameters import NanotronParameter


@pytest.fixture(scope="module")
def group(tmp_path_factory):
    initialize = not dist.is_initialized()
    if initialize:
        path = tmp_path_factory.mktemp("clip") / "init"
        dist.init_process_group("gloo", init_method=path.as_uri(), rank=0, world_size=1)
    try:
        if dist.get_world_size() != 1:
            pytest.skip("Single rank reference")
        yield dist.group.WORLD
    finally:
        if initialize:
            dist.destroy_process_group()


@pytest.mark.parametrize("norm_type", [1.0, 2.0, torch.inf])
@pytest.mark.parametrize("mode", ["mixed", "unused", "accumulator"])
def test_clip_missing_grads(group, norm_type, mode):
    active = NanotronParameter(torch.ones(2))
    unused = NanotronParameter(torch.ones(2))
    params = [("active", active), ("unused", unused)]
    accumulator = None
    if mode == "accumulator":
        buffers = {"active": torch.tensor([3.0, 4.0]), "unused": torch.zeros(2)}
        accumulator = SimpleNamespace(get_grad_buffer=buffers.__getitem__)
    elif mode == "mixed":
        (active * torch.tensor([3.0, 4.0])).sum().backward()

    norm = clip_grad_norm(group, iter(params), 1.0, accumulator, norm_type)
    assert unused.grad is None
    if mode == "unused":
        assert active.grad is None and norm.item() == 0
    else:
        ref = torch.nn.Parameter(torch.ones(2))
        ref.grad = torch.tensor([3.0, 4.0])
        expected_norm = torch.nn.utils.clip_grad_norm_([ref], 1.0, norm_type)
        torch.testing.assert_close(norm, expected_norm)
        torch.testing.assert_close(buffers["active"] if accumulator else active.grad, ref.grad)
