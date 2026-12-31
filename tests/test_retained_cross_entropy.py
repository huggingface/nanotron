import pytest
import torch
import torch.distributed as dist
from torch.nn import functional as F

from nanotron.parallel.tensor_parallel.functional import sharded_cross_entropy


@pytest.fixture(scope="module")
def single_rank(tmp_path_factory):
    initialize = not dist.is_initialized()
    if initialize:
        path = tmp_path_factory.mktemp("retained_ce") / "init"
        dist.init_process_group("gloo", init_method=path.as_uri(), rank=0, world_size=1)
    try:
        if dist.get_world_size() != 1:
            pytest.skip("Single-rank reference")
        yield dist.group.WORLD
    finally:
        if initialize:
            dist.destroy_process_group()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("label_dtype", [torch.int32, torch.int64])
def test_sharded_loss_repeated_gradients(single_rank, dtype, label_dtype):
    logits = torch.linspace(-2, 2, 128).view(2, 4, 16).to(dtype).requires_grad_()
    before = logits.detach().clone()
    labels = torch.arange(0, 16, 2, dtype=label_dtype).reshape(2, 4)
    actual = sharded_cross_entropy(logits, labels, single_rank, dtype=torch.float32)
    reference = F.cross_entropy(logits.float().flatten(0, 1), labels.long().flatten(), reduction="none").view_as(labels)

    torch.testing.assert_close(actual, reference)

    # Different objectives can reuse the same token losses.
    for i, weights in enumerate((labels.lt(8).float(), labels.ge(8).float(), torch.linspace(-1, 1, 8).view_as(actual))):
        grad = torch.autograd.grad(actual, logits, weights, retain_graph=i < 2)[0]
        ref_grad = torch.autograd.grad(reference, logits, weights, retain_graph=i < 2)[0]
        torch.testing.assert_close(grad, ref_grad)
    torch.testing.assert_close(logits, before, atol=0, rtol=0)
