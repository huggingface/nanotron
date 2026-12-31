import pytest
import torch
import torch.distributed as dist
from torch.nn import functional as F

from nanotron.models import llama, qwen


@pytest.fixture(scope="module")
def tp_group(tmp_path_factory):
    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA")
    initialize = not dist.is_initialized()
    if initialize:
        path = tmp_path_factory.mktemp("zero_z_loss") / "init"
        dist.init_process_group("nccl", init_method=path.as_uri(), world_size=1, rank=0)
    try:
        if dist.get_world_size() != 1:
            pytest.skip("Single-rank reference")
        yield dist.group.WORLD
    finally:
        if initialize:
            dist.destroy_process_group()


@pytest.mark.parametrize("model", [llama, qwen])
@pytest.mark.parametrize("size", [1, 2, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_zero_z_loss(tp_group, model, size, dtype):
    # The first dimension of the per-token loss is sequence for Llama and batch for Qwen.
    batch, length = (2, size) if model is llama else (size, 3)
    labels = torch.arange(batch * length, device="cuda").view(batch, length) % 8
    mask = torch.ones_like(labels, dtype=torch.bool)
    mask[0, -1] = False
    logits = torch.arange(batch * length * 8, device="cuda", dtype=dtype).view(batch, length, 8)
    logits = (logits / 8).requires_grad_()
    inputs = logits.transpose(0, 1).contiguous() if model is llama else logits.flatten(0, 1)
    result = model.LossWithZLoss(tp_group, 0.0)(inputs, labels, mask)
    expected = F.cross_entropy(logits.float()[mask], labels[mask])
    torch.testing.assert_close(result["loss"], expected)
    torch.testing.assert_close(result["z_loss"], expected.new_zeros(()))
    assert not result["z_loss"].requires_grad
    actual_grad = torch.autograd.grad(result["loss"], logits)[0]
    torch.testing.assert_close(actual_grad, torch.autograd.grad(expected, logits)[0])


@pytest.mark.parametrize("model", [llama, qwen])
def test_positive_z_loss(tp_group, model):
    # Zero logits give a known log partition function without a maximum shift.
    logits = torch.zeros(2, 3, 8, device="cuda", requires_grad=True)
    labels = torch.zeros(2, 3, dtype=torch.long, device="cuda")
    inputs = logits.transpose(0, 1).contiguous() if model is llama else logits.flatten(0, 1)
    result = model.LossWithZLoss(tp_group, 0.01)(inputs, labels, labels == 0)
    penalty = 0.01 * logits.logsumexp(-1).square().mean()
    expected = F.cross_entropy(logits.flatten(0, 1), labels.flatten()) + penalty
    torch.testing.assert_close(result["z_loss"], penalty)
    torch.testing.assert_close(result["loss"], expected)
    torch.testing.assert_close(torch.autograd.grad(result["loss"], logits), torch.autograd.grad(expected, logits))
