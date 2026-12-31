import pytest
import torch

from nanotron.models import llama, qwen, starcoder2


@pytest.mark.parametrize("model", [llama, qwen, starcoder2])
@pytest.mark.parametrize("mask", [[False, False], [True, False], [True, True], [0.25, 0.0]])
def test_masked_mean_loss_and_gradient(model, mask):
    losses = torch.tensor([[2.0, 4.0]], requires_grad=True)
    weights = torch.tensor([mask])
    loss = model.masked_mean(losses, weights, torch.float32)
    loss.backward()

    normalized = weights.float() / (sum(mask) or 1)
    torch.testing.assert_close(loss, (losses.detach() * normalized).sum())
    torch.testing.assert_close(losses.grad, normalized)
