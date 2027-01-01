import pytest
import torch
from torch import nn

from nanotron.models.llama import LlamaDecoderLayer


class SmallDecoder(LlamaDecoderLayer):
    def __init__(self):
        nn.Module.__init__(self)
        self.proj = nn.Linear(8, 8)

    def _core_forward(self, hidden_states, sequence_mask):
        return self.proj(hidden_states).relu(), sequence_mask


@pytest.mark.parametrize("frozen", [True, False])
def test_decoder_recompute_gradients(frozen):
    layer = SmallDecoder()
    inputs = torch.randn(6, 8)
    mask = torch.ones(2, 3, dtype=torch.bool)

    def run(recompute):
        layer.recompute_layer = recompute
        layer.zero_grad(set_to_none=True)
        x = inputs.detach().requires_grad_(not frozen)
        out = layer(x, mask)
        assert out["hidden_states"].requires_grad
        out["hidden_states"].sum().backward()
        assert all(param.grad is not None for param in layer.parameters())
        return out["hidden_states"].detach(), x.grad, [param.grad.clone() for param in layer.parameters()]

    torch.testing.assert_close(run(False), run(True))
