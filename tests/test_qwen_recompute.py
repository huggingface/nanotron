import pytest
import torch
from torch import nn

from nanotron.models.qwen import Qwen2DecoderLayer


class SmallDecoder(Qwen2DecoderLayer):
    def __init__(self):
        nn.Module.__init__(self)
        self.proj = nn.Linear(8, 8)

    def _core_forward(self, hidden_states, position_ids, cu_seqlens):
        return self.proj(hidden_states).relu(), position_ids, cu_seqlens


@pytest.mark.parametrize("frozen", [True, False])
def test_decoder_recompute_gradients(frozen):
    layer = SmallDecoder()
    inputs = torch.randn(6, 8)
    positions = torch.arange(3).repeat(2, 1)
    offsets = torch.tensor([0, 3, 6], dtype=torch.int32)

    def run(recompute):
        layer.recompute_layer = recompute
        layer.zero_grad(set_to_none=True)
        x = inputs.detach().requires_grad_(not frozen)
        out = layer(x, positions, offsets)
        assert out["hidden_states"].requires_grad
        out["hidden_states"].sum().backward()
        assert all(param.grad is not None for param in layer.parameters())
        return out["hidden_states"].detach(), x.grad, [param.grad.clone() for param in layer.parameters()]

    torch.testing.assert_close(run(False), run(True))
