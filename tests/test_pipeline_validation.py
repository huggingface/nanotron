from unittest.mock import patch

import pytest
import torch
from torch import nn

from nanotron.parallel.pipeline_parallel.engine import (
    AllForwardAllBackwardPipelineEngine,
    OneForwardOneBackwardPipelineEngine,
)
from nanotron.parallel.pipeline_parallel.state import PipelineTrainBatchState


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(()))

    def forward(self, x, as_dict):
        assert torch.is_inference_mode_enabled()
        loss = x.mean() * self.scale
        return {"loss": loss, "metric": x.max()} if as_dict else loss


@pytest.mark.parametrize("engine_cls", [AllForwardAllBackwardPipelineEngine, OneForwardOneBackwardPipelineEngine])
@pytest.mark.parametrize("as_dict", [True, False])
@pytest.mark.parametrize("count", [1, 4])
def test_pipeline_validation(engine_cls, as_dict, count):
    model = Model()
    engine = engine_cls()
    values = torch.arange(8, dtype=torch.float32)
    batch = [{"x": x, "as_dict": as_dict} for x in values.chunk(count)]
    state = PipelineTrainBatchState()
    pending = len(state.microbatches_activations_requiring_backward)
    with patch("nanotron.parallel.pipeline_parallel.engine.log_rank"):
        for _ in range(2):
            outputs = engine.validate_batch_iter(model, batch, count)
            assert len(outputs) == count
            torch.testing.assert_close(sum(out["loss"] for out in outputs), values.mean())
            assert all(not out["loss"].requires_grad for out in outputs)
            if as_dict:
                torch.testing.assert_close(outputs[-1]["metric"], values.max())
            assert len(state.microbatches_activations_requiring_backward) == pending
    assert model.scale.grad is None
