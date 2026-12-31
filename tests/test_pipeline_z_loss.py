import pytest
import torch
import torch.distributed as dist
from torch import nn

from nanotron.parallel.pipeline_parallel.engine import (
    AllForwardAllBackwardPipelineEngine,
    OneForwardOneBackwardPipelineEngine,
)


class ToyLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, value, log_z):
        loss = value * self.scale
        result = {"loss": loss}
        if log_z:
            result["z_loss"] = loss.detach() / 4
        return result


@pytest.fixture(scope="module")
def group(tmp_path_factory):
    initialize = not dist.is_initialized()
    if initialize:
        path = tmp_path_factory.mktemp("z_log") / "init"
        dist.init_process_group("gloo", init_method=path.as_uri(), rank=0, world_size=1)
    try:
        if dist.get_world_size() != 1:
            pytest.skip("Single-stage reference")
        yield dist.group.WORLD
    finally:
        if initialize:
            dist.destroy_process_group()


@pytest.mark.parametrize("engine", [AllForwardAllBackwardPipelineEngine, OneForwardOneBackwardPipelineEngine])
@pytest.mark.parametrize("count", [1, 2, 4])
@pytest.mark.parametrize("log_z", [False, True])
def test_pipeline_loss_scaling(group, engine, count, log_z):
    model = ToyLoss()
    values = torch.arange(1, 9, dtype=torch.float32)
    batches = [{"value": chunk.mean(), "log_z": log_z} for chunk in values.chunk(count)]
    outputs = engine().train_batch_iter(model, group, batches, count, grad_accumulator=None)
    torch.testing.assert_close(sum(out["loss"] for out in outputs), values.mean())
    torch.testing.assert_close(model.scale.grad, values.mean())
    if log_z:
        torch.testing.assert_close(sum(out["z_loss"] for out in outputs), values.mean() / 4)
    else:
        assert all("z_loss" not in out for out in outputs)
