import pytest
import torch
import torch.distributed as dist

from nanotron.parallel.tensor_parallel.functional import sharded_cross_entropy


@pytest.fixture(scope="module")
def single_rank(tmp_path_factory):
    initialize = not dist.is_initialized()
    if initialize:
        path = tmp_path_factory.mktemp("ce") / "init"
        dist.init_process_group("gloo", init_method=path.as_uri(), rank=0, world_size=1)
    try:
        yield dist.group.WORLD
    finally:
        if initialize:
            dist.destroy_process_group()


@pytest.mark.parametrize("transpose_logits,transpose_labels", [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize("z_loss_coef", [0.0, 0.001])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_strided_cross_entropy(single_rank, transpose_logits, transpose_labels, z_loss_coef, dtype):
    x = torch.arange(48, dtype=torch.float32).reshape(3, 2, 8).transpose(0, 1) / 8
    y = torch.tensor([[0, 4], [6, 2], [3, 7]], dtype=dtype).T
    weights = torch.arange(1, 7, dtype=torch.float32).reshape(2, 3)

    def evaluate(logits, labels):
        logits = logits.detach().requires_grad_()
        output = sharded_cross_entropy(logits, labels, group=single_rank, z_loss_coef=z_loss_coef)
        loss = output[0] if z_loss_coef else output
        grad = torch.autograd.grad((loss * weights).sum(), logits)[0]
        return output, grad

    expected = evaluate(x.contiguous(), y.contiguous())
    actual = evaluate(x if transpose_logits else x.contiguous(), y if transpose_labels else y.contiguous())
    torch.testing.assert_close(actual, expected)
