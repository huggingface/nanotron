import pytest
import torch
from helpers.utils import available_gpus, init_distributed
from nanotron import distributed as dist
from nanotron.optim import NamedOptimizer, OptimizerFromGradientAccumulator, ZeroDistributedOptimizer
from nanotron.optim.gradient_accumulator import FP32GradBucketManager, FP32GradientAccumulator, get_fp32_accum_hook
from nanotron.parallel.parameters import NanotronParameter
from torch.nn.parallel import DistributedDataParallel


@pytest.mark.skipif(available_gpus() < 2, reason="requires two GPUs")
def test_zero_ddp_fp32_accumulation():
    init_distributed(tp=1, dp=2, pp=1)(_check_zero_ddp)()


def _check_zero_ddp(parallel_context):
    group = parallel_context.dp_pg
    rank = dist.get_rank(group)
    for width in (4, 5):
        layer = torch.nn.Linear(width, 1, bias=False, device="cuda", dtype=torch.bfloat16)
        layer.weight = NanotronParameter(torch.ones_like(layer.weight))
        model = DistributedDataParallel(layer, process_group=group)
        params = list(layer.named_parameters())
        optimizer = ZeroDistributedOptimizer(
            dp_pg=group,
            named_params_or_groups=params,
            optimizer_builder=lambda groups: OptimizerFromGradientAccumulator(
                gradient_accumulator_builder=lambda local: FP32GradientAccumulator(
                    named_parameters=local, grad_buckets_named_params=params
                ),
                named_params_or_groups=groups,
                optimizer_builder=lambda local_groups: NamedOptimizer(
                    named_params_or_groups=local_groups,
                    optimizer_builder=lambda p: torch.optim.SGD(p, lr=0.125),
                ),
            ),
        )
        accumulator = optimizer.optimizer.gradient_accumulator
        accumulator.assign_param_offsets(optimizer.param_name_to_dp_rank_offsets, rank)
        model.register_comm_hook(
            state=FP32GradBucketManager(
                dp_cp_pg=group, accumulator=accumulator, param_id_to_name={id(layer.weight): "weight"}
            ),
            hook=get_fp32_accum_hook(reduce_scatter=True),
        )
        optimizer.zero_grad()
        x = torch.arange(width, dtype=torch.bfloat16, device="cuda").view(1, -1)
        with model.no_sync(), accumulator.no_sync():
            accumulator.backward(model(x + rank).sum())
        accumulator.backward(model(x + rank + 1).sum())
        accumulator.fp32_grads_allreduce_handle.wait()
        torch.testing.assert_close(accumulator.get_grad_buffer("weight").view(-1), (2 * x + 2).float().view(-1))
        optimizer.step()
        # Mean across both ranks of (x + rank) + (x + rank + 1).
        torch.testing.assert_close(layer.weight, 1 - 0.125 * (2 * x + 2), rtol=0, atol=0)
