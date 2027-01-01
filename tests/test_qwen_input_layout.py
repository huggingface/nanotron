from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from nanotron.config import ParallelismArgs
from nanotron.models.qwen import Qwen2Config, Qwen2Model
from nanotron.parallel.pipeline_parallel.block import PipelineBlock


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_qwen_input_views(tmp_path):
    initialize = not dist.is_initialized()
    if initialize:
        dist.init_process_group("nccl", init_method=(tmp_path / "init").as_uri(), rank=0, world_size=1)
    try:
        if dist.get_world_size() != 1:
            pytest.skip("Single-rank reference")
        group = dist.group.WORLD
        ctx = SimpleNamespace(tp_pg=group, pp_pg=group, dp_pg=group, cp_pg=group, world_pg=group)
        config = Qwen2Config(
            hidden_size=128,
            intermediate_size=256,
            num_attention_heads=2,
            num_key_value_heads=2,
            num_hidden_layers=1,
            vocab_size=64,
            max_position_embeddings=32,
        )
        model = Qwen2Model(config=config, parallel_context=ctx, parallel_config=ParallelismArgs(dp=1, pp=1, tp=1))
        for block in model.modules():
            if isinstance(block, PipelineBlock):
                block.build_and_set_rank(0)
        model.cuda().half().eval()
        with torch.no_grad():
            for param in model.parameters():
                if param.ndim > 1:
                    param.normal_(0, 0.02)
                else:
                    param.fill_(1)
            tokens = torch.arange(12, device="cuda").view(2, 6)[:, :-1]
            positions = torch.arange(5, device="cuda", dtype=torch.int32).expand(2, -1)
            expected = model(tokens.contiguous(), positions.contiguous())
            torch.testing.assert_close(model(tokens, positions.contiguous()), expected)
            torch.testing.assert_close(model(tokens.contiguous(), positions), expected)
            torch.testing.assert_close(model(tokens, positions), expected)
    finally:
        if initialize:
            dist.destroy_process_group()
