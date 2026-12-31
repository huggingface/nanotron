from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from nanotron.generation.sampler import BasicSampler, TopPSampler


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("sampler_cls", [BasicSampler, TopPSampler])
def test_sample_last_token_strided_logits(tmp_path, sampler_cls):
    initialize = not dist.is_initialized()
    if initialize:
        dist.init_process_group("nccl", init_method=(tmp_path / "init").as_uri(), world_size=1, rank=0)
    try:
        if dist.get_world_size() != 1:
            pytest.skip("Single-rank reference")
        sampler = sampler_cls(pg=dist.group.WORLD)
        logits = torch.zeros(2, 3, 8, device="cuda")
        logits[0, -1, 1] = 2
        logits[1, -1, 5] = 2
        last = logits[:, -1, :]
        assert not last.is_contiguous()
        with patch.object(torch, "multinomial", wraps=torch.multinomial) as draw:
            sampler(last)
            actual = draw.call_args.args[0].clone()
            sampler(last.contiguous())
            expected = draw.call_args.args[0]
        torch.testing.assert_close(actual, expected)
    finally:
        if initialize:
            dist.destroy_process_group()
