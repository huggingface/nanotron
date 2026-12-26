from datetime import timedelta
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data import DataLoader

from nanotron.parallel.pipeline_parallel.tensor_pointer import TensorPointer
from nanotron.tp_loader import TPDataLoader


class Samples:
    def __init__(self, fail_at=None):
        self.reads = 0
        self.fail_at = fail_at

    def __len__(self):
        return 5

    def __getitem__(self, index):
        if index == self.fail_at:
            raise ValueError("bad sample")
        self.reads += 1
        return index


def collate(indices):
    tokens = np.arange(6)[None, :] + np.array(indices)[:, None]
    return {"input_ids": tokens[:, ::2], "mask": tokens[:, ::2] > 1, "labels": TensorPointer(1)}


def run_rank(rank, url):
    dist.init_process_group("gloo", init_method=url, rank=rank, world_size=2, timeout=timedelta(seconds=40))
    try:
        samples = Samples()
        expected = list(DataLoader(Samples(), batch_size=2, collate_fn=collate))
        options = {"batch_size": 2, "collate_fn": collate, "batch_bytes": 128}
        state = torch.get_rng_state()
        loader = TPDataLoader(samples, tp_group=dist.group.WORLD, **options)
        for _ in range(2):
            batches = list(loader)
            assert len(batches) == len(expected)
            for batch, reference in zip(batches, expected):
                for key in reference:
                    np.testing.assert_equal(batch[key], reference[key])
        assert samples.reads == (10 if rank == 0 else 0)
        assert torch.equal(state, torch.get_rng_state())
        partial = iter(loader)
        next(partial)
        partial.close()
        resumed = TPDataLoader(samples, tp_group=dist.group.WORLD, sampler=[2, 3, 4], **options)
        np.testing.assert_equal(list(resumed)[0]["input_ids"], expected[1]["input_ids"])
        assert list(TPDataLoader([], tp_group=dist.group.WORLD, **options)) == []
        for index in (0, 2):
            with pytest.raises(RuntimeError, match="bad sample"):
                list(TPDataLoader(Samples(index), tp_group=dist.group.WORLD, **options))
        with patch("nanotron.tp_loader.tempfile.NamedTemporaryFile", side_effect=OSError("no space")):
            with pytest.raises(RuntimeError, match="no space"):
                next(iter(loader))
        with pytest.raises(RuntimeError, match="capacity"):
            next(iter(TPDataLoader(samples, tp_group=dist.group.WORLD, batch_bytes=1, collate_fn=collate)))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_tp_loader(tmp_path):
    mp.spawn(run_rank, args=((tmp_path / "store").as_uri(),), nprocs=2)
