from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from nanotron.parallel.pipeline_parallel.p2p import P2P, BatchTensorSendRecvState


def _views(rank, dtype):
    x = torch.arange(48, dtype=dtype).view(8, 6) + 100 * rank
    return [x[:2], x[2:5], x[-1:], x, x.t()]


def _exchange(rank, init_method, dtype):
    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        peer = 1 - rank
        batch = BatchTensorSendRecvState(P2P(dist.group.WORLD, torch.device("cpu")))
        for tensor in _views(rank, dtype):
            batch.add_send(tensor, to_rank=peer)
            batch.add_recv(from_rank=peer)
        received = batch.flush()
        expected = _views(peer, dtype)
        assert len(received) == len(expected)
        for actual, reference in zip(received, expected):
            torch.testing.assert_close(actual, reference, check_stride=True)
            assert actual.untyped_storage().nbytes() == reference.numel() * reference.element_size()
        assert batch.flush() == []

        # One-way sends use a different flush path. Reject unsupported slices
        # before queueing any metadata so the same batch can be reused.
        if rank == 0:
            with pytest.raises(AssertionError, match="Expect storage_size"):
                batch.add_send(torch.ones(4, 4)[:, ::2], to_rank=peer)
            assert not batch.first_metadata_p2p_ops
            batch.add_send(_views(rank, dtype)[1], to_rank=peer)
            assert batch.flush() == []
        else:
            batch.add_recv(from_rank=peer)
            (actual,) = batch.flush()
            torch.testing.assert_close(actual, _views(peer, dtype)[1], check_stride=True)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Requires Gloo")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16, torch.int64])
def test_batched_p2p_slices(tmp_path, dtype):
    mp.spawn(_exchange, args=((tmp_path / "init").as_uri(), dtype), nprocs=2, join=True)
