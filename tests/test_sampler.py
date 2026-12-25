import socket

import pytest
import torch
import torch.distributed as torch_dist
from nanotron.generation.sampler import TopKSampler, TopPSampler


@pytest.fixture(scope="module")
def single_rank_pg():
    # The samplers only need a process group for their collectives, a single CPU rank is enough here.
    if torch_dist.is_initialized():
        yield torch_dist.group.WORLD
        return
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    torch_dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
    yield torch_dist.group.WORLD
    torch_dist.destroy_process_group()


def test_top_k_larger_than_vocab_samples_from_full_vocab(single_rank_pg):
    torch.manual_seed(0)
    logits = torch.randn(3, 10)

    # default k=50 is larger than the 10 logits
    tokens = TopKSampler(pg=single_rank_pg)(sharded_logits=logits)
    assert tokens.shape == (3, 1)
    assert ((tokens >= 0) & (tokens < 10)).all()

    # with a very low temperature it picks the argmax
    tokens = TopKSampler(pg=single_rank_pg, k=50, temperature=1e-4)(sharded_logits=logits)
    assert torch.equal(tokens.squeeze(-1), logits.argmax(dim=-1))


@pytest.mark.parametrize("p", [0.0, 1e-9])
def test_top_p_keeps_the_most_likely_token(single_rank_pg, p):
    torch.manual_seed(0)
    logits = torch.randn(3, 10)

    tokens = TopPSampler(pg=single_rank_pg, p=p)(sharded_logits=logits)
    assert torch.equal(tokens.squeeze(-1), logits.argmax(dim=-1))
