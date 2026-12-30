import random

import pytest
import torch

from nanotron.nn.llama3_ring_attention import prepare_batched_causal_ring


@pytest.mark.parametrize("world_size", [2, 3, 4])
@pytest.mark.parametrize("batch", [2, 3, 5])
def test_ring_rows_follow_document_boundaries(world_size, batch):
    rng = random.Random(476)
    width = 8
    length = world_size * width
    tokens = torch.arange(batch * length).reshape(batch, length)
    gathered = torch.cat([row_shards.flatten() for row_shards in tokens.split(width, dim=1)])
    for _ in range(10):
        positions = torch.zeros_like(tokens)
        for row in positions:
            for i in range(1, length):
                if rng.random() >= 0.25:
                    row[i] = row[i - 1] + 1
        for rank in range(world_size):
            q, k, max_q, max_k, indices = prepare_batched_causal_ring(positions, rank, world_size)
            keys = gathered[indices]
            left = rank * width
            queries = tokens[:, left : left + width].flatten()
            assert len(indices.unique()) == len(indices)
            assert q.dtype == k.dtype == torch.int32
            assert q[-1] == len(queries) and k[-1] == len(keys)
            assert q.numel() == k.numel()
            assert max_q == q.diff().max() and max_k == k.diff().max()
            # FlashAttention aligns causal masks to the bottom right of each document.
            for a, b, c, d in zip(q.tolist(), q.tolist()[1:], k.tolist(), k.tolist()[1:]):
                for i in range(a, b):
                    token = queries[i].item()
                    start = token - positions.flatten()[token].item()
                    expected = torch.arange(start, token + 1)
                    torch.testing.assert_close(keys[c : d - (b - i - 1)], expected)
