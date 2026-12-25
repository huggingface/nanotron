import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch.distributed as dist
from datasets import Dataset
from nanotron.data.dataloader import get_train_dataloader
from nanotron.utils import find_free_port


@pytest.fixture
def single_rank_parallel_context():
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(find_free_port())
    dist.init_process_group(backend="gloo", rank=0, world_size=1)
    group = dist.group.WORLD
    yield SimpleNamespace(dp_pg=group, pp_pg=group, tp_pg=group, cp_pg=group, context_parallel_size=1)
    dist.destroy_process_group()


@pytest.mark.parametrize("use_position_ids", [False, True])
def test_get_train_dataloader_first_batch(single_rank_parallel_context, use_position_ids: bool):
    sequence_length = 8
    micro_batch_size = 2
    train_dataset = Dataset.from_dict({"input_ids": [list(range(i, i + sequence_length + 1)) for i in range(6)]})

    dataloader = get_train_dataloader(
        train_dataset=train_dataset,
        sequence_length=sequence_length,
        parallel_context=single_rank_parallel_context,
        input_pp_rank=0,
        output_pp_rank=0,
        micro_batch_size=micro_batch_size,
        consumed_train_samples=0,
        dataloader_num_workers=0,
        seed_worker=42,
        dataloader_pin_memory=False,
        use_position_ids=use_position_ids,
    )
    batch = next(iter(dataloader))

    input_key = "position_ids" if use_position_ids else "input_mask"
    assert set(batch.keys()) == {"input_ids", input_key, "label_ids", "label_mask"}
    for value in batch.values():
        assert value.shape == (micro_batch_size, sequence_length)
    np.testing.assert_array_equal(batch["label_ids"][:, :-1], batch["input_ids"][:, 1:])
