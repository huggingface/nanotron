from types import SimpleNamespace

import numpy as np
import pytest
import torch.distributed as dist

from nanotron.config import NanosetDatasetsArgs
from nanotron.data.tokenized_bytes import get_tb_datasets


@pytest.fixture
def world(tmp_path):
    initialize = not dist.is_initialized()
    if initialize:
        dist.init_process_group("gloo", init_method=(tmp_path / "init").as_uri(), rank=0, world_size=1)
    try:
        yield SimpleNamespace(world_pg=dist.group.WORLD)
    finally:
        if initialize:
            dist.destroy_process_group()


@pytest.mark.parametrize(
    "weights, offset, counts",
    [
        (None, 0, [4, 12]),
        ([1, 1], 0, [8, 8]),
        ([1, 1], 3, [8, 8]),
        (None, 9, [4, 12]),
        ([0, 1], 0, [0, 16]),
    ],
)
def test_tb_blend(tmp_path, world, weights, offset, counts):
    folders = []
    for size in (4, 12):
        folder = tmp_path / str(size)
        folder.mkdir()
        np.arange(1, 1 + size * 9, dtype=np.uint16).tofile(folder / "00000.ds")
        folders.append(str(folder))

    config = NanosetDatasetsArgs(
        dataset_folder=folders, dataset_weights=weights, token_size_in_bytes=2, return_positions=False
    )
    dataset, _ = get_tb_datasets(
        config=config,
        sequence_length=8,
        global_batch_size=4,
        train_steps=4,
        current_iteration=0,
        parallel_context=world,
        last_stages_consumed_tokens_per_dataset_folder={folders[0]: offset * 8},
    )
    assert dataset.dataset_num_samples.tolist() == counts
    seen = [offset, 0]
    for i, folder_idx in enumerate(dataset.dataset_index):
        expected = seen[folder_idx] % (4, 12)[folder_idx]
        assert dataset[i]["input_ids"].tolist() == list(range(1 + expected * 9, 10 + expected * 9))
        seen[folder_idx] += 1
    with pytest.raises(IndexError):
        dataset[len(dataset)]


def test_tb_no_complete_samples(tmp_path, world):
    np.arange(3, dtype=np.uint16).tofile(tmp_path / "00000.ds")
    config = NanosetDatasetsArgs(dataset_folder=str(tmp_path), token_size_in_bytes=2, return_positions=False)
    with pytest.raises(ValueError, match="No complete samples") as exc:
        get_tb_datasets(
            config=config,
            sequence_length=8,
            global_batch_size=4,
            train_steps=4,
            current_iteration=0,
            parallel_context=world,
            last_stages_consumed_tokens_per_dataset_folder={},
        )
    assert str(tmp_path) in str(exc.value)
