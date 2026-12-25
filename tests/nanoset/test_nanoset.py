import numpy as np
import pytest
from nanotron.data import nanoset as nanoset_module
from nanotron.data.nanoset import Nanoset


@pytest.fixture(autouse=True)
def no_log_rank(monkeypatch):
    # print_nanoset_info logs through log_rank, which needs a process group
    monkeypatch.setattr(nanoset_module, "log_rank", lambda *args, **kwargs: None)


def write_ds_file(path, n_samples, sequence_length):
    tokens = np.arange(1, 1 + n_samples * (sequence_length + 1), dtype=np.uint16)
    tokens.tofile(path)


def test_nanoset_relative_dataset_folder(tmp_path, monkeypatch):
    sequence_length = 8
    (tmp_path / "data").mkdir()
    write_ds_file(tmp_path / "data" / "00000_tokens.ds", n_samples=16, sequence_length=sequence_length)
    monkeypatch.chdir(tmp_path)

    nanoset = Nanoset(
        dataset_folders=["data"],
        sequence_length=sequence_length,
        token_size=2,
        train_split_num_samples=16,
        eos_token_id=0,
    )

    assert nanoset.dataset_lengths == [16]
    assert len(nanoset[0]["input_ids"]) == sequence_length + 1
