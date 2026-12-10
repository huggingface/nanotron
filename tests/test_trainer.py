from dataclasses import replace

import pytest
from helpers.qwen_helper import TINY_QWEN_CONFIG, get_qwen_training_config
from helpers.utils import init_distributed, rerun_if_address_is_in_use

from nanotron.config import ModelArgs, RandomInit
from nanotron.trainer import DistributedTrainer


def _check_trainer_config(parallel_context, from_file, config_path):
    model_config = replace(TINY_QWEN_CONFIG, num_hidden_layers=1)
    config = get_qwen_training_config(ModelArgs(model_config=model_config, init_method=RandomInit(std=0.02)))
    config.parallelism.tp = config.parallelism.expert_parallel_size = 1
    if from_file:
        config.save_as_yaml(config_path)
        trainer = DistributedTrainer(str(config_path))
        assert trainer.config.as_dict() == config.as_dict()
    else:
        trainer = DistributedTrainer(config)
        assert trainer.config is config
    parallel_context.destroy()


@pytest.mark.parametrize("from_file", [False, True], ids=["config", "yaml"])
@rerun_if_address_is_in_use()
def test_trainer_config(from_file, tmp_path):
    init_distributed(tp=1, dp=1, pp=1)(_check_trainer_config)(
        from_file=from_file, config_path=tmp_path / "config.yaml"
    )
