import re

import pytest
from nanotron.config import LRSchedulerArgs, ModelArgs, RandomInit, SpectralMupInit
from nanotron.config.config import MetricsLoggingArgs
from nanotron.config.models_config import LlamaConfig, MoEConfig, Qwen2Config, Starcoder2Config


@pytest.mark.parametrize(
    ("model_config", "expected_type"),
    [
        ({"is_llama_config": True}, LlamaConfig),
        ({"is_qwen2_config": True}, Qwen2Config),
        ({"is_starcoder2_config": True}, Starcoder2Config),
    ],
)
def test_model_args_restores_serialized_model_config(model_config, expected_type):
    model_args = ModelArgs(model_config=model_config, init_method=RandomInit(std=0.02))

    assert isinstance(model_args.model_config, expected_type)
    assert model_args.model_config._is_using_mup is False


def test_model_args_restores_nested_moe_config():
    model_args = ModelArgs(
        model_config={"is_qwen2_config": True, "moe_config": {"num_experts": 4, "top_k": 2}},
        init_method=RandomInit(std=0.02),
    )

    assert isinstance(model_args.model_config.moe_config, MoEConfig)
    assert model_args.model_config.moe_config.num_experts == 4


def test_model_args_sets_mup_on_restored_config():
    model_args = ModelArgs(
        model_config={"is_llama_config": True},
        init_method=SpectralMupInit(use_mup=True),
    )

    assert isinstance(model_args.model_config, LlamaConfig)
    assert model_args.model_config.is_using_mup is True


def test_lr_scheduler_args_defaults_warmup_style_to_linear():
    assert LRSchedulerArgs(learning_rate=3e-4).lr_warmup_style == "linear"


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"log_level": 2}, "log_level should be either 0 (basic) or 1 (full) and not 2"),
        ({"log_detail_interval": 0}, "log_detail_interval should be a positive integer and not 0"),
    ],
)
def test_metrics_logging_args_rejects_invalid_values(kwargs, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        MetricsLoggingArgs(**kwargs)
