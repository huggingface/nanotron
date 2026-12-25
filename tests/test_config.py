from dataclasses import dataclass
from pathlib import Path

import pytest
import yaml
from nanotron.config import ModelArgs, RandomInit, SpectralMupInit, get_config_from_file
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


TINY_LLAMA_CONFIG = Path(__file__).parent.parent / "examples" / "config_tiny_llama.yaml"


@dataclass
class CustomModelConfig:
    hidden_size: int = 16
    num_attention_heads: int = 4
    num_key_value_heads: int = 4
    vocab_size: int = 256
    is_custom_config: bool = True


def test_get_config_from_file_with_builtin_model_config_class():
    config = get_config_from_file(TINY_LLAMA_CONFIG, model_config_class=LlamaConfig)

    assert isinstance(config.model.model_config, LlamaConfig)
    assert config.model.model_config.num_key_value_heads == 2


def test_get_config_from_file_with_custom_model_config_class(tmp_path):
    with open(TINY_LLAMA_CONFIG) as f:
        config_dict = yaml.safe_load(f)
    config_dict["model"]["model_config"] = {"hidden_size": 32, "is_custom_config": True}
    config_path = tmp_path / "config.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config_dict, f)

    config = get_config_from_file(config_path, model_config_class=CustomModelConfig)

    assert isinstance(config.model.model_config, CustomModelConfig)
    assert config.model.model_config.hidden_size == 32
