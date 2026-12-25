from pathlib import Path

import pytest
import yaml
from nanotron.config import ModelArgs, RandomInit, SpectralMupInit, get_config_from_dict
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


EXAMPLES_DIR = Path(__file__).parent.parent / "examples"


@pytest.mark.parametrize(
    "example",
    [
        "config_nanoset.yaml",
        "config_qwen.yaml",
        "config_qwen_with_moe.yaml",
        "config_resume_training.yaml",
        "config_tiny_llama.yaml",
        "config_tiny_llama_with_s3_upload.yaml",
        "contributor-guide/debug_config_tiny_llama.yaml",
        "custom-dataloader/config_custom_dl.yaml",
    ],
)
def test_example_config_loads(example):
    with open(EXAMPLES_DIR / example) as f:
        config_dict = yaml.safe_load(f)
    # Nanoset stages read the tokenizer and vocab size from the *.metadata files of the
    # dataset folders, which don't exist here, so take them from the config itself.
    for stage in config_dict.get("data_stages") or []:
        dataset = stage["data"]["dataset"]
        if dataset is not None and "dataset_folder" in dataset:
            dataset.setdefault("vocab_size", config_dict["model"]["model_config"]["vocab_size"])
            dataset.setdefault("tokenizer_name", config_dict["tokenizer"]["tokenizer_name_or_path"])

    get_config_from_dict(config_dict)
