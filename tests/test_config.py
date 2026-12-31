from dataclasses import dataclass
from typing import List, Optional, Union

import dacite
import pytest
from dacite import from_dict
from dacite.exceptions import UnionMatchError
from nanotron.config import DataArgs, ModelArgs, RandomInit, SpectralMupInit
from nanotron.config.config import explain_union_match_error, get_config_from_dict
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


@dataclass
class _Nanoset:
    dataset_folder: Union[str, List[str]]
    dataset_weights: Optional[List[float]] = None

    def __post_init__(self):
        if self.dataset_weights is not None and len(self.dataset_weights) != len(self.dataset_folder):
            raise ValueError(
                f"Number of dataset weights ({len(self.dataset_weights)}) does not match"
                f" number of dataset folders ({len(self.dataset_folder)})"
            )


@dataclass
class _Pretrain:
    hf_dataset_or_datasets: Union[str, list, dict]
    hf_dataset_splits: Optional[Union[str, list]] = None


@dataclass
class _Data:
    dataset: Optional[Union[_Pretrain, _Nanoset]]
    seed: Optional[int] = 42


_STRICT = dacite.Config(cast=[], strict=True)


def _union_error(config_dict: dict) -> UnionMatchError:
    with pytest.raises(UnionMatchError) as excinfo:
        from_dict(data_class=_Data, data=config_dict, config=_STRICT)
    return excinfo.value


def test_union_match_error_names_the_unknown_key():
    """strict=True makes one stray key fail every member of the union, and dacite
    reports only that nothing matched. The keys have to be named for the message
    to be actionable (#371)."""
    config_dict = {"dataset": {"dataset_folder": ["a", "b"], "dataset_weight": [0.5, 0.5]}}
    message = explain_union_match_error(_union_error(config_dict), config_dict, _STRICT)

    # The typo is named, against the type that otherwise fits.
    assert "_Nanoset: unknown keys: dataset_weight" in message
    # The member that cannot fit says what it is missing rather than staying silent.
    assert "missing required keys: hf_dataset_or_datasets" in message
    # dacite's own message is kept, so nothing is lost by wrapping it.
    assert "can not match type" in message
    assert "typo" in message


def test_union_match_error_reports_what_a_matching_member_raised():
    """dacite also hides an exception from a member whose keys all fit, such as a
    ValueError from its __post_init__. That exception is the actual problem."""
    config_dict = {"dataset": {"dataset_folder": ["a", "b"], "dataset_weights": [0.2, 0.3, 0.5]}}
    message = explain_union_match_error(_union_error(config_dict), config_dict, _STRICT)

    assert (
        "_Nanoset: no key mismatch, but building it raised ValueError: Number of dataset weights (3)"
        " does not match number of dataset folders (2)"
    ) in message
    assert "_Pretrain: unknown keys: dataset_folder, dataset_weights" in message
    assert "typo" not in message


def test_get_config_from_dict_reports_nanoset_post_init_error():
    """The same through the real config: the weights/folders check in
    NanosetDatasetsArgs.__post_init__ runs before any file is read."""
    config_dict = {"dataset": {"dataset_folder": ["a", "b"], "dataset_weights": [0.2, 0.3, 0.5]}, "seed": 1}
    with pytest.raises(ValueError) as excinfo:
        get_config_from_dict(config_dict, config_class=DataArgs)

    assert isinstance(excinfo.value.__cause__, UnionMatchError)
    assert (
        "NanosetDatasetsArgs: no key mismatch, but building it raised ValueError: Number of dataset weights (3)"
        " does not match number of dataset folders (2)"
    ) in str(excinfo.value)


def test_union_match_error_falls_back_to_the_original_message():
    """A shape this does not understand degrades to dacite's message rather than
    raising out of the error handler."""

    class _Opaque(Exception):
        field_type = Union[str, int]
        value = "not a mapping"

        def __str__(self) -> str:
            return "original dacite message"

    assert explain_union_match_error(_Opaque(), {}) == "original dacite message"
