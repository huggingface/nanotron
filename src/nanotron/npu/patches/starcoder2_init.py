"""P70 -- StarCoder2 ``Starcoder2ForTraining.init_model_randomly`` ParameterDict handling.

Upstream ``starcoder2.py::Starcoder2ForTraining.init_model_randomly`` iterates
``named_parameters()`` and looks up each parameter's owning module with
``model.get_submodule(module_name)``.  For the MQA ``qkv`` weights/biases the owning module is
``nn.ParameterDict`` (``attn.qkv.q`` / ``attn.qkv.kv``), not the parent
``MQAColumnLinears`` -- so upstream falls into the final ``else`` and raises
``Exception: Parameter ... was not initialized`` for every StarCoder2 training run.

This REPL copies the upstream body verbatim and adds the missing ``ParameterDict`` branch
(initialize through the sharded parameter view, writing back into the coalesced buffer).
It is NPU-side only because this branch keeps upstream files unmodified.
"""

from __future__ import annotations

import importlib
from typing import Any, Dict

from nanotron.npu import coverage as _coverage
from nanotron.npu.patches import PatchError, require_npu_opt_in

__all__ = [
    "PATCH_ID",
    "TARGET_MODULE",
    "TARGET_CLASS",
    "TARGET_SYMBOL",
    "UPSTREAM_TARGETS",
    "npu_starcoder2_init_model_randomly",
    "apply",
    "is_applied",
]

PATCH_ID = "P70"
P70 = PATCH_ID
TARGET_MODULE = "nanotron.models.starcoder2"
TARGET_CLASS = "Starcoder2ForTraining"
TARGET_SYMBOL = "init_model_randomly"
_PATCH_MARK = "__nanotron_npu_patch__"
UPSTREAM_TARGETS: "Dict[str, Any]" = {}


def _target():
    try:
        module = importlib.import_module(TARGET_MODULE)
    except ImportError as exc:
        raise PatchError(f"{PATCH_ID}: target module {TARGET_MODULE} is not importable: {exc}") from exc
    cls = getattr(module, TARGET_CLASS, None)
    if cls is None:
        raise PatchError(f"{PATCH_ID}: {TARGET_MODULE} does not provide {TARGET_CLASS}")
    current = getattr(cls, TARGET_SYMBOL, None)
    if current is None:
        raise PatchError(f"{PATCH_ID}: {TARGET_CLASS} does not provide {TARGET_SYMBOL}()")
    return cls, current


def npu_starcoder2_init_model_randomly(self, config) -> None:
    import torch
    from torch import nn

    from nanotron.models import starcoder2 as _starcoder2

    math = _starcoder2.math
    MQAColumnLinears = _starcoder2.MQAColumnLinears
    LayerNorm = _starcoder2.LayerNorm
    TensorParallelColumnLinear = _starcoder2.TensorParallelColumnLinear
    TensorParallelRowLinear = _starcoder2.TensorParallelRowLinear
    TensorParallelEmbedding = _starcoder2.TensorParallelEmbedding
    NanotronParameter = _starcoder2.NanotronParameter

    _coverage.record_hit(P70)
    with torch.no_grad():
        """Initialize model parameters randomly.
        Note:
            Layernorm weight all 0 or 1 depending on `apply_layernorm_1p`
        """
        model = self
        initialized_parameters = set()
        # Handle tensor parallelism
        module_id_to_prefix = {id(module): f"{module_name}." for module_name, module in model.named_modules()}
        # Fix the root_model
        module_id_to_prefix[id(model)] = ""

        std = config.model.init_method.std
        sigma = config.model.init_method.std
        num_layers = config.model.model_config.num_hidden_layers

        for param_name, param in model.named_parameters():
            assert isinstance(param, NanotronParameter)

            module_name, param_name = param_name.rsplit(".", 1)

            if param.is_tied:
                tied_info = param.get_tied_info()
                full_param_name = tied_info.get_full_name_from_module_id_to_prefix(
                    module_id_to_prefix=module_id_to_prefix
                )
            else:
                full_param_name = f"{module_name}.{param_name}"

            if full_param_name in initialized_parameters:
                # Already initialized
                continue

            module = model.get_submodule(module_name)

            if isinstance(module, TensorParallelColumnLinear):
                if "weight" == param_name:
                    nn.init.normal_(module.weight, mean=0.0, std=std)
                elif "bias" == param_name:
                    module.bias.zero_()
                else:
                    raise ValueError(f"Who the fuck is {param_name}?")
            elif isinstance(module, TensorParallelRowLinear):
                if "weight" == param_name:
                    nn.init.normal_(module.weight, mean=0.0, std=sigma / math.sqrt(2 * num_layers))
                elif "bias" == param_name:
                    param.zero_()
                else:
                    raise ValueError(f"Who the fuck is {param_name}?")
            elif isinstance(module, LayerNorm):
                if "weight" == param_name:
                    # TODO @thomasw21: Sometimes we actually want 0
                    module.weight.fill_(1)
                elif "bias" == param_name:
                    module.bias.zero_()
                else:
                    raise ValueError(f"Who the fuck is {param_name}?")
            elif isinstance(module, nn.ParameterDict) and isinstance(
                model.get_submodule(module_name.rsplit(".", 1)[0]), MQAColumnLinears
            ):
                if "weight" == param_name:
                    nn.init.normal_(param, mean=0.0, std=std)
                elif "bias" == param_name:
                    param.zero_()
                else:
                    raise ValueError(f"Who the fuck is {param_name}?")
            elif isinstance(module, MQAColumnLinears):
                if "weight" == param_name:
                    nn.init.normal_(module.weight, mean=0.0, std=std)
                elif "bias" == param_name:
                    module.bias.zero_()
                else:
                    raise ValueError(f"Who the fuck is {param_name}?")

            elif isinstance(module, TensorParallelEmbedding):
                nn.init.normal_(module.weight, mean=0.0, std=std)
            else:
                raise Exception(f"Parameter {full_param_name} was not initialized")

            assert full_param_name not in initialized_parameters
            initialized_parameters.add(full_param_name)

        assert initialized_parameters == {
            param.get_tied_info().get_full_name_from_module_id_to_prefix(module_id_to_prefix=module_id_to_prefix)
            if param.is_tied
            else name
            for name, param in model.named_parameters()
        }, f"Somehow the initialized set of parameters don't match:\n - Expected: { {name for name, _ in model.named_parameters()} }\n - Got: {initialized_parameters}"


setattr(npu_starcoder2_init_model_randomly, _PATCH_MARK, PATCH_ID)


def apply() -> None:
    """Install the StarCoder2 init_model_randomly REPL (idempotent)."""
    require_npu_opt_in(PATCH_ID)
    cls, current = _target()
    if current is npu_starcoder2_init_model_randomly:
        return
    if getattr(current, _PATCH_MARK, None) == PATCH_ID:
        return
    UPSTREAM_TARGETS[PATCH_ID] = current
    cls.init_model_randomly = npu_starcoder2_init_model_randomly  # type: ignore[assignment]


def is_applied(patch_id: str = PATCH_ID) -> bool:
    if patch_id != PATCH_ID:
        return False
    try:
        _, current = _target()
    except PatchError:
        return False
    return current is npu_starcoder2_init_model_randomly
