"""``flash_attn`` shadow-module family (plan §1.3 S1–S8 + S1b, W10).

The shared nanotron modules import flash-attn **at module level**::

    models/llama.py:20       from flash_attn import bert_padding
    models/llama.py:21       from flash_attn.flash_attn_interface import flash_attn_varlen_func
    models/llama.py:343      from flash_attn.layers.rotary import RotaryEmbedding as FlashRotaryEmbedding
    models/qwen.py:4         from flash_attn.modules.mha import flash_attn_varlen_kvpacked_func
    nn/rotary.py:2,4         from flash_attn.layers.rotary import apply_rotary_emb / RotaryEmbedding
    nn/layer_norm.py:2       from flash_attn.ops.triton.layer_norm import layer_norm_fn
    nn/attention.py:32-40    import flash_attn; version >= 2.1.0 -> import flash_attn_func
    nn/{ring,llama3_ring}_attention.py:4  from flash_attn.flash_attn_interface import _flash_attn_varlen_*
    logging/base.py:420      import flash_attn  (logs flash_attn.__version__)

so this family only has to make those *imports* resolve to the NPU kernels of W05–W08.
Two hard constraints (plan §7 risk 3):

* ``flash_attn.__version__`` must be **>= 2.1.0**, otherwise ``nn/attention.py:39`` skips
  ``from flash_attn.flash_attn_interface import flash_attn_func`` and
  ``flash_attention_forward`` dies with a ``NameError``;
* ``flash_attn_varlen_func`` must expose a ``window_size`` **parameter**, because
  ``models/starcoder2.py:225`` probes it with ``inspect.signature`` before enabling
  sliding-window attention.

The whole family is skipped when the real ``flash_attn`` package is importable.
"""

from __future__ import annotations

import importlib
import sys
from typing import Dict, Mapping, Tuple

from nanotron.npu.registry import ShimSpec
from nanotron.npu.shims import _module

__all__ = ["FAMILY", "FLASH_ATTN_VERSION", "install", "stub_selftest"]

FAMILY = "flash_attn"

#: Reported as ``flash_attn.__version__``.  Must stay >= 2.1.0 (see module docstring).
FLASH_ATTN_VERSION = "2.7.0"

#: ``key -> symbol -> provider module`` for every symbol that is *bound* from an NPU
#: kernel module.  Everything not listed here is either a child shadow module
#: (``_CHILDREN``) or a literal (``_STATIC``).
_BOUND: Dict[str, Dict[str, str]] = {
    "flash_attn": {
        "flash_attn_func": "nanotron.npu.kernels.attention",
        "flash_attn_varlen_func": "nanotron.npu.kernels.attention",
        "flash_attn_varlen_kvpacked_func": "nanotron.npu.kernels.attention",
        "flash_attn_with_kvcache": "nanotron.npu.kernels.attention",
    },
    "flash_attn.bert_padding": {
        "index_first_axis": "nanotron.npu.kernels.bert_padding",
        "unpad_input": "nanotron.npu.kernels.bert_padding",
        "pad_input": "nanotron.npu.kernels.bert_padding",
    },
    "flash_attn.layers.rotary": {
        "apply_rotary_emb": "nanotron.npu.kernels.rotary",
        "RotaryEmbedding": "nanotron.npu.kernels.rotary",
    },
    "flash_attn.flash_attn_interface": {
        "flash_attn_func": "nanotron.npu.kernels.attention",
        "flash_attn_varlen_func": "nanotron.npu.kernels.attention",
        "flash_attn_varlen_kvpacked_func": "nanotron.npu.kernels.attention",
        "flash_attn_with_kvcache": "nanotron.npu.kernels.attention",
        "_flash_attn_varlen_forward": "nanotron.npu.kernels.attention",
        "_flash_attn_varlen_backward": "nanotron.npu.kernels.attention",
    },
    "flash_attn.modules.mha": {
        "flash_attn_varlen_kvpacked_func": "nanotron.npu.kernels.attention",
    },
    "flash_attn.ops.triton.layer_norm": {
        "layer_norm_fn": "nanotron.npu.kernels.layer_norm",
    },
}

#: ``key -> child module names`` attached as attributes of the parent shadow module.
_CHILDREN: Dict[str, Tuple[str, ...]] = {
    "flash_attn": ("bert_padding", "layers", "flash_attn_interface", "modules", "ops"),
    "flash_attn.layers": ("rotary",),
    "flash_attn.modules": ("mha",),
    "flash_attn.ops": ("triton",),
    "flash_attn.ops.triton": ("layer_norm",),
}

#: ``key -> symbol -> literal value``.
_STATIC: Dict[str, Dict[str, object]] = {
    "flash_attn": {"__version__": FLASH_ATTN_VERSION},
}

_DOCS: Dict[str, str] = {
    "flash_attn": "Shadow of the top-level flash_attn package (NPU kernels of W05-W08 behind the real names).",
    "flash_attn.bert_padding": "Shadow of flash_attn.bert_padding -> nanotron.npu.kernels.bert_padding.",
    "flash_attn.layers": "Shadow package shell for flash_attn.layers.",
    "flash_attn.layers.rotary": "Shadow of flash_attn.layers.rotary -> nanotron.npu.kernels.rotary.",
    "flash_attn.flash_attn_interface": "Shadow of flash_attn.flash_attn_interface -> nanotron.npu.kernels.attention.",
    "flash_attn.modules": "Shadow package shell for flash_attn.modules.",
    "flash_attn.modules.mha": "Shadow of flash_attn.modules.mha -> nanotron.npu.kernels.attention.",
    "flash_attn.ops": "Shadow package shell for flash_attn.ops.",
    "flash_attn.ops.triton": "Shadow package shell for flash_attn.ops.triton.",
    "flash_attn.ops.triton.layer_norm": "Shadow of flash_attn.ops.triton.layer_norm -> nanotron.npu.kernels.layer_norm.",
}


def _resolve(key: str, symbol: str) -> object:
    if symbol in _STATIC.get(key, {}):
        return _STATIC[key][symbol]
    if symbol in _CHILDREN.get(key, ()):
        child_key = f"{key}.{symbol}"
        try:
            return sys.modules[child_key]
        except KeyError as exc:
            raise _module.ShimError(f"child shadow module {child_key!r} is not installed") from exc
    provider = _BOUND.get(key, {}).get(symbol)
    if provider is None:
        raise _module.ShimError(f"no source declared for {key}.{symbol}")
    return getattr(importlib.import_module(provider), symbol)


def install(specs: Mapping[str, ShimSpec]) -> Tuple[str, ...]:
    """Install the ``flash_attn`` family; returns the installed ``sys.modules`` keys."""
    return _module.install_family(specs, _resolve, _DOCS)


def stub_selftest() -> None:
    """Assert the two hard constraints of this family on the installed shadows.

    Raises :class:`AssertionError` when a constraint is broken; never installs anything.
    """
    import inspect

    from packaging import version

    facade = sys.modules.get("flash_attn")
    assert _module.is_shadow_module(facade), "flash_attn is not the nanotron NPU shadow module"
    assert version.parse(str(facade.__version__)) >= version.parse("2.1.0"), (
        f"flash_attn.__version__={facade.__version__!r} < 2.1.0 -> nn/attention.py:39 would skip "
        "the flash_attn_func import and flash_attention_forward would raise NameError"
    )

    interface = sys.modules.get("flash_attn.flash_attn_interface")
    assert _module.is_shadow_module(interface), "flash_attn.flash_attn_interface is not a shadow module"
    parameters = list(inspect.signature(interface.flash_attn_varlen_func).parameters)
    assert "window_size" in parameters, (
        "flash_attn_varlen_func must expose a `window_size` parameter: models/starcoder2.py:225 "
        f"probes it with inspect.signature (got {parameters})"
    )
    assert "window_size" in list(inspect.signature(facade.flash_attn_varlen_func).parameters)

    # Inference / ring attention are explicitly not restored (plan §3).
    for owner, name in (
        (interface, "flash_attn_with_kvcache"),
        (interface, "_flash_attn_varlen_forward"),
        (interface, "_flash_attn_varlen_backward"),
        (facade, "flash_attn_with_kvcache"),
    ):
        try:
            getattr(owner, name)()
        except NotImplementedError:
            continue
        raise AssertionError(f"{owner.__name__}.{name}() must raise NotImplementedError on NPU (plan §3)")
