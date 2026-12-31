"""P69 -- derived ``Starcoder2Config.num_key_value_heads`` property (DICT-VALUE).

Why this module exists
----------------------
``src/nanotron/config/config.py::Config.__post_init__`` (:559-566) unconditionally reads::

    self.model.model_config.num_key_value_heads

and asserts four head-count invariants on it.  ``Starcoder2Config`` (a dataclass in
``src/nanotron/config/models_config.py``) only declares ``num_kv_heads`` plus the two
flags ``multi_query`` / ``grouped_query`` -- it has no ``num_key_value_heads`` attribute.
Loading **any** StarCoder2 config therefore dies with ``AttributeError`` before the
model is ever built.

Both upstream files are public and forbidden to modify (zero upstream diff), so the
compensation lives on the NPU side: this applier adds a **read-only derived property**
``num_key_value_heads`` on ``Starcoder2Config`` at ``bootstrap.install()`` time.

Derivation (matches ``models/starcoder2.py``'s actual attention classes)
------------------------------------------------------------------------
* ``multi_query is True`` -> ``1``: ``CausalSelfMQA`` projects a single KV head
  (``kv_out_features = d_qk + d_v``).
* otherwise, ``num_kv_heads is not None`` -> ``num_kv_heads``: ``CausalSelfGQA`` uses
  ``config.num_kv_heads`` as its KV head count, and ``Starcoder2Config.__post_init__``
  already asserts it is set whenever ``grouped_query=True``.
* otherwise -> ``num_attention_heads`` (plain multi-head attention fallback).

Note that ``Starcoder2Config.__post_init__`` flips ``multi_query`` to ``True`` whenever
neither ``multi_query`` nor ``grouped_query`` was requested, so a default-constructed
instance resolves to ``1`` (MQA).

What is *not* changed
---------------------
* ``Config.__post_init__`` -- not copied, not wrapped, zero upstream edits;
* the ``Starcoder2Config`` dataclass fields / serialization -- untouched (the property
  is a class attribute, not a dataclass field, so dacite strict parsing is unaffected);
* every other model config (``LlamaConfig`` / ``Qwen2Config``) -- untouched.

Guarantees
----------
* **torch-free at import time** -- only stdlib + torch-free ``nanotron.npu`` modules are
  imported; the target config module is imported lazily inside :func:`apply`;
* **opt-in guard** -- :func:`apply` calls :func:`require_npu_opt_in` *before* importing
  the target module, so a CUDA/CPU process is refused with ``PatchError`` and nothing
  is imported or patched;
* **idempotent** -- the installed property's getter carries a patch-id marker; a second
  :func:`apply` is a no-op;
* **fail-fast** -- if upstream ever defines ``num_key_value_heads`` on the class itself,
  :func:`apply` raises ``PatchError`` instead of overwriting upstream semantics.
"""

from __future__ import annotations

import importlib
import sys
from typing import Any

from nanotron.npu import coverage as _coverage
from nanotron.npu.patches import PatchError, require_npu_opt_in

__all__ = [
    "PATCH_ID",
    "TARGET_MODULE",
    "TARGET_CLASS",
    "PROPERTY_NAME",
    "apply",
    "is_applied",
]


PATCH_ID = "P69"

#: Module holding the dataclass the property is attached to.
TARGET_MODULE = "nanotron.config.models_config"

#: Class the derived property is attached to.
TARGET_CLASS = "Starcoder2Config"

#: Attribute consumed by ``Config.__post_init__`` (and ``helpers.create_table_log``).
PROPERTY_NAME = "num_key_value_heads"

#: Marker stamped on the property getter so ``apply`` / ``is_applied`` can recognise it.
_PATCH_MARK = "__nanotron_npu_patch__"


def _npu_num_key_value_heads(self: Any) -> int:
    """Derived KV-head count consistent with StarCoder2's MQA / GQA attention."""
    _coverage.record_hit(PATCH_ID)  # L3 observability (additive)
    if getattr(self, "multi_query", False):
        return 1
    num_kv_heads = getattr(self, "num_kv_heads", None)
    if num_kv_heads is not None:
        return int(num_kv_heads)
    return int(self.num_attention_heads)


def _npu_hidden_act(self: Any) -> str:
    """Upstream logging/summary accesses ``hidden_act``; StarCoder2 names it ``activation_function``."""
    return getattr(self, "activation_function", "gelu_pytorch_tanh")


def _npu_tie_word_embeddings(self: Any) -> bool:
    """Upstream logging/summary accesses ``tie_word_embeddings``; StarCoder2 has no tied embeddings."""
    return False


for _fn in (_npu_num_key_value_heads, _npu_hidden_act, _npu_tie_word_embeddings):
    setattr(_fn, _PATCH_MARK, PATCH_ID)

_DERIVED_PROPERTIES = {
    "num_key_value_heads": _npu_num_key_value_heads,
    "hidden_act": _npu_hidden_act,
    "tie_word_embeddings": _npu_tie_word_embeddings,
}


def apply() -> None:
    """Attach the read-only ``num_key_value_heads`` property on ``Starcoder2Config``."""
    require_npu_opt_in(PATCH_ID)
    try:
        module = importlib.import_module(TARGET_MODULE)
    except ImportError as exc:  # pragma: no cover - defensive
        raise PatchError(f"{PATCH_ID}: target module {TARGET_MODULE} is not importable: {exc}") from exc

    config_cls = getattr(module, TARGET_CLASS, None)
    if config_cls is None:
        raise PatchError(f"{PATCH_ID}: {TARGET_MODULE} does not provide {TARGET_CLASS}")

    for name in _DERIVED_PROPERTIES:
        if name in config_cls.__dict__:
            existing = config_cls.__dict__[name]
            if not (isinstance(existing, property) and getattr(existing.fget, _PATCH_MARK, None) == PATCH_ID):
                raise PatchError(
                    f"{PATCH_ID}: {TARGET_CLASS}.{name} is already defined upstream "
                    f"({existing!r}); refusing to overwrite it."
                )

    for name, getter in _DERIVED_PROPERTIES.items():
        if name not in config_cls.__dict__:
            setattr(config_cls, name, property(getter))


def is_applied(patch_id: str = PATCH_ID) -> bool:
    """True when the P69 property is the live ``Starcoder2Config.num_key_value_heads``.

    Reads ``sys.modules`` instead of importing the target module so an audit never pulls
    ``torch`` / the config package in by accident; :func:`apply` eagerly imports the module
    so presence in ``sys.modules`` is a sound signal.
    """
    if patch_id != PATCH_ID:
        return False
    module = sys.modules.get(TARGET_MODULE)
    if module is None:
        return False
    config_cls = getattr(module, TARGET_CLASS, None)
    if config_cls is None:
        return False
    existing = config_cls.__dict__.get(PROPERTY_NAME)
    return isinstance(existing, property) and getattr(existing.fget, _PATCH_MARK, None) == PATCH_ID
