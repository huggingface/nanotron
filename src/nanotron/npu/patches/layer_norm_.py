"""P20 -- ``nn/layer_norm.py::LlamaRMSNorm.forward`` output-dtype invariant (W15).

Target
------
``src/nanotron/nn/layer_norm.py::LlamaRMSNorm.forward`` -- **WRAP-COERCE**: the upstream
body is not copied, it is wrapped and only the *returned dtype* is coerced
(plan §1.4 row P20: "output dtype invariant fix (enabled only when a measured dtype drift exists; default ``enabled=False``)").

Why the invariant matters
-------------------------
Upstream ends with ``return self.weight * input.to(input_dtype)``.  ``self.weight`` is
created with ``torch.ones(hidden_size)`` (fp32) and is only as narrow as whatever casts the
model afterwards, so whenever the parameter dtype differs from the activation dtype the
multiply promotes the result:

    weight fp32 x input bf16  ->  output **fp32**  (measured, see the W15 evidence)

A ``LlamaRMSNorm`` that silently widens bf16 activations to fp32 changes both memory and
the dtype contract every downstream block relies on.  The wrapper restores
``output.dtype == input.dtype`` and is a **no-op whenever the dtypes already agree**, so
the fp32 / matching-dtype case stays bit-identical to base.

Default state
-------------
The registry entry is **disabled** (plan §1.4 "default enabled=False"): the wrapper ships with
W15 but is only applied on an explicit opt-in, because the drift only exists for the
(weight dtype != activation dtype) combination.  :func:`apply` still refuses to run unless
``NANOTRON_DEVICE == "npu"`` (D1 ①), and :func:`nanotron.npu.registry.mark_applied` refuses
to mark a disabled entry as applied, so the audit trail stays truthful.
"""

from __future__ import annotations

import functools
import importlib
from typing import Any, Callable, Optional

import torch

from nanotron.npu import coverage as _coverage
from nanotron.npu.patches import PatchError, require_npu_opt_in

__all__ = [
    "PATCH_ID",
    "TARGET_MODULE",
    "TARGET_CLASS",
    "TARGET_SYMBOL",
    "MARKER",
    "apply",
    "unapply",
    "is_applied",
]

PATCH_ID = "P20"
TARGET_MODULE = "nanotron.nn.layer_norm"
TARGET_CLASS = "LlamaRMSNorm"
TARGET_SYMBOL = "forward"
#: attribute stamped on the wrapper so :func:`is_applied` / :func:`unapply` can find it.
MARKER = "__nanotron_npu_patch__"


def _target_class():
    try:
        module = importlib.import_module(TARGET_MODULE)
    except ImportError as exc:  # pragma: no cover - defensive
        raise PatchError(f"{PATCH_ID}: target module {TARGET_MODULE} is not importable: {exc}") from exc
    cls = getattr(module, TARGET_CLASS, None)
    if cls is None:
        raise PatchError(f"{PATCH_ID}: {TARGET_MODULE} does not provide {TARGET_CLASS}")
    return cls


def _wrap(original: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap ``forward`` so the returned tensor always carries the input dtype."""

    @functools.wraps(original)
    def forward(self, input):  # noqa: A002 - upstream parameter name
        _coverage.record_hit(PATCH_ID)  # L3 observability (additive)
        output = original(self, input)
        input_dtype = getattr(input, "dtype", None)
        if torch.is_tensor(output) and input_dtype is not None and output.dtype != input_dtype:
            return output.to(input_dtype)
        return output

    setattr(forward, MARKER, PATCH_ID)
    return forward


def apply() -> None:
    """Install the dtype-invariant wrapper on ``LlamaRMSNorm.forward`` (idempotent).

    Explicit opt-in only: the registry entry stays ``enabled=False`` by default, so the
    bootstrap never calls this.  It is still guarded by ``NANOTRON_DEVICE == "npu"``.
    """
    require_npu_opt_in(PATCH_ID)
    cls = _target_class()
    current = getattr(cls, TARGET_SYMBOL)
    if getattr(current, MARKER, None) == PATCH_ID:
        return  # already applied
    setattr(cls, TARGET_SYMBOL, _wrap(current))


def unapply() -> None:
    """Restore the upstream ``forward`` (test / rollback helper)."""
    cls = _target_class()
    current = getattr(cls, TARGET_SYMBOL)
    original: Optional[Callable[..., Any]] = getattr(current, "__wrapped__", None)
    if getattr(current, MARKER, None) != PATCH_ID or original is None:
        return
    setattr(cls, TARGET_SYMBOL, original)


def is_applied() -> bool:
    """True when the dtype-invariant wrapper is the live ``LlamaRMSNorm.forward``.

    Safe to call from any process: a target module that cannot be imported simply means
    "not applied".
    """
    try:
        cls = _target_class()
    except PatchError:
        return False
    return getattr(getattr(cls, TARGET_SYMBOL), MARKER, None) == PATCH_ID
