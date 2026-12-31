"""W14 -- **P18**: ``nanotron.nn.moe.Router.__init__`` on NPU.

Target
------
``src/nanotron/nn/moe.py::Router.__init__`` -- **WRAP-PROXY** (v3 §1.4 row P18).

Why it is needed
----------------
``Router.__init__`` allocates the fp32 routing weights inside an
``ignore_init_on_device_and_dtype()`` window (``moe.py:42-45``)::

    with ignore_init_on_device_and_dtype():
        self.weight = nn.Parameter(
            torch.randn(self.num_experts, config.hidden_size, dtype=torch.float32, device="cuda")
        )

Because the surrounding ``init_on_device_and_dtype`` context is explicitly *ignored* here,
the hard-coded ``device="cuda"`` is the only thing that decides where the router weight
lands -- and CUDA does not exist in an NPU process.  The W11 call-scoped proxy rewrites the
literal to ``"npu"`` for the duration of this one call; the upstream body is **not copied**
and cannot drift.

``nanotron.nn.moe`` imports ``grouped_gemm.ops`` at module level (``moe.py:19``); that import
only succeeds because the W10 shadow shim S9 / S9b is already installed, which is why this
applier runs inside ``bootstrap.install()`` step 5 (after step 4).

Activation guard
----------------
:func:`apply` calls :func:`nanotron.npu.patches.require_npu_opt_in` **before** anything
else (in particular before ``torch`` / ``nanotron.nn.moe`` are imported), so a CUDA/CPU
process is refused with :class:`~nanotron.npu.patches.PatchError` and nothing is patched.
This module is **torch-free at import time** (D1 ①, C2' / C4').
"""

from __future__ import annotations

import importlib
from typing import Any, Dict, Optional

from nanotron.npu.patches import PatchError, require_npu_opt_in

__all__ = [
    "PATCH_ID",
    "TARGET_MODULE",
    "TARGET_CLASS",
    "TARGET_SYMBOL",
    "UPSTREAM_TARGETS",
    "apply",
    "is_applied",
]


PATCH_ID = "P18"
TARGET_MODULE = "nanotron.nn.moe"
TARGET_CLASS = "Router"
TARGET_SYMBOL = "__init__"

#: Marker attribute stamped on the installed wrapper.
_PATCH_MARK = "__nanotron_npu_patch__"

#: ``patch id -> the upstream object that was wrapped`` (audit + test evidence).
UPSTREAM_TARGETS: "Dict[str, Any]" = {}


def _target() -> Any:
    try:
        module = importlib.import_module(TARGET_MODULE)
    except ImportError as exc:
        raise PatchError(f"{PATCH_ID}: target module {TARGET_MODULE} is not importable: {exc}") from exc
    cls = getattr(module, TARGET_CLASS, None)
    if cls is None:
        raise PatchError(f"{PATCH_ID}: {TARGET_MODULE} does not provide {TARGET_CLASS}")
    return module, cls


def apply() -> None:
    """Route ``Router.__init__`` through the W11 proxy (idempotent, zero copy)."""
    require_npu_opt_in(PATCH_ID)
    from nanotron.npu.patches._torch_proxy import wrap_call

    module, cls = _target()
    current = getattr(cls, TARGET_SYMBOL, None)
    if current is None:
        raise PatchError(f"{PATCH_ID}: {TARGET_CLASS} does not provide {TARGET_SYMBOL}()")
    if getattr(current, _PATCH_MARK, None) == PATCH_ID:
        return  # already applied

    UPSTREAM_TARGETS[PATCH_ID] = current
    wrapper = wrap_call(current, module=module)
    setattr(wrapper, _PATCH_MARK, PATCH_ID)
    wrapper.__nanotron_npu_wrapped__ = current  # type: ignore[attr-defined]
    setattr(cls, TARGET_SYMBOL, wrapper)


def is_applied() -> bool:
    """True when the NPU wrapper is the live ``Router.__init__``.

    Safe on any process: a target module that cannot be imported simply means "not applied".
    """
    try:
        _, cls = _target()
    except PatchError:
        return False
    current: Optional[Any] = getattr(cls, TARGET_SYMBOL, None)
    return getattr(current, _PATCH_MARK, None) == PATCH_ID
