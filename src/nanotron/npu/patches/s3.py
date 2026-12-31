"""P49 -- ``nanotron.s3_checkpoints.s3_mover.S3Mover.distributed_wait_for_completion`` on NPU.

Target
------
``src/nanotron/s3_checkpoints/s3_mover.py::S3Mover.distributed_wait_for_completion`` --
**WRAP-PROXY** (v3 §1.4 row P49; v3 §4.1 assigns the id to W12, this step delivers the
leftover from 4a).

Why it is needed
----------------
The method builds the all-gather probe tensor twice with a hard-coded CUDA device::

    test_tensor = torch.tensor([self.is_previous_save_finished()], device=torch.device("cuda"))   # :206
    ...
    test_tensor = torch.tensor([self.is_previous_save_finished()], device=torch.device("cuda"))   # :223

``torch.device("cuda")`` is the **value form** of v4.1 G-F: the object is constructed before
``torch.tensor`` is called, and the literal is a keyword argument.  The W11 call-scoped proxy
rewrites it to ``torch.device("npu")`` for the duration of this one call; the upstream body is
**not copied** and cannot drift.

``nanotron.s3_checkpoints.s3_mover`` imports ``datasets.download.streaming_download_manager``
and ``filelock`` at module level.  No ``boto3`` is involved (uploads go through the external
``s5cmd`` binary), so the module is importable in the clean venv and this patch applies
normally.  If a host lacks those dependencies the applier fails fast with
:class:`~nanotron.npu.patches.PatchError` rather than silently skipping the entry.

Activation guard
----------------
:func:`apply` calls :func:`nanotron.npu.patches.require_npu_opt_in` **before** anything
else (in particular before ``torch`` / the target module are imported), so a CUDA/CPU process
is refused with :class:`~nanotron.npu.patches.PatchError` and nothing is patched.  This module
is **torch-free at import time** (D1 ①, C2' / C4').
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


PATCH_ID = "P49"
TARGET_MODULE = "nanotron.s3_checkpoints.s3_mover"
TARGET_CLASS = "S3Mover"
TARGET_SYMBOL = "distributed_wait_for_completion"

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
    """Route ``S3Mover.distributed_wait_for_completion`` through the W11 proxy (idempotent)."""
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
    """True when the NPU wrapper is the live ``distributed_wait_for_completion``.

    Safe on any process: a target module that cannot be imported simply means "not applied".
    """
    try:
        _, cls = _target()
    except PatchError:
        return False
    current: Optional[Any] = getattr(cls, TARGET_SYMBOL, None)
    return getattr(current, _PATCH_MARK, None) == PATCH_ID
