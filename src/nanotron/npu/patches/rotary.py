"""W14 (rotary half) -- **P07**: ``nanotron.nn.rotary.RotaryEmbedding.__init__`` on NPU.

Target
------
``src/nanotron/nn/rotary.py::RotaryEmbedding.__init__`` -- **REPL** (plan §1.4 row P07).

Why a REPL and not a WRAP-PROXY
-------------------------------
The upstream body allocates the ``freqs_cis`` buffer with a hard-coded ``device="cuda"``
and then asserts ``self.freqs_cis.device.type == "cuda"`` (``nn/rotary.py:37``).  A
WRAP-PROXY *could* rewrite the device literal, but the assert runs on the resulting
tensor's ``.device.type`` -- a **string comparison on a runtime value**, which the W11
proxy deliberately never rewrites (v3 §1.4: "the proxy does not rewrite string-literal comparisons").  So this one
site is a REPL; the upstream file itself stays byte-identical to base (decision 7).

What changes / what does not
----------------------------
===================================  ==========================================
base (CUDA)                          NPU (this patch)
===================================  ==========================================
``torch.arange(..., device="cuda")``  ``torch.arange(..., device=get_device_str())``
``assert self.freqs_cis.device.type  **deleted** (v3 §1.4 row P07) -- the buffer is
  == "cuda"`` (:37)                    created on the active backend device two
                                       lines above, so the invariant holds by
                                       construction
===================================  ==========================================

Everything else is copied verbatim: the attribute assignments, both ``register_buffer``
calls (``persistent=False``) and the ``1.0 / (base ** (...))`` inverse-frequency formula.

``super().__init__()`` becomes an explicit ``torch.nn.Module.__init__(self)``: this
module is a module-level function (not a method defined inside a class body), so the
zero-argument ``super()`` form has no ``__class__`` cell.  ``RotaryEmbedding`` is a
**direct** ``nn.Module`` subclass, so the two are equivalent.

REPL drift protection (v4.1 V4-08 / W11b)
-----------------------------------------
The registry entry pins ``upstream_fingerprint`` (blob id of ``nanotron/nn/rotary.py`` +
AST digest of ``RotaryEmbedding.__init__``); ``bootstrap.selfcheck``
(``repl-fingerprint-match``) fails fast when the upstream file / function drifts.

Activation guard
----------------
:func:`apply` calls :func:`nanotron.npu.patches.require_npu_opt_in` **before** anything
else (in particular before ``torch`` / ``nanotron.nn.rotary`` are imported), so a
CUDA/CPU process is refused with :class:`~nanotron.npu.patches.PatchError` and nothing is
patched.  This module is **torch-free at import time** (D1 ①, C2' / C4').
"""

from __future__ import annotations

import importlib
from typing import Any, Dict, Optional

from nanotron.npu import coverage as _coverage
from nanotron.npu.patches import PatchError, require_npu_opt_in

__all__ = [
    "PATCH_ID",
    "TARGET_MODULE",
    "TARGET_CLASS",
    "TARGET_SYMBOL",
    "UPSTREAM_TARGETS",
    "npu_rotary_embedding_init",
    "apply",
    "is_applied",
]

PATCH_ID = "P07"
TARGET_MODULE = "nanotron.nn.rotary"
TARGET_CLASS = "RotaryEmbedding"
TARGET_SYMBOL = "__init__"

#: ``patch id -> the upstream object that was replaced`` (audit + test evidence), so a
#: test can call the *upstream* function and prove the patch is what changes behaviour.
UPSTREAM_TARGETS: "Dict[str, Any]" = {}


def _target_class(patch_id: str = PATCH_ID):
    try:
        module = importlib.import_module(TARGET_MODULE)
    except ImportError as exc:  # pragma: no cover - defensive
        raise PatchError(f"{patch_id}: target module {TARGET_MODULE} is not importable: {exc}") from exc
    cls = getattr(module, TARGET_CLASS, None)
    if cls is None:
        raise PatchError(f"{patch_id}: {TARGET_MODULE} does not provide {TARGET_CLASS}")
    return cls


def npu_rotary_embedding_init(
    self,
    dim: int,
    max_seq_len: int,
    base: float = 10000.0,
    interleaved: bool = False,
    seq_len_scaling_factor: float = None,
    fused: bool = False,
):
    """NPU replacement of ``nanotron.nn.rotary.RotaryEmbedding.__init__``.

    Byte-for-byte the upstream body except (a) the inverse-frequency buffer is allocated
    on :func:`nanotron.npu.device.get_device_str` (``"npu"``) instead of the hard-coded
    ``"cuda"`` and (b) the ``assert self.freqs_cis.device.type == "cuda"`` of
    ``nn/rotary.py:37`` is deleted -- a device-literal assert the W11 proxy cannot rewrite
    and which is false on NPU by definition.
    """
    # Imported inside the function on purpose: this module must stay torch-free at import
    # time (a CUDA/CPU process refuses the patch before any of this runs).
    import torch

    from nanotron.npu.device import get_device_str

    _coverage.record_hit(PATCH_ID)  # L3 observability (additive)
    # ``super().__init__()`` in upstream; equivalent for this direct nn.Module subclass
    # (a module-level function has no ``__class__`` cell for the zero-argument form).
    torch.nn.Module.__init__(self)

    self.dim = dim
    self.max_seq_len = max_seq_len  # we set it as max_position_embeddings in init. but we ignore it of we provide `seq_length` in forward
    self.interleaved = interleaved
    self.seq_len_scaling_factor = seq_len_scaling_factor
    self.fused = fused
    # Generate inverse frequency buffer directly in the constructor
    # P07: ``device="cuda"`` -> the active backend device (``"npu"``).
    self.register_buffer(
        "freqs_cis",
        1.0 / (base ** (torch.arange(0, dim, 2, device=get_device_str(), dtype=torch.float) / dim)),
        persistent=False,
    )
    # These are caches that are recomputed during inference
    self.register_buffer("cos_values", None, persistent=False)
    self.register_buffer("sin_values", None, persistent=False)

    # P07: upstream asserts ``self.freqs_cis.device.type == "cuda"`` here (nn/rotary.py:37).
    # Deleted per plan §1.4 row P07: the buffer was created on the active backend device
    # right above, so "the buffer lives on the accelerator" still holds by construction.


def apply() -> None:
    """Replace ``RotaryEmbedding.__init__`` with the NPU version (idempotent)."""
    require_npu_opt_in(PATCH_ID)
    cls = _target_class()
    current: Optional[Any] = getattr(cls, TARGET_SYMBOL, None)
    if current is None:  # pragma: no cover - defensive
        raise PatchError(f"{PATCH_ID}: {TARGET_CLASS} does not provide {TARGET_SYMBOL}()")
    if current is npu_rotary_embedding_init:
        return  # already applied
    UPSTREAM_TARGETS[PATCH_ID] = current
    setattr(cls, TARGET_SYMBOL, npu_rotary_embedding_init)


def is_applied() -> bool:
    """True when the NPU version is the live ``RotaryEmbedding.__init__``.

    Safe on any process: a target module that cannot be imported simply means "not applied".
    """
    try:
        cls = _target_class()
    except PatchError:
        return False
    return getattr(cls, TARGET_SYMBOL, None) is npu_rotary_embedding_init
