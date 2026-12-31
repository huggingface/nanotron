"""Fused-kernel fallback observability for the NPU kernels (W04).

Why this module exists
----------------------
Several NPU dispatchers route a call to a fused ``torch_npu`` kernel when its
preconditions hold and to a plain torch implementation otherwise.  The torch path is
the *correctness* path, but taking it used to be completely silent, which hides both
"this call shape is not covered by the fused kernel" and "this build does not support
the fused kernel at all".  Every fallback is therefore recorded here (and logged once
per ``(op, reason)`` pair) so it becomes observable.

Modes (``NANOTRON_NPU_FUSED_FALLBACK``)
---------------------------------------
============================  ================================================
value                          behaviour
============================  ================================================
unset / ``strict`` (default)   record the event and raise
                               :class:`FusedKernelFallbackError` (fail fast)
``record``                     record the event and continue on the torch path
                               (**documented escape hatch** for a host / call shape
                               that is known to need the torch path)
anything else                  :class:`ValueError`
============================  ================================================

The default is ``strict``: a fused kernel that is silently skipped on the training path is
exactly the failure this module exists to surface, so the *default* must make it loud.
``NANOTRON_NPU_FUSED_FALLBACK=record`` remains the documented escape hatch for a host or a
call shape where the torch path is known to be intended.

The mode is read from the environment on **every** call, so a test can flip it inside
one process.  A *disabled* fallback (``escalate=False``) is used by callers that
already propagate an explicit error -- there is nothing silent left to escalate
(:func:`escalate_for_unsupported` builds that decision from the offending kwargs).

Design rules
------------
* **torch-free at import time**: no ``torch`` / ``torch_npu`` import here, so this
  module can be imported by any NPU-side module without pulling an accelerator
  runtime.  The active backend is resolved lazily and never raises.
* Nothing in this module is active on its own: it only *records* what the kernels
  report, and every kernel that uses it lives under ``nanotron.npu`` (D1 ①).
"""

from __future__ import annotations

import logging as _stdlib_logging
import os
from typing import Any, Dict, List, Mapping, Tuple

__all__ = [
    "FALLBACK_ENV_VAR",
    "FALLBACK_MODES",
    "DEFAULT_FALLBACK_MODE",
    "MAX_FALLBACK_EVENTS",
    "FusedKernelFallbackError",
    "get_fallback_mode",
    "escalate_for_unsupported",
    "record_fallback",
    "get_fallback_events",
    "get_fallback_counts",
    "reset_fallback_events",
]


FALLBACK_ENV_VAR = "NANOTRON_NPU_FUSED_FALLBACK"
FALLBACK_MODES = ("record", "strict")
#: Fail fast by default: a fused kernel that is silently skipped on the training path is the
#: failure this module exists to surface.  ``NANOTRON_NPU_FUSED_FALLBACK=record`` is the
#: documented escape hatch (see the module docstring).
DEFAULT_FALLBACK_MODE = "strict"

#: Ring-buffer size: old events are dropped so a long training run cannot grow
#: this list without bound (the per-``(op, reason)`` counters keep the totals).
MAX_FALLBACK_EVENTS = 256

_LOGGER = _stdlib_logging.getLogger("nanotron.npu.fallback")

_EVENTS: List[Dict[str, Any]] = []
_COUNTS: Dict[Tuple[str, str], int] = {}


class FusedKernelFallbackError(RuntimeError):
    """Raised in ``NANOTRON_NPU_FUSED_FALLBACK=strict`` mode instead of falling back."""


def _active_backend() -> str:
    """Active backend name; **never raises** (keeps this module torch-free and safe)."""
    try:
        from nanotron.npu.device import get_active_backend  # lazy: no torch import here

        return str(get_active_backend())
    except Exception:  # pragma: no cover - diagnostics must never break a kernel call
        return os.environ.get("NANOTRON_DEVICE", "").strip().lower() or "unknown"


def get_fallback_mode() -> str:
    """Current fallback mode (``"strict"`` by default / ``"record"`` escape hatch).

    ``strict`` is the default (:data:`DEFAULT_FALLBACK_MODE`); ``record`` must be requested
    explicitly through ``NANOTRON_NPU_FUSED_FALLBACK=record``.

    Raises:
        ValueError: the environment variable holds a value outside :data:`FALLBACK_MODES`.
    """
    raw = os.environ.get(FALLBACK_ENV_VAR, "")
    mode = raw.strip().lower() or DEFAULT_FALLBACK_MODE
    if mode not in FALLBACK_MODES:
        raise ValueError(f"Invalid {FALLBACK_ENV_VAR}={raw!r}: expected one of {', '.join(FALLBACK_MODES)}.")
    return mode


def escalate_for_unsupported(unsupported_kwargs: Mapping[str, Any]) -> bool:
    """Should a precondition fallback still escalate in ``strict`` mode?

    A dispatcher that already raises an explicit :class:`NotImplementedError` for every
    offending keyword has **nothing silent left to escalate**: the caller gets a loud,
    actionable error either way, so a second ``FusedKernelFallbackError`` would only mask
    the real one.  Escalate only when the call would otherwise continue silently on the
    torch path, i.e. when no unsupported keyword was requested.

    Args:
        unsupported_kwargs: ``name -> bool`` for the keyword arguments this dispatcher does
            not implement.

    Returns:
        ``True`` when the recorded fallback must escalate (``escalate=True``), ``False``
        when the caller already propagates an explicit error.
    """
    return not any(bool(value) for value in unsupported_kwargs.values())


def record_fallback(op: str, reason: str, escalate: bool = True, **details: Any) -> Dict[str, Any]:
    """Record (and log) a fused-kernel -> torch fallback.

    Args:
        op: dispatcher that fell back (e.g. ``"apply_rotary_emb"``).
        reason: why the fused kernel was not used.
        escalate: when ``True`` and the mode is ``strict``, raise
            :class:`FusedKernelFallbackError`.  Pass ``False`` when the caller already
            propagates an explicit error (nothing silent left to escalate).
        details: extra observable values (dtype, device, offending parameter, ...).

    Returns:
        The recorded event dict.

    Raises:
        FusedKernelFallbackError: strict mode and ``escalate`` is true.
        ValueError: the environment variable holds an invalid mode.
    """
    key = (op, reason)
    count = _COUNTS.get(key, 0) + 1
    _COUNTS[key] = count
    event: Dict[str, Any] = {"op": op, "reason": reason, "backend": _active_backend(), "count": count, **details}
    if len(_EVENTS) >= MAX_FALLBACK_EVENTS:
        _EVENTS.pop(0)
    _EVENTS.append(event)
    if count == 1:
        _LOGGER.warning(
            "nanotron.npu: fused kernel not used, torch fallback taken "
            "(op=%s, reason=%s, backend=%s, details=%s)",
            op,
            reason,
            event["backend"],
            details,
        )
    if escalate and get_fallback_mode() == "strict":
        raise FusedKernelFallbackError(
            f"Fused kernel fallback is not allowed in strict mode: op={op}, reason={reason}, details={details}"
        )
    return event


def get_fallback_events() -> List[Dict[str, Any]]:
    """Shallow copies of the recorded fused-kernel fallback events (oldest first)."""
    return [dict(event) for event in _EVENTS]


def get_fallback_counts() -> Dict[Tuple[str, str], int]:
    """Copy of the per-``(op, reason)`` fallback counters."""
    return dict(_COUNTS)


def reset_fallback_events() -> None:
    """Clear the recorded fallback events and counters."""
    _EVENTS.clear()
    _COUNTS.clear()
