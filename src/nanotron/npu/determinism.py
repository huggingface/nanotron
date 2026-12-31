"""Deterministic execution configuration for Ascend NPU (P0-05).

Location (P1 rebuild)
---------------------
This module is the **only** implementation (v4.1 V4-01 removed the thin
``nanotron.determinism`` re-export; call ``nanotron.npu.determinism`` directly).  It
imports :mod:`nanotron.npu.device` (there is no ``nanotron.device`` any more) so that
:func:`nanotron.npu.bootstrap.install` can configure determinism before any NPU tensor
exists without a circular import.

Why this module exists
----------------------
On Ascend NPU several *backward* kernels reduce with a non-deterministic ordering by
default.  Measured on this repository (tiny Llama shapes, bf16, 5 independent
processes per experiment, ``torch.equal`` comparison):

======================================  ==================  ==========================
sub-operator                            default             deterministic
======================================  ==================  ==========================
``F.linear`` (qkv / MLP) fwd+bwd        10/10 pairs equal   10/10 pairs equal
``torch_npu.npu_rotary_mul`` fwd+bwd    10/10 pairs equal   10/10 pairs equal
``torch_npu.npu_fusion_attention`` bwd  **0/10** (dK, dV)   10/10 pairs equal
``npu_add_rms_norm`` bwd (dgamma)       **0/10** (dgamma)   10/10 pairs equal
======================================  ==================  ==========================

``dK``/``dV`` are the GQA head-group reduction of the fused attention backward and
``dgamma`` is the token reduction of the RMSNorm backward -- both classic
split-reduction patterns whose partial-sum order varies between launches.  The
forward outputs of both kernels are already deterministic.

``torch_npu.npu.set_deterministic_level(level)`` (CANN deterministic / strong
consistency) turns on the deterministic implementations and, as a side effect of the
public API, enables ``torch.use_deterministic_algorithms(True)``.  Both mechanisms
were verified to make every sub-operator bitwise stable.

Policy
------
* The active backend decides: on **NPU** deterministic training is enabled by
  default, on **CUDA/CPU nothing is touched** (the GPU branches keep their exact
  previous behaviour).
* Opt out with ``NANOTRON_NPU_DETERMINISTIC=0``.
* ``NANOTRON_NPU_DETERMINISTIC_LEVEL`` selects the CANN level (default ``2``).
* ``set_deterministic_level`` cannot be changed dynamically, so the configuration is
  applied exactly once, as early as possible, and the **read-back** values are kept
  in :func:`get_determinism_state` so callers can log / assert that it took effect.
"""

from __future__ import annotations

import os
import warnings
from typing import Any, Dict, Optional

import torch

from nanotron.npu.device import get_active_backend, import_torch_npu, is_npu_available

__all__ = [
    "DETERMINISM_ENV_VAR",
    "DETERMINISM_LEVEL_ENV_VAR",
    "DEFAULT_DETERMINISM_LEVEL",
    "configure_npu_determinism",
    "get_determinism_state",
    "is_determinism_enabled",
    "assert_determinism_enabled",
]


DETERMINISM_ENV_VAR = "NANOTRON_NPU_DETERMINISTIC"
DETERMINISM_LEVEL_ENV_VAR = "NANOTRON_NPU_DETERMINISTIC_LEVEL"
DEFAULT_DETERMINISM_LEVEL = 2

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})

_STATE: Dict[str, Any] = {
    "configured": False,
    "backend": get_active_backend(),
    "requested": None,
    "requested_level": None,
    "applied": False,
    "torch_deterministic_algorithms": None,
    "npu_deterministic_level": None,
    "source": None,
    "warnings": [],
}


def _parse_bool(raw: Optional[str]) -> Optional[bool]:
    """Parse ``NANOTRON_NPU_DETERMINISTIC`` (``None`` when unset or empty).

    Raises:
        nanotron.npu.bootstrap.NpuBootstrapError: the value is not a recognised boolean.
    """
    if raw is None:
        return None
    normalized = raw.strip().lower()
    if normalized == "":
        return None
    if normalized in _TRUE_VALUES:
        return True
    if normalized in _FALSE_VALUES:
        return False
    from nanotron.npu.bootstrap import NpuBootstrapError

    raise NpuBootstrapError(
        f"Invalid {DETERMINISM_ENV_VAR}={raw!r}: expected one of {sorted(_TRUE_VALUES | _FALSE_VALUES)}."
    )


def _parse_level(raw: Optional[str]) -> int:
    """Parse ``NANOTRON_NPU_DETERMINISTIC_LEVEL`` (defaults to ``2`` when unset or empty).

    Raises:
        nanotron.npu.bootstrap.NpuBootstrapError: the value is not an integer, or is not
            1 (deterministic) or 2 (strong).
    """
    if raw is None or raw.strip() == "":
        return DEFAULT_DETERMINISM_LEVEL
    try:
        level = int(raw.strip())
    except ValueError as exc:
        from nanotron.npu.bootstrap import NpuBootstrapError

        raise NpuBootstrapError(
            f"Invalid {DETERMINISM_LEVEL_ENV_VAR}={raw!r}: expected an integer 1 (deterministic) or 2 (strong)."
        ) from exc
    if level not in (1, 2):
        from nanotron.npu.bootstrap import NpuBootstrapError

        raise NpuBootstrapError(
            f"Invalid {DETERMINISM_LEVEL_ENV_VAR}={raw!r}: expected 1 (deterministic) or 2 (strong)."
        )
    return level


def _readback() -> None:
    """Read the *effective* switch values back from the runtime (proof of effect)."""
    _STATE["torch_deterministic_algorithms"] = bool(torch.are_deterministic_algorithms_enabled())
    torch_npu = import_torch_npu()
    if torch_npu is not None and hasattr(torch_npu, "npu"):
        try:
            _STATE["npu_deterministic_level"] = int(torch_npu.npu._get_deterministic_level())
        except Exception:  # pragma: no cover - read-back must never break training
            _STATE["npu_deterministic_level"] = None


def configure_npu_determinism() -> Dict[str, Any]:
    """Enable deterministic NPU execution (idempotent, no-op outside NPU).

    Returns the resulting state dictionary (a copy of :func:`get_determinism_state`).
    Calling it a second time is a no-op: ``set_deterministic_level`` does not support
    dynamic modification, so the first call wins.
    """
    if _STATE["configured"]:
        return get_determinism_state()

    requested = _parse_bool(os.environ.get(DETERMINISM_ENV_VAR))
    level = _parse_level(os.environ.get(DETERMINISM_LEVEL_ENV_VAR))
    _STATE["configured"] = True
    _STATE["requested"] = True if requested is None else requested
    _STATE["requested_level"] = level
    _STATE["source"] = "env" if requested is not None else "default"

    if not is_npu_available():
        # CUDA / CPU: nothing is touched, the GPU branches keep their exact behaviour.
        _STATE["applied"] = False
        _STATE["source"] = f"{_STATE['source']}:backend={_STATE['backend']}"
        return get_determinism_state()

    if not _STATE["requested"]:
        _STATE["applied"] = False
        _STATE["source"] = f"{_STATE['source']}:disabled"
        _readback()
        return get_determinism_state()

    torch_npu = import_torch_npu()
    if torch_npu is None:  # pragma: no cover - device.py already guards this
        raise RuntimeError("Active backend is NPU but `torch_npu` could not be imported.")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        torch_npu.npu.set_deterministic_level(level)
    _STATE["warnings"] = [str(w.message) for w in caught]
    _STATE["applied"] = True
    _readback()
    return get_determinism_state()


def get_determinism_state() -> Dict[str, Any]:
    """Copy of the current determinism state (proof that the switch took effect)."""
    state = dict(_STATE)
    state["warnings"] = list(_STATE["warnings"])
    return state


def is_determinism_enabled() -> bool:
    """True when deterministic execution was applied for the active backend."""
    return bool(_STATE["applied"])


def assert_determinism_enabled() -> Dict[str, Any]:
    """Raise unless deterministic execution is active and really took effect."""
    state = get_determinism_state()
    if not state["applied"]:
        raise AssertionError(f"NPU determinism is not active: {state}")
    if not state["torch_deterministic_algorithms"]:
        raise AssertionError(f"torch deterministic algorithms are not enabled: {state}")
    if state["npu_deterministic_level"] != state["requested_level"]:
        raise AssertionError(f"CANN deterministic level read-back mismatch: {state}")
    return state
