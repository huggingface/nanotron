"""Accelerator backend resolution for CUDA / Ascend NPU (A01/A04, A15/A17, P0-02).

Location (P1 rebuild)
---------------------
This module is the **only** implementation (v4.1 V4-01 removed the thin ``nanotron.device``
re-export; call ``nanotron.npu.device`` directly).  It is imported lazily by
:func:`nanotron.npu.bootstrap.install` and only in an explicitly opted-in NPU process, so
that ``import nanotron`` stays free of ``torch`` / ``torch_npu``.  **D3: the
auto-detection semantics below are unchanged** -- ``resolve_backend()`` still returns
``"npu"`` when the host exposes a usable NPU and the env var is unset, but v4.1 V4-03
makes that probe **inert**: it never triggers an activation and never raises.

This module is the **single entry point** that decides which accelerator backend a
nanotron process uses.  Every other module must ask here instead of probing
``torch_npu`` / ``torch.npu.is_available()`` on its own.

Resolution rules (``NANOTRON_DEVICE`` environment variable)
-----------------------------------------------------------
===============================  ==========================
``NANOTRON_DEVICE``              active backend
===============================  ==========================
``cuda``                         ``"cuda"`` (forced)
``npu``                          ``"npu"``  (forced)
unset / empty                    ``"npu"`` when the host exposes a
                                 usable NPU, else ``"cuda"``
anything else                    :class:`InvalidBackendError`
                                 raised on first backend use
===============================  ==========================

Core semantics (P0-02)
----------------------
* :func:`is_npu_available` answers "**is the active backend NPU**", *not* "does this
  host have an NPU installed".  An explicit ``NANOTRON_DEVICE=cuda`` therefore keeps
  the whole process on the CUDA path even when ``torch_npu`` / ``npu-smi`` exist.
* Explicit selection wins over host auto-detection, and an invalid value fails fast
  instead of silently falling back.
* Anything that can dispatch **per tensor** must branch on ``tensor.device.type``
  (see :func:`is_npu_tensor`) and must not consult the process-wide backend.
* The process-wide backend is only for initialisation that cannot be deferred
  (device module, distributed backend, RNG, timers, pin-memory defaults).

Import-guard semantics (P1-01)
------------------------------
Every *centralised* ``torch_npu`` probe in the repository goes through this module and
tolerates :data:`_PROBE_EXCEPTIONS` (``ImportError`` / ``RuntimeError`` / ``OSError`` /
``AttributeError``) -- a missing wheel, a broken CANN install (the classic
``OSError: libascend_hal.so: cannot open shared object file``) or a torch build without
the ``npu`` submodule all mean "no usable NPU here".  Business calls into NPU kernels
must **not** be swallowed by that policy.  The three boundaries are:

=========================================  =====================================
state                                      outcome
=========================================  =====================================
``NANOTRON_DEVICE`` unset + broken         probe fails -> auto-detect -> ``"cuda"``.
``torch_npu``                              The process **never aborts at import**;
                                           the CUDA/CPU path stays usable.
``NANOTRON_DEVICE=npu`` + broken           :class:`NpuBackendUnavailableError`
``torch_npu``                              raised on first backend use -- an explicit
                                           request is never silently downgraded
                                           to CUDA.
``NANOTRON_DEVICE`` invalid                :class:`InvalidBackendError` raised on
                                           first backend use (unchanged).
=========================================  =====================================
"""

from __future__ import annotations

import importlib
import os
from typing import Optional

import torch

__all__ = [
    "BACKEND_ENV_VAR",
    "VALID_BACKENDS",
    "InvalidBackendError",
    "NpuBackendUnavailableError",
    "ACTIVE_BACKEND",
    "get_active_backend",
    "resolve_backend",
    "is_npu_available",
    "is_cuda_available",
    "npu_hardware_available",
    "import_torch_npu",
    "import_torch_npu_submodule",
    "is_npu_tensor",
    "get_device_module",
    "get_device_str",
    "get_device",
    "device_guard",
]


BACKEND_ENV_VAR = "NANOTRON_DEVICE"
VALID_BACKENDS = ("cuda", "npu")

# Every exception an accelerator probe is allowed to raise on a host that simply
# does not have the accelerator (missing wheel, broken CANN install, torch build
# without the ``npu`` submodule, ...).  Probing must never crash the process.
_PROBE_EXCEPTIONS = (ImportError, RuntimeError, OSError, AttributeError)


class InvalidBackendError(ValueError):
    """``NANOTRON_DEVICE`` holds a value outside :data:`VALID_BACKENDS`."""


class NpuBackendUnavailableError(RuntimeError):
    """``NANOTRON_DEVICE=npu`` was requested explicitly but ``torch_npu`` is unusable.

    P1-01: an *explicit* NPU request must never be silently downgraded to CUDA, so a
    broken / missing ``torch_npu`` install aborts here with a clear message instead of
    surfacing later as a confusing CUDA/NPU mismatch.  Auto-detection (env unset)
    never raises -- it simply resolves to ``"cuda"``.
    """


def _import_torch_npu():
    """Import ``torch_npu`` (registers ``torch.npu``); ``None`` when unavailable."""
    try:
        import torch_npu  # noqa: F401  (registers the ``torch.npu`` device module)
    except _PROBE_EXCEPTIONS:
        return None
    return torch_npu


def import_torch_npu():
    """Public wrapper around :func:`_import_torch_npu` for other modules.

    Returns the ``torch_npu`` module or ``None``.  Callers that only need the NPU
    fused-op symbols should gate on :func:`is_npu_available` first so an explicit
    CUDA process never loads the Ascend runtime.

    P1-01: this is the **single** centralised probe.  Modules must not re-implement a
    local ``try: import torch_npu / except ImportError`` -- a broken install raises
    ``OSError`` (not ``ImportError``) and would abort the CUDA/CPU fallback.
    """
    return _import_torch_npu()


def import_torch_npu_submodule(dotted: str):
    """Return ``torch_npu.<dotted>`` (e.g. ``"profiler"``, ``"optim"``) or ``None``.

    P1-01: same exception policy as :func:`import_torch_npu`, so a partially broken
    ``torch_npu`` install cannot abort a CUDA/CPU process at a diagnostic call site.
    """
    module = _import_torch_npu()
    if module is None:
        return None
    try:
        return importlib.import_module(f"torch_npu.{dotted}")
    except _PROBE_EXCEPTIONS:
        return getattr(module, dotted, None)


def npu_hardware_available() -> bool:
    """Host-level probe: does this machine expose a usable Ascend NPU?

    Independent of :data:`BACKEND_ENV_VAR` -- this is *hardware* detection, used by
    :func:`resolve_backend` for the auto mode and available for diagnostics.  It
    never raises: any :data:`_PROBE_EXCEPTIONS` failure means "no NPU here".
    """
    if _import_torch_npu() is None:
        return False
    npu_module = getattr(torch, "npu", None)
    if npu_module is None:
        return False
    try:
        return bool(npu_module.is_available())
    except _PROBE_EXCEPTIONS:
        return False


def _parse_backend_env(raw: Optional[str]) -> Optional[str]:
    """Normalise the env value; ``None`` means "not set, use auto-detection"."""
    if raw is None:
        return None
    normalized = raw.strip().lower()
    if normalized == "":
        # `NANOTRON_DEVICE=` behaves like "unset" (mirrors bash `${NANOTRON_DEVICE:-}`).
        return None
    if normalized not in VALID_BACKENDS:
        raise InvalidBackendError(
            f"Invalid {BACKEND_ENV_VAR}={raw!r}: expected one of " f"{', '.join(repr(b) for b in VALID_BACKENDS)}."
        )
    return normalized


_UNSET = object()


def resolve_backend(env_value=_UNSET) -> str:
    """Resolve the backend name without touching the cached :data:`ACTIVE_BACKEND`.

    Args:
        env_value: value to resolve.  Omit it to read ``NANOTRON_DEVICE`` from the
            environment; pass ``None`` (or ``""``) to force auto-detection.

    Returns:
        ``"cuda"`` or ``"npu"``.

    Raises:
        InvalidBackendError: the requested value is not a valid backend.
    """
    raw = os.environ.get(BACKEND_ENV_VAR) if env_value is _UNSET else env_value
    explicit = _parse_backend_env(raw)
    if explicit is not None:
        return explicit
    return "npu" if npu_hardware_available() else "cuda"


# Lazily resolved on the first backend use (importing this module does **not** parse
# ``NANOTRON_DEVICE``, probe the hardware or raise): an invalid value / an explicit
# ``npu`` request with a broken ``torch_npu`` fails on first use instead of at import
# time.  ``_EXPLICIT_BACKEND`` records whether the value came from the environment
# (P1-01: only an *explicit* ``npu`` request is allowed to hard-fail on a broken install).
_INITIALIZED: bool = False
_EXPLICIT_BACKEND: Optional[str] = None
_ACTIVE_BACKEND: Optional[str] = None
_TORCH_NPU = None


def _ensure_initialized() -> str:
    """Resolve and cache the active backend on first use (never runs at import time)."""
    global _INITIALIZED, _EXPLICIT_BACKEND, _ACTIVE_BACKEND, _TORCH_NPU
    if _INITIALIZED and _ACTIVE_BACKEND is not None:
        return _ACTIVE_BACKEND

    explicit = _parse_backend_env(os.environ.get(BACKEND_ENV_VAR))
    active = resolve_backend()
    torch_npu = _import_torch_npu() if active == "npu" else None

    # P1-01 semantic boundary: ``NANOTRON_DEVICE=npu`` + broken ``torch_npu`` -> explicit
    # error (never a silent CUDA fallback).  With the env unset the probe above already
    # resolved to ``"cuda"``, so the CUDA/CPU path is never blocked.
    if explicit == "npu" and torch_npu is None:
        raise NpuBackendUnavailableError(
            f"{BACKEND_ENV_VAR}=npu was requested explicitly but `torch_npu` could not be imported "
            "(missing wheel, broken CANN install / OSError, or a torch build without the `npu` submodule). "
            "Fix the torch_npu installation, or set NANOTRON_DEVICE=cuda to run on CUDA/CPU."
        )

    _EXPLICIT_BACKEND = explicit
    _ACTIVE_BACKEND = active
    _TORCH_NPU = torch_npu
    _INITIALIZED = True
    return active


def __getattr__(name: str):
    if name == "ACTIVE_BACKEND":
        _ensure_initialized()
        return _ACTIVE_BACKEND
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def get_active_backend() -> str:
    """Active accelerator backend for this process (``"cuda"`` / ``"npu"``)."""
    return _ensure_initialized()


def is_npu_available() -> bool:
    """True when the **active backend** is Ascend NPU.

    This is deliberately *not* "the host has an NPU": with ``NANOTRON_DEVICE=cuda``
    it returns ``False`` even on a machine where ``torch_npu`` is installed.
    """
    return _ensure_initialized() == "npu"


def is_cuda_available() -> bool:
    """True when the **active backend** is CUDA."""
    return _ensure_initialized() == "cuda"


def is_npu_tensor(tensor) -> bool:
    """Per-tensor dispatch predicate: ``True`` only for a real NPU tensor.

    Call sites that can dispatch per tensor must use this (or ``tensor.device.type``)
    instead of :func:`is_npu_available`, so a CUDA/CPU tensor never enters an NPU
    kernel on a mixed host.
    """
    device = getattr(tensor, "device", None)
    return device is not None and getattr(device, "type", None) == "npu"


def get_device_module():
    """Return the torch device module of the active backend (``torch.npu`` / ``torch.cuda``)."""
    active = _ensure_initialized()
    if active == "npu":
        if _TORCH_NPU is None and _import_torch_npu() is None:
            raise NpuBackendUnavailableError(
                f"{BACKEND_ENV_VAR}=npu was requested but `torch_npu` could not be imported; "
                "install torch_npu or set NANOTRON_DEVICE=cuda."
            )
        return torch.npu
    return torch.cuda


def get_device_str() -> str:
    """Device type string for tensor factories / ``.to(...)`` calls (``"npu"`` / ``"cuda"``)."""
    return _ensure_initialized()


def get_device() -> torch.device:
    """Default accelerator device object (``torch.device("npu")`` / ``torch.device("cuda")``)."""
    return torch.device(_ensure_initialized())


def device_guard(device_index: int):
    """``torch.npu.device(i)`` / ``torch.cuda.device(i)`` for the active backend."""
    return get_device_module().device(device_index)
