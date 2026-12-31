"""W20 -- NPU patches for ``nanotron.logging`` (P43 / P44 / **P45** / P46).

Targets (v3 §1.4 rows P43-P46)
------------------------------
=========  ==================  ==============================================================
id         kind                target
=========  ==================  ==============================================================
``P43``    WRAP-PROXY          ``logging/base.py::log_memory``
``P44``    WRAP-COERCE         ``logging/base.py::log_libraries_versions``
``P45``    **REPL**            ``logging/timers.py::TimerRecord.start`` / ``.end`` / ``.elapsed``
``P46``    WRAP-COERCE         ``logging/timers.py::Timers.__call__``
=========  ==================  ==============================================================

Why each one is needed on NPU
-----------------------------
* **P43** -- ``log_memory`` (``base.py:282``) reads ``torch.cuda.memory_allocated()`` /
  ``max_memory_allocated()`` / ``max_memory_reserved()`` and then calls
  ``torch.cuda.reset_peak_memory_stats()`` (``:292``).  On this host ``torch`` is a CPU build:
  the last one **raises** outright, so ``log_memory`` is unreachable without a patch.  The
  W11 call-scoped proxy resolves ``torch.cuda`` to the active device module (``torch.npu``),
  which implements all four -- zero copy of the upstream body.
* **P44** -- ``log_libraries_versions`` (``:418``) logs every library it imports.  The wrapper
  calls the upstream function **unchanged** (its ``import flash_attn`` keeps working through
  the W10 shadow shim and is never edited) and appends one extra ``torch_npu version`` line,
  so an NPU run is self-describing.
* **P45** -- ``TimerRecord.start`` / ``.end`` / ``.elapsed`` are hard-coded to
  ``torch.cuda.is_available()`` / ``torch.cuda.synchronize()`` / ``torch.cuda.Event``.  The
  activity dispatch is an ``if`` on a *method call result*, not a device literal, so the
  proxy cannot reach it: this is a **REPL**.  The NPU body is the upstream body with
  ``torch.cuda`` replaced by :func:`nanotron.npu.device.get_device_module` -- every other
  statement (the CPU fallback, the ``_cpu_total_time`` bookkeeping, the disabled / dummy
  short-circuits) is copied verbatim.
* **P46** -- ``Timers.__call__`` (``:222``) validates ``timer_type`` through
  ``TimerType(timer_type)``, which raises ``ValueError`` for anything that is not
  ``"cpu"`` / ``"cuda"``.  The wrapper binds the signature + ``apply_defaults()`` (so the
  ``timer_type: Union[TimerType, str] = TimerType.CUDA`` default is explicit) and accepts the
  NPU aliases ``"npu"`` / :data:`NPU_TIMER_TYPE`, mapping them onto ``TimerType.CUDA`` --
  the value the NPU-aware ``TimerRecord`` (P45) reads as "accelerator event timer".  The
  eight ``nanotron_timer(..., "cuda")`` call sites in ``trainer.py`` therefore need **zero**
  changes, and the upstream enum is never extended.

REPL drift protection (v4.1 V4-08 / W11b)
-----------------------------------------
``P45`` copies three upstream methods, so its registry entry pins an ``upstream_fingerprint``.
Because the fingerprint format addresses **one** symbol, the pinned symbol is
``TimerRecord.start``; the ``blob=`` component is the git blob id of the whole
``nanotron/logging/timers.py``, so a change to ``end`` / ``elapsed`` also trips
``repl-fingerprint-match`` (fail-fast, C7' / C17').

``elapsed`` is a ``property`` upstream and is re-installed as a ``property``.

Activation guard
----------------
Every entry point calls :func:`nanotron.npu.patches.require_npu_opt_in` **before** anything
else (in particular before ``torch`` / ``nanotron.logging.*`` are imported), so a CUDA/CPU
process is refused with :class:`~nanotron.npu.patches.PatchError` and nothing is patched.
This module is **torch-free at import time** (D1 ①, C2' / C4').

Multi-patch module
------------------
This module implements four registry ids, so it exposes the :data:`APPLYERS` mapping consumed
by :func:`nanotron.npu.patches.apply_patch`.
"""

from __future__ import annotations

import functools
import importlib
import inspect
import time
from typing import Any, Callable, Dict, Optional, Tuple

from nanotron.npu import coverage as _coverage
from nanotron.npu.patches import PatchError, require_npu_opt_in

__all__ = [
    "PATCH_IDS",
    "APPLYERS",
    "P43",
    "P44",
    "P45",
    "P46",
    "BASE_MODULE",
    "TIMERS_MODULE",
    "TIMER_RECORD_CLASS",
    "TIMERS_CLASS",
    "NPU_TIMER_TYPE",
    "NPU_TIMER_TYPE_ALIASES",
    "UPSTREAM_TARGETS",
    "REBOUND_EXPORTS",
    "coerce_timer_type",
    "npu_timer_record_start",
    "npu_timer_record_end",
    "npu_timer_record_elapsed",
    "apply_p43",
    "apply_p44",
    "apply_p45",
    "apply_p46",
    "apply",
    "is_applied",
]


P43 = "P43"
P44 = "P44"
P45 = "P45"
P46 = "P46"

#: registry ids implemented by this module, in apply order (P45 before P46: the coercion only
#: makes sense once ``TimerRecord`` reads ``TimerType.CUDA`` as "accelerator event timer").
PATCH_IDS = (P43, P44, P45, P46)

BASE_MODULE = "nanotron.logging.base"
TIMERS_MODULE = "nanotron.logging.timers"
TIMER_RECORD_CLASS = "TimerRecord"
TIMERS_CLASS = "Timers"
#: package that re-exports ``log_memory`` / ``log_libraries_versions`` by name.
LOGGING_PACKAGE = "nanotron.logging"

#: Sentinel accepted by the patched ``Timers.__call__`` (v3 §1.4 P46: "TimerType.NPU needs no
#: new member (use a sentinel)").  It is deliberately **not** added to the upstream enum.
NPU_TIMER_TYPE = "npu"
#: string aliases that mean "accelerator event timer" on NPU.
NPU_TIMER_TYPE_ALIASES: Tuple[str, ...] = ("npu",)

#: Marker attribute stamped on every wrapper installed by this module.
_PATCH_MARK = "__nanotron_npu_patch__"

#: ``patch id -> the upstream object that was replaced / wrapped`` (audit + test evidence).
UPSTREAM_TARGETS: "Dict[str, Any]" = {}

#: ``patch id -> tuple of "module.attribute" re-exports that were re-bound``.
REBOUND_EXPORTS: "Dict[str, Tuple[str, ...]]" = {}


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def _import(module_name: str, patch_id: str) -> Any:
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:  # pragma: no cover - defensive
        raise PatchError(f"{patch_id}: target module {module_name} is not importable: {exc}") from exc


def _rebind_exports(
    patch_id: str,
    upstream: Any,
    replacement: Any,
    targets: Tuple[Tuple[str, str], ...],
) -> Tuple[str, ...]:
    """Re-bind ``module.attribute`` re-exports that still point at ``upstream``."""
    rebound = []
    for module_name, attribute in targets:
        try:
            module = importlib.import_module(module_name)
        except ImportError as exc:
            raise PatchError(
                f"{patch_id}: cannot import {module_name} to re-bind its `{attribute}` re-export "
                f"({exc}); refusing to apply a patch that would be a silent no-op on the training path"
            ) from exc
        if getattr(module, attribute, None) is upstream:
            setattr(module, attribute, replacement)
            rebound.append(f"{module_name}.{attribute}")
    REBOUND_EXPORTS[patch_id] = tuple(rebound)
    return REBOUND_EXPORTS[patch_id]


# --------------------------------------------------------------------------- #
# P43 -- log_memory (WRAP-PROXY)
# --------------------------------------------------------------------------- #


def apply_p43() -> None:
    """Route ``log_memory`` through the W11 proxy (idempotent, zero copy).

    Covers the four ``torch.cuda`` calls of ``base.py:285-292`` -- including
    ``torch.cuda.reset_peak_memory_stats()``, which raises on this host's CPU torch build and
    therefore makes the unpatched ``log_memory`` unreachable.
    """
    require_npu_opt_in(P43)
    from nanotron.npu.patches._torch_proxy import wrap_call

    module = _import(BASE_MODULE, P43)
    current = getattr(module, "log_memory", None)
    if current is None:
        raise PatchError(f"{P43}: {BASE_MODULE} does not provide log_memory()")
    if getattr(current, _PATCH_MARK, None) == P43:
        return
    UPSTREAM_TARGETS[P43] = current
    wrapper = wrap_call(current, module=module)
    setattr(wrapper, _PATCH_MARK, P43)
    wrapper.__nanotron_npu_wrapped__ = current  # type: ignore[attr-defined]
    module.log_memory = wrapper  # type: ignore[assignment]
    _rebind_exports(
        P43,
        current,
        wrapper,
        ((LOGGING_PACKAGE, "log_memory"), ("nanotron.trainer", "log_memory")),
    )


# --------------------------------------------------------------------------- #
# P44 -- log_libraries_versions (after-append wrapper)
# --------------------------------------------------------------------------- #


def _append_torch_npu_version(logger: Any) -> Optional[str]:
    """Log one extra ``torch_npu version`` line after the upstream output."""
    import logging as _stdlib_logging

    from nanotron import distributed as dist
    from nanotron.logging.base import log_rank
    from nanotron.npu.device import import_torch_npu

    torch_npu = import_torch_npu()
    version = getattr(torch_npu, "__version__", None) if torch_npu is not None else None
    if version is None:
        from nanotron.npu import fallback as _fallback

        _fallback.record_fallback(
            "log_libraries_versions",
            "torch_npu is not importable, the torch_npu version line was skipped",
        )
    if dist.get_rank() == 0:
        log_rank(
            f"torch_npu version: {version}",
            logger=logger,
            level=_stdlib_logging.INFO,
            rank=0,
        )
    return version


def apply_p44() -> None:
    """Append a ``torch_npu version`` line after the upstream ``log_libraries_versions``.

    The upstream function (and its ``import flash_attn``) is **never edited**: it is called
    first, unchanged, and only then is the extra line logged.
    """
    require_npu_opt_in(P44)
    module = _import(BASE_MODULE, P44)
    current = getattr(module, "log_libraries_versions", None)
    if current is None:
        raise PatchError(f"{P44}: {BASE_MODULE} does not provide log_libraries_versions()")
    if getattr(current, _PATCH_MARK, None) == P44:
        return
    UPSTREAM_TARGETS[P44] = current

    @functools.wraps(current)
    def wrapper(logger: Any, *args: Any, **kwargs: Any) -> Any:
        require_npu_opt_in(P44)
        _coverage.record_hit(P44)  # L3 observability (additive)
        result = current(logger, *args, **kwargs)
        _append_torch_npu_version(logger)
        return result

    setattr(wrapper, _PATCH_MARK, P44)
    wrapper.__nanotron_npu_wrapped__ = current  # type: ignore[attr-defined]
    module.log_libraries_versions = wrapper  # type: ignore[assignment]
    _rebind_exports(
        P44,
        current,
        wrapper,
        ((LOGGING_PACKAGE, "log_libraries_versions"), ("nanotron.trainer", "log_libraries_versions")),
    )


# --------------------------------------------------------------------------- #
# P45 -- TimerRecord.start / .end / .elapsed (REPL)
# --------------------------------------------------------------------------- #


def npu_timer_record_start(self: Any) -> Any:
    """NPU replacement of ``TimerRecord.start`` (upstream ``timers.py:57-81``).

    Identical to upstream except that the accelerator module comes from
    :func:`nanotron.npu.device.get_device_module` instead of the hard-coded ``torch.cuda``.
    """
    from nanotron.logging.timers import TimerType
    from nanotron.logging.timers import logger as _logger
    from nanotron.npu.device import get_device_module

    _coverage.record_hit(P45)  # L3 observability (additive)
    if self.name == "dummy" or not self.enabled:  # disabled
        return self

    if self.running:
        _logger.warning(f"Timer '{self.name}' already running. Restarting.")

    device_module = get_device_module()
    if self.timer_type == TimerType.CUDA:
        if device_module.is_available():
            # Synchronize before starting timing if requested
            if self.cuda_sync:
                device_module.synchronize()
            # Create a new start event - we'll create the end event when end() is called
            self._current_start_event = device_module.Event(enable_timing=True)
            self._current_start_event.record()
        else:
            _logger.warning("CUDA timer requested but CUDA is not available. Falling back to CPU timer.")
            self.timer_type = TimerType.CPU
            self.start_time = time.time()
    else:
        self.start_time = time.time()

    self.running = True
    return self


def npu_timer_record_end(self: Any) -> None:
    """NPU replacement of ``TimerRecord.end`` (upstream ``timers.py:83-115``)."""
    from nanotron.logging.timers import TimerType
    from nanotron.logging.timers import logger as _logger
    from nanotron.npu.device import get_device_module

    _coverage.record_hit(P45)  # L3 observability (additive)
    if self.name == "dummy" or not self.enabled:  # disabled
        return

    if not self.running:
        _logger.warning(f"Timer '{self.name}' was not running. Ignoring end call.")
        return

    device_module = get_device_module()
    if self.timer_type == TimerType.CUDA:
        if device_module.is_available() and self._current_start_event is not None:
            # Synchronize before ending timing if requested
            if self.cuda_sync:
                device_module.synchronize()
            # Create and record an end event
            end_event = device_module.Event(enable_timing=True)
            end_event.record()

            # Store the start/end event pair for later querying
            self._cuda_events.append((self._current_start_event, end_event))
            self._current_start_event = None
        else:
            _logger.warning("CUDA timer end called but CUDA events are not available.")
            self.timer_type = TimerType.CPU
            self.end_time = time.time()
            self._cpu_total_time += self.end_time - self.start_time
    else:
        self.end_time = time.time()
        self._cpu_total_time += self.end_time - self.start_time

    self.call_count += 1
    self.running = False


def npu_timer_record_elapsed(self: Any) -> float:
    """NPU replacement of the ``TimerRecord.elapsed`` property (upstream ``timers.py:127-156``)."""
    from nanotron.logging.timers import TimerType
    from nanotron.npu.device import get_device_module

    _coverage.record_hit(P45)  # L3 observability (additive)
    device_module = get_device_module()
    if not self.running:
        if self.timer_type == TimerType.CPU:
            return self.end_time - self.start_time

        # For CUDA timers, we need to synchronize to get the last elapsed time
        if not self._cuda_events:
            return 0.0

        # Get the last event pair
        start_event, end_event = self._cuda_events[-1]
        end_event.synchronize()  # Make sure the event is complete
        return start_event.elapsed_time(end_event) / 1000.0  # Convert ms to sec

    # Timer is still running
    if self.timer_type == TimerType.CUDA:
        if device_module.is_available() and self._current_start_event is not None:
            # Create a temporary end event to measure elapsed time so far
            if self.cuda_sync:
                device_module.synchronize()
            tmp_end_event = device_module.Event(enable_timing=True)
            tmp_end_event.record()
            tmp_end_event.synchronize()
            return self._current_start_event.elapsed_time(tmp_end_event) / 1000.0
        else:
            return time.time() - self.start_time
    else:
        return time.time() - self.start_time


def apply_p45() -> None:
    """Replace ``TimerRecord.start`` / ``.end`` / ``.elapsed`` with the NPU versions (idempotent)."""
    require_npu_opt_in(P45)
    module = _import(TIMERS_MODULE, P45)
    cls = getattr(module, TIMER_RECORD_CLASS, None)
    if cls is None:
        raise PatchError(f"{P45}: {TIMERS_MODULE} does not provide {TIMER_RECORD_CLASS}")
    if getattr(cls.start, _PATCH_MARK, None) == P45:
        return

    UPSTREAM_TARGETS[f"{P45}:start"] = cls.__dict__.get("start")
    UPSTREAM_TARGETS[f"{P45}:end"] = cls.__dict__.get("end")
    UPSTREAM_TARGETS[f"{P45}:elapsed"] = cls.__dict__.get("elapsed")

    for name, replacement in (("start", npu_timer_record_start), ("end", npu_timer_record_end)):
        setattr(replacement, _PATCH_MARK, P45)
        setattr(replacement, "__nanotron_npu_wrapped__", UPSTREAM_TARGETS[f"{P45}:{name}"])
        setattr(cls, name, replacement)
    elapsed = npu_timer_record_elapsed
    setattr(elapsed, _PATCH_MARK, P45)
    elapsed.__nanotron_npu_wrapped__ = UPSTREAM_TARGETS[f"{P45}:elapsed"]  # type: ignore[attr-defined]
    # ``elapsed`` is a property upstream and must stay one.
    setattr(cls, "elapsed", property(elapsed))


# --------------------------------------------------------------------------- #
# P46 -- Timers.__call__ (WRAP-COERCE)
# --------------------------------------------------------------------------- #


def coerce_timer_type(value: Any) -> Any:
    """Map the NPU timer aliases onto ``TimerType.CUDA``; everything else is untouched.

    ``TimerType.CUDA`` is what the NPU-aware ``TimerRecord`` (P45) reads as "accelerator event
    timer", so no enum member has to be added upstream.  An unknown string still raises inside
    the upstream ``TimerType(timer_type)`` -- the wrapper never swallows a typo.
    """
    if isinstance(value, str) and value.strip().lower() in NPU_TIMER_TYPE_ALIASES:
        from nanotron.logging.timers import TimerType

        return TimerType.CUDA
    return value


def apply_p46() -> None:
    """Coerce ``timer_type`` of ``Timers.__call__`` (bind + apply defaults, idempotent).

    The same applier also installs a **tolerant** ``Timers.__new__``: upstream declares
    ``def __new__(cls)`` (``timers.py:201``), so the frozen v3 §2 W20 acceptance command
    ``t = Timers('x')`` raises ``TypeError: Timers.__new__() takes 1 positional argument but 2
    were given`` on base -- **before** any NPU patch is involved.  The replacement simply
    forwards to the upstream ``__new__`` (ignoring the extra arguments), so the singleton
    semantics are byte-for-byte the upstream ones and ``Timers()`` keeps working.  This is a
    strict widening, NPU-only, with **zero** upstream file change.
    """
    require_npu_opt_in(P46)
    module = _import(TIMERS_MODULE, P46)
    cls = getattr(module, TIMERS_CLASS, None)
    if cls is None:
        raise PatchError(f"{P46}: {TIMERS_MODULE} does not provide {TIMERS_CLASS}")
    current = cls.__dict__.get("__call__")
    if current is None:
        raise PatchError(f"{P46}: {TIMERS_CLASS} does not define __call__")
    if getattr(current, _PATCH_MARK, None) == P46:
        return
    UPSTREAM_TARGETS[P46] = current
    signature = inspect.signature(current)

    @functools.wraps(current)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        require_npu_opt_in(P46)
        _coverage.record_hit(P46)  # L3 observability (additive)
        bound = signature.bind(self, *args, **kwargs)
        # G-E: without apply_defaults() the ``timer_type=TimerType.CUDA`` default stays
        # implicit and the coercion would be a silent no-op for the default call form.
        bound.apply_defaults()
        if "timer_type" in bound.arguments:
            bound.arguments["timer_type"] = coerce_timer_type(bound.arguments["timer_type"])
        return current(*bound.args, **bound.kwargs)

    setattr(wrapper, _PATCH_MARK, P46)
    wrapper.__nanotron_npu_wrapped__ = current  # type: ignore[attr-defined]
    setattr(cls, "__call__", wrapper)

    # tolerant ``__new__`` (see docstring) -- forwards to the upstream implementation.
    upstream_new = cls.__dict__.get("__new__")
    if upstream_new is not None and getattr(upstream_new, _PATCH_MARK, None) != P46:
        UPSTREAM_TARGETS[f"{P46}:__new__"] = upstream_new

        @functools.wraps(upstream_new)
        def tolerant_new(target_cls: Any, *args: Any, **kwargs: Any) -> Any:
            return upstream_new(target_cls)

        setattr(tolerant_new, _PATCH_MARK, P46)
        tolerant_new.__nanotron_npu_wrapped__ = upstream_new  # type: ignore[attr-defined]
        setattr(cls, "__new__", staticmethod(tolerant_new))


# --------------------------------------------------------------------------- #
# applier wiring
# --------------------------------------------------------------------------- #

#: registry id -> applier, consumed by :func:`nanotron.npu.patches.apply_patch`.
APPLYERS: "Dict[str, Callable[[], None]]" = {
    P43: apply_p43,
    P44: apply_p44,
    P45: apply_p45,
    P46: apply_p46,
}


def apply(patch_id: Optional[str] = None) -> None:
    """Apply one (or every) patch of this module -- convenience entry point."""
    ids = PATCH_IDS if patch_id is None else (patch_id,)
    for entry_id in ids:
        applier = APPLYERS.get(entry_id)
        if applier is None:
            raise PatchError(f"unknown patch id {entry_id!r} (known: {list(PATCH_IDS)})")
        applier()


def is_applied(patch_id: str) -> bool:
    """True when the NPU version is the live target of ``patch_id``.

    Safe on any process: a target module that cannot be imported simply means "not applied".
    """
    try:
        if patch_id in (P43, P44):
            module = _import(BASE_MODULE, patch_id)
            attribute = "log_memory" if patch_id == P43 else "log_libraries_versions"
            return getattr(getattr(module, attribute, None), _PATCH_MARK, None) == patch_id
        if patch_id == P45:
            module = _import(TIMERS_MODULE, P45)
            cls = getattr(module, TIMER_RECORD_CLASS)
            return (
                getattr(cls.start, _PATCH_MARK, None) == P45
                and getattr(cls.end, _PATCH_MARK, None) == P45
                and isinstance(cls.__dict__.get("elapsed"), property)
                and getattr(cls.__dict__["elapsed"].fget, _PATCH_MARK, None) == P45
            )
        if patch_id == P46:
            module = _import(TIMERS_MODULE, P46)
            cls = getattr(module, TIMERS_CLASS)
            return getattr(cls.__dict__.get("__call__"), _PATCH_MARK, None) == P46
    except PatchError:
        return False
    raise PatchError(f"unknown patch id {patch_id!r} (known: {list(PATCH_IDS)})")
