"""W19 -- NPU patches for ``nanotron.helpers`` (P39 / P40 / **P41**).

Targets (v3 §1.4 rows P39-P41)
------------------------------
=========  ==================  ====================================================
id         kind                target
=========  ==================  ====================================================
``P39``    WRAP-PROXY          ``helpers.py::test_all_pair_to_pair``
``P40``    WRAP-PROXY          ``helpers.py::create_table_log``
``P41``    **REPL**            ``helpers.py::get_profiler``
=========  ==================  ====================================================

Why each one is needed on NPU
-----------------------------
* **P39** -- ``test_all_pair_to_pair`` allocates its throughput buffer with
  ``torch.zeros((...), dtype=torch.uint8, device=torch.device("cuda"))`` (``helpers.py:592``,
  the ``torch.device`` **value form** of v4.1 G-F) and synchronises / frees through
  ``torch.cuda.synchronize()`` (``:595``, ``:600``) and ``torch.cuda.empty_cache()``
  (``:604``).  The W11 call-scoped proxy rewrites the device object and resolves
  ``torch.cuda`` to ``torch.npu`` -- zero copy of the upstream body.
* **P40** -- ``create_table_log`` reads ``torch.cuda.device_count()`` (``:635``) and
  ``torch.cuda.max_memory_allocated()`` / ``max_memory_reserved()`` (``:643``, ``:644``).
  Same mechanism, zero copy.
* **P41** -- ``get_profiler`` (``:498``) builds ``torch.profiler.profile`` with
  ``activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]``.  The activity list is a
  **plain list of enum members**, which neither the device-literal rewriter nor a
  ``torch.cuda -> torch.npu`` attribute mapping can reach, so this one is a **REPL**
  (v3 §1.4 row P41).  The NPU implementation uses ``torch_npu.profiler``'s own
  ``profile`` / ``ProfilerActivity`` (``CPU`` + ``NPU``) / ``schedule`` /
  ``tensorboard_trace_handler``; when ``torch_npu.profiler`` is unavailable the patch
  **refuses loudly** (``PatchError``) instead of silently returning a null profiler.

REPL drift protection (v4.1 V4-08 / W11b)
-----------------------------------------
``P41`` copies the upstream body, so its registry entry pins an ``upstream_fingerprint``
(git blob id of ``nanotron/helpers.py`` + AST digest of ``get_profiler``);
``bootstrap.selfcheck`` (``repl-fingerprint-match``) fails fast when the upstream drifts.

Import-time captures
--------------------
``nanotron.trainer`` captures ``get_profiler`` by name
(``from nanotron.helpers import ... get_profiler ...``), so :func:`apply_p41` re-binds that
re-export -- but only while it still is the *same* upstream object.

Activation guard
----------------
Every entry point calls :func:`nanotron.npu.patches.require_npu_opt_in` **before** anything
else (in particular before ``torch`` / ``nanotron.helpers`` are imported), so a CUDA/CPU
process is refused with :class:`~nanotron.npu.patches.PatchError` and nothing is patched.
This module is **torch-free at import time** (D1 ①, C2' / C4').

Multi-patch module
------------------
This module implements three registry ids, so it exposes the :data:`APPLYERS` mapping
consumed by :func:`nanotron.npu.patches.apply_patch`.
"""

from __future__ import annotations

import importlib
from typing import Any, Callable, Dict, Optional, Tuple

from nanotron.npu import coverage as _coverage
from nanotron.npu.patches import PatchError, require_npu_opt_in

__all__ = [
    "PATCH_IDS",
    "APPLYERS",
    "P39",
    "P40",
    "P41",
    "TARGET_MODULE",
    "UPSTREAM_TARGETS",
    "REBOUND_EXPORTS",
    "npu_get_profiler",
    "apply_p39",
    "apply_p40",
    "apply_p41",
    "apply",
    "is_applied",
]


P39 = "P39"
P40 = "P40"
P41 = "P41"

#: registry ids implemented by this module, in apply order.
PATCH_IDS = (P39, P40, P41)

TARGET_MODULE = "nanotron.helpers"

#: Marker attribute stamped on every wrapper installed by this module.
_PATCH_MARK = "__nanotron_npu_patch__"

#: ``patch id -> the upstream object that was replaced / wrapped`` (audit + test evidence).
UPSTREAM_TARGETS: "Dict[str, Any]" = {}

#: ``patch id -> tuple of "module.attribute" re-exports that were re-bound``.
REBOUND_EXPORTS: "Dict[str, Tuple[str, ...]]" = {}


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def _target_module(patch_id: str) -> Any:
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError as exc:  # pragma: no cover - defensive
        raise PatchError(f"{patch_id}: target module {TARGET_MODULE} is not importable: {exc}") from exc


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


def _install_proxy_wrapper(patch_id: str, attribute: str) -> Any:
    """Wrap ``nanotron.helpers.<attribute>`` with the W11 call-scoped proxy (idempotent)."""
    require_npu_opt_in(patch_id)
    from nanotron.npu.patches._torch_proxy import wrap_call

    module = _target_module(patch_id)
    current = getattr(module, attribute, None)
    if current is None:
        raise PatchError(f"{patch_id}: {TARGET_MODULE} does not provide {attribute}()")
    if getattr(current, _PATCH_MARK, None) == patch_id:
        return None
    UPSTREAM_TARGETS[patch_id] = current
    wrapper = wrap_call(current, module=module)
    setattr(wrapper, _PATCH_MARK, patch_id)
    wrapper.__nanotron_npu_wrapped__ = current  # type: ignore[attr-defined]
    setattr(module, attribute, wrapper)
    return wrapper


# --------------------------------------------------------------------------- #
# P39 -- test_all_pair_to_pair (WRAP-PROXY)
# --------------------------------------------------------------------------- #


def apply_p39() -> None:
    """Route ``test_all_pair_to_pair`` through the W11 proxy (idempotent, zero copy).

    Covers ``helpers.py:592`` ``device=torch.device("cuda")`` (value form, G-F) plus the
    ``torch.cuda.synchronize()`` / ``torch.cuda.empty_cache()`` calls at ``:595`` / ``:600`` /
    ``:604`` (the proxy resolves ``torch.cuda`` to the active device module).
    """
    _install_proxy_wrapper(P39, "test_all_pair_to_pair")


# --------------------------------------------------------------------------- #
# P40 -- create_table_log (WRAP-PROXY)
# --------------------------------------------------------------------------- #


def apply_p40() -> None:
    """Route ``create_table_log`` through the W11 proxy (idempotent, zero copy).

    Covers ``helpers.py:635`` ``torch.cuda.device_count()`` and ``:643`` / ``:644``
    ``torch.cuda.max_memory_allocated()`` / ``max_memory_reserved()``.
    """
    _install_proxy_wrapper(P40, "create_table_log")


# --------------------------------------------------------------------------- #
# P41 -- get_profiler (REPL)
# --------------------------------------------------------------------------- #


def npu_get_profiler(config: Any) -> Any:
    """NPU replacement of ``nanotron.helpers.get_profiler``.

    Mirrors the upstream body one-to-one; the only difference is that the profiler comes from
    ``torch_npu.profiler`` with ``activities=[ProfilerActivity.CPU, ProfilerActivity.NPU]``
    instead of ``torch.profiler`` with ``[ProfilerActivity.CPU, ProfilerActivity.CUDA]``.

    Raises:
        PatchError: ``config.profiler`` is set but ``torch_npu.profiler`` is unavailable --
            the patch refuses to silently downgrade an explicitly requested profiler to a
            ``nullcontext``.
    """
    import contextlib
    from datetime import datetime

    import torch

    from nanotron import distributed as dist
    from nanotron.npu.device import import_torch_npu_submodule

    _coverage.record_hit(P41)  # L3 observability (additive)
    if config.profiler is not None and dist.get_rank() == 0:
        npu_profiler = import_torch_npu_submodule("profiler")
        if npu_profiler is None or not hasattr(npu_profiler, "profile"):
            raise PatchError(
                f"{P41}: config.profiler is set but torch_npu.profiler is unavailable on this host; "
                "refusing to silently downgrade an explicitly requested profiler."
            )
        profiler_activity = npu_profiler.ProfilerActivity

        if config.profiler.profiler_export_path is not None:
            on_trace_ready = npu_profiler.tensorboard_trace_handler(
                config.profiler.profiler_export_path
                / datetime.now().strftime("%Y%m%d-%H%M%S-" + config.general.run)
            )
        else:
            on_trace_ready = None

        prof = npu_profiler.profile(
            activities=[profiler_activity.CPU, profiler_activity.NPU],
            schedule=torch.profiler.schedule(
                wait=config.profiler.wait,
                warmup=config.profiler.warmup,
                active=config.profiler.active,
                repeat=config.profiler.repeat,
                skip_first=config.profiler.skip_first,
            ),
            on_trace_ready=on_trace_ready,
            record_shapes=config.profiler.record_shapes,
            profile_memory=config.profiler.profile_memory,
            with_stack=config.profiler.with_stack,
        )
    else:
        prof = contextlib.nullcontext()
    return prof


def apply_p41() -> None:
    """Replace ``get_profiler`` with the NPU implementation (idempotent)."""
    require_npu_opt_in(P41)
    module = _target_module(P41)
    current = getattr(module, "get_profiler", None)
    if current is None:
        raise PatchError(f"{P41}: {TARGET_MODULE} does not provide get_profiler()")
    if current is npu_get_profiler:
        return
    UPSTREAM_TARGETS[P41] = current
    module.get_profiler = npu_get_profiler  # type: ignore[assignment]
    _rebind_exports(P41, current, npu_get_profiler, (("nanotron.trainer", "get_profiler"),))


# --------------------------------------------------------------------------- #
# applier wiring
# --------------------------------------------------------------------------- #

#: registry id -> applier, consumed by :func:`nanotron.npu.patches.apply_patch`.
APPLYERS: "Dict[str, Callable[[], None]]" = {
    P39: apply_p39,
    P40: apply_p40,
    P41: apply_p41,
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
        module = _target_module(patch_id)
    except PatchError:
        return False
    if patch_id == P39:
        return getattr(getattr(module, "test_all_pair_to_pair", None), _PATCH_MARK, None) == P39
    if patch_id == P40:
        return getattr(getattr(module, "create_table_log", None), _PATCH_MARK, None) == P40
    if patch_id == P41:
        return getattr(module, "get_profiler", None) is npu_get_profiler
    raise PatchError(f"unknown patch id {patch_id!r} (known: {list(PATCH_IDS)})")
