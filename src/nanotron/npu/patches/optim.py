"""W17 -- NPU patches for ``nanotron.optim`` (P25 / P26 / **P26b** / P28).

Targets (plan §1.4 rows P25/P26/P28 + v4.1 V4-06 gap G-C)
---------------------------------------------------------
===========  ==================  ==============================================================
id           kind                target
===========  ==================  ==============================================================
``P25``      WRAP-PROXY          ``optim/clip_grads.py::clip_grad_norm``
``P26``      WRAP-PROXY          ``optim/gradient_accumulator.py::FP32GradientAccumulator.__init__``
``P26b``     WRAP-PROXY          ``optim/gradient_accumulator.py::FP32GradientAccumulator.build_grad_buffers``
``P28``      WRAP-PROXY          ``optim/zero.py::merge_dp_shard_in_zero1_optimizer``
===========  ==================  ==============================================================

Why each one is needed on NPU
-----------------------------
* **P25** -- ``clip_grad_norm`` allocates the empty-norm fallback twice with a CUDA device
  (``clip_grads.py:60`` and ``:72``): ``torch.zeros([], dtype=torch.float, device=torch.device("cuda"))``.
  This is the **value form** of v4.1 G-F; the W11 call-scoped proxy rewrites it for the
  duration of one call and the upstream body is never copied.
* **P26** -- ``FP32GradientAccumulator.__init__`` allocates the flat fp32 weight buffer with
  ``torch.empty(length, dtype=torch.float, device="cuda")`` (``gradient_accumulator.py:95``).
* **P26b** (v4.1 V4-06 gap **G-C**) -- ``build_grad_buffers`` (``:159``) allocates
  ``torch.zeros(needed_buffer_size, dtype=torch.float, device="cuda")`` at ``:174``, which
  lives **inside** ``build_grad_buffers`` and therefore outside the ``__init__``-only target
  of P26.  v4.1 pins it as its own registry id: *one id, one target*, P26 is **not**
  widened.  It is patched as a ``staticmethod`` (the upstream one is) so
  ``self.build_grad_buffers(...)`` keeps its calling convention.
* **P28** -- ``merge_dp_shard_in_zero1_optimizer`` allocates the un-sharding buffer with
  ``torch.zeros(unshard_dp_size, device="cuda")`` (``zero.py:453``).

All four are **zero-copy** WRAP-PROXY patches: the upstream bodies stay byte-identical to
base and cannot drift.

Import-time captures (G-E class of bug)
---------------------------------------
``nanotron.trainer`` captures ``clip_grad_norm`` by name (``from nanotron.optim.clip_grads
import clip_grad_norm``) and ``nanotron.serialize.optimizer`` captures
``merge_dp_shard_in_zero1_optimizer`` (``from nanotron.optim.zero import ...``), so both
re-exports are re-bound by their applier -- but only while they still are the *same*
upstream object.  ``FP32GradientAccumulator`` is patched on the class itself, so every
reference (helpers / zero / clip_grads) sees it.

Activation guard
----------------
Every applier calls :func:`nanotron.npu.patches.require_npu_opt_in` **before** anything
else (in particular before ``torch`` / the target modules are imported), so a CUDA/CPU
process is refused with :class:`~nanotron.npu.patches.PatchError` and nothing is patched.
This module is **torch-free at import time** (D1 ①, C2' / C4').

Multi-patch module
------------------
This module implements four registry ids, so it exposes the :data:`APPLYERS` mapping
consumed by :func:`nanotron.npu.patches.apply_patch`.
"""

from __future__ import annotations

import importlib
from typing import Any, Callable, Dict, Optional, Tuple

from nanotron.npu.patches import PatchError, require_npu_opt_in

__all__ = [
    "PATCH_IDS",
    "APPLYERS",
    "P25",
    "P26",
    "P26B",
    "P28",
    "CLIP_GRADS_MODULE",
    "GRAD_ACCUMULATOR_MODULE",
    "GRAD_ACCUMULATOR_CLASS",
    "ZERO_MODULE",
    "UPSTREAM_TARGETS",
    "REBOUND_EXPORTS",
    "apply_p25",
    "apply_p26",
    "apply_p26b",
    "apply_p28",
    "apply",
    "is_applied",
]


P25 = "P25"
P26 = "P26"
#: v4.1 V4-06 gap G-C -- its own registry id (one id, one target; P26 is not widened).
P26B = "P26b"
P28 = "P28"

#: registry ids implemented by this module, in apply order.
PATCH_IDS = (P25, P26, P26B, P28)

CLIP_GRADS_MODULE = "nanotron.optim.clip_grads"
GRAD_ACCUMULATOR_MODULE = "nanotron.optim.gradient_accumulator"
GRAD_ACCUMULATOR_CLASS = "FP32GradientAccumulator"
ZERO_MODULE = "nanotron.optim.zero"

#: Marker attribute stamped on every wrapper installed by this module.
_PATCH_MARK = "__nanotron_npu_patch__"

#: module-level alias (a local parameter must never shadow the builtin).
_STATICMETHOD = staticmethod

#: ``patch id -> the upstream object that was wrapped`` (audit + test evidence).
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
    """Re-bind ``module.attribute`` re-exports that still point at ``upstream``.

    Raises:
        PatchError: a re-export module cannot be imported (the patch would otherwise be
            applied without ever covering the training path).
    """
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


def _install_proxy_wrapper(patch_id: str, owner: Any, attribute: str, module: Any, *, as_staticmethod: bool = False):
    """Wrap ``owner.attribute`` with the W11 call-scoped proxy (idempotent)."""
    require_npu_opt_in(patch_id)
    from nanotron.npu.patches._torch_proxy import wrap_call

    current = getattr(owner, attribute, None)
    if current is None:
        raise PatchError(f"{patch_id}: {getattr(owner, '__name__', owner)} does not provide {attribute}()")
    if getattr(current, _PATCH_MARK, None) == patch_id:
        return None  # already applied
    UPSTREAM_TARGETS[patch_id] = current
    wrapper = wrap_call(current, module=module)
    setattr(wrapper, _PATCH_MARK, patch_id)
    wrapper.__nanotron_npu_wrapped__ = current  # type: ignore[attr-defined]
    # A ``staticmethod`` must stay a ``staticmethod``: installing a plain function on the
    # class would silently bind ``self`` as the first argument.
    setattr(owner, attribute, _STATICMETHOD(wrapper) if as_staticmethod else wrapper)
    return wrapper


# --------------------------------------------------------------------------- #
# P25 -- clip_grad_norm (WRAP-PROXY)
# --------------------------------------------------------------------------- #


def apply_p25() -> None:
    """Route ``clip_grad_norm`` through the W11 proxy (idempotent, zero copy)."""
    require_npu_opt_in(P25)
    module = _import(CLIP_GRADS_MODULE, P25)
    wrapper = _install_proxy_wrapper(P25, module, "clip_grad_norm", module)
    if wrapper is None:
        return
    _rebind_exports(P25, UPSTREAM_TARGETS[P25], wrapper, (("nanotron.trainer", "clip_grad_norm"),))


# --------------------------------------------------------------------------- #
# P26 -- FP32GradientAccumulator.__init__ (WRAP-PROXY)
# --------------------------------------------------------------------------- #


def _grad_accumulator_class(patch_id: str) -> Tuple[Any, Any]:
    module = _import(GRAD_ACCUMULATOR_MODULE, patch_id)
    cls = getattr(module, GRAD_ACCUMULATOR_CLASS, None)
    if cls is None:
        raise PatchError(f"{patch_id}: {GRAD_ACCUMULATOR_MODULE} does not provide {GRAD_ACCUMULATOR_CLASS}")
    return module, cls


def apply_p26() -> None:
    """Route ``FP32GradientAccumulator.__init__`` through the W11 proxy (idempotent)."""
    require_npu_opt_in(P26)
    module, cls = _grad_accumulator_class(P26)
    _install_proxy_wrapper(P26, cls, "__init__", module)


# --------------------------------------------------------------------------- #
# P26b -- FP32GradientAccumulator.build_grad_buffers (WRAP-PROXY, staticmethod)
# --------------------------------------------------------------------------- #


def apply_p26b() -> None:
    """Route ``build_grad_buffers`` through the W11 proxy (idempotent, staticmethod kept).

    v4.1 V4-06 gap G-C: ``gradient_accumulator.py:174`` lives inside ``build_grad_buffers``
    (``:159``), which P26's ``__init__``-only target does not name.  This applier gives it
    its own registry id so the coverage is explicit and independently auditable.
    """
    require_npu_opt_in(P26B)
    module, cls = _grad_accumulator_class(P26B)
    _install_proxy_wrapper(P26B, cls, "build_grad_buffers", module, as_staticmethod=True)


# --------------------------------------------------------------------------- #
# P28 -- merge_dp_shard_in_zero1_optimizer (WRAP-PROXY)
# --------------------------------------------------------------------------- #


def apply_p28() -> None:
    """Route ``merge_dp_shard_in_zero1_optimizer`` through the W11 proxy (idempotent)."""
    require_npu_opt_in(P28)
    module = _import(ZERO_MODULE, P28)
    wrapper = _install_proxy_wrapper(P28, module, "merge_dp_shard_in_zero1_optimizer", module)
    if wrapper is None:
        return
    _rebind_exports(
        P28,
        UPSTREAM_TARGETS[P28],
        wrapper,
        (("nanotron.serialize.optimizer", "merge_dp_shard_in_zero1_optimizer"),),
    )


# --------------------------------------------------------------------------- #
# applier wiring
# --------------------------------------------------------------------------- #

#: registry id -> applier, consumed by :func:`nanotron.npu.patches.apply_patch`.
APPLYERS: "Dict[str, Callable[[], None]]" = {
    P25: apply_p25,
    P26: apply_p26,
    P26B: apply_p26b,
    P28: apply_p28,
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
    """True when the NPU wrapper is the live target of ``patch_id``.

    Safe on any process: a target module that cannot be imported simply means "not applied".
    """
    try:
        if patch_id in (P26, P26B):
            _, cls = _grad_accumulator_class(patch_id)
            attribute = "__init__" if patch_id == P26 else "build_grad_buffers"
            return getattr(getattr(cls, attribute, None), _PATCH_MARK, None) == patch_id
        if patch_id == P25:
            module = _import(CLIP_GRADS_MODULE, P25)
            return getattr(getattr(module, "clip_grad_norm", None), _PATCH_MARK, None) == P25
        if patch_id == P28:
            module = _import(ZERO_MODULE, P28)
            current = getattr(module, "merge_dp_shard_in_zero1_optimizer", None)
            return getattr(current, _PATCH_MARK, None) == P28
    except PatchError:
        return False
    raise PatchError(f"unknown patch id {patch_id!r} (known: {list(PATCH_IDS)})")
