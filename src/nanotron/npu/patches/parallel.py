"""W12 -- ``nanotron.parallel`` patches: P01 / P02 / P03 / P04.

Targets
-------
==========================================  ==========  ================================
registry id                                 kind        target
==========================================  ==========  ================================
``P01``                                     REPL        ``parallel/context.py::ParallelContext.set_device``
``P02``                                     WRAP        ``parallel/utils.py::initial_sync``
``P03``                                     WRAP-PROXY  ``parallel/utils.py::MemoryBuffer.get``
``P04``                                     REPL        ``parallel/context.py::ParallelContext.__init__``
==========================================  ==========  ================================

Why each one is needed on NPU
-----------------------------
* **P01** -- base calls ``torch.cuda.set_device(torch.cuda.device(device_id))``.  This host
  has a CPU-only torch build (``2.14.0+cpu``) + ``torch_npu``, so the *attribute* lookup
  itself fails before any device is touched::

      AttributeError: module 'torch._C' has no attribute '_cuda_setDevice'

  ``ParallelContext.__init__`` calls ``self.set_device()``, so **every** distributed
  ``ParallelContext`` construction dies there (this is what blocked the W13 end-to-end
  ``dist.get_backend() == "hccl"`` assertion).  The NPU replacement goes through
  :func:`nanotron.npu.device.get_device_module` -- ``torch.npu`` on an opted-in NPU
  process -- instead of hard-coding a backend.

* **P02** -- ``initial_sync`` calls ``dist.all_reduce(param, op=AVG, ...)`` on **leaf**
  parameters that require grad.  An in-place collective on such a tensor is refused by
  autograd ("a leaf Variable that requires grad is being used in an in-place operation"),
  which HCCL hits exactly like NCCL would.  Wrapping the upstream call in
  ``torch.no_grad()`` makes the collective legal; the upstream body is **not copied** and
  cannot drift.  Synchronisation is a pure value copy, so no autograd graph is needed.

* **P03** -- ``MemoryBuffer.get`` allocates with ``device=torch.cuda.current_device()``.
  The W11 proxy maps ``torch.cuda`` -> ``torch.npu`` and rewrites device literals for the
  duration of one call, so this is a zero-copy ``WRAP-PROXY`` (the upstream body stays
  byte-identical to base).

* **P04** -- base asserts ``TP*PP*CP*DP == world_size``, i.e. it silently assumes
  ``expert_parallel_size == 1`` even though ``_init_parallel_groups`` reshapes the rank
  matrix as ``(ep, pp, dp, cp, tp)``.  With EP>1 the reshape *needs*
  ``ep*pp*dp*cp*tp == world_size``; the base assert rejects the configuration before the
  reshape ever runs.  The REPL relaxes exactly that one assert (v3 §1.4 row P04: "only change:
  assert becomes ``tp*pp*cp*dp*ep == world_size``").  Everything else -- including
  ``assert backend == "nccl"`` (v3 §4.1: "backend assert relaxation **not restored**"), the group
  construction and the ``dist.initialize_torch_distributed()`` call -- is copied verbatim.

Explicitly **not** implemented here
-----------------------------------
* **E01** (``CUDA_DEVICE_MAX_CONNECTIONS``) -- already implemented, single landing point is
  :func:`nanotron.npu.bootstrap._install_npu` (v4.1 V4-10 step 2).  W12 must not duplicate it.
* **G01 / G02** -- global torch patches stay disabled (v4.1 V4-05); the W11 proxy explicitly
  does not rewrite ``Tensor`` methods.

REPL drift protection (v4.1 V4-08 / W11b)
-----------------------------------------
``P01`` and ``P04`` copy upstream bodies, so both registry entries pin an
``upstream_fingerprint`` (``nanotron.npu.fingerprint.compute``) and
:func:`nanotron.npu.bootstrap.selfcheck` fails fast (``repl-fingerprint-match``) when the
upstream file / target function drifts.

Activation guard
----------------
Every entry point calls :func:`nanotron.npu.patches.require_npu_opt_in` **before** anything
else (including before ``torch`` / the target modules are imported), so a CUDA/CPU process
that calls ``apply_patch`` is refused with :class:`~nanotron.npu.patches.PatchError` and
nothing is patched.  This module is **torch-free at import time** (D1 ①, C2' / C4').

Multi-patch module
------------------
Unlike the single-patch appliers (``P06`` / ``P19`` / ``P20``), this module implements four
registry ids, so it exposes the :data:`APPLYERS` mapping consumed by
:func:`nanotron.npu.patches.apply_patch`.
"""

from __future__ import annotations

import functools
import importlib
import os
from typing import Any, Callable, Dict, Optional

from nanotron.npu import coverage as _coverage
from nanotron.npu.patches import PatchError, require_npu_opt_in

__all__ = [
    "PATCH_IDS",
    "APPLYERS",
    "P01",
    "P02",
    "P03",
    "P04",
    "CONTEXT_MODULE",
    "UTILS_MODULE",
    "UPSTREAM_TARGETS",
    "npu_set_device",
    "npu_parallel_context_init",
    "apply_p01",
    "apply_p02",
    "apply_p03",
    "apply_p04",
    "apply",
    "is_applied",
]


P01 = "P01"
P02 = "P02"
P03 = "P03"
P04 = "P04"

#: registry ids implemented by this module, in apply order.
PATCH_IDS = (P01, P02, P03, P04)

CONTEXT_MODULE = "nanotron.parallel.context"
UTILS_MODULE = "nanotron.parallel.utils"

#: Marker attribute stamped on every wrapper installed by this module.
_PATCH_MARK = "__nanotron_npu_patch__"

#: ``patch id -> the upstream object that was replaced / wrapped`` (audit + test evidence).
#: Filled in by the ``apply_*`` functions, so a test can call the *upstream* function and
#: prove the patch is what changes the behaviour.
UPSTREAM_TARGETS: "Dict[str, Any]" = {}


# --------------------------------------------------------------------------- #
# target module helpers
# --------------------------------------------------------------------------- #


def _import(module_name: str, patch_id: str):
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:  # pragma: no cover - defensive
        raise PatchError(f"{patch_id}: target module {module_name} is not importable: {exc}") from exc


def _context_class(patch_id: str):
    module = _import(CONTEXT_MODULE, patch_id)
    cls = getattr(module, "ParallelContext", None)
    if cls is None:
        raise PatchError(f"{patch_id}: {CONTEXT_MODULE} does not provide ParallelContext")
    return cls


def _utils_module(patch_id: str):
    return _import(UTILS_MODULE, patch_id)


def _already_applied(obj: Any, patch_id: str) -> bool:
    return getattr(obj, _PATCH_MARK, None) == patch_id


# --------------------------------------------------------------------------- #
# P01 -- ParallelContext.set_device (REPL)
# --------------------------------------------------------------------------- #


def npu_set_device(self) -> None:
    """NPU replacement of ``ParallelContext.set_device`` (base: ``torch.cuda``).

    Mirrors the upstream body one-to-one; the only difference is that the device module
    comes from :func:`nanotron.npu.device.get_device_module` (``torch.npu`` on an opted-in
    NPU process) instead of the hard-coded ``torch.cuda``.
    """
    # Imported inside the function on purpose: this module stays torch-free at import.
    from nanotron.npu.device import get_device_module

    _coverage.record_hit(P01)  # L3 observability (additive)
    local_rank = int(os.getenv("LOCAL_RANK", "0"))

    # NOTE: Set the device id.
    # `torch.npu.device_count` should return the number of devices on a single node.
    # We assume the nodes to be homogeneous (same number of npus per node)
    device_module = get_device_module()
    device_id = local_rank
    device_module.set_device(device_module.device(device_id))


def apply_p01() -> None:
    """Replace ``ParallelContext.set_device`` with the NPU implementation (idempotent)."""
    require_npu_opt_in(P01)
    cls = _context_class(P01)
    current = getattr(cls, "set_device", None)
    if current is None:
        raise PatchError(f"{P01}: ParallelContext does not provide set_device()")
    if current is npu_set_device:
        return
    UPSTREAM_TARGETS[P01] = current
    cls.set_device = npu_set_device  # type: ignore[assignment]


# --------------------------------------------------------------------------- #
# P02 -- initial_sync (WRAP: torch.no_grad())
# --------------------------------------------------------------------------- #


def _make_initial_sync_wrapper(orig: Callable[..., Any]) -> Callable[..., Any]:
    """Build the ``torch.no_grad()`` wrapper around the upstream ``initial_sync``.

    The upstream body is called untouched -- no copy, no drift.  Only the autograd mode of
    the call window changes, which is what makes an in-place ``all_reduce`` on a leaf
    parameter that requires grad legal.
    """

    @functools.wraps(orig)
    def npu_initial_sync(model: Any, parallel_context: Any) -> Any:
        require_npu_opt_in(P02)
        _coverage.record_hit(P02)  # L3 observability (additive)
        import torch

        with torch.no_grad():
            return orig(model, parallel_context)

    setattr(npu_initial_sync, _PATCH_MARK, P02)
    npu_initial_sync.__nanotron_npu_wrapped__ = orig  # type: ignore[attr-defined]
    return npu_initial_sync


def apply_p02() -> None:
    """Wrap ``nanotron.parallel.utils.initial_sync`` in ``torch.no_grad()`` (idempotent)."""
    require_npu_opt_in(P02)
    module = _utils_module(P02)
    current = getattr(module, "initial_sync", None)
    if current is None:
        raise PatchError(f"{P02}: {UTILS_MODULE} does not provide initial_sync()")
    if _already_applied(current, P02):
        return
    UPSTREAM_TARGETS[P02] = current
    module.initial_sync = _make_initial_sync_wrapper(current)


# --------------------------------------------------------------------------- #
# P03 -- MemoryBuffer.get (WRAP-PROXY)
# --------------------------------------------------------------------------- #


def apply_p03() -> None:
    """Route ``MemoryBuffer.get`` through the W11 call-scoped device proxy (idempotent).

    Inside the call window the module's ``torch`` global is the proxy, so
    ``torch.cuda.current_device()`` resolves to ``torch.npu.current_device()``.  The
    upstream body is never copied or edited.
    """
    require_npu_opt_in(P03)
    from nanotron.npu.patches._torch_proxy import wrap_call

    module = _utils_module(P03)
    cls = getattr(module, "MemoryBuffer", None)
    if cls is None:
        raise PatchError(f"{P03}: {UTILS_MODULE} does not provide MemoryBuffer")
    current = getattr(cls, "get", None)
    if current is None:
        raise PatchError(f"{P03}: MemoryBuffer does not provide get()")
    if _already_applied(current, P03):
        return
    UPSTREAM_TARGETS[P03] = current
    wrapper = wrap_call(current, module=module)
    setattr(wrapper, _PATCH_MARK, P03)
    wrapper.__nanotron_npu_wrapped__ = current  # type: ignore[attr-defined]
    cls.get = wrapper  # type: ignore[assignment]


# --------------------------------------------------------------------------- #
# P04 -- ParallelContext.__init__ (REPL, upstream body copied, EP assert relaxed)
# --------------------------------------------------------------------------- #


def npu_parallel_context_init(
    self,
    tensor_parallel_size: int,
    pipeline_parallel_size: int,
    data_parallel_size: int,
    context_parallel_size: int = 1,
    expert_parallel_size: int = 1,
    backend: "DistributedBackend" = "nccl",  # noqa: F821 - upstream annotation, never evaluated
):
    """NPU replacement of ``ParallelContext.__init__``.

    Byte-for-byte the upstream body **except** the world-size assert, which gains the
    ``expert_parallel_size`` factor so an EP>1 topology is accepted (the rank matrix
    reshape in ``_init_parallel_groups`` already expects ``ep*pp*dp*cp*tp == world_size``).

    ``assert backend == "nccl"`` is kept verbatim: v3 §4.1 pins "backend assert relaxation
    **not restored**" -- the parameter default is ``"nccl"`` and the real backend is chosen by
    ``dist.initialize_torch_distributed()`` (P06, ``hccl``), so the upstream assert still
    holds on NPU without any relaxation.
    """
    # Imported inside the function: ``nanotron.distributed`` pulls torch, and this module
    # must stay torch-free at import time.
    import nanotron.distributed as dist

    _coverage.record_hit(P04)  # L3 observability (additive)

    world_size = int(os.environ["WORLD_SIZE"])
    local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", "8")) if world_size > 8 else world_size

    # P04: the **only** change vs base -- EP joins the product, because
    # ``_init_parallel_groups`` reshapes the ranks as (ep, pp, dp, cp, tp).
    assert (
        tensor_parallel_size
        * pipeline_parallel_size
        * context_parallel_size
        * data_parallel_size
        * expert_parallel_size
    ) == world_size, f"TP*CP*DP*PP*EP={tensor_parallel_size}*{pipeline_parallel_size}*{context_parallel_size}*{data_parallel_size}*{expert_parallel_size}={tensor_parallel_size * pipeline_parallel_size * context_parallel_size * data_parallel_size * expert_parallel_size} != WORLD_SIZE={world_size}"

    if not dist.is_available():
        raise ValueError("torch.distributed is not available as a package, please install it.")

    self.tensor_parallel_size = tensor_parallel_size
    self.pipeline_parallel_size = pipeline_parallel_size
    self.data_parallel_size = data_parallel_size
    self.context_parallel_size = context_parallel_size
    self.expert_parallel_size = expert_parallel_size
    self.world_size = world_size
    self.local_world_size = local_world_size

    self._groups = {}

    # dynamic dispatch -> picks up P01 (npu_set_device) when it is applied.
    self.set_device()

    assert backend == "nccl", "Only nccl backend is supported for now."

    if not dist.is_initialized():
        dist.initialize_torch_distributed()

    ranks = list(range(self.world_size))
    process_group = dist.new_group(
        ranks=ranks,
        backend=dist.get_backend(),
    )
    self.world_pg = process_group

    self._init_parallel_groups()


def apply_p04() -> None:
    """Replace ``ParallelContext.__init__`` with the EP-aware NPU version (idempotent)."""
    require_npu_opt_in(P04)
    cls = _context_class(P04)
    current = getattr(cls, "__init__", None)
    if current is None:  # pragma: no cover - defensive
        raise PatchError(f"{P04}: ParallelContext does not provide __init__()")
    if current is npu_parallel_context_init:
        return
    UPSTREAM_TARGETS[P04] = current
    cls.__init__ = npu_parallel_context_init  # type: ignore[assignment]


# --------------------------------------------------------------------------- #
# applier wiring
# --------------------------------------------------------------------------- #

#: registry id -> applier, consumed by :func:`nanotron.npu.patches.apply_patch`.
APPLYERS: "Dict[str, Callable[[], None]]" = {
    P01: apply_p01,
    P02: apply_p02,
    P03: apply_p03,
    P04: apply_p04,
}


def apply(patch_id: Optional[str] = None) -> None:
    """Apply one (or every) patch of this module -- convenience entry point.

    ``apply()`` applies P01..P04 in :data:`PATCH_IDS` order; ``apply("P02")`` applies one.
    Each applier runs its own :func:`require_npu_opt_in` guard first.
    """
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
        if patch_id in (P01, P04):
            cls = _context_class(patch_id)
            attribute = "set_device" if patch_id == P01 else "__init__"
            current = getattr(cls, attribute, None)
            return current is (npu_set_device if patch_id == P01 else npu_parallel_context_init)
        module = _utils_module(patch_id)
        if patch_id == P02:
            return _already_applied(getattr(module, "initial_sync", None), P02)
        if patch_id == P03:
            cls = getattr(module, "MemoryBuffer", None)
            return cls is not None and _already_applied(getattr(cls, "get", None), P03)
    except PatchError:
        return False
    raise PatchError(f"unknown patch id {patch_id!r} (known: {list(PATCH_IDS)})")
