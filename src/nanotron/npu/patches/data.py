"""W19 -- NPU patches for ``nanotron.data`` (P36 / P37 / P38 / **P53** / **P56** / **P60**).

Targets (v3 §1.4 rows P36-P38 + v4.1 V4-06 gap **G-D** + v4.1 V4-05 (b) + step 7b6 **P60**)
--------------------------------------------------------------------------------------------
=========  ==================  ====================================================================
id         kind                target
=========  ==================  ====================================================================
``P36``    WRAP-PROXY          ``data/dataloader.py::dummy_infinite_data_generator``
``P37``    WRAP-COERCE         ``data/dataloader.py::get_train_dataloader``
``P38``    WRAP-COERCE         ``data/dataloader_builder.py::build_nanoset_dataloader`` /
                               ``data/tokenized_bytes.py::get_tb_dataloader``
``P53``    WRAP-PROXY          ``data/dataloader.py::dummy_infinite_data_generator.<locals>.data_generator``
``P56``    **REPL**            ``data/dataloader.py::sanity_check_dataloader``
``P60``    **WRAP-COERCE**     ``data/dataloader.py::get_train_dataloader`` (kwarg alias, chained on P37)
=========  ==================  ====================================================================

Why ``P53`` exists (v4.1 V4-06 gap G-D) -- the generator problem
----------------------------------------------------------------
``dummy_infinite_data_generator`` (:100) is **not** a generator: it *returns* the closure
``data_generator`` (:132).  Every device literal lives inside that closure:

* ``:134`` ``generator = torch.Generator(device="cuda")``
* ``:143, :149, :159, :172, :181, :194, :203, :212, :221`` ``device="cuda"`` on
  ``torch.full`` / ``torch.arange`` / ``torch.randint`` / ``torch.ones``

A plain ``WRAP-PROXY`` (P36) opens the W11 scope around the **outer call** only.  The outer
call merely *builds* the closure and returns it -- by the time the training loop calls
``next()``, the call-scoped proxy has long been torn down, so all 10 literals would still be
``"cuda"``.  P53 is therefore a **generator-aware** proxy: it wraps the *returned closure* so
that **every** ``next()`` re-enters :meth:`TorchProxyEngine.scope` for the duration of the
resume-and-run window, and leaves the scope again before handing the batch to the consumer
(so nothing the training loop does with a batch happens under the proxy).

P36 and P53 therefore name **different targets** (the outer function vs. the inner closure) --
one id, one target, no duplicate registration.

Why ``P56`` exists (step 7b continued, v4.1 V4-05 (b) / §6 R3 -- public file, npu-side REPL only)
-----------------------------------------------------------------------------------------------
``sanity_check_dataloader`` (:25) is the **first** consumer of every micro-batch on the
training path (``trainer.py:433`` / ``:514`` build it, ``trainer.py:619`` pulls from it).  Its
``:58``

    v.to("cuda", memory_format=torch.contiguous_format, non_blocking=True)

is a **Tensor instance method** -- it resolves through ``type(tensor)``, so the W11
call-scoped proxy (which only swaps a module's ``torch`` global) can never reach it, and
v4.1 V4-05 keeps ``G01`` / ``G01-windowed`` **disabled by default**.  The first micro-batch
therefore dies with ``AssertionError: Torch not compiled with CUDA enabled``.

``P36`` / ``P37`` / ``P38`` / ``P53`` all target *other* symbols of this module, so none of
them covers ``:58``.  A REPL is the only remaining shape (v4.1 V4-05 (b) names this exact
function as a REPL candidate).  Because the function is a **generator** (``yield`` at ``:93``)
the replacement must stay a generator function, so ``sanity_check_dataloader(...)`` keeps
returning a lazy iterator and the whole ``while True / try / except StopIteration`` structure
is preserved verbatim -- only the device literal changes.

**Drift**: a REPL copies the upstream body, so the registry entry pins
``upstream_fingerprint`` and ``bootstrap.selfcheck`` (``repl-fingerprint-match``) fails fast
when ``data/dataloader.py`` / ``sanity_check_dataloader`` moves.

Why ``P37`` / ``P38`` must bind + apply the defaults (v4.1 G-E)
---------------------------------------------------------------
``get_train_dataloader`` (:280), ``build_nanoset_dataloader`` (:30) and ``get_tb_dataloader``
(:665) all declare ``dataloader_pin_memory: bool = True``.  A wrapper that only rewrites
*explicitly passed* arguments would be a **silent no-op** for every real call site (the
trainer never passes it).  Both wrappers therefore do
``inspect.signature(orig).bind(*a, **k)`` + ``bound.apply_defaults()`` before coercing, and
record the bound / resolved values in :data:`COERCION_LOG` so a test can prove the default was
actually reached.

What ``resolve_pin_memory`` does
--------------------------------
The upstream default is ``True``.  On NPU the value is resolved through
:func:`is_pin_memory_supported` -- an **empirical, cached probe** (does pinning a tiny host
tensor work in this process?) that can be forced through ``NANOTRON_NPU_PIN_MEMORY``.
An explicit ``dataloader_pin_memory=False`` is always kept ``False`` (only a requested
``True`` is resolved), so the wrapper never turns pinning *on* behind the caller's back.

Import-time captures
--------------------
``nanotron.data.__init__`` re-exports ``dummy_infinite_data_generator`` and
``get_train_dataloader`` by name, so every applier re-binds that re-export -- but only while
it still is the *same* upstream object (a third-party replacement is never clobbered).
``sanity_check_dataloader`` (P56) is additionally captured by ``nanotron.trainer``
(``trainer.py:40``: ``from nanotron.data.dataloader import sanity_check_dataloader``), so P56
re-binds that global too -- **only when the module is already imported** (a not-yet-imported
module will pick the patched symbol up through its own ``from ... import``).

Why ``P60`` exists (step 7b6 -- upstream defect #1 on the real-data path, public files)
---------------------------------------------------------------------------------------
``run_train.py:170`` calls

    get_train_dataloader(..., consumed_train_samples_stage=consumed_train_samples_stage, ...)

while ``src/nanotron/data/dataloader.py:276`` declares the parameter as
``consumed_train_samples`` (a fixed call site would use the corrected name).  Both files
are public / R1-forbidden, and the
defect is **device independent**: on CUDA the bare call raises
``TypeError: got an unexpected keyword argument 'consumed_train_samples_stage'``, and with P37
already installed it surfaces even earlier, inside P37's
``inspect.signature(orig).bind(*a, **k)`` (``missing a required argument:
'consumed_train_samples'``).

P60 is therefore the **smallest correct change**: a WRAP-COERCE that renames the alias to the
canonical parameter name *before* delegating.  No upstream body is copied (so no
``upstream_fingerprint`` is required -- the registry only mandates one for ``kind="REPL"``),
and the value is forwarded **unchanged**.

Chaining: P60 must be applied **after** P37 (registry order guarantees it -- P60 is
registered last), so the live call chain is ``P60 -> P37 -> upstream``.  P37's
``signature.bind`` therefore never sees the alias.  Because P37 is no longer the outermost
wrapper, :func:`is_applied` reports it through the wrapper-chain walk (:func:`_chain_marks`),
exactly like P36 under P53.

Activation guard
----------------
Every entry point calls :func:`nanotron.npu.patches.require_npu_opt_in` **before** anything
else (in particular before ``torch`` / ``nanotron.data.*`` are imported), so a CUDA/CPU
process is refused with :class:`~nanotron.npu.patches.PatchError` and nothing is patched.
This module is **torch-free at import time** (D1 ①, C2' / C4').

Multi-patch module
------------------
This module implements seven registry ids, so it exposes the :data:`APPLYERS` mapping consumed
by :func:`nanotron.npu.patches.apply_patch`.
"""

from __future__ import annotations

import functools
import importlib
import inspect
import os
import sys
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterator, List, Optional, Tuple

if TYPE_CHECKING:  # pragma: no cover - annotation-only import (keeps the module torch-free)
    from datasets import Dataset

from nanotron.npu import coverage as _coverage
from nanotron.npu.patches import PatchError, require_npu_opt_in

__all__ = [
    "PATCH_IDS",
    "APPLYERS",
    "P36",
    "P37",
    "P38",
    "P53",
    "P56",
    "P59",
    "P60",
    "DATALOADER_MODULE",
    "PROCESSING_MODULE",
    "DATALOADER_BUILDER_MODULE",
    "TOKENIZED_BYTES_MODULE",
    "REEXPORT_MODULE",
    "TRAINER_MODULE",
    "PIN_MEMORY_ENV_VAR",
    "KWARG_ALIASES",
    "UPSTREAM_TARGETS",
    "REBOUND_EXPORTS",
    "SKIPPED_TARGETS",
    "INSTALLED_TARGETS",
    "COERCION_LOG",
    "ALIAS_LOG",
    "is_pin_memory_supported",
    "resolve_pin_memory",
    "npu_sanity_check_dataloader",
    "npu_clm_process",
    "apply_p36",
    "apply_p37",
    "apply_p38",
    "apply_p53",
    "apply_p56",
    "apply_p59",
    "apply_p60",
    "apply",
    "is_applied",
]


P36 = "P36"
P37 = "P37"
P38 = "P38"
#: v4.1 V4-06 gap G-D -- the *inner* generator closure, a target distinct from P36's.
P53 = "P53"
#: step 7b (continued) / v4.1 V4-05 (b) -- the generator that moves every micro-batch to the
#: accelerator with a **Tensor** ``.to("cuda")`` (``:58``), unreachable by the W11 proxy.
P56 = "P56"
#: transformers 5.12 removed ``tokenizer.batch_encode_plus`` -- the CLM preprocessing entry
#: point (``run_train.py`` -> ``clm_process``) is a REPL that calls ``tokenizer(...)`` instead.
P59 = "P59"
#: step 7b6 -- upstream defect #1 on the real-data path: ``run_train.py:170`` passes
#: ``consumed_train_samples_stage=`` while ``data/dataloader.py:276`` declares
#: ``consumed_train_samples``.  WRAP-COERCE (kwarg alias), chained **on top of** P37.
P60 = "P60"

#: registry ids implemented by this module, in apply order (P36 must land before P53: P53
#: chains on whatever ``dummy_infinite_data_generator`` currently is; **P60 must land after
#: P37**: it chains on whatever ``get_train_dataloader`` currently is, i.e. P37's wrapper).
PATCH_IDS = (P36, P37, P38, P53, P56, P59, P60)

DATALOADER_MODULE = "nanotron.data.dataloader"
DATALOADER_BUILDER_MODULE = "nanotron.data.dataloader_builder"
TOKENIZED_BYTES_MODULE = "nanotron.data.tokenized_bytes"
#: module that defines ``clm_process`` (P59 target).
PROCESSING_MODULE = "nanotron.data.processing"
#: package that re-exports the very same function objects (``from .dataloader import ...``).
REEXPORT_MODULE = "nanotron.data"
#: module that captured ``sanity_check_dataloader`` by name at import time (trainer.py:40).
TRAINER_MODULE = "nanotron.trainer"

#: Escape hatch for the pin-memory probe (``0`` / ``1``); unset = empirical probe.
PIN_MEMORY_ENV_VAR = "NANOTRON_NPU_PIN_MEMORY"

#: P60 kwarg aliases: ``{what run_train.py passes} -> {what the upstream signature declares}``.
#: ``run_train.py:170`` passes ``consumed_train_samples_stage=`` while
#: ``data/dataloader.py:276`` declares ``consumed_train_samples`` (upstream defect #1, both
#: files public / R1-forbidden and both present on ``origin/main``).
KWARG_ALIASES: "Dict[str, str]" = {"consumed_train_samples_stage": "consumed_train_samples"}

#: Marker attribute stamped on every wrapper installed by this module.
_PATCH_MARK = "__nanotron_npu_patch__"

#: ``patch id -> the upstream object that was wrapped`` (audit + test evidence).
UPSTREAM_TARGETS: "Dict[str, Any]" = {}

#: ``patch id -> tuple of "module.attribute" re-exports that were re-bound``.
REBOUND_EXPORTS: "Dict[str, Tuple[str, ...]]" = {}

#: ``patch id -> {target: reason}`` for targets that could not be imported on this host.
#: ``nanotron.data.dataloader_builder`` / ``nanotron.data.tokenized_bytes`` both need the
#: optional ``datatrove`` package; when it is missing the wrapper is simply not installed and
#: the reason is recorded here instead of failing the whole bootstrap.
SKIPPED_TARGETS: "Dict[str, Dict[str, str]]" = {}

#: ``patch id -> tuple of targets that really received a wrapper`` (audit + honesty check).
INSTALLED_TARGETS: "Dict[str, Tuple[str, ...]]" = {}

#: audit trail of every pin-memory coercion: ``{"patch": id, "target": ..., "requested": ...,
#: "resolved": ...}``.  Proves that ``apply_defaults()`` really reached the upstream default.
COERCION_LOG: "List[Dict[str, Any]]" = []

#: audit trail of every P60 kwarg alias rewrite: ``{"patch": id, "target": ...,
#: "renamed": [(alias, canonical), ...]}``.  Proves the alias really was adapted (an empty
#: entry means the call already used the canonical name and nothing was rewritten).
ALIAS_LOG: "List[Dict[str, Any]]" = []

_PIN_MEMORY_SUPPORTED: Optional[bool] = None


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


def _rebind_if_imported(
    patch_id: str,
    upstream: Any,
    replacement: Any,
    targets: Tuple[Tuple[str, str], ...],
) -> Tuple[str, ...]:
    """Re-bind ``module.attribute`` **only for modules already in ``sys.modules``**.

    Used by P56 for ``nanotron.trainer``, which captured
    ``sanity_check_dataloader`` by name at import time (``trainer.py:40``).  Unlike
    :func:`_rebind_exports` this helper never *forces* an import: a module that is not
    imported yet will simply pick the patched symbol up through its own
    ``from nanotron.data.dataloader import sanity_check_dataloader`` when it is first
    imported, so forcing the import here would only reorder the bootstrap for no gain.
    """
    rebound = []
    for module_name, attribute in targets:
        module = sys.modules.get(module_name)
        if module is None:
            continue
        if getattr(module, attribute, None) is upstream:
            setattr(module, attribute, replacement)
            rebound.append(f"{module_name}.{attribute}")
    return tuple(rebound)


def _rebind_captures(patch_id: str, upstream: Any, replacement: Any, attribute: str) -> Tuple[str, ...]:
    """Re-bind **every already-imported module** whose ``attribute`` still *is* ``upstream``.

    This is the generic import-time-capture safety net for P60: ``run_train.py`` does
    ``from nanotron.data.dataloader import get_train_dataloader`` at module level, and it is
    executed by ``runpy`` **after** ``bootstrap.install()`` -- so it picks the patched object up
    by itself and never needs a re-bind.  A caller that was imported *before* the bootstrap
    (a custom launcher, a test module) would however keep the pre-patch object and make P60 a
    silent no-op, so every ``sys.modules`` entry that still holds the very object we just
    wrapped is re-bound here.

    The identity check (``is upstream``) means a third-party / user replacement is never
    clobbered, and only modules that are already imported are touched (a not-yet-imported
    module resolves the patched symbol through its own ``from ... import``).
    """
    rebound = []
    for module_name, module in list(sys.modules.items()):
        if module is None or module_name == DATALOADER_MODULE:
            continue
        try:
            current = getattr(module, attribute, None)
        except Exception:  # pragma: no cover - a module whose __getattr__ raises
            continue
        if current is upstream:
            try:
                setattr(module, attribute, replacement)
            except Exception:  # pragma: no cover - read-only module attribute
                continue
            rebound.append(f"{module_name}.{attribute}")
    return tuple(rebound)


# --------------------------------------------------------------------------- #
# pin memory (P37 / P38)
# --------------------------------------------------------------------------- #


def is_pin_memory_supported() -> bool:
    """Can this process pin host memory for the DataLoader?  (cached empirical probe)

    ``NANOTRON_NPU_PIN_MEMORY=0/1`` forces the answer; otherwise a single tiny host tensor
    is pinned once and the result is cached.  The probe is what makes the P37 / P38 wrappers
    an explicit decision instead of an inherited CUDA default.
    """
    global _PIN_MEMORY_SUPPORTED
    override = os.environ.get(PIN_MEMORY_ENV_VAR)
    if override is not None and override.strip() in ("0", "1"):
        return override.strip() == "1"
    if _PIN_MEMORY_SUPPORTED is not None:
        return _PIN_MEMORY_SUPPORTED
    try:
        import torch
        from torch.utils.data._utils import pin_memory as _pin_memory

        probe = _pin_memory.pin_memory(torch.zeros(1))
        _PIN_MEMORY_SUPPORTED = bool(probe.is_pinned())
    except Exception:  # pragma: no cover - a host without a pinning allocator
        _PIN_MEMORY_SUPPORTED = False
    return _PIN_MEMORY_SUPPORTED


def resolve_pin_memory(requested: Any) -> Any:
    """Resolve a requested ``dataloader_pin_memory`` value for NPU.

    Only a requested ``True`` is resolved (through :func:`is_pin_memory_supported`); an
    explicit ``False`` / ``None`` is passed through untouched, so the wrapper never turns
    pinning *on* behind the caller's back.
    """
    if requested is True:
        return is_pin_memory_supported()
    return requested


def _make_pin_memory_wrapper(orig: Callable[..., Any], patch_id: str, target_name: str) -> Callable[..., Any]:
    """WRAP-COERCE around a dataloader builder: bind + apply defaults, then resolve pin memory."""
    signature = inspect.signature(orig)

    @functools.wraps(orig)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        require_npu_opt_in(patch_id)
        _coverage.record_hit(patch_id)  # L3 observability (additive)
        bound = signature.bind(*args, **kwargs)
        # v4.1 G-E: without apply_defaults() the upstream ``dataloader_pin_memory: bool = True``
        # default stays implicit and this wrapper would be a silent no-op.
        bound.apply_defaults()
        if "dataloader_pin_memory" in bound.arguments:
            requested = bound.arguments["dataloader_pin_memory"]
            resolved = resolve_pin_memory(requested)
            bound.arguments["dataloader_pin_memory"] = resolved
            COERCION_LOG.append(
                {
                    "patch": patch_id,
                    "target": target_name,
                    "requested": requested,
                    "resolved": resolved,
                    "explicit": "dataloader_pin_memory" in signature.parameters
                    and _was_explicit(signature, args, kwargs),
                }
            )
        return orig(*bound.args, **bound.kwargs)

    setattr(wrapper, _PATCH_MARK, patch_id)
    wrapper.__nanotron_npu_wrapped__ = orig  # type: ignore[attr-defined]
    return wrapper


def _was_explicit(signature: inspect.Signature, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> bool:
    """Was ``dataloader_pin_memory`` passed by the caller (as opposed to bound from the default)?"""
    names = list(signature.parameters)
    if "dataloader_pin_memory" in kwargs:
        return True
    try:
        index = names.index("dataloader_pin_memory")
    except ValueError:  # pragma: no cover - defensive
        return False
    return len(args) > index


# --------------------------------------------------------------------------- #
# P36 -- dummy_infinite_data_generator (WRAP-PROXY, outer call window)
# --------------------------------------------------------------------------- #


def apply_p36() -> None:
    """Route ``dummy_infinite_data_generator`` through the W11 proxy (idempotent, zero copy).

    The outer call only builds and returns the inner closure, so this window covers the outer
    body only; the 10 device literals of the closure are P53's job (v4.1 V4-06 G-D).
    """
    require_npu_opt_in(P36)
    from nanotron.npu.patches._torch_proxy import wrap_call

    module = _import(DATALOADER_MODULE, P36)
    current = getattr(module, "dummy_infinite_data_generator", None)
    if current is None:
        raise PatchError(f"{P36}: {DATALOADER_MODULE} does not provide dummy_infinite_data_generator()")
    if getattr(current, _PATCH_MARK, None) == P36:
        return
    UPSTREAM_TARGETS[P36] = current
    wrapper = wrap_call(current, module=module)
    setattr(wrapper, _PATCH_MARK, P36)
    wrapper.__nanotron_npu_wrapped__ = current  # type: ignore[attr-defined]
    module.dummy_infinite_data_generator = wrapper  # type: ignore[assignment]
    _rebind_exports(P36, current, wrapper, ((REEXPORT_MODULE, "dummy_infinite_data_generator"),))


# --------------------------------------------------------------------------- #
# P53 -- the inner generator closure (generator-aware WRAP-PROXY)
# --------------------------------------------------------------------------- #


def _scoped_generator(inner: Iterator[Any], module: Any, engine: Any) -> Iterator[Any]:
    """Yield from ``inner`` while the W11 scope is open for **every** resume.

    ``next(inner)`` runs the closure body up to its next ``yield`` -- that whole window is
    inside the proxy scope; the batch is handed to the consumer *after* the scope is closed.
    """
    while True:
        with engine.scope(module):
            try:
                _coverage.record_hit(P53)  # L3 observability (additive, one per next())
                item = next(inner)
            except StopIteration:
                return
        yield item


def _make_generator_factory(gen_func: Callable[..., Any], module: Any, engine: Any) -> Callable[..., Any]:
    @functools.wraps(gen_func)
    def factory(*args: Any, **kwargs: Any) -> Any:
        require_npu_opt_in(P53)
        _coverage.record_hit(P53)  # L3 observability (additive)
        with engine.scope(module):
            inner = gen_func(*args, **kwargs)
        if not hasattr(inner, "__next__"):
            return inner
        return _scoped_generator(inner, module, engine)

    setattr(factory, _PATCH_MARK, P53)
    factory.__nanotron_npu_wrapped__ = gen_func  # type: ignore[attr-defined]
    return factory


def _make_generator_aware_wrapper(outer: Callable[..., Any], module: Any) -> Callable[..., Any]:
    """Wrap the *outer* function so that the closure it returns is generator-aware."""
    from nanotron.npu.patches._torch_proxy import get_engine

    engine = get_engine()

    @functools.wraps(outer)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        require_npu_opt_in(P53)
        _coverage.record_hit(P53)  # L3 observability (additive)
        produced = outer(*args, **kwargs)
        if not callable(produced):
            return produced
        # record the *inner closure* as P53's real upstream target (audit evidence)
        UPSTREAM_TARGETS.setdefault(P53, produced)
        return _make_generator_factory(produced, module, engine)

    setattr(wrapper, _PATCH_MARK, P53)
    wrapper.__nanotron_npu_wrapped__ = outer  # type: ignore[attr-defined]
    return wrapper


def apply_p53() -> None:
    """Install the generator-aware proxy on the closure ``dummy_infinite_data_generator`` returns.

    v4.1 V4-06 gap G-D: the 10 ``device="cuda"`` literals live inside ``data_generator``
    (:132), which only runs on ``next()`` -- long after any call-scoped proxy has been torn
    down.  This applier therefore chains on the live ``dummy_infinite_data_generator`` (P36's
    wrapper) and re-wraps **the object it returns**, so every ``next()`` re-enters the scope.
    """
    require_npu_opt_in(P53)
    module = _import(DATALOADER_MODULE, P53)
    current = getattr(module, "dummy_infinite_data_generator", None)
    if current is None:
        raise PatchError(f"{P53}: {DATALOADER_MODULE} does not provide dummy_infinite_data_generator()")
    if getattr(current, _PATCH_MARK, None) == P53:
        return
    wrapper = _make_generator_aware_wrapper(current, module)
    module.dummy_infinite_data_generator = wrapper  # type: ignore[assignment]
    _rebind_exports(P53, current, wrapper, ((REEXPORT_MODULE, "dummy_infinite_data_generator"),))


# --------------------------------------------------------------------------- #
# P56 -- sanity_check_dataloader (REPL, generator)
# --------------------------------------------------------------------------- #


def npu_sanity_check_dataloader(dataloader, parallel_context, config):
    """NPU replacement of ``nanotron.data.dataloader.sanity_check_dataloader`` (``:25-99``).

    Byte-for-byte the upstream body -- including the ``while True`` / ``try`` /
    ``except StopIteration: raise StopIteration`` structure and the ``yield micro_batch`` at
    ``:93`` -- **except** ``:58``:

    * upstream -- ``v.to("cuda", memory_format=torch.contiguous_format, non_blocking=True)``
    * here     -- ``v.to(get_device_str(), memory_format=..., non_blocking=True)``

    ``.to("cuda")`` is a **Tensor instance method**: it resolves through ``type(tensor)``, so
    the W11 call-scoped proxy (which only swaps a module's ``torch`` global) can never reach
    it, and v4.1 V4-05 keeps ``G01`` / ``G01-windowed`` disabled by default.  This is exactly
    why the row is a REPL and not a WRAP-PROXY.

    This replacement is a **generator function** (it contains ``yield``), so
    ``sanity_check_dataloader(...)`` still returns a lazy iterator and nothing is consumed
    until the training loop calls ``next()`` -- the generator semantics and the yielded
    ``micro_batch`` structure are unchanged.

    Drift protection: the registry entry pins ``upstream_fingerprint``; ``bootstrap.selfcheck``
    (``repl-fingerprint-match``) fails fast when ``data/dataloader.py`` /
    ``sanity_check_dataloader`` drifts.
    """
    require_npu_opt_in(P56)
    _coverage.record_hit(P56)  # L3 observability (additive, once per generator start)
    # Imported inside the function on purpose: this module must stay torch-free at import.
    import numpy as np
    import torch

    from nanotron.logging.timers import nanotron_timer
    from nanotron.npu.device import get_device_str
    from nanotron.parallel.pipeline_parallel.tensor_pointer import TensorPointer
    from nanotron.sanity_checks import assert_fail_except_rank_with, assert_tensor_synced_across_pg

    # WARNING: This is called in the middle of the training loop, so make sure it's optimized
    dataloader_iter = iter(dataloader)
    while True:
        try:
            # Measure just the time to fetch the next batch
            nanotron_timer("dataloader_fetch").start()
            batch = next(dataloader_iter)
            nanotron_timer("dataloader_fetch").end()

            # Process the batch (this part is not timed as part of the dataloader fetch)
            # maybe numpy to torch
            batch = {k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v for k, v in batch.items()}

            # non_blocking=True seems to be fine? https://discuss.pytorch.org/t/should-we-set-non-blocking-to-true/38234/4
            micro_batch = {
                k: v if isinstance(v, TensorPointer)
                # P56: the **only** change vs base -- "cuda" -> the active backend device.
                else v.to(get_device_str(), memory_format=torch.contiguous_format, non_blocking=True)
                for k, v in batch.items()
            }

            if not config.general.ignore_sanity_checks:
                # SANITY CHECK: Check input are not the same across DP
                for key, value in sorted(micro_batch.items(), key=lambda x: x[0]):
                    if isinstance(value, TensorPointer):
                        continue

                    if "mask" in key or "position_ids" in key:
                        # It's fine if mask is the same across DP
                        continue

                    with assert_fail_except_rank_with(AssertionError, rank_exception=0, pg=parallel_context.dp_pg):
                        assert_tensor_synced_across_pg(
                            tensor=value, pg=parallel_context.dp_pg, msg=lambda err: f"{key} {err}"
                        )

                # SANITY CHECK: Check input are synchronized throughout TP
                for key, value in sorted(micro_batch.items(), key=lambda x: x[0]):
                    if isinstance(value, TensorPointer):
                        continue
                    assert_tensor_synced_across_pg(
                        tensor=value,
                        pg=parallel_context.tp_pg,
                        msg=lambda err: f"{key} are not synchronized throughout TP {err}",
                    )

                # SANITY CHECK: Check that input are synchronized throughout PP
                # TODO @thomasw21: That's really hard to test as input gets sharded across the PP, let's assume it works for now.

                # SANITY CHECK: Check that an input only exists on the PP rank responsible for it
                # TODO @nouamanetazi: add this test

            yield micro_batch

        except StopIteration:
            # End of dataloader
            raise StopIteration


def apply_p56() -> None:
    """Replace ``sanity_check_dataloader`` with the NPU version (idempotent).

    Also re-binds the import-time captures: ``nanotron.data`` (package re-export) and
    ``nanotron.trainer`` (``trainer.py:40``) -- the latter only when already imported.
    """
    require_npu_opt_in(P56)
    module = _import(DATALOADER_MODULE, P56)
    current = getattr(module, "sanity_check_dataloader", None)
    if current is None:
        raise PatchError(f"{P56}: {DATALOADER_MODULE} does not provide sanity_check_dataloader()")
    if current is npu_sanity_check_dataloader:
        return  # already applied
    UPSTREAM_TARGETS[P56] = current
    setattr(module, "sanity_check_dataloader", npu_sanity_check_dataloader)
    setattr(npu_sanity_check_dataloader, _PATCH_MARK, P56)
    rebound = _rebind_exports(
        P56, current, npu_sanity_check_dataloader, ((REEXPORT_MODULE, "sanity_check_dataloader"),)
    )
    rebound = rebound + _rebind_if_imported(
        P56, current, npu_sanity_check_dataloader, ((TRAINER_MODULE, "sanity_check_dataloader"),)
    )
    REBOUND_EXPORTS[P56] = rebound


# --------------------------------------------------------------------------- #
# P59 -- clm_process (REPL, transformers 5.12 removed ``batch_encode_plus``)
# --------------------------------------------------------------------------- #


def npu_clm_process(
    raw_dataset: "Dataset",
    tokenizer,
    text_column_name: str,
    dataset_processing_num_proc_per_process: int,
    dataset_overwrite_cache: bool,
    sequence_length: int,
):
    """NPU-side replacement of ``nanotron.data.processing.clm_process``.

    Byte-for-byte the upstream body -- the docstring, the ``group_texts`` closure, the
    ``_tokenize_and_group_texts`` closure and the ``raw_dataset.map(...)`` call are copied
    verbatim -- **except** the single tokenisation statement of ``processing.py:65``:

    * upstream -- ``tokenizer.batch_encode_plus(texts, return_attention_mask=False,
      return_token_type_ids=False)``
    * here     -- ``tokenizer(texts, return_attention_mask=False,
      return_token_type_ids=False)``

    ``transformers`` 5.12 removed ``batch_encode_plus`` (it now raises
    ``AttributeError``), and ``PreTrainedTokenizerBase.__call__`` is its documented
    replacement: with the two extra outputs disabled it returns exactly the same
    ``{"input_ids": [[...]]}`` mapping (one list of token ids per text), so the very next
    upstream statement -- ``{k: [np.array(tokenized_texts) for tokenized_texts in v] for k, v
    in tokenized_batch.items()}`` -- and everything downstream (``group_texts`` /
    ``Features`` / ``map``) stay unchanged.

    Drift protection: the registry entry pins ``upstream_fingerprint``; ``bootstrap.selfcheck``
    (``repl-fingerprint-match``) fails fast when ``data/processing.py`` / ``clm_process``
    moves.
    """
    require_npu_opt_in(P59)
    _coverage.record_hit(P59)  # L3 observability (additive)
    # Imported inside the function on purpose: this module must stay torch-free at import.

    import numpy as np
    from datasets import Features, Sequence, Value

    """
    Concatenate all texts from raw_dataset and generate chunks of `sequence_length + 1`,
    where chunks overlap by a single token.

    Args:
        raw_dataset: Dataset containing raw text
        tokenizer: HuggingFace tokenizer
        text_column_name: Name of the column containing text data
        dataset_processing_num_proc_per_process: Number of processes for parallelization
        dataset_overwrite_cache: Whether to overwrite the cache
        sequence_length: Maximum sequence length

    Returns:
        Processed dataset with tokenized sequences
    """
    # Adapted from https://github.com/huggingface/transformers/blob/47e1676255e5dd86b9541f734cd4f4bdcbb50f4a/examples/pytorch/language-modeling/run_clm.py#L391-L439

    def group_texts(examples: Dict[str, List[np.ndarray]]) -> Dict[str, List[np.ndarray]]:
        # Concatenate all texts.
        concatenated_examples = {k: np.concatenate(v) for k, v in examples.items()}
        total_length = len(concatenated_examples[next(iter(examples.keys()))])
        # WARNING: We drop the small remainder, we could add padding if the model supported it instead of this drop, you can
        # customize this part to your needs.
        if total_length >= sequence_length + 1:
            total_length = ((total_length - 1) // sequence_length) * sequence_length + 1
        # Split by chunks of sequence_length.
        result = {
            k: [
                t[i : i + sequence_length + 1] for i in range(0, total_length - (sequence_length + 1), sequence_length)
            ]
            for k, t in concatenated_examples.items()
        }
        return result

    def _tokenize_and_group_texts(texts: List[str]) -> Dict[str, List[np.ndarray]]:
        # P59: the **only** change vs base -- transformers 5.12 dropped ``batch_encode_plus``;
        # ``__call__`` returns the same ``{"input_ids": [[...]]}`` mapping for the same kwargs.
        tokenized_batch = tokenizer(texts, return_attention_mask=False, return_token_type_ids=False)
        tokenized_batch = {k: [np.array(tokenized_texts) for tokenized_texts in v] for k, v in tokenized_batch.items()}
        return group_texts(tokenized_batch)

    train_dataset = raw_dataset.map(
        _tokenize_and_group_texts,
        input_columns=text_column_name,
        remove_columns=raw_dataset.column_names,
        features=Features({"input_ids": Sequence(feature=Value(dtype="int64"), length=sequence_length + 1)}),
        batched=True,
        num_proc=dataset_processing_num_proc_per_process,
        load_from_cache_file=not dataset_overwrite_cache,
        desc=f"Grouping texts in chunks of {sequence_length+1}",
    )
    return train_dataset


def apply_p59() -> None:
    """Replace ``nanotron.data.processing.clm_process`` with the NPU version (idempotent).

    Also re-binds the import-time captures: ``nanotron.data`` (package re-export, captured by
    ``run_train.py``'s ``from nanotron.data import ... clm_process ...``) -- only for modules
    that are already imported, because a not-yet-imported module picks the patched symbol up
    through its own ``from ... import``.
    """
    require_npu_opt_in(P59)
    module = _import(PROCESSING_MODULE, P59)
    current = getattr(module, "clm_process", None)
    if current is None:
        raise PatchError(f"{P59}: {PROCESSING_MODULE} does not provide clm_process()")
    if current is npu_clm_process:
        return  # already applied
    UPSTREAM_TARGETS[P59] = current
    setattr(module, "clm_process", npu_clm_process)
    setattr(npu_clm_process, _PATCH_MARK, P59)
    rebound = _rebind_if_imported(
        P59,
        current,
        npu_clm_process,
        ((PROCESSING_MODULE, "clm_process"), (REEXPORT_MODULE, "clm_process")),
    )
    REBOUND_EXPORTS[P59] = rebound


# --------------------------------------------------------------------------- #
# P37 / P38 -- pin-memory coercion (WRAP-COERCE, bind + apply_defaults)
# --------------------------------------------------------------------------- #


def apply_p37() -> None:
    """Coerce ``dataloader_pin_memory`` of ``get_train_dataloader`` (bind + apply defaults)."""
    require_npu_opt_in(P37)
    module = _import(DATALOADER_MODULE, P37)
    current = getattr(module, "get_train_dataloader", None)
    if current is None:
        raise PatchError(f"{P37}: {DATALOADER_MODULE} does not provide get_train_dataloader()")
    if getattr(current, _PATCH_MARK, None) == P37:
        return
    UPSTREAM_TARGETS[P37] = current
    wrapper = _make_pin_memory_wrapper(current, P37, f"{DATALOADER_MODULE}::get_train_dataloader")
    module.get_train_dataloader = wrapper  # type: ignore[assignment]
    _rebind_exports(P37, current, wrapper, ((REEXPORT_MODULE, "get_train_dataloader"),))


#: ``(module, attribute)`` pairs P38 covers (v3 §1.4 row P38 names both).
P38_TARGETS: Tuple[Tuple[str, str], ...] = (
    (DATALOADER_BUILDER_MODULE, "build_nanoset_dataloader"),
    (TOKENIZED_BYTES_MODULE, "get_tb_dataloader"),
)


def apply_p38() -> None:
    """Coerce ``dataloader_pin_memory`` of ``build_nanoset_dataloader`` / ``get_tb_dataloader``.

    Both modules import the optional ``datatrove`` package.  When it is missing the target is
    recorded in :data:`SKIPPED_TARGETS` (with the import error) instead of failing the whole
    bootstrap -- a wrapper that cannot be installed must never be silently reported as applied
    to a symbol that does not exist.
    """
    require_npu_opt_in(P38)
    skipped: Dict[str, str] = {}
    wrapped: List[str] = []
    for module_name, attribute in P38_TARGETS:
        try:
            module = importlib.import_module(module_name)
        except ImportError as exc:
            skipped[f"{module_name}::{attribute}"] = f"{type(exc).__name__}: {exc}"
            continue
        current = getattr(module, attribute, None)
        if current is None:
            skipped[f"{module_name}::{attribute}"] = f"{module_name} does not provide {attribute}()"
            continue
        if getattr(current, _PATCH_MARK, None) == P38:
            wrapped.append(f"{module_name}::{attribute}")
            continue
        UPSTREAM_TARGETS[f"{P38}:{module_name}"] = current
        wrapper = _make_pin_memory_wrapper(current, P38, f"{module_name}::{attribute}")
        setattr(module, attribute, wrapper)
        wrapped.append(f"{module_name}::{attribute}")
    SKIPPED_TARGETS[P38] = skipped
    INSTALLED_TARGETS[P38] = tuple(wrapped)
    # Deliberately **not** a PatchError: both target modules need the optional ``datatrove``
    # package, and a host without it must still be able to run training.  The entry is then
    # honestly reported as *not installed* by :func:`is_applied` (applier-level predicate) and
    # the reason is recorded in :data:`SKIPPED_TARGETS` -- never a silent "covered" claim.


# --------------------------------------------------------------------------- #
# P60 -- get_train_dataloader kwarg alias (WRAP-COERCE, chained on P37)
# --------------------------------------------------------------------------- #


def _make_kwarg_alias_wrapper(
    orig: Callable[..., Any],
    patch_id: str,
    target_name: str,
    aliases: Dict[str, str],
) -> Callable[..., Any]:
    """WRAP-COERCE around a callable: rename ``alias -> canonical`` kwargs, then delegate.

    The upstream body is never copied (so there is no REPL drift surface and no
    ``upstream_fingerprint``): only the *name* of one keyword argument is adapted, the value is
    forwarded untouched.

    An alias is renamed **only when the canonical name is absent**.  When both are present the
    kwargs are passed through unchanged, so the upstream / P37 ``signature.bind`` raises its
    own ``TypeError`` -- an ambiguous call is never silently resolved by dropping an argument.
    """
    resolved = dict(aliases)

    @functools.wraps(orig)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        require_npu_opt_in(patch_id)
        _coverage.record_hit(patch_id)  # L3 observability (additive)
        renamed: List[Tuple[str, str]] = []
        for alias, canonical in resolved.items():
            if alias in kwargs and canonical not in kwargs:
                kwargs[canonical] = kwargs.pop(alias)
                renamed.append((alias, canonical))
        if renamed:
            ALIAS_LOG.append({"patch": patch_id, "target": target_name, "renamed": renamed})
        return orig(*args, **kwargs)

    setattr(wrapper, _PATCH_MARK, patch_id)
    wrapper.__nanotron_npu_wrapped__ = orig  # type: ignore[attr-defined]
    return wrapper


def apply_p60() -> None:
    """Adapt the ``consumed_train_samples_stage`` kwarg of ``get_train_dataloader`` (idempotent).

    ``run_train.py:170`` passes ``consumed_train_samples_stage=`` while
    ``src/nanotron/data/dataloader.py:276`` declares ``consumed_train_samples`` -- an upstream
    defect in two public files (both also present on ``origin/main``), device independent, and
    therefore compensated **NPU-side only** (a CUDA process keeps the upstream ``TypeError``).

    Chains on whatever ``get_train_dataloader`` currently is (P37's pin-memory wrapper when P37
    was applied first, which the registry order guarantees), so the live call chain is
    ``P60 -> P37 -> upstream`` and P37's ``signature.bind`` never sees the alias.
    """
    require_npu_opt_in(P60)
    module = _import(DATALOADER_MODULE, P60)
    current = getattr(module, "get_train_dataloader", None)
    if current is None:
        raise PatchError(f"{P60}: {DATALOADER_MODULE} does not provide get_train_dataloader()")
    if getattr(current, _PATCH_MARK, None) == P60:
        return
    UPSTREAM_TARGETS[P60] = current
    wrapper = _make_kwarg_alias_wrapper(current, P60, f"{DATALOADER_MODULE}::get_train_dataloader", KWARG_ALIASES)
    module.get_train_dataloader = wrapper  # type: ignore[assignment]
    rebound = _rebind_exports(P60, current, wrapper, ((REEXPORT_MODULE, "get_train_dataloader"),))
    rebound = rebound + _rebind_captures(P60, current, wrapper, "get_train_dataloader")
    REBOUND_EXPORTS[P60] = rebound


# --------------------------------------------------------------------------- #
# applier wiring
# --------------------------------------------------------------------------- #

#: registry id -> applier, consumed by :func:`nanotron.npu.patches.apply_patch`.
APPLYERS: "Dict[str, Callable[[], None]]" = {
    P36: apply_p36,
    P37: apply_p37,
    P38: apply_p38,
    P53: apply_p53,
    P56: apply_p56,
    P59: apply_p59,
    P60: apply_p60,
}


def apply(patch_id: Optional[str] = None) -> None:
    """Apply one (or every) patch of this module -- convenience entry point."""
    ids = PATCH_IDS if patch_id is None else (patch_id,)
    for entry_id in ids:
        applier = APPLYERS.get(entry_id)
        if applier is None:
            raise PatchError(f"unknown patch id {entry_id!r} (known: {list(PATCH_IDS)})")
        applier()


def _chain_marks(obj: Any) -> List[str]:
    """Patch ids present in a wrapper chain (``wrapper -> __nanotron_npu_wrapped__ -> ...``)."""
    marks: List[str] = []
    current = obj
    for _ in range(16):
        if current is None:
            break
        mark = getattr(current, _PATCH_MARK, None)
        if mark:
            marks.append(str(mark))
        current = getattr(current, "__nanotron_npu_wrapped__", None)
    return marks


def is_applied(patch_id: str) -> bool:
    """True when the NPU wrapper of ``patch_id`` is in the **live chain** of its target.

    P36 sits *under* P53 (P53 chains on P36's wrapper) and P37 sits *under* P60 (P60 chains on
    P37's wrapper), so a naive "is the live attribute mine?" test would report them as not
    applied.  The chain walk keeps the answer honest.

    Safe on any process: a target module that cannot be imported simply means "not applied".
    """
    try:
        if patch_id in (P36, P53):
            module = _import(DATALOADER_MODULE, patch_id)
            current = getattr(module, "dummy_infinite_data_generator", None)
            return patch_id in _chain_marks(current)
        if patch_id in (P37, P60):
            module = _import(DATALOADER_MODULE, patch_id)
            current = getattr(module, "get_train_dataloader", None)
            return patch_id in _chain_marks(current)
        if patch_id == P38:
            for module_name, attribute in P38_TARGETS:
                try:
                    module = importlib.import_module(module_name)
                except ImportError:
                    continue
                current = getattr(module, attribute, None)
                if getattr(current, _PATCH_MARK, None) == P38:
                    return True
            return False
        if patch_id == P56:
            module = _import(DATALOADER_MODULE, P56)
            return getattr(module, "sanity_check_dataloader", None) is npu_sanity_check_dataloader
        if patch_id == P59:
            module = _import(PROCESSING_MODULE, P59)
            return getattr(module, "clm_process", None) is npu_clm_process
    except PatchError:
        return False
    raise PatchError(f"unknown patch id {patch_id!r} (known: {list(PATCH_IDS)})")
