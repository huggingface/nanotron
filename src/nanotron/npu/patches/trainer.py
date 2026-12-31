"""W21 -- NPU patches for ``nanotron.trainer`` (P47 / P48 / **P51** / **P52** / **P61**).

Targets (v3 §1.4 rows P47-P48 + v4.1 V4-06 gaps **G-A** / **G-B** + step 7b6 **P61**)
--------------------------------------------------------------------------------------
=========  ==================  =============================================================
id         kind                target
=========  ==================  =============================================================
``P47``    WRAP (after)       ``trainer.py::DistributedTrainer.__init__``
``P48``    WRAP-COERCE        ``trainer.py::DistributedTrainer.train_step_logs``
``P51``    WRAP-PROXY         ``trainer.py::DistributedTrainer._init_model``
``P52``    WRAP-PROXY         ``trainer.py::DistributedTrainer.train``
                               (+ chained call window on ``train_step_logs``)
``P55``    WRAP               ``trainer.py::DistributedTrainer._load_model_checkpoint``
``P58``    WRAP               ``trainer.py::DistributedTrainer.__init__``
                               (+ ``nanotron.trainer.load_meta`` rebound **inside** the
                               ``__init__`` call window -> legacy-migration loader)
``P61``    WRAP (after)       ``trainer.py::DistributedTrainer._update_dataloader_based_on_training_stages``
                               (+ ``get_consumption_stats`` attached to the stage dataset)
=========  ==================  =============================================================

The eight Trainer sites (v4.1 V4-06: G-A and G-B merged into one enumeration)
----------------------------------------------------------------------------
===================  ==========================================  ==========
site                 upstream statement                          covered by
===================  ==========================================  ==========
``:549``             ``torch.cuda.empty_cache()`` (``train``)     **P52**
``:927``             ``torch.cuda.memory_allocated()``            **P52** (chain)
``:930``             ``torch.cuda.max_memory_reserved()``         **P52** (chain)
``:1117``            ``torch.tensor(num_params, device="cuda")``  **P51**
``:1118``            ``torch.tensor(size_params, device="cuda")``  **P51**
``:1142``            ``torch.cuda.memory_allocated()``            **P51**
``:1143``            ``torch.cuda.max_memory_allocated()``        **P51**
``:1144``            ``torch.cuda.max_memory_reserved()``         **P51**
===================  ==========================================  ==========

Why ``P48`` and ``P52`` are two ids on one call path
---------------------------------------------------
``train_step_logs`` needs **two** different things:

* **P48** (WRAP-COERCE, v3 §1.4) -- when ``loss_avg is None`` (a **PP>1 non-last stage** never
  computes a loss) the upstream body calls ``loss_avg.item()`` and crashes.  P48 substitutes
  ``torch.zeros((), device=get_device())``.  v4.1 V4-08 §8.9 pins this: *P48 keeps the coerce,
  P52 is added, P48 is never replaced.*
* **P52** (WRAP-PROXY) -- the same body reads ``torch.cuda.memory_allocated()`` /
  ``max_memory_reserved()`` at ``:927`` / ``:930``.  Those are ``torch.cuda`` **attribute**
  lookups inside the function body, which only a call-window proxy can rewrite.

Because the registry requires **one id, one target**, P52's registered target is
``DistributedTrainer.train`` and the ``train_step_logs`` window is installed by the *same*
applier as a **chained** wrapper around whatever ``train_step_logs`` currently is -- i.e.
around P48's wrapper.  P48's coerce therefore stays in the call path (P52 -> P48 -> upstream)
and is never overwritten.

What ``P47`` adds after ``__init__`` (v3 §1.4 row P47)
-----------------------------------------------------
The upstream ``__init__`` returns with everything built; the wrapper then appends

1. one ``[NPU] determinism`` log line (the effective NPU determinism state);
2. ``self._load_checkpoint_random_states()`` -- an NPU-side method attached to the instance;
   base saves the RNG states in ``save_checkpoint`` but never restores them on resume;
3. ``self.configured_lrs`` -- a snapshot of the **configured** per-group learning rates
   (``param_groups[i]["initial_lr"]``, set by ``LambdaLR.__init__`` before any schedule step);
4. ``self._restore_configured_lrs()`` -- re-applies that snapshot to
   ``lr_scheduler.base_lrs`` **only when a loaded scheduler drifted** (a no-op for a fresh
   run and for a resume whose checkpoint carries the same configuration).

``_restore_configured_lrs`` never touches a schedule that is already consistent, and the
current ``param_groups[i]["lr"]`` is recomputed through the scheduler's own ``get_lr()`` so
the warmup / decay curve stays the scheduler's business.

Why ``P55`` exists (step 7b, v4.1 §6 R3 -- public file, npu-side WRAP only)
----------------------------------------------------------------------------
``_load_model_checkpoint`` synchronises a freshly initialised model with

    for _, param in sorted(model.named_parameters(), key=lambda x: x[0]):
        dist.all_reduce(param, op=dist.ReduceOp.AVG, group=self.parallel_context.dp_pg)   # :1067

on **leaf parameters that require grad**, which autograd refuses as an in-place operation
(``RuntimeError: a leaf Variable that requires grad is being used in an in-place
operation``).  The ``@torch.no_grad()`` that protects the *parametrization* is the decorator
of ``LlamaForTraining.init_model_randomly`` (``llama.py:1081``) and only covers the call at
``:1062``; ``trainer.py`` itself contains **no** ``no_grad`` at all.  ``P02`` wraps
``parallel/utils.py::initial_sync`` in exactly the right window, but ``initial_sync(`` has
**zero upstream callers**, so it protects a dead path.  ``P55`` is the same zero-copy WRAP on
the real call path -- the upstream body is never copied, so it cannot drift.

Why ``P58`` exists (step 7b4, C15' -- resume path, npu-side WRAP only)
--------------------------------------------------------------------
The **resume** branch of ``DistributedTrainer.__init__`` loads the checkpoint metadata with

    checkpoint_metadata = load_meta(              # trainer.py:241
        parallel_context=self.parallel_context, root_folder=self.init_checkpoint_path
    )

``load_meta`` is an **import-time capture** (``from nanotron.serialize import load_meta``,
``trainer.py:96``), so it is the *unwrapped* upstream loader: it builds the dataclasses through
``dacite``, which **drops** the ``folder_accounting`` key that P33 attaches at runtime (it is not
a dataclass field, and upstream ``save_meta`` writes ``dataclasses.asdict`` so no checkpoint ever
carries it either).  The stages therefore come back with ``folder_accounting=None`` = the
*strict* per-folder accounting, and a dummy/HF stage (whose
``consumed_tokens_per_dataset_folder`` is always ``{}``) immediately trips P33's
``sanity_consumed_train_samples()``:

    AssertionError: Mismatch between the total consumed samples and the sum of consumed samples
    across dataset folders! consumed_train_samples=10, sequence_length=512,
    consumed_tokens_per_dataset_folder={}

``P58`` closes exactly that hole, **without copying a single upstream line**: for the duration of
the ``__init__`` call window ``nanotron.trainer.load_meta`` is rebound to
:func:`npu_resume_load_meta`, which routes the call through the already-audited
``nanotron.npu.patches.serialize.load_meta_with_legacy_migration`` using
``build_stage_folder_accounting(self.config.data_stages)`` (the **current** config -- the mapping
``migrate_legacy_folder_accounting`` documents).  The original module global is restored when
``__init__`` returns, so nothing outside the window observes a different ``load_meta``.

Why ``P61`` exists (step 7b6 -- upstream defect #2 on the real-data path, public file)
-------------------------------------------------------------------------------------
``trainer.py:576`` calls, **without any ``hasattr`` guard**,

    if hasattr(self.current_base_dl, "dataset"):
        consumption_stats = self.current_base_dl.dataset.get_consumption_stats()      # :576
        current_stage = self.metadata.data_stages[self.metadata.last_stage_idx]
        for folder_path, stats in consumption_stats.items():                          # :580
            current_stage.consumed_tokens_per_dataset_folder[folder_path] = stats["tokens"]

while its immediate neighbour at ``:565`` **is** guarded
(``hasattr(..., "update_consumption_metrics")``).  Only ``BlendableDataset``
(``data/nemo_dataset/blendable_dataset.py:179``) implements ``get_consumption_stats``; the CLM /
SFT real-data path feeds a ``datasets.Dataset`` (or ``EmptyInfiniteDataset`` on the ranks that do
not need data), so the first training step dies with
``AttributeError: 'Dataset' object has no attribute 'get_consumption_stats'``.  The same
unguarded call exists in ``train_step_logs`` (``trainer.py:887``, reached by default because
``DEBUG_DL`` defaults to ``"1"``).  The defect is device independent and ``trainer.py`` is
public / R1-forbidden, so the compensation is NPU-side only.

**What the compensation does -- and why it cannot change the bookkeeping.**  ``P61`` wraps
``_update_dataloader_based_on_training_stages`` (the only place that assigns
``self.current_base_dl``) and, **after** the upstream call, attaches a stand-in
``get_consumption_stats`` to ``self.current_base_dl.dataset`` **only when the dataset does not
already provide one**.  The stand-in returns ``{}``.

* ``BlendableDataset.get_consumption_stats`` returns ``{dataset.folder_path: {"tokens": int}}``
  -- one entry per sub-dataset folder.  A ``datasets.Dataset`` has **no** ``folder_path`` at all
  (it is not a Nanoset), so "the same shape for an equivalent dataset" is the same
  ``Dict[str, Dict[str, int]]`` mapping with **zero** entries: the ``:580`` loop then writes
  nothing and ``current_stage.consumed_tokens_per_dataset_folder`` stays ``{}`` -- exactly the
  state an upstream ``hasattr`` guard would leave, and exactly the state the NPU metadata layer
  already models for HF stages (``folder_accounting=False`` -> global-only accounting, see
  ``patches.serialize.build_stage_folder_accounting`` / P33 / P34 / P58).
* A dataset that **does** implement the method (``BlendableDataset`` on the Nanoset path) is
  never touched, so the per-folder accounting of a Nanoset stage is byte-identical to upstream.
* Nothing is invented: no synthetic folder key is added to ``metadata.json``, and the legacy
  counters at ``:584-587`` (``consumed_train_samples`` / ``consumed_tokens_total`` /
  ``current_stage.consumed_train_samples``) keep running untouched.

The attached object is the **module-level** function :func:`npu_empty_consumption_stats`, so the
dataset stays picklable for ``DataLoader`` workers (``num_loading_workers > 0``).

Import-time captures: none.  ``_update_dataloader_based_on_training_stages`` is resolved through
``self.`` (i.e. through the class), so patching the class attribute is sufficient -- there is no
``from ... import ...`` capture to re-bind, unlike P56 / P59.


Activation guard
----------------
Every entry point calls :func:`nanotron.npu.patches.require_npu_opt_in` **before** anything
else (in particular before ``torch`` / ``nanotron.trainer`` are imported), so a CUDA/CPU
process is refused with :class:`~nanotron.npu.patches.PatchError` and nothing is patched.
This module is **torch-free at import time** (D1 ①, C2' / C4').

Multi-patch module
------------------
This module implements seven registry ids, so it exposes the :data:`APPLYERS` mapping consumed
by :func:`nanotron.npu.patches.apply_patch`.
"""

from __future__ import annotations

import contextlib
import functools
import importlib
import inspect
import os
import types
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from nanotron.npu import coverage as _coverage
from nanotron.npu.patches import PatchError, require_npu_opt_in

__all__ = [
    "PATCH_IDS",
    "APPLYERS",
    "P47",
    "P48",
    "P51",
    "P52",
    "P55",
    "P58",
    "P61",
    "TRAINER_MODULE",
    "TRAINER_CLASS",
    "RESTORE_RNG_ENV_VAR",
    "CONSUMPTION_STATS_METHOD",
    "UPSTREAM_TARGETS",
    "REBOUND_EXPORTS",
    "ATTACH_LOG",
    "npu_after_init",
    "coerce_loss_avg",
    "snapshot_configured_lrs",
    "restore_configured_lrs",
    "load_checkpoint_random_states",
    "npu_empty_consumption_stats",
    "attach_consumption_stats",
    "apply_p47",
    "apply_p48",
    "apply_p51",
    "apply_p52",
    "apply_p55",
    "apply_p58",
    "apply_p61",
    "npu_resume_load_meta",
    "resume_load_meta_window",
    "apply",
    "is_applied",
]


P47 = "P47"
P48 = "P48"
#: v4.1 V4-06 gap G-A -- ``_init_model`` (``:1117/1118`` + ``:1142/1143/1144``).
P51 = "P51"
#: v4.1 V4-06 gap G-B -- ``train`` (``:549``) + the ``train_step_logs`` body (``:927/930``).
P52 = "P52"
#: step 7b -- ``torch.no_grad()`` window on the real init sync path (``:1067``).
P55 = "P55"
#: step 7b4 (C15') -- resume-path ``load_meta`` -> legacy ``folder_accounting`` migration.
P58 = "P58"
#: step 7b6 -- upstream defect #2 on the real-data path: ``trainer.py:576`` calls
#: ``dataset.get_consumption_stats()`` unguarded while only ``BlendableDataset`` implements it.
P61 = "P61"

#: registry ids implemented by this module, in apply order.  **P48 must land before P52**:
#: P52 chains on whatever ``train_step_logs`` currently is (i.e. P48's wrapper).
#: **P58 must land last**: it chains on whatever ``__init__`` currently is (i.e. P47's
#: after-wrap), so the migration window covers the whole upstream ``__init__`` body *and*
#: P47's ``npu_after_init`` tail.  P61 targets a method no other id touches, so its position
#: is free.
PATCH_IDS = (P47, P48, P51, P52, P55, P58, P61)

TRAINER_MODULE = "nanotron.trainer"
TRAINER_CLASS = "DistributedTrainer"

#: Name of the method ``trainer.py:576`` / ``:887`` call on the stage dataset.
CONSUMPTION_STATS_METHOD = "get_consumption_stats"

#: Escape hatch for the P47 resume-side RNG restore (``0`` disables it).
RESTORE_RNG_ENV_VAR = "NANOTRON_NPU_RESTORE_RNG"

#: Marker attribute stamped on every wrapper installed by this module.
_PATCH_MARK = "__nanotron_npu_patch__"

#: ``patch id -> the upstream object that was wrapped`` (audit + test evidence).
UPSTREAM_TARGETS: "Dict[str, Any]" = {}

#: ``patch id -> tuple of "module.attribute" re-exports that were re-bound``.
REBOUND_EXPORTS: "Dict[str, Tuple[str, ...]]" = {}

#: audit trail of every P61 attach attempt: ``{"attached": bool, "dataset": <type name>,
#: "reason": ...}``.  A dataset that already implements ``get_consumption_stats`` is **not**
#: recorded as attached (it is never touched).
ATTACH_LOG: "List[Dict[str, Any]]" = []


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def _trainer_class(patch_id: str) -> Tuple[Any, Any]:
    try:
        module = importlib.import_module(TRAINER_MODULE)
    except ImportError as exc:  # pragma: no cover - defensive
        raise PatchError(f"{patch_id}: target module {TRAINER_MODULE} is not importable: {exc}") from exc
    cls = getattr(module, TRAINER_CLASS, None)
    if cls is None:
        raise PatchError(f"{patch_id}: {TRAINER_MODULE} does not provide {TRAINER_CLASS}")
    return module, cls


# --------------------------------------------------------------------------- #
# P47 -- DistributedTrainer.__init__ (after-wrap)
# --------------------------------------------------------------------------- #


def snapshot_configured_lrs(trainer: Any) -> Optional[List[float]]:
    """Per-group **configured** learning rates (``initial_lr``, set before any schedule step)."""
    optimizer = getattr(trainer, "optimizer", None)
    if optimizer is None:
        return None
    try:
        base_optimizer = optimizer.get_base_optimizer()
    except Exception:  # pragma: no cover - a custom optimizer without get_base_optimizer
        return None
    return [group.get("initial_lr", group.get("lr")) for group in base_optimizer.param_groups]


def restore_configured_lrs(trainer: Any) -> Dict[str, Any]:
    """Re-apply ``trainer.configured_lrs`` to ``lr_scheduler.base_lrs`` **only on drift**.

    A fresh run and a resume whose checkpoint carries the same configuration are no-ops.
    """
    configured = getattr(trainer, "configured_lrs", None)
    scheduler = getattr(trainer, "lr_scheduler", None)
    if not configured or scheduler is None:
        return {"restored": False, "reason": "no snapshot or no lr_scheduler"}
    base_lrs = list(getattr(scheduler, "base_lrs", []) or [])
    if len(base_lrs) != len(configured):
        return {"restored": False, "reason": f"length mismatch {len(base_lrs)} != {len(configured)}"}
    drifted = [index for index, (left, right) in enumerate(zip(base_lrs, configured)) if left != right]
    if not drifted:
        return {"restored": False, "reason": "no drift", "groups": []}

    scheduler.base_lrs = list(configured)
    optimizer = getattr(trainer, "optimizer", None)
    if optimizer is not None:
        try:
            base_optimizer = optimizer.get_base_optimizer()
            # Recompute the *current* lrs through the scheduler's own curve (warmup / decay
            # stay the scheduler's business); only the base value is restored.
            for group, lr in zip(base_optimizer.param_groups, scheduler.get_lr()):
                group["lr"] = lr
        except Exception as exc:  # pragma: no cover - defensive
            return {"restored": True, "groups": drifted, "warning": f"{type(exc).__name__}: {exc}"}
    return {"restored": True, "groups": drifted}


def load_checkpoint_random_states(trainer: Any) -> Dict[str, Any]:
    """Restore the RNG states saved by ``save_checkpoint`` (``random/`` folder).

    Base saves the random states but never restores them on resume; P47 adds the restore so
    a resumed NPU run continues the RNG stream of the checkpoint.  Set
    ``NANOTRON_NPU_RESTORE_RNG=0`` to keep the base behaviour.

    Step 7b4 (C15'): the **process-wide** snapshot that P31 stores next to the mapping
    (``CheckpointRandomStates.global_state``, i.e. python ``random`` / ``numpy`` /
    ``torch`` CPU / accelerator generator) is now restored too.  Before this fix only the
    *per-module* entries of the mapping were replayed, so a resumed run kept whatever
    process RNG state the freshly initialised trainer happened to end ``__init__`` with --
    the accelerator state restored by :func:`npu_set_random_state` (P22) therefore never came
    from the checkpoint, and two runs that reached the same step through different paths
    disagreed on ``global_state.torch_cuda``.  The global restore is applied **last** so it
    wins over the per-key replay.
    """
    if os.environ.get(RESTORE_RNG_ENV_VAR, "1").strip() == "0":
        return {"loaded": False, "reason": f"{RESTORE_RNG_ENV_VAR}=0"}
    root = getattr(trainer, "init_checkpoint_path", None)
    if root is None:
        return {"loaded": False, "reason": "no init_checkpoint_path (fresh run)"}
    root = Path(root)
    if not (root / "random").is_dir():
        return {"loaded": False, "reason": f"no random/ directory under {root}"}

    from nanotron.npu.patches import serialize as npu_serialize
    from nanotron.random import set_random_state

    loaded = npu_serialize.npu_load_random_states(trainer.parallel_context, root)
    restored = []
    for key, state in loaded.items():
        set_random_state(state)
        restored.append(key)

    global_state = getattr(loaded, "global_state", None)
    if global_state is not None:
        # P31 stored the process-wide RNG snapshot; restore it **after** the per-key replay.
        set_random_state(global_state)
        restored.append(npu_serialize.GLOBAL_RNG_KEY)

    return {"loaded": True, "keys": restored, "global_state": global_state is not None}


def npu_after_init(trainer: Any) -> Dict[str, Any]:
    """Everything P47 appends **after** the upstream ``DistributedTrainer.__init__`` returned."""
    require_npu_opt_in(P47)
    import logging as _stdlib_logging

    from nanotron import logging as nanotron_logging
    from nanotron.logging import log_rank
    from nanotron.npu import determinism as npu_determinism

    logger = nanotron_logging.get_logger(TRAINER_MODULE)
    state = npu_determinism.get_determinism_state()
    log_rank(
        f"[NPU] determinism: applied={state.get('applied')} level={state.get('npu_deterministic_level')} "
        f"backend={state.get('backend')}",
        logger=logger,
        level=_stdlib_logging.INFO,
        rank=0,
    )

    # Attach the NPU-side helpers on the instance (no upstream class edit).
    trainer._load_checkpoint_random_states = types.MethodType(load_checkpoint_random_states, trainer)
    trainer._restore_configured_lrs = types.MethodType(restore_configured_lrs, trainer)
    trainer.configured_lrs = snapshot_configured_lrs(trainer)

    rng_report = trainer._load_checkpoint_random_states()
    lr_report = trainer._restore_configured_lrs()
    return {"determinism": state, "rng": rng_report, "lr": lr_report}


def apply_p47() -> None:
    """Install the after-wrap on ``DistributedTrainer.__init__`` (idempotent)."""
    require_npu_opt_in(P47)
    _, cls = _trainer_class(P47)
    current = cls.__dict__.get("__init__")
    if current is None:
        raise PatchError(f"{P47}: {TRAINER_CLASS} does not define __init__")
    if getattr(current, _PATCH_MARK, None) == P47:
        return
    UPSTREAM_TARGETS[P47] = current

    @functools.wraps(current)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        require_npu_opt_in(P47)
        _coverage.record_hit(P47)  # L3 observability (additive)
        result = current(self, *args, **kwargs)
        npu_after_init(self)
        return result

    setattr(wrapper, _PATCH_MARK, P47)
    wrapper.__nanotron_npu_wrapped__ = current  # type: ignore[attr-defined]
    setattr(cls, "__init__", wrapper)


# --------------------------------------------------------------------------- #
# P48 -- train_step_logs (WRAP-COERCE)
# --------------------------------------------------------------------------- #


def coerce_loss_avg(value: Any) -> Any:
    """``None`` -> ``torch.zeros((), device=get_device())`` (PP>1 non-last stage)."""
    if value is not None:
        return value
    import torch

    from nanotron.npu.device import get_device

    return torch.zeros((), device=get_device())


def apply_p48() -> None:
    """Coerce ``loss_avg`` of ``train_step_logs`` (bind + apply defaults, idempotent).

    With **PP>1** a non-last pipeline stage never produces a loss, so the trainer passes
    ``loss_avg=None`` and the upstream body crashes on ``loss_avg.item()``.
    """
    require_npu_opt_in(P48)
    _, cls = _trainer_class(P48)
    current = cls.__dict__.get("train_step_logs")
    if current is None:
        raise PatchError(f"{P48}: {TRAINER_CLASS} does not define train_step_logs()")
    if getattr(current, _PATCH_MARK, None) == P48:
        return
    UPSTREAM_TARGETS[P48] = current
    signature = inspect.signature(current)

    @functools.wraps(current)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        require_npu_opt_in(P48)
        _coverage.record_hit(P48)  # L3 observability (additive)
        bound = signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        if "loss_avg" in bound.arguments:
            bound.arguments["loss_avg"] = coerce_loss_avg(bound.arguments["loss_avg"])
        return current(*bound.args, **bound.kwargs)

    setattr(wrapper, _PATCH_MARK, P48)
    wrapper.__nanotron_npu_wrapped__ = current  # type: ignore[attr-defined]
    setattr(cls, "train_step_logs", wrapper)


# --------------------------------------------------------------------------- #
# P51 -- _init_model (WRAP-PROXY)
# --------------------------------------------------------------------------- #


def apply_p51() -> None:
    """Route ``_init_model`` through the W11 proxy (idempotent, zero copy).

    v4.1 V4-06 gap **G-A**: ``:1117`` / ``:1118``
    ``torch.tensor(num_params, device="cuda")`` (NPU training initialisation hard-crashes)
    and ``:1142`` / ``:1143`` / ``:1144`` ``torch.cuda.memory_*``.
    """
    require_npu_opt_in(P51)
    from nanotron.npu.patches._torch_proxy import wrap_call

    module, cls = _trainer_class(P51)
    current = cls.__dict__.get("_init_model")
    if current is None:
        raise PatchError(f"{P51}: {TRAINER_CLASS} does not define _init_model()")
    if getattr(current, _PATCH_MARK, None) == P51:
        return
    UPSTREAM_TARGETS[P51] = current
    wrapper = wrap_call(current, module=module)
    setattr(wrapper, _PATCH_MARK, P51)
    wrapper.__nanotron_npu_wrapped__ = current  # type: ignore[attr-defined]
    setattr(cls, "_init_model", wrapper)


# --------------------------------------------------------------------------- #
# P52 -- train (WRAP-PROXY) + chained train_step_logs window
# --------------------------------------------------------------------------- #


def _install_proxy_on(patch_id: str, module: Any, cls: Any, attribute: str) -> bool:
    from nanotron.npu.patches._torch_proxy import wrap_call

    current = cls.__dict__.get(attribute)
    if current is None:
        raise PatchError(f"{patch_id}: {TRAINER_CLASS} does not define {attribute}()")
    if getattr(current, _PATCH_MARK, None) == patch_id:
        return False
    UPSTREAM_TARGETS[f"{patch_id}:{attribute}"] = current
    wrapper = wrap_call(current, module=module)
    setattr(wrapper, _PATCH_MARK, patch_id)
    wrapper.__nanotron_npu_wrapped__ = current  # type: ignore[attr-defined]
    setattr(cls, attribute, wrapper)
    return True


def apply_p52() -> None:
    """Open the W11 window on ``train`` (``:549``) and chain it onto ``train_step_logs``.

    v4.1 V4-06 gap **G-B**.  The registered target of P52 is ``DistributedTrainer.train``;
    the ``train_step_logs`` window (``:927`` / ``:930``) is installed by the same applier as a
    **chained** wrapper around the live ``train_step_logs`` -- which at this point is P48's
    coerce wrapper.  P48's semantics are therefore preserved (P52 -> P48 -> upstream) and
    never overwritten.
    """
    require_npu_opt_in(P52)
    module, cls = _trainer_class(P52)
    _install_proxy_on(P52, module, cls, "train")
    _install_proxy_on(P52, module, cls, "train_step_logs")


# --------------------------------------------------------------------------- #
# P55 -- _load_model_checkpoint (WRAP: torch.no_grad())
# --------------------------------------------------------------------------- #


def _make_load_model_checkpoint_wrapper(orig: Callable[..., Any]) -> Callable[..., Any]:
    """Build the ``torch.no_grad()`` wrapper around the upstream ``_load_model_checkpoint``.

    The upstream body is called untouched -- no copy, no drift.  Only the autograd mode of
    the call window changes, which is what makes the in-place ``dist.all_reduce`` on a leaf
    parameter that requires grad (``:1067``) legal.  Identical in shape to P02, but on the
    path that is actually executed (P02's ``initial_sync`` has no upstream caller).
    """

    @functools.wraps(orig)
    def npu_load_model_checkpoint(self: Any, *args: Any, **kwargs: Any) -> Any:
        require_npu_opt_in(P55)
        _coverage.record_hit(P55)  # L3 observability (additive)
        import torch

        with torch.no_grad():
            return orig(self, *args, **kwargs)

    setattr(npu_load_model_checkpoint, _PATCH_MARK, P55)
    npu_load_model_checkpoint.__nanotron_npu_wrapped__ = orig  # type: ignore[attr-defined]
    return npu_load_model_checkpoint


def apply_p55() -> None:
    """Wrap ``DistributedTrainer._load_model_checkpoint`` in ``torch.no_grad()`` (idempotent)."""
    require_npu_opt_in(P55)
    _, cls = _trainer_class(P55)
    current = cls.__dict__.get("_load_model_checkpoint")
    if current is None:
        raise PatchError(f"{P55}: {TRAINER_CLASS} does not define _load_model_checkpoint()")
    if getattr(current, _PATCH_MARK, None) == P55:
        return
    UPSTREAM_TARGETS[P55] = current
    setattr(cls, "_load_model_checkpoint", _make_load_model_checkpoint_wrapper(current))


# --------------------------------------------------------------------------- #
# P58 -- DistributedTrainer.__init__ (WRAP: resume-path load_meta migration)
# --------------------------------------------------------------------------- #


def npu_resume_load_meta(trainer: Any, parallel_context: Any, root_folder: Any) -> Any:
    """``nanotron.trainer.load_meta`` replacement used **inside** the P58 ``__init__`` window.

    Routes the upstream ``load_meta`` call (``trainer.py:241``) through
    :func:`nanotron.npu.patches.serialize.load_meta_with_legacy_migration` so that the
    ``folder_accounting`` value P33 needs survives ``dacite``.  The mapping is derived from
    the **current** training config (``self.config.data_stages``) -- exactly what
    ``migrate_legacy_folder_accounting`` documents -- and is resolved **lazily at call time**
    (the upstream ``__init__`` only sets ``self.config`` a few lines after the wrapper enters).

    Nothing upstream is copied: the upstream ``load_meta`` is still the function that parses
    the file, it merely runs inside ``legacy_folder_accounting_context``.
    """
    require_npu_opt_in(P58)
    from nanotron.npu.patches import serialize as npu_serialize

    config = getattr(trainer, "config", None)
    stage_folder_accounting = (
        npu_serialize.build_stage_folder_accounting(config.data_stages) if config is not None else None
    )
    return npu_serialize.load_meta_with_legacy_migration(
        parallel_context=parallel_context,
        root_folder=root_folder,
        stage_folder_accounting=stage_folder_accounting,
    )


@contextlib.contextmanager
def resume_load_meta_window(trainer: Any) -> Iterator[Callable[..., Any]]:
    """Rebind ``nanotron.trainer.load_meta`` to the migration loader for the duration of the block.

    ``trainer.py:241`` resolves ``load_meta`` through the module global captured at
    ``trainer.py:96``, so this is the only way to make the **resume** branch go through
    :func:`npu_resume_load_meta` without touching the public file.  The original global is
    restored on exit (minimal blast radius; outside the window CUDA/CPU semantics are
    byte-identical to upstream).
    """
    require_npu_opt_in(P58)
    module = importlib.import_module(TRAINER_MODULE)
    upstream_load_meta = getattr(module, "load_meta", None)
    if upstream_load_meta is None:
        raise PatchError(
            f"{P58}: {TRAINER_MODULE} does not expose a `load_meta` name "
            "(the resume path at trainer.py:241 would not be covered)"
        )

    def _bound_load_meta(parallel_context: Any, root_folder: Any) -> Any:
        return npu_resume_load_meta(trainer, parallel_context, root_folder)

    setattr(_bound_load_meta, _PATCH_MARK, P58)
    setattr(module, "load_meta", _bound_load_meta)
    REBOUND_EXPORTS[P58] = (f"{TRAINER_MODULE}.load_meta",)
    try:
        yield _bound_load_meta
    finally:
        setattr(module, "load_meta", upstream_load_meta)
        REBOUND_EXPORTS[P58] = ()


def apply_p58() -> None:
    """Make the resume path of ``DistributedTrainer.__init__`` use the migration loader.

    Idempotent.  Chains on whatever ``__init__`` currently is (P47's after-wrap when P47 was
    applied first), so the rebind window covers the whole upstream body.
    """
    require_npu_opt_in(P58)
    _, cls = _trainer_class(P58)
    current = cls.__dict__.get("__init__")
    if current is None:
        raise PatchError(f"{P58}: {TRAINER_CLASS} does not define __init__")
    if getattr(current, _PATCH_MARK, None) == P58:
        return
    UPSTREAM_TARGETS[P58] = current

    @functools.wraps(current)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        require_npu_opt_in(P58)
        _coverage.record_hit(P58)  # L3 observability (additive)
        with resume_load_meta_window(self):
            return current(self, *args, **kwargs)

    setattr(wrapper, _PATCH_MARK, P58)
    wrapper.__nanotron_npu_wrapped__ = current  # type: ignore[attr-defined]
    setattr(cls, "__init__", wrapper)


# --------------------------------------------------------------------------- #
# P61 -- _update_dataloader_based_on_training_stages (WRAP after: consumption-stats guard)
# --------------------------------------------------------------------------- #


def npu_empty_consumption_stats() -> Dict[str, Dict[str, int]]:
    """Stand-in for ``BlendableDataset.get_consumption_stats`` on a dataset that has none.

    ``BlendableDataset.get_consumption_stats`` (``blendable_dataset.py:179``) returns
    ``{dataset.folder_path: {"tokens": int}}`` -- one entry per sub-dataset folder.  A CLM /
    SFT ``datasets.Dataset`` has no ``folder_path`` (it is not a Nanoset), so the same shape
    ``Dict[str, Dict[str, int]]`` with **zero** entries is the equivalent answer: the
    ``trainer.py:580`` loop then writes nothing and
    ``current_stage.consumed_tokens_per_dataset_folder`` stays ``{}`` -- byte-identical to what
    an upstream ``hasattr`` guard (the one the neighbour at ``:565`` already has) would leave,
    and exactly the state the NPU metadata layer models for HF stages (``folder_accounting=False``
    -> global-only accounting, ``patches.serialize.build_stage_folder_accounting``).

    The function is **module level** on purpose: it is attached as an instance attribute of the
    dataset, so it must stay picklable for ``DataLoader`` workers (``num_loading_workers > 0``).
    """
    return {}


def attach_consumption_stats(dataset: Any) -> bool:
    """Attach :func:`npu_empty_consumption_stats` to ``dataset`` **only when it has none**.

    Returns ``True`` when the stand-in was attached.  A dataset that already implements
    ``get_consumption_stats`` (``BlendableDataset`` on the Nanoset path) is **never** touched,
    so its per-folder accounting stays byte-identical to upstream.

    A dataset that refuses ``setattr`` (e.g. ``__slots__``) is recorded in :data:`ATTACH_LOG`
    with its reason and left alone: the compensation did not happen, and the upstream
    ``AttributeError`` then remains a loud, honest failure instead of a silent divergence.
    """
    require_npu_opt_in(P61)
    if dataset is None:
        return False
    if hasattr(dataset, CONSUMPTION_STATS_METHOD):
        return False
    try:
        setattr(dataset, CONSUMPTION_STATS_METHOD, npu_empty_consumption_stats)
    except Exception as exc:  # pragma: no cover - a dataset that forbids attribute setting
        ATTACH_LOG.append(
            {"attached": False, "dataset": type(dataset).__name__, "reason": f"{type(exc).__name__}: {exc}"}
        )
        return False
    ATTACH_LOG.append({"attached": True, "dataset": type(dataset).__name__})
    return True


def apply_p61() -> None:
    """Install the after-wrap on ``_update_dataloader_based_on_training_stages`` (idempotent).

    The upstream body is called untouched (zero copy, no ``upstream_fingerprint`` needed).  After
    it returned, ``self.current_base_dl`` holds the dataloader of the current stage -- the only
    place in ``trainer.py`` that assigns it (``:436`` / ``:517``) -- so the wrapper attaches the
    consumption-stats stand-in to ``self.current_base_dl.dataset`` when the dataset has none.

    The dummy-data path is unaffected: a generator has no ``dataset`` attribute, so
    ``getattr(base_dl, "dataset", None)`` is ``None`` and nothing is attached (and the upstream
    ``hasattr(self.current_base_dl, "dataset")`` guard at ``:575`` already skips it).
    """
    require_npu_opt_in(P61)
    _, cls = _trainer_class(P61)
    current = cls.__dict__.get("_update_dataloader_based_on_training_stages")
    if current is None:
        raise PatchError(f"{P61}: {TRAINER_CLASS} does not define _update_dataloader_based_on_training_stages()")
    if getattr(current, _PATCH_MARK, None) == P61:
        return
    UPSTREAM_TARGETS[P61] = current

    @functools.wraps(current)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        require_npu_opt_in(P61)
        _coverage.record_hit(P61)  # L3 observability (additive)
        result = current(self, *args, **kwargs)
        base_dl = getattr(self, "current_base_dl", None)
        dataset = getattr(base_dl, "dataset", None)
        if dataset is not None:
            attach_consumption_stats(dataset)
        return result

    setattr(wrapper, _PATCH_MARK, P61)
    wrapper.__nanotron_npu_wrapped__ = current  # type: ignore[attr-defined]
    setattr(cls, "_update_dataloader_based_on_training_stages", wrapper)


# --------------------------------------------------------------------------- #
# applier wiring
# --------------------------------------------------------------------------- #

#: registry id -> applier, consumed by :func:`nanotron.npu.patches.apply_patch`.
APPLYERS: "Dict[str, Callable[[], None]]" = {
    P47: apply_p47,
    P48: apply_p48,
    P51: apply_p51,
    P52: apply_p52,
    P55: apply_p55,
    P58: apply_p58,
    P61: apply_p61,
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

    P48 sits *under* P52 (P52 chains on P48's coerce wrapper), so a naive "is the live
    attribute mine?" test would report P48 as not applied.  The chain walk keeps the answer
    honest and is exactly what proves "P48's coerce was not overwritten by P52".

    Safe on any process: a target module that cannot be imported simply means "not applied".
    """
    try:
        _, cls = _trainer_class(patch_id)
    except PatchError:
        return False
    if patch_id == P47:
        # P58 (step 7b4) chains on top of P47's after-wrap, so a naive "is the live attribute
        # mine?" test would report P47 as not applied.  The chain walk keeps the answer honest.
        return P47 in _chain_marks(cls.__dict__.get("__init__"))
    if patch_id == P48:
        return P48 in _chain_marks(cls.__dict__.get("train_step_logs"))
    if patch_id == P51:
        return getattr(cls.__dict__.get("_init_model"), _PATCH_MARK, None) == P51
    if patch_id == P52:
        return (
            getattr(cls.__dict__.get("train"), _PATCH_MARK, None) == P52
            and getattr(cls.__dict__.get("train_step_logs"), _PATCH_MARK, None) == P52
        )
    if patch_id == P55:
        return getattr(cls.__dict__.get("_load_model_checkpoint"), _PATCH_MARK, None) == P55
    if patch_id == P58:
        return getattr(cls.__dict__.get("__init__"), _PATCH_MARK, None) == P58
    if patch_id == P61:
        return (
            getattr(cls.__dict__.get("_update_dataloader_based_on_training_stages"), _PATCH_MARK, None) == P61
        )
    raise PatchError(f"unknown patch id {patch_id!r} (known: {list(PATCH_IDS)})")
