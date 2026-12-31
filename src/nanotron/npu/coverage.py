"""Three-layer reconciliation of the NPU patch set (L1 intent / L2 applier / L3 runtime).

Why this module exists (root cause)
-----------------------------------
Three independent layers each claim to know what protects the NPU training path, and they
can disagree without anybody noticing:

* **L1 -- intent** (:mod:`nanotron.npu.registry`): what *should* be in effect.  It is
  bookkeeping only: :func:`~nanotron.npu.registry.mark_applied` is called by the bootstrap
  for every enabled entry, whether or not the applier really installed anything.
* **L2 -- applier** (:mod:`nanotron.npu.patches`): what is *really* live on the target
  symbol.  An applier may honestly report "not installed" (optional dependency missing,
  target symbol gone) while L1 already says "applied".
* **L3 -- runtime** (:mod:`nanotron.npu.fallback` + the per-wrapper hit counter here): what
  actually *ran*.  A patch that is installed but never called protects nothing.

This module reconciles the three into one report (:func:`build_report`) and turns the
disagreement into a fail-fast check (:func:`assert_consistent`) so the gap cannot silently
re-open:

1. ``L1_applied ⊆ (L2_applied ∪ L2_skipped_with_reason)`` -- nothing may be *claimed*
   applied unless the applier confirms it, or records an explicit reason for not
   installing it;
2. every entry that claims to protect the **training path** must show ``L3_hits > 0``,
   except the explicit :data:`ALLOW_LIST` (P02: dead in the training path, live in tests;
   G02: disabled).  "Training path" here means strictly *before / outside* the step loop --
   see :data:`TRAINING_PATH_IDS` for the membership rule and for the four loop-gated ids
   (P45 / P46 / P48 / P56) that were deliberately moved to :data:`MODEL_CONDITIONAL_IDS`
   so that a valid zero-step resume cannot be turned into a non-zero exit;
3. **no ``position_ids`` branch may be taken in a training report** -- every id of
   :data:`POSITION_IDS_BRANCH_IDS` must show zero hits (:data:`TRAINING_POSITION_IDS_ALLOW_LIST`
   is the explicit, reason-carrying escape hatch and is empty today).  This is the only
   invariant that can tell "the patch is installed and called" (true even in training) from
   "the generation-only branch really ran" (impossible in training).

Design rules
------------
* **torch-free at import time** and **never raises at import**: only
  :mod:`nanotron.npu.registry` / :mod:`nanotron.npu.fallback` are imported here (both
  torch-free); every ``nanotron.npu.patches.*`` module is imported *lazily* inside
  :func:`build_report` and a module that cannot be imported is reported, never fatal.
* **Additive**: :func:`record_hit` only bumps a module-level counter.  It is called from
  inside the already-installed wrappers and changes no return value, no argument and no
  exception -- a diagnostics counter must never be able to break a training step (it
  swallows its own errors for the same reason).
* ``"n/a"`` is a first-class answer: an id whose applier module exposes no predicate is
  reported as ``"n/a"``, **never** silently as ``True``.
"""

from __future__ import annotations

import importlib
import inspect
import logging as _stdlib_logging
import os
from typing import Any, Dict, List, Optional, Tuple

from nanotron.npu import fallback as _fallback
from nanotron.npu import registry as _registry

__all__ = [
    "REPORT_SCHEMA",
    "CoverageInconsistencyError",
    "TRAINING_PATH_IDS",
    "MODEL_CONDITIONAL_IDS",
    "ALLOW_LIST",
    "POSITION_IDS_BRANCH_SUFFIX",
    "POSITION_IDS_BRANCH_IDS",
    "TRAINING_POSITION_IDS_ALLOW_LIST",
    "position_ids_branch_hits",
    "record_hit",
    "get_hits",
    "reset_hits",
    "build_report",
    "violations",
    "assert_consistent",
    "format_report",
]


REPORT_SCHEMA = "nanotron-npu-coverage/1"

_LOGGER = _stdlib_logging.getLogger("nanotron.npu.coverage")

# --------------------------------------------------------------------------- #
# L3: per-wrapper runtime hit counter (additive, never raises)
# --------------------------------------------------------------------------- #

#: ``patch id -> number of runtime calls`` of the wrapper installed for that id.
_HITS: "Dict[str, int]" = {}


def record_hit(patch_id: str) -> None:
    """Count one runtime call of the wrapper installed for ``patch_id``.

    Called from inside the already-installed wrappers (additive: no return value, no
    argument and no exception is changed).  Never raises -- an observability counter must
    not be able to break a training step.
    """
    try:
        key = str(patch_id)
        _HITS[key] = _HITS.get(key, 0) + 1
    except Exception:  # pragma: no cover - diagnostics must never break a kernel call
        pass


def get_hits() -> Dict[str, int]:
    """Copy of the per-patch runtime hit counters."""
    return dict(_HITS)


def reset_hits() -> None:
    """Clear the runtime hit counters (test helper)."""
    _HITS.clear()


# --------------------------------------------------------------------------- #
# classification of what "claims to protect the training path"
# --------------------------------------------------------------------------- #

#: Ids that claim to protect the **training path of every** NPU training run, whatever the
#: model / dataset / checkpointing configuration -- **and** whose only call site fires
#: *before or outside* the training step loop.
#:
#: Membership rule (enforced by ``tests_npu/test_p1_coverage.py``): an id may only live
#: here when **every** one of its call sites runs unconditionally *before* the step loop of
#: ``trainer.train()`` (or is the step loop's own entry point).  An id whose only call sites
#: are *inside* the loop, *behind a step-interval gate*, or *behind a generator's first
#: ``next()`` **must not** be listed here: a **valid** run can then record **zero** hits for
#: it -- e.g. ``iteration_step_info_interval > 1`` with a resume window that contains no
#: ``(step - 1) % interval == 0`` step (P48), or a Generator dataloader for which
#: ``trainer.py:438-442`` returns early without ever calling ``sanity_check_dataloader``
#: (P56) -- and asserting it would turn a run that did nothing wrong into a non-zero exit.
#: The literal *empty step range* (``initial_iter_step > last_iter_step``) is currently
#: blocked upstream by ``trainer.py:249-250``; that is an **upstream** assertion, not part of
#: the NPU contract, so nothing here may depend on it.
#:
#: ====  ==========================================================================
#: id    unconditional call site (all verified against the live upstream source)
#: ====  ==========================================================================
#: P01   ``ParallelContext.set_device`` -- called by P04's body (``parallel/context.py:43``
#:       from ``__init__``), reached from ``trainer.py:170`` (``DistributedTrainer.__init__``)
#: P04   ``ParallelContext.__init__``   -- ``trainer.py:170``
#: P06   ``initialize_torch_distributed`` -- called by P04's body (``parallel/context.py:48``)
#: P17   ``build_model``                 -- ``trainer.py:1098`` inside ``_init_model`` <-
#:       ``_init_model_instance`` (``trainer.py:1022``) <- ``init_model`` <- ``trainer.py:196``
#:       (all inside ``DistributedTrainer.__init__``)
#: P21   ``set_random_seed``             -- ``trainer.py:190`` (``__init__``)
#: P41   ``get_profiler``                -- ``trainer.py:546`` (``train``, **before** the
#:       ``for self.iteration_step in range(...)`` at ``:551``)
#: P44   ``log_libraries_versions``      -- ``trainer.py:282`` (``__init__``)
#: P47   ``DistributedTrainer.__init__`` -- ``run_train.py:411``
#: P51   ``_init_model``                 -- ``trainer.py:1022``, reached from ``trainer.py:196``
#:       (``__init__``)
#: P52   ``train``                       -- ``run_train.py:415`` (the loop's own entry point:
#:       it fires once even when the step range is empty)
#: ====  ==========================================================================
#:
#: Deliberately **not** here (zero hits is legitimate for a valid run):
#:
#: ====  ==========================================================================
#: id    why zero hits is legitimate
#: ====  ==========================================================================
#: P45   every ``nanotron_timer(...)`` call site is **inside** the iteration loop
#:       (``trainer.py:557,614,623,641,662,665,679,716,719`` + ``data/dataloader.py:46,48``)
#: P46   ``Timers.__call__`` -- same call sites as P45 (inside the loop)
#: P48   ``train_step_logs`` -- ``trainer.py:591``, inside the loop **and** gated by
#:       ``trainer.py:590`` ``(step - 1) % iteration_step_info_interval == 0``
#: P56   ``sanity_check_dataloader`` -- ``patches/data.py:566`` sits at the top of a
#:       **generator** body (only fires on the first ``next()``), and ``trainer.py:437-441``
#:       returns early for a Generator dataloader without ever calling it
#: ====  ==========================================================================
TRAINING_PATH_IDS: Tuple[str, ...] = (
    "P01",
    "P04",
    "P06",
    "P17",
    "P21",
    "P41",
    "P44",
    "P47",
    "P51",
    "P52",
)

#: Ids whose runtime hit depends on the model / dataset / checkpointing configuration -- **or
#: on the step loop actually executing at least one iteration** -- so a zero hit count is
#: **not** evidence of a dead patch.  They are reported (never silently dropped) but not
#: asserted.  See the "Deliberately not here" table of :data:`TRAINING_PATH_IDS` for the four
#: loop-gated ids (P45 / P46 / P48 / P56) that were re-classified into this bucket.
MODEL_CONDITIONAL_IDS: Tuple[str, ...] = (
    # model-family specific (llama / starcoder2 / qwen / moe / rotary / attention table)
    "P07",
    "P08",
    "P09",
    "P10",
    "P11",
    "P12",
    "P13",
    "P14",
    "P15",
    "P16",
    "P18",
    "P19",
    "P54",
    # dataset / dataloader shape (dummy generator vs. real dataset, datatrove, HF processing)
    "P36",
    "P37",
    "P38",
    "P53",
    "P59",
    # real-data (CLM / SFT) compensation.  **Measured correction (W4)**: the *hit* counters
    # here do **not** prove that the real-data path was taken -- P61's wrapper records its
    # entry hit on ``_update_dataloader_based_on_training_stages`` unconditionally
    # (``patches/trainer.py``), so a **dummy-data** training run hits P61 as well.  Only the
    # *effect* is real-data-only (the consumption-stats stand-in is attached only when
    # ``current_base_dl.dataset`` exists).  They stay unasserted because a dataset that
    # already implements ``get_consumption_stats`` legitimately records zero *effect*.
    "P60",
    "P61",
    # P62-P67 -- the ``position_ids`` REPL chain of the **generation** path.  **Measured
    # correction (W4)**: it is **not** true that "the training path never reaches them" --
    # every REPL records its *entry* hit unconditionally at the top of the copied body, so a
    # plain training run **does** hit P62-P67 (verified in a real run).  What the training
    # path never does is take the ``position_ids`` **branch**, and that is now observable
    # through the separate branch-level ids in :data:`POSITION_IDS_BRANCH_IDS` (asserted to
    # stay at zero in a training report).  They stay unasserted here because their entry hit
    # is not evidence of anything.
    "P62",
    "P63",
    "P64",
    "P65",
    "P66",
    "P67",
    # generation path only -- decode_text's max_micro_batch_size override (run_generate.py:186
    # hardcodes 2 and exposes no flag); the training path never calls decode_text
    "P68",
    # StarCoder2 config gate + init_model_randomly ParameterDict handling
    "P69",
    "P70",
    # checkpoint / resume / benchmark only
    "P29",
    "P31",
    "P32",
    "P33",
    "P34",
    "P55",
    "P57",
    "P58",
    "P49",
    # only on an explicit benchmark / memory-logging / pair-to-pair run
    "P39",
    "P40",
    "P43",
    # optimizer / zero / grad-accumulator internals (depend on zero_stage / accumulation)
    "P22",
    "P23",
    "P24",
    "P25",
    "P26",
    "P26b",
    "P28",
    # pipeline MemoryBuffer (depends on pp engine)
    "P03",
    # ---- step-loop gated (BLOCKER 1 re-classification) -------------------------------
    # These four only ever run **inside** the iteration loop of ``trainer.train()``, behind a
    # step-interval gate, or behind a generator's first ``next()``.  A zero-step / already
    # finished resume legitimately records zero hits for them, so they must never be asserted.
    "P45",
    "P46",
    "P48",
    "P56",
)

#: Explicit exceptions to the "must show runtime hits" rule.
ALLOW_LIST: "Dict[str, str]" = {
    "P02": (
        "initial_sync is dead in the training path (no caller on the NPU training flow) but "
        "live in tests_npu -- kept registered on purpose, hits are not expected"
    ),
    "G02": "disabled entry (v4.1 V4-05): never applied, so it can never record a hit",
}


# --------------------------------------------------------------------------- #
# branch-level observability of the position_ids REPL chain (W4)
# --------------------------------------------------------------------------- #

#: Suffix of a **branch-level** hit id: ``"<registry id>/position_ids"``.
#:
#: Kept in sync with ``nanotron.npu.patches.position_ids.BRANCH_HIT_SUFFIX`` (asserted by
#: ``tests_npu/test_p1_coverage.py``); duplicated as a literal so that this module stays
#: importable without pulling any applier module in (L2 must stay lazy).
POSITION_IDS_BRANCH_SUFFIX = "/position_ids"

#: The six branch-level ids recorded by ``nanotron.npu.patches.position_ids`` **only** when a
#: REPL really entered its ``position_ids is not None`` branch.
POSITION_IDS_BRANCH_IDS: Tuple[str, ...] = (
    "P62/position_ids",
    "P63/position_ids",
    "P64/position_ids",
    "P65/position_ids",
    "P66/position_ids",
    "P67/position_ids",
)

#: Explicit, documented exemptions from the training invariant below.  **Empty on purpose**:
#: if a legitimate training path ever starts passing ``position_ids``, the invariant fires
#: first and the fix is to add the id here *with a reason* (never to weaken the check).
TRAINING_POSITION_IDS_ALLOW_LIST: "Dict[str, str]" = {}


def position_ids_branch_hits(hits: Optional[Dict[str, Any]] = None) -> Dict[str, int]:
    """``branch id -> hit count`` for every :data:`POSITION_IDS_BRANCH_IDS` entry (non-zero only).

    Args:
        hits: a hit mapping (``None`` reads the live counters via :func:`get_hits`).
    """
    resolved = get_hits() if hits is None else hits
    found: Dict[str, int] = {}
    if not isinstance(resolved, dict):  # pragma: no cover - defensive: a corrupt report must not crash
        return found
    for branch_id in POSITION_IDS_BRANCH_IDS:
        try:
            count = int(resolved.get(branch_id, 0) or 0)
        except (TypeError, ValueError):  # pragma: no cover - a corrupt counter must not crash
            count = 0
        if count > 0:
            found[branch_id] = count
    return found


class CoverageInconsistencyError(RuntimeError):
    """The three audit layers disagree (see :func:`violations` for the details)."""


# --------------------------------------------------------------------------- #
# L1 -- intent (registry bookkeeping)
# --------------------------------------------------------------------------- #


def _entry_view(entry: Any) -> Dict[str, Any]:
    view: Dict[str, Any] = {
        "id": entry.id,
        "enabled": bool(entry.enabled),
        "condition": entry.condition,
        "risk": entry.risk,
        "test": entry.test,
        "work_item": entry.work_item,
        "applied": bool(_registry.is_applied(entry.id)),
        "skipped": bool(_registry.is_skipped(entry.id)),
    }
    if entry.enabled is False:
        view["disabled_reason"] = entry.disabled_reason
    sys_modules_key = getattr(entry, "sys_modules_key", None)
    if sys_modules_key is not None:
        view["kind"] = "SHIM"
        view["target"] = f"sys.modules[{sys_modules_key!r}] -> {entry.provider}"
        view["symbols"] = list(entry.symbols)
    else:
        view["kind"] = entry.kind
        view["target"] = entry.target
        if getattr(entry, "upstream_fingerprint", None):
            view["upstream_fingerprint"] = entry.upstream_fingerprint
    return view


def _layer_intent() -> Dict[str, Any]:
    entries = _registry.dump()
    return {
        "entries": [_entry_view(entry) for entry in entries],
        "counts": {
            "entries": len(entries),
            "patches": len(_registry.dump_patches()),
            "shims": len(_registry.dump_shims()),
            "enabled": len([entry for entry in entries if entry.enabled]),
            "disabled": len([entry for entry in entries if not entry.enabled]),
            "applied": len(_registry.applied_ids()),
            "skipped": len(_registry.skipped_ids()),
        },
        "applied": list(_registry.applied_ids()),
        "skipped_reasons": dict(_registry.skipped_reasons()),
        "disabled": [entry.id for entry in entries if not entry.enabled],
        "table": _registry.format_table(),
    }


# --------------------------------------------------------------------------- #
# L2 -- applier truth (uniform adapter over every ``nanotron.npu.patches.*`` module)
# --------------------------------------------------------------------------- #


def _applier_module_name(entry_id: str) -> Optional[str]:
    try:
        from nanotron.npu.patches import APPLIER_MODULES

        return APPLIER_MODULES.get(entry_id)
    except Exception:  # pragma: no cover - defensive: never let the audit import fail
        return None


def _predicate_arity(predicate: Any) -> Optional[int]:
    """Number of positional parameters of an ``is_applied`` predicate (``None`` = unknown)."""
    try:
        parameters = inspect.signature(predicate).parameters.values()
    except (TypeError, ValueError):  # pragma: no cover - builtins / C callables
        return None
    return len(
        [
            parameter
            for parameter in parameters
            if parameter.kind in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)
        ]
    )


def _call_predicate(module: Any, entry_id: str) -> Tuple[Optional[bool], str]:
    """Uniform call of ``module.is_applied`` -- ``(result, detail)``.

    ``result`` is ``None`` when the module exposes no predicate, when the predicate does
    not cover ``entry_id`` or when calling it failed.  A ``None`` result is reported as
    ``"n/a"`` by the caller -- **never** silently treated as ``True``.
    """
    predicate = getattr(module, "is_applied", None)
    if not callable(predicate):
        return None, "module exposes no is_applied predicate"

    arity = _predicate_arity(predicate)
    if arity is None:
        return None, "cannot introspect the is_applied signature"

    try:
        if arity >= 1:
            return bool(predicate(entry_id)), "is_applied(patch_id)"
        declared = getattr(module, "PATCH_ID", None)
        if declared is not None and str(declared) != entry_id:
            return None, f"no-arg is_applied covers {declared!r}, not {entry_id!r}"
        return bool(predicate()), "is_applied()"
    except Exception as exc:  # noqa: BLE001 - an audit must report, never crash
        return None, f"{type(exc).__name__}: {exc}"


def _module_skips(module: Any) -> Dict[str, Dict[str, str]]:
    skipped = getattr(module, "SKIPPED_TARGETS", None)
    if isinstance(skipped, dict):
        return {str(key): dict(value) for key, value in skipped.items() if isinstance(value, dict)}
    return {}


def _module_installed(module: Any) -> Dict[str, List[str]]:
    installed = getattr(module, "INSTALLED_TARGETS", None)
    if isinstance(installed, dict):
        return {str(key): list(value) for key, value in installed.items()}
    return {}


def _shim_live(spec: Any) -> Tuple[Optional[bool], str]:
    """L2 truth for a shadow shim: does ``sys.modules`` hold *its* shadow module?"""
    import sys

    try:
        from nanotron.npu.shims import _module as shim_module
    except Exception as exc:  # noqa: BLE001 - defensive
        return None, f"nanotron.npu.shims._module unavailable: {type(exc).__name__}: {exc}"
    module = sys.modules.get(spec.sys_modules_key)
    if module is None:
        return False, "no sys.modules entry for the shimmed key"
    owner = shim_module.shim_id_of(module)
    if owner != spec.id:
        return False, f"sys.modules entry is owned by {owner!r}, not {spec.id!r}"
    return True, "shadow module present and owned by this registry id"


def _layer_applier() -> Dict[str, Any]:
    from nanotron.npu.registry import ShimSpec

    results: Dict[str, Any] = {}
    module_cache: Dict[str, Any] = {}
    import_errors: Dict[str, str] = {}

    for entry in _registry.dump():
        entry_id = entry.id
        record: Dict[str, Any] = {"state": "n/a", "detail": "", "module": None}

        if isinstance(entry, ShimSpec):
            live, detail = _shim_live(entry)
            record["module"] = "sys.modules"
            record["detail"] = detail
            record["state"] = "n/a" if live is None else ("applied" if live else "not-applied")
            results[entry_id] = record
            continue

        module_name = _applier_module_name(entry_id)
        if module_name is None:
            record["detail"] = "no applier module registered for this id"
            results[entry_id] = record
            continue

        record["module"] = module_name
        module = module_cache.get(module_name)
        if module is None and module_name not in import_errors:
            try:
                module = importlib.import_module(module_name)
                module_cache[module_name] = module
            except Exception as exc:  # noqa: BLE001 - reported, never fatal
                import_errors[module_name] = f"{type(exc).__name__}: {exc}"
                module = None
        if module_name in import_errors:
            record["state"] = "error"
            record["detail"] = f"applier module not importable: {import_errors[module_name]}"
            results[entry_id] = record
            continue
        assert module is not None

        live, detail = _call_predicate(module, entry_id)
        record["detail"] = detail
        record["state"] = "n/a" if live is None else ("applied" if live else "not-applied")

        skipped = _module_skips(module).get(entry_id)
        if skipped:
            record["skipped_targets"] = skipped
        installed = _module_installed(module).get(entry_id)
        if installed:
            record["installed_targets"] = installed
        results[entry_id] = record

    return {
        "entries": results,
        "applied": [entry_id for entry_id, record in results.items() if record["state"] == "applied"],
        "not_applied": [entry_id for entry_id, record in results.items() if record["state"] == "not-applied"],
        "not_applicable": [entry_id for entry_id, record in results.items() if record["state"] == "n/a"],
        "errors": [entry_id for entry_id, record in results.items() if record["state"] == "error"],
        "module_import_errors": dict(import_errors),
    }


# --------------------------------------------------------------------------- #
# L3 -- runtime (fallback recorder + per-wrapper hits)
# --------------------------------------------------------------------------- #


def _layer_runtime() -> Dict[str, Any]:
    counts = {f"{op}|{reason}": count for (op, reason), count in _fallback.get_fallback_counts().items()}
    events = _fallback.get_fallback_events()
    hits = get_hits()
    return {
        "fallback_counts": counts,
        "fallback_events": [dict(event) for event in events],
        "fallback_event_count": len(events),
        "hits": hits,
        "hit_ids": sorted(hits),
    }


# --------------------------------------------------------------------------- #
# reconciliation
# --------------------------------------------------------------------------- #


def _classification(entry_id: str) -> str:
    if entry_id in ALLOW_LIST:
        return "allow-listed"
    if entry_id in TRAINING_PATH_IDS:
        return "training-path"
    if entry_id in MODEL_CONDITIONAL_IDS:
        return "model-conditional"
    return "unclassified"


def violations(report: Dict[str, Any]) -> List[str]:
    """Every violated invariant of ``report`` (empty list == consistent).

    1. ``L1_applied ⊆ (L2_applied ∪ L2_skipped_with_reason)``;
    2. every applied ``TRAINING_PATH_IDS`` entry that is not in :data:`ALLOW_LIST` must show
       ``L3_hits > 0``;
    3. **training invariant (W4)**: every :data:`POSITION_IDS_BRANCH_IDS` id must show **zero**
       hits.  Coverage is only ever emitted by :mod:`nanotron.npu.entry` (the **training**
       entry -- ``nanotron.npu.generate_entry`` deliberately emits none), and the training path
       calls the model without ``position_ids`` (``LlamaForTraining.forward`` ->
       ``self.model(input_ids=..., input_mask=...)``), so a non-zero branch hit means a
       training run took a generation-only code path.  Exemptions are explicit and carry a
       reason (:data:`TRAINING_POSITION_IDS_ALLOW_LIST`).
    """
    problems: List[str] = []
    intent = report.get("l1_intent", {})
    applier = report.get("l2_applier", {})
    runtime = report.get("l3_runtime", {})

    l2_entries = applier.get("entries", {})
    l2_applied = set(applier.get("applied", []))
    l1_skipped = intent.get("skipped_reasons", {}) or {}
    hits = runtime.get("hits", {}) or {}

    for entry_id in intent.get("applied", []):
        if entry_id in l2_applied:
            continue
        record = l2_entries.get(entry_id, {})
        reasons: List[str] = []
        if entry_id in l1_skipped:
            reasons.append(f"registry skip: {l1_skipped[entry_id]}")
        skipped_targets = record.get("skipped_targets") or {}
        if skipped_targets:
            reasons.append(f"applier skipped targets: {sorted(skipped_targets)}")
        if not reasons:
            problems.append(
                f"L1 claims {entry_id} applied but the applier reports "
                f"state={record.get('state', 'missing')!r} ({record.get('detail', 'no detail')}) "
                "and no skip reason was recorded"
            )

    for entry_id in TRAINING_PATH_IDS:
        if entry_id in ALLOW_LIST:
            continue
        if entry_id not in intent.get("applied", []):
            continue  # not in effect in this process -> it claims nothing here
        if int(hits.get(entry_id, 0)) <= 0:
            problems.append(
                f"{entry_id} claims to protect the training path but recorded 0 runtime hits "
                f"(allow-list it explicitly in coverage.ALLOW_LIST if that is intended)"
            )

    # ---- invariant 3: no position_ids branch may be taken in a training report ----------
    for branch_id, count in position_ids_branch_hits(hits).items():
        reason = TRAINING_POSITION_IDS_ALLOW_LIST.get(branch_id)
        if reason:
            continue  # explicit, documented exemption
        patch_id = branch_id.split("/", 1)[0]
        problems.append(
            f"{branch_id} recorded {count} branch hit(s): the training path must never take "
            f"the position_ids branch of {patch_id}. This report is a TRAINING report "
            "(coverage is only emitted by nanotron.npu.entry; nanotron.npu.generate_entry "
            "emits none), and training calls the model without position_ids "
            "(LlamaForTraining.forward -> self.model(input_ids=..., input_mask=...)), so a "
            "non-zero branch hit means a training run executed generation-only code "
            "(e.g. a position_ids kwarg leaked into the training forward, or a generation "
            "call ran inside the training process). If a legitimate training path really "
            f"passes position_ids, exempt {branch_id!r} explicitly in "
            "coverage.TRAINING_POSITION_IDS_ALLOW_LIST with a reason -- do not weaken the check."
        )
    return problems


def build_report() -> Dict[str, Any]:
    """Reconcile L1 / L2 / L3 into one JSON-serialisable dict (never raises)."""
    try:
        intent = _layer_intent()
    except Exception as exc:  # noqa: BLE001 - an audit must report, never crash
        intent = {"entries": [], "applied": [], "skipped_reasons": {}, "error": f"{type(exc).__name__}: {exc}"}
    try:
        applier = _layer_applier()
    except Exception as exc:  # noqa: BLE001
        applier = {"entries": {}, "applied": [], "error": f"{type(exc).__name__}: {exc}"}
    try:
        runtime = _layer_runtime()
    except Exception as exc:  # noqa: BLE001
        runtime = {"hits": {}, "fallback_counts": {}, "error": f"{type(exc).__name__}: {exc}"}

    report: Dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "env": {
            "NANOTRON_DEVICE": os.environ.get("NANOTRON_DEVICE"),
            "NANOTRON_NPU_FUSED_FALLBACK": os.environ.get(_fallback.FALLBACK_ENV_VAR),
            "fallback_mode": _safe_mode(),
        },
        "l1_intent": intent,
        "l2_applier": applier,
        "l3_runtime": runtime,
        "classification": {
            entry_id: _classification(entry_id) for entry_id in sorted(entry.id for entry in _registry.dump())
        },
        "allow_list": dict(ALLOW_LIST),
        "training_path_ids": list(TRAINING_PATH_IDS),
        "position_ids_branch_ids": list(POSITION_IDS_BRANCH_IDS),
        "position_ids_branch_hits": position_ids_branch_hits(runtime.get("hits") or {}),
        "training_position_ids_allow_list": dict(TRAINING_POSITION_IDS_ALLOW_LIST),
    }
    try:
        problems = violations(report)
    except Exception as exc:  # noqa: BLE001
        problems = [f"coverage audit itself failed: {type(exc).__name__}: {exc}"]
    report["violations"] = problems
    report["consistent"] = not problems
    return report


def _safe_mode() -> str:
    try:
        return _fallback.get_fallback_mode()
    except Exception as exc:  # noqa: BLE001 - an invalid env value must not break the audit
        return f"invalid: {type(exc).__name__}: {exc}"


def assert_consistent(report: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Raise :class:`CoverageInconsistencyError` unless every invariant holds.

    Args:
        report: a report from :func:`build_report`; ``None`` builds one.

    Returns:
        The report (so the caller can log / persist it).

    Raises:
        CoverageInconsistencyError: at least one invariant is violated.
    """
    resolved = build_report() if report is None else report
    problems = list(resolved.get("violations") or violations(resolved))
    if problems:
        raise CoverageInconsistencyError("nanotron.npu coverage layers disagree:\n  - " + "\n  - ".join(problems))
    return resolved


def format_report(report: Dict[str, Any]) -> str:
    """Compact, log-friendly rendering of :func:`build_report`."""
    intent = report.get("l1_intent", {})
    applier = report.get("l2_applier", {})
    runtime = report.get("l3_runtime", {})
    counts = intent.get("counts", {})
    lines = [
        f"nanotron.npu coverage ({report.get('schema')}): "
        f"entries={counts.get('entries')} enabled={counts.get('enabled')} "
        f"applied={counts.get('applied')} skipped={counts.get('skipped')}",
        f"  L2 applier: applied={len(applier.get('applied', []))} "
        f"not-applied={len(applier.get('not_applied', []))} "
        f"n/a={len(applier.get('not_applicable', []))} errors={len(applier.get('errors', []))}",
        f"  L3 runtime: hit ids={runtime.get('hit_ids', [])} "
        f"fallbacks={sorted((runtime.get('fallback_counts') or {}).items())}",
        f"  position_ids branch hits (must be empty in a training report)="
        f"{report.get('position_ids_branch_hits', {})}",
        f"  consistent={report.get('consistent')} violations={report.get('violations', [])}",
    ]
    return "\n".join(lines)
