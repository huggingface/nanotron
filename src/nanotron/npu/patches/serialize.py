"""W18 -- NPU patches for ``nanotron.serialize`` (P29 / P31 / P32 / P33 / P34 / **P57**).

Targets (plan §1.4 rows P29 / P31-P34 + v4.1 V4-05 (b))
-------------------------------------------------------
=========  ==================  ==========================================================
id         kind                target
=========  ==================  ==========================================================
``P29``    **REPL**            ``serialize/optimizer.py::state_dict_to_device``
``P31``    **REPL**            ``serialize/random.py::save_random_states``
``P32``    **REPL**            ``serialize/random.py::load_random_states``
``P33``    **REPL**            ``serialize/metadata.py::DataStageMetadata.__post_init__``
``P34``    **REPL**            ``serialize/metadata.py::TrainingMetadata.__post_init__``
``P57``    **REPL**            ``serialize/main.py::save``
=========  ==================  ==========================================================

Why each one is needed on NPU
-----------------------------
* **P29** -- ``state_dict_to_device`` frees the accelerator cache twice with
  ``torch.cuda.empty_cache()`` (``:136`` / ``:145``) and asserts
  ``state_dict["state"][0]["exp_avg"].device.type == "cuda"`` (``:143``).  The assert is a
  **runtime string comparison**, which the W11 proxy never rewrites (v3 §1.4), so this must
  be a REPL.  ``trainer.py:706`` calls it with the literal ``"cuda"``; the NPU version
  coerces the ``device`` argument through the *single* device-literal rewriter
  (:mod:`nanotron.npu.patches._torch_proxy`) -- no second cuda->npu mapping is introduced.
* **P31** -- ``save_random_states`` writes the raw ``RandomStates`` mapping.  The NPU version
  writes a :class:`CheckpointRandomStates` **payload** that additionally carries the
  process-wide (``GLOBAL_RNG_KEY``) RNG snapshot, so a resume can restore python / NumPy /
  CPU-torch / accelerator RNG.  The file layout (``random/tp-.._dp-.._pp-...pt``) is
  unchanged, so base-written checkpoints stay readable.
* **P32** -- ``load_random_states`` calls ``torch.load(filename)``.  ``torch >= 2.6``
  defaults to ``weights_only=True``, which refuses the pickled ``RandomStates`` dataclass,
  so the NPU version opts in **explicitly and only under ``NANOTRON_DEVICE==npu``** with
  ``weights_only=False``.  This is **trusted-only** (pickle executes code from the file) --
  see the docstring of :func:`npu_load_random_states` and the trust-boundary assertion.
  ``weights_only`` is **never** relaxed globally: the CUDA/CPU path keeps the upstream
  ``torch.load(filename)`` call byte for byte (decision 8, v3 §3 "not restored").
* **P33 / P34** -- the metadata ``__post_init__`` hooks gain the ``folder_accounting``
  semantics (``False`` -> skip the strict per-folder assertion).  The field itself is
  attached **at runtime** with :func:`dataclasses.setattr`; the dataclass **definitions are
  not modified** (no new field, no signature change).
* **P57** -- ``serialize/main.py::save`` (``:49-205``) moves every tied-parameter optimizer
  state tensor with ``tensor.to("cuda")`` at ``:184`` ("Some data is actually on ``cpu``,
  just for this test we most it to ``cuda``").  That is a **Tensor instance method**, so the
  W11 call-scoped proxy cannot reach it and v4.1 V4-05 keeps ``G01`` / ``G01-windowed``
  disabled by default -- the same reason P56 is a REPL.  Saving a checkpoint on NPU would
  otherwise die with ``AssertionError: Torch not compiled with CUDA enabled``.  v4.1 V4-05
  (b) names this exact function as a REPL candidate; the entry therefore pins an
  ``upstream_fingerprint``.

Legacy metadata migration
-------------------------
``folder_accounting`` is not a dataclass field, so ``dacite`` (used by the upstream
``load_meta``) drops it from the raw JSON and a checkpoint cannot carry it through the
untouched ``load_meta``.  This module therefore ships the migration helpers
(:class:`LegacyCheckpointMigrationError`, :func:`build_stage_folder_accounting`,
:func:`migrate_legacy_folder_accounting`) plus :func:`load_meta_with_legacy_migration`,
which migrates the raw payload and hands the resolved per-stage values to the patched
``__post_init__`` through a :class:`contextvars.ContextVar` -- the upstream ``load_meta``
stays untouched.

REPL drift protection (v4.1 V4-08 / W11b)
-----------------------------------------
All six entries copy upstream bodies, so each one pins an ``upstream_fingerprint``;
``bootstrap.selfcheck`` (``repl-fingerprint-match``) fails fast when the upstream file /
target function drifts.

Activation guard
----------------
Every entry point calls :func:`nanotron.npu.patches.require_npu_opt_in` **before**
anything else (in particular before ``torch`` / the target modules are imported), so a
CUDA/CPU process is refused with :class:`~nanotron.npu.patches.PatchError` and nothing is
patched.  This module is **torch-free at import time** (D1 ①, C2' / C4').
"""

from __future__ import annotations

import contextlib
import contextvars
import importlib
import re
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from nanotron.npu import coverage as _coverage
from nanotron.npu.patches import PatchError, require_npu_opt_in

__all__ = [
    "PATCH_IDS",
    "APPLYERS",
    "P29",
    "P31",
    "P32",
    "P33",
    "P34",
    "P57",
    "OPTIMIZER_MODULE",
    "RANDOM_MODULE",
    "METADATA_MODULE",
    "SERIALIZE_MAIN_MODULE",
    "GLOBAL_RNG_KEY",
    "CheckpointRandomStates",
    "CrossTopologyRandomStatesError",
    "LegacyCheckpointMigrationError",
    "UPSTREAM_TARGETS",
    "REBOUND_EXPORTS",
    "checkpoint_random_states_class",
    "parse_random_state_filename",
    "assert_topology_compatible",
    "restore_random_states_in_place",
    "build_stage_folder_accounting",
    "migrate_legacy_folder_accounting",
    "folder_accounting_payload_mapping",
    "legacy_folder_accounting_context",
    "load_meta_with_legacy_migration",
    "npu_state_dict_to_device",
    "npu_save_random_states",
    "npu_load_random_states",
    "npu_data_stage_metadata_post_init",
    "npu_training_metadata_post_init",
    "npu_save",
    "apply_p29",
    "apply_p31",
    "apply_p32",
    "apply_p33",
    "apply_p34",
    "apply_p57",
    "apply",
    "is_applied",
]


P29 = "P29"
P31 = "P31"
P32 = "P32"
P33 = "P33"
P34 = "P34"
#: step 7b (continued) / v4.1 V4-05 (b) -- ``serialize/main.py::save`` ``:184``
#: ``tensor.to("cuda")`` (Tensor instance method, unreachable by the W11 proxy).
P57 = "P57"

#: registry ids implemented by this module, in apply order.
PATCH_IDS = (P29, P31, P32, P33, P34, P57)

OPTIMIZER_MODULE = "nanotron.serialize.optimizer"
RANDOM_MODULE = "nanotron.serialize.random"
METADATA_MODULE = "nanotron.serialize.metadata"
SERIALIZE_MAIN_MODULE = "nanotron.serialize.main"

#: Marker attribute stamped on every replacement installed by this module.
_PATCH_MARK = "__nanotron_npu_patch__"

#: Name of the process-wide RNG entry stored next to the ``RandomStates`` mapping.
GLOBAL_RNG_KEY = "global"

#: ``random/tp-{rank}-of-{size}_dp-{rank}-of-{size}_pp-{rank}-of-{size}.pt``
_RANDOM_STATE_FILENAME_RE = re.compile(
    r"^tp-(?P<tp_rank>\d+)-of-(?P<tp_size>\d+)"
    r"_dp-(?P<dp_rank>\d+)-of-(?P<dp_size>\d+)"
    r"_pp-(?P<pp_rank>\d+)-of-(?P<pp_size>\d+)\.pt$"
)

#: ``patch id -> the upstream object that was replaced`` (audit + test evidence).
UPSTREAM_TARGETS: "Dict[str, Any]" = {}

#: ``patch id -> tuple of "module.attribute" re-exports that were re-bound``.
REBOUND_EXPORTS: "Dict[str, Tuple[str, ...]]" = {}

_MISSING = object()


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

    ``nanotron.serialize`` re-exports everything with ``import *`` and ``nanotron.trainer``
    captures ``state_dict_to_device`` / ``save_random_states`` by name at import time, so a
    patch on the defining module alone would be a **silent no-op** on the training path.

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


def _rebind_if_imported(
    patch_id: str,
    upstream: Any,
    replacement: Any,
    targets: Tuple[Tuple[str, str], ...],
) -> Tuple[str, ...]:
    """Re-bind ``module.attribute`` **only for modules already in ``sys.modules``**.

    Used by P57 for ``nanotron.trainer``, which captured ``save`` by name at import time
    (``trainer.py:99``: ``from nanotron.serialize import (... save ...)`).  Unlike
    :func:`_rebind_exports` this never *forces* an import: a module that is not imported yet
    picks the patched symbol up through its own ``from ... import`` when it is first imported.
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


# --------------------------------------------------------------------------- #
# P29 -- state_dict_to_device (REPL)
# --------------------------------------------------------------------------- #


def npu_state_dict_to_device(state_dict: Dict, device: Any) -> None:
    """NPU replacement of ``nanotron.serialize.optimizer.state_dict_to_device``.

    Two differences from the upstream body, everything else is verbatim:

    1. the accelerator cache is freed through
       :func:`nanotron.npu.device.get_device_module` (``torch.npu``) instead of
       ``torch.cuda``;
    2. the post-condition assert compares against the active backend device type instead of
       the hard-coded ``"cuda"`` (the assert is a runtime string comparison, which the W11
       proxy never rewrites -- that is why this entry is a REPL).

    The ``device`` argument is coerced through the single W11 device-literal rewriter, so
    ``trainer.py:706``'s ``state_dict_to_device(..., "cuda")`` lands on the NPU device.
    """
    require_npu_opt_in(P29)
    _coverage.record_hit(P29)  # L3 observability (additive)

    import torch

    from nanotron.npu.device import get_device_module, get_device_str
    from nanotron.npu.patches import _torch_proxy

    device_module = get_device_module()
    device = _torch_proxy.rewrite_device_value(_torch_proxy._make_ctx(torch), device)

    # Upstream is decorated with ``@torch.no_grad()``; keep the exact same grad mode.
    with torch.no_grad():
        assert (
            state_dict["state"][0]["exp_avg"].device.type == "cpu"
        ), "Optimizer states should be on CPU to avoid extra memory usage when loading from checkpoint"
        device_module.empty_cache()

        for _, optim_state in sorted(state_dict["state"].items(), key=lambda x: x[0]):
            for name, tensor in optim_state.items():
                optim_state[name] = tensor.to(device)

        assert (
            state_dict["state"][0]["exp_avg"].device.type == get_device_str()
        ), "Optimizer states should be on GPU because model is on GPU"
        device_module.empty_cache()


def apply_p29() -> None:
    """Replace ``state_dict_to_device`` with the NPU implementation (idempotent)."""
    require_npu_opt_in(P29)
    module = _import(OPTIMIZER_MODULE, P29)
    current = getattr(module, "state_dict_to_device", None)
    if current is None:
        raise PatchError(f"{P29}: {OPTIMIZER_MODULE} does not provide state_dict_to_device()")
    if current is npu_state_dict_to_device:
        return
    UPSTREAM_TARGETS[P29] = current
    setattr(module, "state_dict_to_device", npu_state_dict_to_device)
    setattr(npu_state_dict_to_device, _PATCH_MARK, P29)
    _rebind_exports(
        P29,
        current,
        npu_state_dict_to_device,
        (
            ("nanotron.serialize", "state_dict_to_device"),
            ("nanotron.trainer", "state_dict_to_device"),
        ),
    )


# --------------------------------------------------------------------------- #
# P31 / P32 -- save / load random states (REPL) + payload helpers
# --------------------------------------------------------------------------- #


class CrossTopologyRandomStatesError(NotImplementedError):
    """Raised when RNG states are resumed under a different parallel topology.

    RNG states are per-rank files named after the topology that produced them, so a
    resharding resume cannot be served from them.  This used to surface as a bare
    ``FileNotFoundError`` from ``torch.load``; it is now an explicit, actionable error so a
    cross-topology resume can never silently run with the wrong RNG states.
    """


_CHECKPOINT_RANDOM_STATES_CLS: Optional[type] = None


def checkpoint_random_states_class() -> type:
    """Build (once) the ``RandomStates`` subclass that carries the process-wide RNG state.

    Created lazily because :mod:`nanotron.random` imports ``torch`` and this module must stay
    torch-free at import time.  The class is bound into this module's globals under its own
    ``__qualname__`` so ``pickle`` (used by ``torch.save`` / ``torch.load``) can resolve it
    by reference.
    """
    global _CHECKPOINT_RANDOM_STATES_CLS
    if _CHECKPOINT_RANDOM_STATES_CLS is not None:
        return _CHECKPOINT_RANDOM_STATES_CLS

    from nanotron.random import RandomStates

    class CheckpointRandomStates(RandomStates):
        """``RandomStates`` mapping + the process-wide (``GLOBAL_RNG_KEY``) RNG state.

        Kept as a ``RandomStates`` subclass so every existing consumer (``loaded[key]``,
        ``loaded == saved``) keeps working unchanged, including on legacy checkpoints that
        only stored a plain ``RandomStates`` object.
        """

        def __init__(self, dict: dict, global_state: Any = None):  # noqa: A002 - upstream name
            super().__init__(dict)
            self.global_state = global_state

        @property
        def has_global_state(self) -> bool:
            """False for legacy checkpoints that never stored the process-wide RNG state."""
            return self.global_state is not None

    CheckpointRandomStates.__qualname__ = "CheckpointRandomStates"
    CheckpointRandomStates.__module__ = __name__
    globals()["CheckpointRandomStates"] = CheckpointRandomStates
    _CHECKPOINT_RANDOM_STATES_CLS = CheckpointRandomStates
    return CheckpointRandomStates


def parse_random_state_filename(name: str) -> Optional[Tuple[int, int, int, int, int, int]]:
    """``(tp_rank, tp_size, dp_rank, dp_size, pp_rank, pp_size)`` or ``None``."""
    match = _RANDOM_STATE_FILENAME_RE.match(name)
    if match is None:
        return None
    return tuple(  # type: ignore[return-value]
        int(match.group(group)) for group in ("tp_rank", "tp_size", "dp_rank", "dp_size", "pp_rank", "pp_size")
    )


def assert_topology_compatible(random_folder: Path, expected_filename: Path) -> None:
    """Explicitly reject a resume whose parallel topology differs from the checkpoint's.

    Raises:
        CrossTopologyRandomStatesError: the checkpoint was written with another
            ``(tp, dp, pp)`` size tuple.  Re-sharding RNG states is not supported.
    """
    expected = parse_random_state_filename(expected_filename.name)
    if expected is None or not random_folder.is_dir():
        # Nothing to compare against: the existence check in the loader produces the
        # explicit error instead.
        return

    current_topology = (expected[1], expected[3], expected[5])
    checkpoint_topologies = set()
    for path in sorted(random_folder.glob("*.pt")):
        parsed = parse_random_state_filename(path.name)
        if parsed is not None:
            checkpoint_topologies.add((parsed[1], parsed[3], parsed[5]))

    if not checkpoint_topologies or current_topology in checkpoint_topologies:
        return

    raise CrossTopologyRandomStatesError(
        "Resuming RNG states across a different parallel topology is not supported: "
        f"{random_folder} was saved with (tp, dp, pp) sizes {sorted(checkpoint_topologies)} "
        f"but the current run uses {current_topology}. Re-sharding `random/*.pt` would "
        "silently mix per-rank RNG states; resume with the original topology instead."
    )


def restore_random_states_in_place(target: Any, source: Any) -> None:
    """Copy every state of ``source`` into ``target`` **in place**.

    Modules are built with a reference to the ``RandomStates`` object created at trainer
    init, so the checkpoint states must be written into that very object instead of
    replacing it -- otherwise the blocks would keep using the freshly initialised states.

    Raises:
        CrossTopologyRandomStatesError: the checkpoint and the current run do not expose
            the same keys (different TP mode / topology).
    """
    missing = sorted(key for key in source if key not in target)
    extra = sorted(key for key in target if key not in source)
    if missing or extra:
        raise CrossTopologyRandomStatesError(
            f"Checkpoint RNG keys do not match the current run: checkpoint-only={missing}, "
            f"current-run-only={extra} (checkpoint keys={sorted(source)}, current keys={sorted(target)}). "
            "Resuming with a different TP mode / parallel topology is not supported; "
            "a key the checkpoint does not carry would otherwise silently keep its freshly "
            "initialised state."
        )
    for key, random_state in source.items():
        target[key] = random_state


def _random_state_filename(parallel_context: Any, root_folder: Path) -> Path:
    from nanotron import distributed as dist

    return (
        Path(root_folder)
        / "random"
        / f"tp-{dist.get_rank(parallel_context.tp_pg)}-of-{parallel_context.tp_pg.size()}"
        f"_dp-{dist.get_rank(parallel_context.dp_pg)}-of-{parallel_context.dp_pg.size()}"
        f"_pp-{dist.get_rank(parallel_context.pp_pg)}-of-{parallel_context.pp_pg.size()}.pt"
    )


def npu_save_random_states(
    random_states: Any,
    parallel_context: Any,
    root_folder: Path,
    global_state: Any = None,
) -> None:
    """NPU replacement of ``nanotron.serialize.random.save_random_states``.

    Writes a :class:`CheckpointRandomStates` **payload** (mapping + process-wide RNG
    snapshot) instead of the bare ``RandomStates`` mapping.  The file layout is unchanged so
    base-written checkpoints stay readable; the optional ``global_state`` argument is an
    additive superset of the upstream signature (the single call site, ``trainer.py:1281``,
    passes three arguments).
    """
    require_npu_opt_in(P31)
    _coverage.record_hit(P31)  # L3 observability (additive)

    import torch

    from nanotron.random import get_current_random_state

    filename = _random_state_filename(parallel_context=parallel_context, root_folder=root_folder)
    filename.parent.mkdir(exist_ok=True, parents=True)

    payload_cls = checkpoint_random_states_class()
    payload = payload_cls(
        dict=dict(random_states),
        global_state=get_current_random_state() if global_state is None else global_state,
    )
    # TODO @thomasw21: That's annoying but this actually uses pickle (unchanged from upstream).
    torch.save(payload, filename)


def npu_load_random_states(parallel_context: Any, root_folder: Path) -> Any:
    """NPU replacement of ``nanotron.serialize.random.load_random_states``.

    **Trusted-only.**  ``weights_only=False`` makes ``torch.load`` unpickle the payload,
    which can execute arbitrary code contained in the file.  The RNG payload is a pickled
    ``RandomStates`` dataclass, so ``weights_only=True`` cannot read it and the load cannot
    be hardened without a format change.  Only load ``random/*.pt`` from a checkpoint
    directory this user produced or otherwise trusts; never point this at a checkpoint of
    unknown provenance.

    The opt-in is **explicit and NPU-conditional**: the very first statement re-checks
    ``NANOTRON_DEVICE == "npu"`` (:func:`require_npu_opt_in`), and the CUDA/CPU path keeps
    the upstream ``torch.load(filename)`` call byte for byte -- ``weights_only`` is never
    relaxed globally (decision 8).

    Returns:
        A :class:`CheckpointRandomStates`; ``has_global_state`` is ``False`` for a legacy
        checkpoint that never stored the process-wide RNG state.
    """
    require_npu_opt_in(P32)
    _coverage.record_hit(P32)  # L3 observability (additive)

    import torch

    payload_cls = checkpoint_random_states_class()

    filename = _random_state_filename(parallel_context=parallel_context, root_folder=root_folder)
    assert_topology_compatible(random_folder=filename.parent, expected_filename=filename)
    if not filename.exists():
        raise FileNotFoundError(
            f"Missing RNG checkpoint file {filename} (root_folder={root_folder}): "
            "`random/*.pt` is required to resume a training run."
        )

    # Trust boundary (the one assertion of this function): unpickling executes code from the
    # file, so the payload must be an existing file **inside the caller-supplied checkpoint
    # root** -- never an arbitrary path handed in from the outside.
    trusted_root = Path(root_folder).resolve()
    resolved = filename.resolve()
    assert resolved.is_file() and resolved.is_relative_to(trusted_root), (
        f"P32 trusted-only: refusing to unpickle {resolved} because it is not a file inside the "
        f"trusted checkpoint root {trusted_root} (weights_only=False executes code from the file)"
    )

    # A27 / decision 8: torch>=2.6 defaults ``weights_only=True``, which refuses the pickled
    # ``RandomStates`` dataclass; this is a checkpoint written by nanotron itself.
    state = torch.load(filename, weights_only=False)

    return _normalise_loaded_state(state, filename, payload_cls)


def _normalise_loaded_state(state: Any, filename: Path, payload_cls: type) -> Any:
    """Strip ``GLOBAL_RNG_KEY`` and normalise every accepted payload shape."""
    from nanotron.random import RandomState, RandomStates

    global_state: Any = None
    if isinstance(state, payload_cls):
        global_state = getattr(state, "global_state", None)
        mapping = dict(state)
    elif isinstance(state, RandomStates):
        mapping = dict(state)
    elif isinstance(state, dict):
        mapping = dict(state)
    else:
        raise ValueError(f"Unexpected RNG checkpoint payload {type(state)} in {filename}")

    if GLOBAL_RNG_KEY in mapping:
        key_state = mapping.pop(GLOBAL_RNG_KEY)
        if global_state is None:
            global_state = key_state

    if not all(isinstance(value, RandomState) for value in mapping.values()):
        raise ValueError(
            f"Unexpected RNG checkpoint payload in {filename}: every entry must be a "
            f"nanotron.random.RandomState, got {sorted(type(v).__name__ for v in mapping.values())}"
        )
    return payload_cls(dict=mapping, global_state=global_state)


def apply_p31() -> None:
    """Replace ``save_random_states`` with the NPU implementation (idempotent)."""
    require_npu_opt_in(P31)
    module = _import(RANDOM_MODULE, P31)
    current = getattr(module, "save_random_states", None)
    if current is None:
        raise PatchError(f"{P31}: {RANDOM_MODULE} does not provide save_random_states()")
    if current is npu_save_random_states:
        return
    UPSTREAM_TARGETS[P31] = current
    setattr(module, "save_random_states", npu_save_random_states)
    setattr(npu_save_random_states, _PATCH_MARK, P31)
    _rebind_exports(
        P31,
        current,
        npu_save_random_states,
        (
            ("nanotron.serialize", "save_random_states"),
            ("nanotron.trainer", "save_random_states"),
        ),
    )


def apply_p32() -> None:
    """Replace ``load_random_states`` with the NPU (trusted-only) implementation (idempotent)."""
    require_npu_opt_in(P32)
    module = _import(RANDOM_MODULE, P32)
    current = getattr(module, "load_random_states", None)
    if current is None:
        raise PatchError(f"{P32}: {RANDOM_MODULE} does not provide load_random_states()")
    if current is npu_load_random_states:
        return
    UPSTREAM_TARGETS[P32] = current
    setattr(module, "load_random_states", npu_load_random_states)
    setattr(npu_load_random_states, _PATCH_MARK, P32)
    _rebind_exports(
        P32,
        current,
        npu_load_random_states,
        (("nanotron.serialize", "load_random_states"),),
    )


# --------------------------------------------------------------------------- #
# P33 / P34 -- metadata __post_init__ (REPL) + legacy migration helpers
# --------------------------------------------------------------------------- #


#: ``{start_training_step: folder_accounting}`` supplied by
#: :func:`load_meta_with_legacy_migration` while the upstream ``load_meta`` constructs the
#: dataclasses (``folder_accounting`` is not a dataclass field, so ``dacite`` drops it).
_MIGRATION_CONTEXT: "contextvars.ContextVar[Optional[Dict[int, bool]]]" = contextvars.ContextVar(
    "nanotron_npu_stage_folder_accounting", default=None
)


class LegacyCheckpointMigrationError(RuntimeError):
    """Raised when a legacy checkpoint stage cannot be migrated unambiguously.

    Checkpoints written before ``folder_accounting`` existed carry no such field, which
    historically meant "keep the strict per-folder accounting checks".  Dummy/HF stages
    never record per-folder tokens, so those checks can never be satisfied for them.
    Instead of guessing (which would silently hide a real Nanoset stage that lost its folder
    accounting), the migration requires the *current* training config and raises this error
    whenever the stage cannot be resolved unambiguously.
    """


def _resolve_stage_folder_accounting(stage: Any) -> Optional[bool]:
    """Explicit attribute first, then the active migration context, else ``None`` (legacy)."""
    existing = getattr(stage, "folder_accounting", _MISSING)
    if existing is not _MISSING:
        return existing
    mapping = _MIGRATION_CONTEXT.get()
    if mapping:
        start_training_step = getattr(stage, "start_training_step", None)
        if start_training_step in mapping:
            return mapping[start_training_step]
    return None


def _runtime_setattr(instance: Any, name: str, value: Any) -> None:
    """Attach ``name`` to a dataclass **instance** at runtime (definition untouched).

    v3 §1.4 rows P33/P34 say "the fields themselves are attached dynamically with ``dataclasses.setattr`` (without changing the dataclass definition)".
    CPython's :mod:`dataclasses` module exposes **no** ``setattr`` function (checked on
    3.12: ``hasattr(dataclasses, "setattr") is False``), so the intent -- *attach the field on
    the instance, never on the class* -- is implemented with the builtin ``setattr`` plus an
    ``object.__setattr__`` fallback for a frozen dataclass.  The dataclass **definition**
    (``dataclasses.fields``) stays byte-identical to base.
    """
    try:
        setattr(instance, name, value)
    except Exception:  # pragma: no cover - frozen dataclass
        object.__setattr__(instance, name, value)


def npu_data_stage_metadata_post_init(self: Any) -> None:
    """NPU replacement of ``DataStageMetadata.__post_init__``.

    Upstream body verbatim (``sequence_length`` fallback) plus the ``folder_accounting``
    semantics: the field is attached **at runtime** (:func:`_runtime_setattr`, the dataclass
    definition is untouched) and, when it is not explicitly ``False``, the strict per-folder
    assertion runs.  ``None`` keeps the historical strict semantics.
    """
    _coverage.record_hit(P33)  # L3 observability (additive)
    if getattr(self, "folder_accounting", _MISSING) is _MISSING:
        _runtime_setattr(self, "folder_accounting", _resolve_stage_folder_accounting(self))

    if self.sequence_length is None:
        self.sequence_length = 4096  # TODO: temp (upstream)

    if self.folder_accounting is not False:
        self.sanity_consumed_train_samples()


def _rollup_folder_accounting(stages: Any) -> Optional[bool]:
    """Stage-level rollup used by the ``TrainingMetadata.folder_accounting`` attribute."""
    if not stages:
        return None
    flags = [getattr(stage, "folder_accounting", None) for stage in stages]
    if all(flag is False for flag in flags):
        return False
    if any(flag is None for flag in flags):
        return None
    return True


def npu_training_metadata_post_init(self: Any) -> None:
    """NPU replacement of ``TrainingMetadata.__post_init__``.

    Upstream asserts and assignments verbatim, with one addition: the per-stage token
    accounting honours ``folder_accounting`` (a stage that opted out accounts
    ``consumed_train_samples * sequence_length`` globally instead of per folder).  The
    rollup is attached **at runtime** with :func:`dataclasses.setattr`; the dataclass
    definition is untouched.
    """
    _coverage.record_hit(P34)  # L3 observability (additive)
    if getattr(self, "folder_accounting", _MISSING) is _MISSING:
        _runtime_setattr(self, "folder_accounting", _rollup_folder_accounting(self.data_stages))

    # NOTE: this is a sanity check after loading a trained checkpoint
    assert (
        self.consumed_train_samples == sum(stage.consumed_train_samples for stage in self.data_stages)
    ), "Mismatch between the total consumed samples and the sum of consumed samples across stages! Something went wrong in the training."

    # Legacy (``folder_accounting=None``) metadata retains the original strict per-folder
    # semantics.  Only stages that explicitly opted out account their tokens globally.
    stage_consumed_tokens = [
        (
            stage.consumed_tokens_all_datasets
            if getattr(stage, "folder_accounting", None) is not False
            else stage.consumed_train_samples * stage.sequence_length
        )
        for stage in self.data_stages
    ]
    if self.consumed_tokens_total is not None:
        assert self.consumed_tokens_total == sum(
            stage_consumed_tokens
        ), "Mismatch between the total consumed tokens and the sum of consumed tokens across stages! Something went wrong in the training."
    else:
        self.consumed_tokens_total = sum(stage_consumed_tokens)

    # TODO(xrsrke): remove this once we entirely remove non-data-stage training
    if self.last_stage_idx is not None:
        assert self.data_stages is not None, "data_stages should not be None if last_stage_idx is not None"


def build_stage_folder_accounting(data_stages: Any) -> Dict[int, bool]:
    """Derive ``{start_training_step: folder_accounting}`` from the current config data stages.

    ``True`` for Nanoset stages (per-folder accounting must stay complete), ``False`` for
    dummy / HF / SFT stages (global-only accounting).

    Raises:
        LegacyCheckpointMigrationError: several current data stages share the same
            ``start_training_step`` (the mapping would be ambiguous).
    """
    # Deferred import: ``nanotron.config`` pulls in the model/parallel stack.
    from nanotron.config.config import NanosetDatasetsArgs

    mapping: Dict[int, bool] = {}
    for stage in data_stages:
        start_training_step = stage.start_training_step
        if start_training_step in mapping:
            raise LegacyCheckpointMigrationError(
                f"Ambiguous current config: several data stages share start_training_step="
                f"{start_training_step}. Legacy checkpoint stages cannot be migrated unambiguously."
            )
        mapping[start_training_step] = isinstance(stage.data.dataset, NanosetDatasetsArgs)
    return mapping


def migrate_legacy_folder_accounting(
    checkpoint_metadata: Dict[str, Any],
    stage_folder_accounting: Optional[Dict[int, bool]],
) -> List[Tuple[str, int, bool]]:
    """Fill in the missing ``folder_accounting`` of legacy stages, in the raw JSON payload.

    A stage is legacy when ``folder_accounting`` is absent or ``null``.  It is migrated from
    the *current* config mapping built by :func:`build_stage_folder_accounting`.

    Returns:
        The list of ``(stage_name, start_training_step, folder_accounting)`` that were migrated.

    Raises:
        LegacyCheckpointMigrationError: no mapping was provided, the stage cannot be matched
            against the current config, or the stage is duplicated/ambiguous.
    """
    migrated: List[Tuple[str, int, bool]] = []
    migrated_steps: Dict[int, str] = {}
    metas = checkpoint_metadata.get("metas") or {}
    for stage in metas.get("data_stages") or []:
        if stage.get("folder_accounting", None) is not None:
            # Already explicit (new checkpoint): never touched.
            continue
        name = stage.get("name", "<unnamed>")
        start_training_step = stage.get("start_training_step")
        if stage_folder_accounting is None:
            raise LegacyCheckpointMigrationError(
                f"Legacy checkpoint stage '{name}' (start_training_step={start_training_step}) has no "
                f"`folder_accounting` field and no current-config stage mapping was provided. Pass "
                f"`stage_folder_accounting=build_stage_folder_accounting(config.data_stages)`."
            )
        if start_training_step in migrated_steps:
            raise LegacyCheckpointMigrationError(
                f"Ambiguous legacy checkpoint: stages '{migrated_steps[start_training_step]}' and '{name}' "
                f"both need migration and both start at step {start_training_step}. Refusing to guess."
            )
        if start_training_step not in stage_folder_accounting:
            raise LegacyCheckpointMigrationError(
                f"Legacy checkpoint stage '{name}' (start_training_step={start_training_step}) has no "
                f"`folder_accounting` field and no data stage of the current config starts at step "
                f"{start_training_step} (current config stages start at "
                f"{sorted(stage_folder_accounting)}). Refusing to guess."
            )
        folder_accounting = stage_folder_accounting[start_training_step]
        stage["folder_accounting"] = folder_accounting
        migrated_steps[start_training_step] = name
        migrated.append((name, start_training_step, folder_accounting))
    return migrated


def folder_accounting_payload_mapping(checkpoint_metadata: Dict[str, Any]) -> Dict[int, bool]:
    """``{start_training_step: folder_accounting}`` for **every** stage of a raw payload.

    The upstream ``load_meta`` builds the dataclasses through ``dacite``, which drops the
    unknown ``folder_accounting`` key, so the values have to be handed to the patched
    ``__post_init__`` through :func:`legacy_folder_accounting_context`.

    Raises:
        LegacyCheckpointMigrationError: two stages share a ``start_training_step`` with
            conflicting values.
    """
    mapping: Dict[int, bool] = {}
    metas = checkpoint_metadata.get("metas") or {}
    for stage in metas.get("data_stages") or []:
        value = stage.get("folder_accounting", None)
        if value is None:
            continue
        start_training_step = stage.get("start_training_step")
        if start_training_step in mapping and mapping[start_training_step] != bool(value):
            raise LegacyCheckpointMigrationError(
                f"Ambiguous checkpoint payload: two stages start at step {start_training_step} with "
                f"conflicting folder_accounting values. Refusing to guess."
            )
        mapping[start_training_step] = bool(value)
    return mapping


@contextlib.contextmanager
def legacy_folder_accounting_context(stage_folder_accounting: Optional[Dict[int, bool]]) -> Iterator[None]:
    """Hand ``{start_training_step: folder_accounting}`` to the patched ``__post_init__``."""
    token = _MIGRATION_CONTEXT.set(dict(stage_folder_accounting) if stage_folder_accounting else None)
    try:
        yield
    finally:
        _MIGRATION_CONTEXT.reset(token)


def load_meta_with_legacy_migration(
    parallel_context: Any,
    root_folder: Path,
    stage_folder_accounting: Optional[Dict[int, bool]] = None,
) -> Any:
    """Load checkpoint metadata through the **untouched** upstream ``load_meta``.

    The raw payload is migrated first (:func:`migrate_legacy_folder_accounting`) and the
    resolved per-stage values are supplied through :func:`legacy_folder_accounting_context`,
    because ``folder_accounting`` is not a dataclass field and ``dacite`` would drop it.
    """
    import json

    from nanotron.constants import CHECKPOINT_FILE_NAME
    from nanotron.serialize.metadata import load_meta

    with open(Path(root_folder) / CHECKPOINT_FILE_NAME, mode="r") as fi:
        payload = json.load(fi)
    migrate_legacy_folder_accounting(payload, stage_folder_accounting)
    mapping = folder_accounting_payload_mapping(payload)
    with legacy_folder_accounting_context(mapping):
        return load_meta(parallel_context=parallel_context, root_folder=root_folder)


def _metadata_class(patch_id: str, class_name: str) -> Tuple[Any, Any]:
    module = _import(METADATA_MODULE, patch_id)
    cls = getattr(module, class_name, None)
    if cls is None:
        raise PatchError(f"{patch_id}: {METADATA_MODULE} does not provide {class_name}")
    return module, cls


def apply_p33() -> None:
    """Replace ``DataStageMetadata.__post_init__`` with the NPU implementation (idempotent)."""
    require_npu_opt_in(P33)
    _, cls = _metadata_class(P33, "DataStageMetadata")
    current = getattr(cls, "__post_init__", None)
    if current is None:
        raise PatchError(f"{P33}: DataStageMetadata does not provide __post_init__()")
    if current is npu_data_stage_metadata_post_init:
        return
    UPSTREAM_TARGETS[P33] = current
    setattr(cls, "__post_init__", npu_data_stage_metadata_post_init)
    setattr(npu_data_stage_metadata_post_init, _PATCH_MARK, P33)


def apply_p34() -> None:
    """Replace ``TrainingMetadata.__post_init__`` with the NPU implementation (idempotent)."""
    require_npu_opt_in(P34)
    _, cls = _metadata_class(P34, "TrainingMetadata")
    current = getattr(cls, "__post_init__", None)
    if current is None:
        raise PatchError(f"{P34}: TrainingMetadata does not provide __post_init__()")
    if current is npu_training_metadata_post_init:
        return
    UPSTREAM_TARGETS[P34] = current
    setattr(cls, "__post_init__", npu_training_metadata_post_init)
    setattr(npu_training_metadata_post_init, _PATCH_MARK, P34)


# --------------------------------------------------------------------------- #
# P57 -- serialize/main.py::save (REPL)
# --------------------------------------------------------------------------- #


def npu_save(
    config,
    model,
    optimizer,
    lr_scheduler,
    parallel_context,
    training_metadata,
    root_folder,
    should_save_config: bool = True,
    should_save_model: bool = True,
    should_save_optimizer: bool = True,
    should_save_lr_scheduler: bool = True,
    sanity_checks: bool = True,
) -> None:
    """NPU replacement of ``nanotron.serialize.main.save`` (``:49-205``).

    Byte-for-byte the upstream body **except** ``:184``:

    * upstream -- ``tensor = tensor.to("cuda")``
    * here     -- ``tensor = tensor.to(get_device_str())``

    ``.to("cuda")`` is a **Tensor instance method**: it resolves through ``type(tensor)``, so
    the W11 call-scoped proxy (which only swaps a module's ``torch`` global) can never reach
    it, and v4.1 V4-05 keeps ``G01`` / ``G01-windowed`` disabled by default.  The line only
    runs when ``sanity_checks=True`` and a **tied** ``NanotronParameter`` has optimizer state
    (``trainer.py:1279`` passes ``sanity_checks=not config.general.ignore_sanity_checks``).

    The upstream module-level names (``save_weights`` / ``save_optimizer`` /
    ``save_lr_scheduler`` / ``save_meta`` / ``logger`` / ...) are re-imported **inside** the
    function from their defining modules, so this module stays torch-free at import time
    (D1 ①, C2' / C4') and always resolves the *live* objects.

    Drift protection: the registry entry pins ``upstream_fingerprint``; ``bootstrap.selfcheck``
    (``repl-fingerprint-match``) fails fast when ``serialize/main.py`` / ``save`` drifts.
    """
    require_npu_opt_in(P57)
    _coverage.record_hit(P57)  # L3 observability (additive)
    # Imported inside the function on purpose: this module must stay torch-free at import.
    from typing import cast

    import torch
    from torch.optim.lr_scheduler import LambdaLR

    from nanotron import distributed as dist
    from nanotron import logging
    from nanotron import optim as optim
    from nanotron.distributed import get_global_rank
    from nanotron.logging import log_rank
    from nanotron.npu.device import get_device_str
    from nanotron.parallel.parameters import NanotronParameter
    from nanotron.sanity_checks import assert_tensor_synced_across_pg, check_optim_state_in_sync
    from nanotron.serialize.main import logger
    from nanotron.serialize.metadata import TrainingMetadata, save_meta
    from nanotron.serialize.optimizer import save_lr_scheduler, save_optimizer
    from nanotron.serialize.weights import save_weights

    assert isinstance(training_metadata, TrainingMetadata)

    try:
        if should_save_config:
            config.save_as_yaml(root_folder / "config.yaml", sanity_checks=sanity_checks)
    except Exception as e:
        # TODO @nouamane: catch full disk error
        log_rank(
            f"Error while saving config: {e}",
            logger=logger,
            level=logging.ERROR,
            rank=0,
        )
        raise e
    try:
        if should_save_model:
            save_weights(model=model, parallel_context=parallel_context, root_folder=root_folder)
    except Exception as e:
        log_rank(
            f"Error while saving weights checkpoint: {e}",
            logger=logger,
            level=logging.ERROR,
            rank=0,
        )
        raise e
    try:
        if should_save_optimizer:
            save_optimizer(optimizer=optimizer, parallel_context=parallel_context, root_folder=root_folder)
    except Exception as e:
        log_rank(
            f"Error while saving optimizer checkpoint: {e}",
            logger=logger,
            level=logging.ERROR,
            rank=0,
        )
        raise e
    try:
        if should_save_lr_scheduler:
            lr_scheduler = cast(LambdaLR, lr_scheduler)
            assert len(lr_scheduler.lr_lambdas) == len(
                optimizer.param_groups
            ), "The number of lambdas functions in the scheduler should be equal to the number of parameter groups in the optimizer."

            save_lr_scheduler(
                lr_scheduler=lr_scheduler,
                is_zero=config.optimizer.zero_stage,
                parallel_context=parallel_context,
                root_folder=root_folder,
            )
    except Exception as e:
        log_rank(
            f"Error while saving lr_scheduler checkpoint: {e}",
            logger=logger,
            level=logging.ERROR,
            rank=0,
        )
        raise e

    save_meta(root_folder=root_folder, parallel_context=parallel_context, training_metadata=training_metadata)

    # TODO @thomas21: sanity check, not sure whether that needs to happen at testing or now (depends how much it costs)
    ###
    # SANITY CHECK: Check that the model params are synchronized across `parallel_context.dp_cp_pg`
    if sanity_checks:
        for name, param_or_buffer in sorted(model.state_dict().items(), key=lambda x: x[0]):
            assert_tensor_synced_across_pg(
                tensor=param_or_buffer,
                pg=parallel_context.dp_cp_pg,
                msg=lambda err: f"{name} are not synced across DP_CP {err}",
            )

        # SANITY CHECK: Check that the tied parameters are synchronized
        sorted_tied_parameters = sorted(
            (
                param
                for parameters_group in optimizer.param_groups
                for param in parameters_group["params"]
                if param.requires_grad and isinstance(param, NanotronParameter) and param.is_tied
            ),
            key=lambda param: param.get_tied_info().name,
        )
        for tied_param in sorted_tied_parameters:
            tied_info = tied_param.get_tied_info()
            group_ranks = tied_info.global_ranks
            group = parallel_context.world_ranks_to_pg[group_ranks]

            assert_tensor_synced_across_pg(
                tensor=tied_param, pg=group, msg=lambda err: f"Tied {tied_info.name} are not synced {err}"
            )
        if not optimizer.inherit_from(optim.ZeroDistributedOptimizer):
            check_optim_state_in_sync(optimizer.state_dict(), parallel_context.dp_cp_pg)

        # SANITY CHECK: tied parameters have their optimizer states synchronized
        # Compute a mapping from id_ to index in the optimizer sense
        state_dict = optimizer.state_dict()
        assert len(optimizer.param_groups) == len(state_dict["param_groups"])
        index_to_param = {}
        for real_param_group, index_param_group in zip(optimizer.param_groups, state_dict["param_groups"]):
            indices = index_param_group["params"]
            parameters = real_param_group["params"]
            assert len(indices) == len(parameters)
            for param, index in zip(parameters, indices):
                assert index not in index_to_param
                index_to_param[index] = param

        current_state_dict = optimizer.state_dict()
        for index, optim_state in sorted(current_state_dict["state"].items(), key=lambda x: x[0]):
            param = index_to_param[index]
            if not isinstance(param, NanotronParameter):
                continue
            if not param.is_tied:
                # If it's not shared, we don't need to check it's synced
                continue
            tied_info = param.get_tied_info()
            group_ranks = tied_info.global_ranks
            group = parallel_context.world_ranks_to_pg[group_ranks]
            reference_rank = 0
            current_rank = dist.get_rank(group)

            for name, tensor in optim_state.items():
                # FIXME @thomasw21: Some data is actually on `cpu`, just for this test we most it to `cuda`
                # P57: the **only** change vs base -- "cuda" -> the active backend device.
                tensor = tensor.to(get_device_str())

                if current_rank == reference_rank:
                    reference_tensor = tensor
                else:
                    reference_tensor = torch.empty_like(tensor)
                dist.broadcast(
                    reference_tensor,
                    src=get_global_rank(group=group, group_rank=reference_rank),
                    group=group,
                )

                torch.testing.assert_close(
                    tensor,
                    reference_tensor,
                    atol=0,
                    rtol=0,
                    msg=lambda msg: f"tensor at {current_state_dict['names'][index]} doesn't match with our reference. Optimizer key: {name}\nCur: {tensor}\nRef: {reference_tensor}\n{msg}",
                )

    dist.barrier(parallel_context.world_pg)


def apply_p57() -> None:
    """Replace ``serialize.main.save`` with the NPU version (idempotent).

    Also re-binds the import-time captures: ``nanotron.serialize`` (package ``import *``
    re-export) and ``nanotron.trainer`` (``trainer.py:99``) -- the latter only when already
    imported.
    """
    require_npu_opt_in(P57)
    module = _import(SERIALIZE_MAIN_MODULE, P57)
    current = getattr(module, "save", None)
    if current is None:
        raise PatchError(f"{P57}: {SERIALIZE_MAIN_MODULE} does not provide save()")
    if current is npu_save:
        return  # already applied
    UPSTREAM_TARGETS[P57] = current
    setattr(module, "save", npu_save)
    setattr(npu_save, _PATCH_MARK, P57)
    rebound = _rebind_exports(P57, current, npu_save, (("nanotron.serialize", "save"),))
    rebound = rebound + _rebind_if_imported(P57, current, npu_save, (("nanotron.trainer", "save"),))
    REBOUND_EXPORTS[P57] = rebound


# --------------------------------------------------------------------------- #
# applier wiring
# --------------------------------------------------------------------------- #

#: registry id -> applier, consumed by :func:`nanotron.npu.patches.apply_patch`.
APPLYERS: "Dict[str, Callable[[], None]]" = {
    P29: apply_p29,
    P31: apply_p31,
    P32: apply_p32,
    P33: apply_p33,
    P34: apply_p34,
    P57: apply_p57,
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
        if patch_id == P29:
            module = _import(OPTIMIZER_MODULE, P29)
            return getattr(module, "state_dict_to_device", None) is npu_state_dict_to_device
        if patch_id == P31:
            module = _import(RANDOM_MODULE, P31)
            return getattr(module, "save_random_states", None) is npu_save_random_states
        if patch_id == P32:
            module = _import(RANDOM_MODULE, P32)
            return getattr(module, "load_random_states", None) is npu_load_random_states
        if patch_id == P33:
            _, cls = _metadata_class(P33, "DataStageMetadata")
            return getattr(cls, "__post_init__", None) is npu_data_stage_metadata_post_init
        if patch_id == P34:
            _, cls = _metadata_class(P34, "TrainingMetadata")
            return getattr(cls, "__post_init__", None) is npu_training_metadata_post_init
        if patch_id == P57:
            module = _import(SERIALIZE_MAIN_MODULE, P57)
            return getattr(module, "save", None) is npu_save
    except PatchError:
        return False
    raise PatchError(f"unknown patch id {patch_id!r} (known: {list(PATCH_IDS)})")
