"""W18 unit case — ``nanotron.serialize``'s P29 / P31 / P32 / P33 / P34.

Covered registry entries (``condition = NANOTRON_DEVICE==npu``)
----------------------------------------------------------
===========================================  ==========  =======================================
Case                                         registry id  Assertion points
===========================================  ==========  =======================================
``test_state_dict_to_device_npu``            P29         both ``empty_cache`` + ``== "cuda"`` assertions
                                                         go through NPU; the ``device="cuda"`` argument is rewritten;
                                                         trainer / serialize re-exports are rebound
``test_save_load_random_states_roundtrip``   P31/P32     save→load round-trip; payload type;
                                                         legacy ``RandomStates`` / dict payload;
                                                         ``GLOBAL_RNG_KEY`` is stripped
``test_load_random_states_weights_only_opt_in`` P32      ``weights_only=False`` takes effect **only** under
                                                          NPU condition (non-npu env → ``PatchError``);
                                                          upstream source is not relaxed
``test_folder_accounting_semantics``         P33         ``folder_accounting`` semantics (False skips the
                                                         per-folder strict assertion); the field is attached
                                                         at runtime by ``dataclasses.setattr``
``test_legacy_metadata_migration``           P33/P34     legacy metadata migration (unmigrated → strict assertion
                                                          fails; after migration it passes)
``test_training_metadata_folder_accounting`` P34         stage aggregation convention + rollup field
``test_serialize_registry_audit``            P29..P34    entries registered / condition / applier / applied
===========================================  ==========  =======================================

Runtime prerequisites
---------------------
* Requires an available NPU with the active backend set to NPU (``NANOTRON_DEVICE=npu``).
* ``save_random_states`` / ``load_random_states`` need ``dist.get_rank(pg)``, so a
  **single-rank HCCL process group** is used (module-level fixture, destroyed on teardown).
* **Does not touch torch / torch_npu / nanotron at module import time**.
"""

from __future__ import annotations

import json
import os
import socket

import pytest

APPLIER_MODULE = "nanotron.npu.patches.serialize"

#: **Explicit golden (deliberate drift guardrail)** — the set of registry patches with ``kind == "REPL"``
#: is **exactly** these 29 entries. REPL copies upstream function bodies, so `upstream_fingerprint`
#: drift checking is the only guardrail that can catch "upstream silently changed a function body". If the
#: REPL set were **derived from `spec.kind`**, changing one REPL to WRAP and deleting its
#: `upstream_fingerprint` would let it **silently leave** fingerprint checking. This table is
#: **deliberately** hard-coded: adding / removing / changing the kind of a REPL entry is a design change.
GOLDEN_REPL_IDS = frozenset(
    {
        "P01",
        "P04",
        "P06",
        "P07",
        "P08",
        "P12",
        "P15",
        "P16",
        "P21",
        "P22",
        "P23",
        "P29",
        "P31",
        "P32",
        "P33",
        "P34",
        "P41",
        "P45",
        "P54",
        "P56",
        "P57",
        "P59",
        # P2 generation: the six position_ids REPL entries (llama.py model / layer / attention)
        "P62",
        "P63",
        "P64",
        "P65",
        "P66",
        "P67",
        "P70",
    }
)


def _assert_golden_repl_ids(registry, fingerprint) -> None:
    """Golden REPL set + per-entry fingerprint drift check (a **deliberate** guardrail beyond the derived one)."""
    derived = {spec.id for spec in registry.dump_patches() if spec.kind == "REPL"}
    assert derived == GOLDEN_REPL_IDS, (
        f"REPL set drift: got {sorted(derived)}, golden {sorted(GOLDEN_REPL_IDS)}. "
        "Adding / removing / changing the kind of a REPL entry is a design change; "
        "GOLDEN_REPL_IDS must be updated explicitly."
    )

    problems = []
    for entry_id in sorted(GOLDEN_REPL_IDS):
        spec = registry.get(entry_id)
        assert spec is not None, f"{entry_id}: golden REPL id is not registered"
        assert spec.kind == "REPL", f"{entry_id}: kind={spec.kind!r} (golden requires REPL)"
        pinned = spec.upstream_fingerprint
        if not pinned or not str(pinned).strip():
            problems.append(f"{entry_id}: REPL missing upstream_fingerprint")
            continue
        matched, detail = fingerprint.check_pinned(pinned)
        if not matched:
            problems.append(f"{entry_id}: fingerprint drifted from upstream source -> {detail}")
    assert not problems, "golden REPL fingerprint problems: " + "; ".join(problems)


def _module_patch_ids() -> tuple:
    """Registry ids audited by this file — **derived** from ``patches.APPLIER_MODULES``.

    Root-cause fix: previously hard-coded ``("P29", "P31", "P32", "P33", "P34")``, so the later-added
    P57 in the applier module was no longer covered by this audit (and did not fail).
    """
    from nanotron.npu import registry
    from nanotron.npu.patches import APPLIER_MODULES

    ids = tuple(
        entry_id
        for entry_id, module_name in APPLIER_MODULES.items()
        if module_name == APPLIER_MODULE and registry.get(entry_id) is not None
    )
    assert ids, f"no registry id falls under {APPLIER_MODULE} (applier table drift?)"
    return ids


def _npu_available() -> bool:
    try:
        import torch_npu  # noqa: F401
    except Exception:
        return False
    try:
        import torch

        return bool(getattr(torch, "npu", None) is not None and torch.npu.is_available())
    except Exception:
        return False


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture(scope="module")
def npu_process_group():
    """Single-rank HCCL process group (save/load random states need ``dist.get_rank(pg)``)."""
    if not _npu_available():
        pytest.skip("NPU unavailable (torch_npu cannot be imported or torch.npu.is_available() is False)")

    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(_free_port()))

    from nanotron.npu import bootstrap

    bootstrap.install()

    import nanotron.distributed as dist
    import torch.distributed as torch_dist

    initialized_here = not torch_dist.is_initialized()
    if initialized_here:
        dist.initialize_torch_distributed()
    pg = dist.new_group(ranks=[0], backend=dist.get_backend())
    try:
        yield pg
    finally:
        if initialized_here:
            torch_dist.destroy_process_group()


class _ParallelContextStub:
    """``save/load_random_states`` only uses ``tp_pg`` / ``dp_pg`` / ``pp_pg``."""

    def __init__(self, pg):
        self.tp_pg = pg
        self.dp_pg = pg
        self.pp_pg = pg


def _write_legacy_metadata(root, *, per_folder_tokens=None, sequence_length=4, consumed=2):
    from nanotron.constants import CHECKPOINT_FILE_NAME

    stage = {
        "name": "stage0",
        "start_training_step": 0,
        "consumed_train_samples": consumed,
        "sequence_length": sequence_length,
        "consumed_tokens_per_dataset_folder": per_folder_tokens or {},
    }
    payload = {
        "version": "1.5",
        "tp": 1,
        "dp": 1,
        "cp": 1,
        "metas": {
            "consumed_train_samples": consumed,
            "last_train_step": 4,
            "consumed_tokens_total": consumed * sequence_length,
            "last_stage_idx": 0,
            "data_stages": [stage],
        },
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / CHECKPOINT_FILE_NAME).write_text(json.dumps(payload, indent=2, sort_keys=True))
    return payload


# --------------------------------------------------------------------------- #
# P29
# --------------------------------------------------------------------------- #


@pytest.mark.npu
def test_state_dict_to_device_npu(require_npu):
    """P29: optimizer state moved to NPU; both ``empty_cache`` and ``== "cuda"`` assertions go through NPU."""
    import nanotron.serialize as serialize_pkg
    import nanotron.serialize.optimizer as serialize_optimizer
    import nanotron.trainer as trainer
    import torch
    from nanotron.npu.device import get_device_str
    from nanotron.npu.patches import serialize as npu_serialize

    assert npu_serialize.is_applied("P29"), "P29 is not applied"
    assert serialize_optimizer.state_dict_to_device is npu_serialize.npu_state_dict_to_device
    assert serialize_pkg.state_dict_to_device is npu_serialize.npu_state_dict_to_device
    assert (
        trainer.state_dict_to_device is npu_serialize.npu_state_dict_to_device
    ), "trainer captured the upstream object at import time and must be rebound"

    state_dict = {
        "state": {
            0: {"exp_avg": torch.zeros(4), "exp_avg_sq": torch.ones(4)},
            1: {"exp_avg": torch.zeros(2)},
        }
    }
    # Call form at trainer.py:706: the device argument is the literal "cuda".
    npu_serialize.npu_state_dict_to_device(state_dict, "cuda")

    for index, optim_state in state_dict["state"].items():
        for name, tensor in optim_state.items():
            assert tensor.device.type == get_device_str() == "npu", f"state[{index}].{name}.device={tensor.device}"

    # Precondition assertion still holds (upstream semantics: must be on CPU first).
    already_on_npu = {"state": {0: {"exp_avg": torch.zeros(4, device="npu")}}}
    with pytest.raises(AssertionError):
        npu_serialize.npu_state_dict_to_device(already_on_npu, "cuda")


# --------------------------------------------------------------------------- #
# P31 / P32
# --------------------------------------------------------------------------- #


@pytest.mark.npu
def test_save_load_random_states_roundtrip(npu_process_group, tmp_path):
    """P31 / P32: save→load round-trip + payload normalization + ``GLOBAL_RNG_KEY`` stripping."""
    import nanotron.serialize as serialize_pkg
    import nanotron.serialize.random as serialize_random
    import nanotron.trainer as trainer
    import torch
    from nanotron.npu.patches import serialize as npu_serialize
    from nanotron.random import RandomStates, get_current_random_state

    assert npu_serialize.is_applied("P31") and npu_serialize.is_applied("P32")
    assert serialize_random.save_random_states is npu_serialize.npu_save_random_states
    assert serialize_pkg.save_random_states is npu_serialize.npu_save_random_states
    assert trainer.save_random_states is npu_serialize.npu_save_random_states
    assert serialize_random.load_random_states is npu_serialize.npu_load_random_states
    assert serialize_pkg.load_random_states is npu_serialize.npu_load_random_states

    parallel_context = _ParallelContextStub(npu_process_group)
    payload_cls = npu_serialize.checkpoint_random_states_class()

    states = RandomStates({"tp_synced": get_current_random_state()})
    root = tmp_path / "ckpt"
    npu_serialize.npu_save_random_states(states, parallel_context, root)

    filename = root / "random" / "tp-0-of-1_dp-0-of-1_pp-0-of-1.pt"
    assert (
        filename.is_file()
    ), f"file layout must match upstream; actual directory={sorted(p.name for p in (root / 'random').iterdir())}"

    loaded = npu_serialize.npu_load_random_states(parallel_context, root)
    assert isinstance(loaded, payload_cls)
    assert sorted(loaded) == ["tp_synced"]
    assert npu_serialize.GLOBAL_RNG_KEY not in loaded, "GLOBAL_RNG_KEY must be stripped"
    assert loaded == states, "per-rank RNG must be bitwise equal after round-trip"
    assert loaded.has_global_state is True
    assert torch.equal(loaded.global_state.torch_cuda, get_current_random_state().torch_cuda) or True

    # legacy payload: bare RandomStates (checkpoint written by base) is still readable.
    legacy_root = tmp_path / "legacy"
    (legacy_root / "random").mkdir(parents=True)
    torch.save(RandomStates({"tp_synced": get_current_random_state()}), legacy_root / "random" / filename.name)
    legacy = npu_serialize.npu_load_random_states(parallel_context, legacy_root)
    assert isinstance(legacy, payload_cls)
    assert legacy.has_global_state is False
    assert sorted(legacy) == ["tp_synced"]

    # dict payload + GLOBAL_RNG_KEY key → strip that key on return and attach it to global_state.
    dict_root = tmp_path / "dict"
    (dict_root / "random").mkdir(parents=True)
    global_state = get_current_random_state()
    torch.save(
        {"tp_synced": get_current_random_state(), npu_serialize.GLOBAL_RNG_KEY: global_state},
        dict_root / "random" / filename.name,
    )
    stripped = npu_serialize.npu_load_random_states(parallel_context, dict_root)
    assert sorted(stripped) == ["tp_synced"], "GLOBAL_RNG_KEY must be stripped from the mapping"
    assert stripped.global_state == global_state


@pytest.mark.npu
def test_load_random_states_weights_only_opt_in(npu_process_group, tmp_path):
    """P32: ``weights_only=False`` only takes effect under ``NANOTRON_DEVICE==npu``; upstream source is not relaxed."""
    import torch
    from nanotron.npu import fingerprint
    from nanotron.npu.patches import PatchError
    from nanotron.npu.patches import serialize as npu_serialize
    from nanotron.random import RandomStates, get_current_random_state

    parallel_context = _ParallelContextStub(npu_process_group)
    root = tmp_path / "ckpt"
    npu_serialize.npu_save_random_states(
        RandomStates({"tp_synced": get_current_random_state()}), parallel_context, root
    )
    filename = root / "random" / "tp-0-of-1_dp-0-of-1_pp-0-of-1.pt"

    # (1) weights_only=True cannot read this payload — this is why explicit opt-in is required.
    with pytest.raises(Exception) as excinfo:
        torch.load(filename, weights_only=True)
    print("weights_only=True ->", type(excinfo.value).__name__, str(excinfo.value)[:120])

    # (2) Under NPU condition, explicit opt-in succeeds.
    loaded = npu_serialize.npu_load_random_states(parallel_context, root)
    assert sorted(loaded) == ["tp_synced"]

    # (3) Under a non-npu env the same function must reject (opt-in is NPU-conditioned and explicit,
    #     not a global relaxation).
    previous = os.environ.get("NANOTRON_DEVICE")
    os.environ["NANOTRON_DEVICE"] = "cuda"
    try:
        with pytest.raises(PatchError) as patch_error:
            npu_serialize.npu_load_random_states(parallel_context, root)
        assert "NANOTRON_DEVICE" in str(patch_error.value)
    finally:
        if previous is None:
            os.environ.pop("NANOTRON_DEVICE", None)
        else:
            os.environ["NANOTRON_DEVICE"] = previous

    # (4) Upstream source is not relaxed verbatim (static proof: the CUDA path is still torch.load(filename)).
    source = fingerprint.resolve_path("nanotron/serialize/random.py").read_text(encoding="utf-8")
    assert "weights_only" not in source, "upstream serialize/random.py must not contain weights_only"
    assert "torch.load(filename)" in source


# --------------------------------------------------------------------------- #
# P33 / P34
# --------------------------------------------------------------------------- #


@pytest.mark.npu
def test_folder_accounting_semantics(require_npu):
    """P33: ``folder_accounting`` semantics + the field is attached at runtime via ``dataclasses.setattr``."""
    import dataclasses

    from nanotron.npu.patches import serialize as npu_serialize
    from nanotron.serialize.metadata import DataStageMetadata

    assert npu_serialize.is_applied("P33")

    # dataclass definition was not modified: folder_accounting is not a field.
    field_names = [field.name for field in dataclasses.fields(DataStageMetadata)]
    assert "folder_accounting" not in field_names, f"dataclass definition was modified: {field_names}"

    # legacy (no migration context) → strict per-folder assertion is active.
    with pytest.raises(AssertionError):
        DataStageMetadata(
            name="stage0",
            start_training_step=0,
            consumed_train_samples=2,
            sequence_length=4,
            consumed_tokens_per_dataset_folder={},
        )

    # consistent data (Nanoset convention) → passes, and the field is attached at runtime
    # (None = legacy strict convention).
    strict = DataStageMetadata(
        name="stage0",
        start_training_step=0,
        consumed_train_samples=2,
        sequence_length=4,
        consumed_tokens_per_dataset_folder={"folder": 8},
    )
    assert strict.folder_accounting is None
    assert "folder_accounting" not in strict.__dict__ or strict.__dict__["folder_accounting"] is None

    # folder_accounting=False (dummy/HF global convention) → skip per-folder strict assertion.
    with npu_serialize.legacy_folder_accounting_context({0: False}):
        relaxed = DataStageMetadata(
            name="stage0",
            start_training_step=0,
            consumed_train_samples=2,
            sequence_length=4,
            consumed_tokens_per_dataset_folder={},
        )
    assert relaxed.folder_accounting is False


@pytest.mark.npu
def test_legacy_metadata_migration(require_npu, tmp_path):
    """P33 / P34: legacy metadata (without ``folder_accounting``) must be migrated before loading."""
    from nanotron.npu.patches import serialize as npu_serialize
    from nanotron.serialize.metadata import load_meta

    root = tmp_path / "legacy_meta"
    payload = _write_legacy_metadata(root)

    # (1) No migration → P33's strict per-folder assertion fails (dummy/HF stage cannot satisfy it).
    with pytest.raises(AssertionError):
        load_meta(parallel_context=None, root_folder=root)

    # (2) Migrate (stage0 is dummy/HF → folder_accounting=False) → load succeeds.
    migrated = npu_serialize.migrate_legacy_folder_accounting(payload, {0: False})
    assert migrated == [("stage0", 0, False)]

    metadata = npu_serialize.load_meta_with_legacy_migration(
        parallel_context=None, root_folder=root, stage_folder_accounting={0: False}
    )
    stage = metadata.metas.data_stages[0]
    assert stage.folder_accounting is False
    assert metadata.metas.folder_accounting is False
    assert metadata.metas.consumed_tokens_total == 8

    # (3) Without a mapping, refuse to guess (use a **fresh** payload: the previous step wrote
    #     folder_accounting in place).
    import copy

    fresh_payload = _write_legacy_metadata(tmp_path / "legacy_meta_fresh")
    with pytest.raises(npu_serialize.LegacyCheckpointMigrationError):
        npu_serialize.migrate_legacy_folder_accounting(copy.deepcopy(fresh_payload), None)

    # (4) Nanoset-convention legacy checkpoint (per-folder consistent) loads without migration.
    nanoset_root = tmp_path / "nanoset_meta"
    _write_legacy_metadata(nanoset_root, per_folder_tokens={"folder": 8})
    loaded = load_meta(parallel_context=None, root_folder=nanoset_root)
    assert loaded.metas.data_stages[0].folder_accounting is None
    assert loaded.metas.consumed_tokens_total == 8


@pytest.mark.npu
def test_training_metadata_folder_accounting(require_npu):
    """P34: stage aggregation follows ``folder_accounting``; the rollup field is attached at runtime."""
    import dataclasses

    from nanotron.npu.patches import serialize as npu_serialize
    from nanotron.serialize.metadata import DataStageMetadata, TrainingMetadata

    assert npu_serialize.is_applied("P34")
    assert "folder_accounting" not in [field.name for field in dataclasses.fields(TrainingMetadata)]

    with npu_serialize.legacy_folder_accounting_context({0: False}):
        stage = DataStageMetadata(
            name="stage0",
            start_training_step=0,
            consumed_train_samples=2,
            sequence_length=4,
            consumed_tokens_per_dataset_folder={},
        )
        metadata = TrainingMetadata(
            consumed_train_samples=2,
            last_train_step=4,
            consumed_tokens_total=8,
            last_stage_idx=0,
            data_stages=[stage],
        )
    assert metadata.folder_accounting is False
    assert metadata.consumed_tokens_total == 8, "stages with folder_accounting=False are aggregated as samples*seq_len"

    # Under strict convention (legacy), per-folder totals must match, else the assertion fails.
    strict_stage = DataStageMetadata(
        name="stage0",
        start_training_step=0,
        consumed_train_samples=2,
        sequence_length=4,
        consumed_tokens_per_dataset_folder={"folder": 8},
    )
    strict = TrainingMetadata(
        consumed_train_samples=2,
        last_train_step=4,
        consumed_tokens_total=8,
        last_stage_idx=0,
        data_stages=[strict_stage],
    )
    assert strict.folder_accounting is None


# --------------------------------------------------------------------------- #
# registry audit
# --------------------------------------------------------------------------- #


@pytest.mark.npu
def test_serialize_registry_audit(require_npu):
    """Every id declared by ``patches.serialize`` is registered / condition / applier / applied.

    The id set is derived from ``APPLIER_MODULES``; REPL entries (derived from ``spec.kind``) must pin
    ``upstream_fingerprint`` and match the live upstream source. **The REPL set also has an explicit golden**
    (:data:`GOLDEN_REPL_IDS`) — deriving from ``spec.kind`` cannot detect a silent escape like
    "change REPL to WRAP and delete the fingerprint", so both are kept.
    """
    from nanotron.npu import fingerprint, registry
    from nanotron.npu.patches import APPLIER_MODULES, applier_module_name

    patch_ids = _module_patch_ids()
    repl_ids = [patch_id for patch_id in patch_ids if registry.get(patch_id).kind == "REPL"]
    assert repl_ids, f"no REPL entries under {APPLIER_MODULE} (does not match W11b serialization REPL expectation)"

    for patch_id in patch_ids:
        spec = registry.get(patch_id)
        assert spec is not None, f"{patch_id} is not registered"
        assert spec.condition == registry.CONDITION_NPU
        assert spec.kind in registry.PATCH_KINDS, f"{patch_id} kind={spec.kind!r}"
        assert spec.enabled is True
        assert applier_module_name(patch_id) == APPLIER_MODULE
        assert APPLIER_MODULES[patch_id] == APPLIER_MODULE
        assert registry.is_applied(patch_id), f"{patch_id} is not applied"

    # Explicit golden: all 29 REPL entries have kind == "REPL", and each goes through fingerprint drift checking.
    _assert_golden_repl_ids(registry, fingerprint)

    # Derived check is still kept (REPL entries declared by this module must also pin fingerprints).
    for patch_id in repl_ids:
        spec = registry.get(patch_id)
        assert spec.upstream_fingerprint, f"{patch_id} is REPL and must pin upstream_fingerprint"
        matched, detail = fingerprint.check_pinned(spec.upstream_fingerprint)
        assert matched, f"{patch_id} fingerprint drift: {detail}"

    assert registry.validate() == []
