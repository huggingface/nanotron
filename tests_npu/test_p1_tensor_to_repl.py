"""Step 7b continuation — P56 / P57 (remaining 2 **Tensor instance methods** ``.to("cuda")`` on training path).

Covered registry entries (all ``condition = NANOTRON_DEVICE==npu``)
---------------------------------------------------------------
===========================================  ==========  =================================================
Case                                         registry id  Assertion points
===========================================  ==========  =================================================
``test_p56_sanity_check_dataloader_on_npu``  P56 (REPL)  upstream ``dataloader.py:58``'s ``v.to("cuda", ...)`` raises
                                                          ``AssertionError: Torch not compiled with CUDA enabled`` on
                                                          the first micro-batch; after patch the batch lands on npu;
                                                          **generator semantics** (``yield`` /
                                                          ``raise StopIteration`` / ``TensorPointer`` pass-through)
                                                          unchanged
``test_p57_save_tied_optim_state_on_npu``    P57 (REPL)  upstream ``serialize/main.py:184``'s ``tensor.to("cuda")``
                                                          raises the same ``AssertionError`` in tied optimizer state
                                                          sync while saving a checkpoint; after patch ``save``
                                                          succeeds and writes to disk, and every
                                                          ``dist.broadcast`` tensor is on npu
``test_p56_p57_registry_audit``              P56/P57     entries registered / have applier / applied / REPL fingerprint
                                                          matches / new ids do not conflict with P01-P55, G01, G02,
                                                          G01-windowed, P20
===========================================  ==========  =================================================

Runtime prerequisites
---------------------
* Requires an available NPU with the active backend set to NPU (``NANOTRON_DEVICE=npu``) — enforced by the
  ``require_npu`` fixture in ``conftest.py`` (this fixture also triggers ``bootstrap.install()``, one of the five
  sanctioned activation points).
* **Does not touch torch / torch_npu / nanotron at module import time**: ensures ``--collect-only`` has zero
  side effects and zero errors.
* Both P57 positive/negative cases run **real** ``dist.broadcast`` (single-rank HCCL group, world_size=1), not mocks —
  the error text matches step 7b observation.
* The P57 case only takes the ``sanity_checks=True`` branch in ``save`` (all ``should_save_*`` False), because
  ``:184`` only executes during tied-parameter optimizer state sync; ``save_meta`` still writes to disk for real.
"""

from __future__ import annotations

import inspect
import os
import socket

import pytest

#: Registry ids covered by this file (kept consistent with `nanotron.npu.registry`).
PATCH_IDS = ("P56", "P57")
#: Modules implementing these two appliers.
DATA_APPLIER = "nanotron.npu.patches.data"
SERIALIZE_APPLIER = "nanotron.npu.patches.serialize"

#: **Explicit golden (deliberate drift guardrail)** — this file's audited id → applier module mapping.
#: The old `APPLIER_MODULES.get(id) == applier_module_name(id)` is `X == X` (two readings of the same
#: dict), so moving an id to another applier module would **silently** pass. This table is
#: **deliberately** hard-coded: a change in applier location is a design change and must update this explicitly.
GOLDEN_APPLIER_MODULES = {
    "P56": DATA_APPLIER,
    "P57": SERIALIZE_APPLIER,
}

#: **Explicit golden (deliberate drift guardrail)** — the set of registry patches with ``kind == "REPL"``
#: is **exactly** these 29 entries. REPL copies upstream function bodies, so `upstream_fingerprint` drift
#: checking is the only guardrail that can catch "upstream silently changed a function body"; changing REPL
#: to WRAP and deleting the fingerprint would let it **silently leave** fingerprint checking. This table is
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
        "P62",
        "P63",
        "P64",
        "P65",
        "P66",
        "P67",
        "P70",
    }
)


def _free_port() -> int:
    """Pick a currently free local port (test-local; writes no files in the repo)."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture(scope="module")
def single_rank_pg():
    """A real single-rank HCCL process group (world_size=1), reused within the module and destroyed at module end.

    P57's ``save`` needs ``dist.get_rank`` / ``dist.broadcast`` / ``dist.barrier``; this fixture ensures the
    cases run a **real** collective (not a mock), restores on teardown, and only the group created by this
    module can leak.
    """
    import torch
    import torch.distributed as torch_dist

    if not hasattr(torch, "npu"):
        pytest.skip("this machine has no torch.npu; cannot create an HCCL process group")
    created = False
    if not torch_dist.is_initialized():
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(_free_port())
        torch.npu.set_device(0)
        torch_dist.init_process_group(backend="hccl", rank=0, world_size=1)
        created = True
    try:
        yield torch_dist.group.WORLD
    finally:
        if created:
            torch_dist.destroy_process_group()
        os.environ.pop("MASTER_PORT", None)


# --------------------------------------------------------------------------- #
# P56 -- data/dataloader.py::sanity_check_dataloader (REPL, generator)
# --------------------------------------------------------------------------- #


@pytest.mark.npu
def test_p56_sanity_check_dataloader_on_npu(require_npu, single_rank_pg):
    """P56: ``:58`` of ``sanity_check_dataloader`` must move the micro-batch to the active backend device."""
    import nanotron.data as data_pkg
    import nanotron.data.dataloader as dataloader_module
    import nanotron.trainer as trainer_module
    import numpy as np
    import torch
    from nanotron.npu.device import get_device_str
    from nanotron.npu.patches import data as npu_data
    from nanotron.parallel.pipeline_parallel.tensor_pointer import TensorPointer

    assert npu_data.is_applied("P56"), "P56 is not applied (bootstrap inactive?)"
    assert dataloader_module.sanity_check_dataloader is npu_data.npu_sanity_check_dataloader
    assert (
        data_pkg.sanity_check_dataloader is npu_data.npu_sanity_check_dataloader
    ), "nanotron.data captured the upstream object at import time and must be rebound"
    assert (
        trainer_module.sanity_check_dataloader is npu_data.npu_sanity_check_dataloader
    ), "nanotron.trainer (trainer.py:40) captured the upstream object at import time and must be rebound"

    upstream = npu_data.UPSTREAM_TARGETS["P56"]
    assert upstream is not npu_data.npu_sanity_check_dataloader
    assert upstream.__module__ == "nanotron.data.dataloader", upstream.__module__
    # REPL must keep the **generator function** form (yield at :93).
    assert inspect.isgeneratorfunction(upstream) is True
    assert inspect.isgeneratorfunction(npu_data.npu_sanity_check_dataloader) is True

    class _Config:
        class general:
            ignore_sanity_checks = True

    def _batch(offset: int):
        return {
            "input_ids": np.full((2, 4), offset, dtype=np.int64),
            "input_mask": torch.zeros(2, 4, dtype=torch.bool),
            "label_ids": torch.full((2, 4), offset, dtype=torch.long),
        }

    # ---- negative case: the upstream original must fail (error text observed in step 7b) -----------------
    upstream_gen = upstream(dataloader=[_batch(1)], parallel_context=None, config=_Config)
    assert inspect.isgenerator(upstream_gen), "upstream should return a generator"
    with pytest.raises(AssertionError) as excinfo:
        next(upstream_gen)
    message = str(excinfo.value)
    assert "Torch not compiled with CUDA enabled" in message, message

    # ---- positive case: after patch the same batch lands on NPU and generator structure is unchanged -----
    pointer = TensorPointer(group_rank=0)
    batches = [
        {**_batch(1), "label_mask": pointer},
        _batch(2),
    ]
    patched_gen = npu_data.npu_sanity_check_dataloader(dataloader=batches, parallel_context=None, config=_Config)
    assert inspect.isgenerator(patched_gen), "after patch it must still be a generator (lazy, no prefetch)"

    device = get_device_str()
    assert device == "npu", f"get_device_str() should be 'npu', got {device!r}"

    first = next(patched_gen)
    assert set(first) == {"input_ids", "input_mask", "label_ids", "label_mask"}, sorted(first)
    for key in ("input_ids", "input_mask", "label_ids"):
        value = first[key]
        assert isinstance(value, torch.Tensor), f"{key} should be a Tensor, got {type(value)}"
        assert value.device.type == "npu", f"{key}.device={value.device} (should be on npu)"
        assert value.is_contiguous(), f"{key} should stay contiguous_format"
    assert int(first["input_ids"][0, 0].item()) == 1
    # TensorPointer branch preserved verbatim (:57's `if isinstance(v, TensorPointer)`).
    assert first["label_mask"] is pointer, "TensorPointer must be passed through untouched and not touched by .to()"

    second = next(patched_gen)
    assert int(second["input_ids"][0, 0].item()) == 2
    assert second["input_ids"].device.type == "npu"

    # ---- generator exhaustion semantics match upstream verbatim (:95-97 `except StopIteration: raise StopIteration`)
    # Use an **empty** dataloader with both upstream and patched first next(): neither reaches :58, so compare
    # only exhaustion semantics.
    def _exhaust(func):
        gen = func(dataloader=[], parallel_context=None, config=_Config)
        try:
            next(gen)
        except BaseException as exc:  # noqa: BLE001 - record the real exception type
            return type(exc), str(exc)
        raise AssertionError("empty dataloader must not yield any batch")

    upstream_exc, upstream_text = _exhaust(upstream)
    patched_exc, patched_text = _exhaust(npu_data.npu_sanity_check_dataloader)
    assert (
        patched_exc is upstream_exc
    ), f"exhaustion exception type should match: patched={patched_exc} upstream={upstream_exc}"
    assert "generator raised StopIteration" in patched_text, patched_text
    assert "generator raised StopIteration" in upstream_text, upstream_text


# --------------------------------------------------------------------------- #
# P57 -- serialize/main.py::save (REPL)
# --------------------------------------------------------------------------- #


@pytest.mark.npu
def test_p57_save_tied_optim_state_on_npu(require_npu, single_rank_pg, tmp_path, monkeypatch):
    """P57: ``:184`` of ``save`` must move tied optimizer state to the active backend device."""
    import nanotron.serialize as serialize_pkg
    import nanotron.serialize.main as serialize_main
    import nanotron.trainer as trainer_module
    import torch
    from nanotron import distributed as nanotron_dist
    from nanotron.npu.device import get_device_str
    from nanotron.npu.patches import serialize as npu_serialize
    from nanotron.parallel.parameters import NanotronParameter
    from torch import nn

    assert npu_serialize.is_applied("P57"), "P57 is not applied (bootstrap inactive?)"
    assert serialize_main.save is npu_serialize.npu_save
    assert serialize_pkg.save is npu_serialize.npu_save, "nanotron.serialize's `import *` re-export must be rebound"
    assert (
        trainer_module.save is npu_serialize.npu_save
    ), "nanotron.trainer (trainer.py:99) captured the upstream object at import time and must be rebound"

    upstream = npu_serialize.UPSTREAM_TARGETS["P57"]
    assert upstream is not npu_serialize.npu_save
    assert upstream.__module__ == "nanotron.serialize.main", upstream.__module__

    device = get_device_str()
    assert device == "npu", f"get_device_str() should be 'npu', got {device!r}"
    group = single_rank_pg

    class _ParallelContext:
        """``save`` only uses world/tp/dp/cp/dp_cp pg and ``world_ranks_to_pg``."""

        def __init__(self, pg):
            self.world_pg = pg
            self.tp_pg = pg
            self.dp_pg = pg
            self.cp_pg = pg
            self.dp_cp_pg = pg
            self.world_ranks_to_pg = {(0,): pg}

    class _TiedModel(nn.Module):
        """A real tied ``NanotronParameter`` (``save``'s tied branch only cares about this)."""

        def __init__(self):
            super().__init__()
            self.emb = nn.Linear(4, 4, bias=False)
            self.emb.weight = NanotronParameter(torch.zeros(4, 4, device=device), requires_grad=True)
            self.emb.weight.mark_as_tied(name="emb.weight", global_ranks=(0,), reduce_op=None, root_module=self)

    class _OptimizerStub:
        """``save`` only uses ``param_groups`` / ``state_dict()`` / ``inherit_from``."""

        def __init__(self, param, exp_avg):
            self.param_groups = [{"params": [param]}]
            self._exp_avg = exp_avg

        def state_dict(self):
            return {
                "state": {0: {"exp_avg": self._exp_avg}},
                "param_groups": [{"params": [0]}],
                "names": ["emb.weight"],
            }

        def inherit_from(self, cls):  # noqa: ARG002 - upstream signature
            return False

    with npu_serialize.legacy_folder_accounting_context({0: False}):
        from nanotron.serialize.metadata import DataStageMetadata, TrainingMetadata

        stage = DataStageMetadata(
            name="stage0",
            start_training_step=0,
            consumed_train_samples=2,
            sequence_length=4,
            consumed_tokens_per_dataset_folder={},
        )
        metadata = TrainingMetadata(
            consumed_train_samples=2,
            last_train_step=1,
            consumed_tokens_total=8,
            last_stage_idx=0,
            data_stages=[stage],
        )

    # Record the tensor device of every broadcast (real collective; semantics are not mocked out).
    real_broadcast = nanotron_dist.broadcast
    broadcast_devices: list[str] = []

    def _recording_broadcast(tensor, *args, **kwargs):
        broadcast_devices.append(str(getattr(tensor, "device", None)))
        return real_broadcast(tensor, *args, **kwargs)

    monkeypatch.setattr(nanotron_dist, "broadcast", _recording_broadcast, raising=True)

    def _call(func, root):
        model = _TiedModel()
        optimizer = _OptimizerStub(model.emb.weight, torch.ones(4, 4, device=device))
        func(
            config=None,
            model=model,
            optimizer=optimizer,
            lr_scheduler=None,
            parallel_context=_ParallelContext(group),
            training_metadata=metadata,
            root_folder=root,
            should_save_config=False,
            should_save_model=False,
            should_save_optimizer=False,
            should_save_lr_scheduler=False,
            sanity_checks=True,
        )

    # ---- negative case: the upstream original must fail (error text observed in step 7b) -----------------
    broadcast_devices.clear()
    with pytest.raises(AssertionError) as excinfo:
        _call(upstream, tmp_path / "neg")
    message = str(excinfo.value)
    assert "Torch not compiled with CUDA enabled" in message, message
    # The first 3 broadcasts (state_dict / tied param / check_optim_state_in_sync) are all already on npu;
    # the 4th one (tied optimizer state after :184) is never reached.
    assert len(broadcast_devices) == 3, f"negative case should only reach the 3rd broadcast, got {broadcast_devices}"

    # ---- positive case: after patch the same path succeeds and broadcasts after :184 are also on npu ------
    broadcast_devices.clear()
    root = tmp_path / "pos"
    _call(serialize_main.save, root)
    assert len(broadcast_devices) == 4, f"positive case should complete 4 broadcasts, got {broadcast_devices}"
    assert all(entry.startswith("npu") for entry in broadcast_devices), broadcast_devices

    from nanotron.constants import CHECKPOINT_FILE_NAME

    assert (root / CHECKPOINT_FILE_NAME).is_file(), (
        f"save_meta should really write {CHECKPOINT_FILE_NAME}, "
        f"actual directory={sorted(p.name for p in root.iterdir())}"
    )


# --------------------------------------------------------------------------- #
# registry audit
# --------------------------------------------------------------------------- #


@pytest.mark.npu
def test_p56_p57_registry_audit(require_npu):
    """P56 / P57 must be auditable in the registry: condition / applier / applied / REPL fingerprint."""
    from nanotron.npu import fingerprint, registry
    from nanotron.npu.patches import APPLIER_MODULES, applier_module_name

    problems = registry.validate()
    assert problems == [], problems

    for patch_id in PATCH_IDS:
        spec = registry.get(patch_id)
        assert spec is not None, f"{patch_id} is not registered"
        assert spec.condition == registry.CONDITION_NPU, spec.condition
        assert spec.enabled, f"{patch_id} should be enabled"
        assert spec.kind == "REPL", f"{patch_id} kind={spec.kind}"
        assert spec.target and spec.risk and spec.test, f"{patch_id}: target/risk/test must be non-empty"
        # work_item only requires "non-empty" (not pinned to "7b2"): it is process metadata; renaming should not
        # fake-fail the audit.
        assert spec.work_item.strip(), f"{patch_id}: work_item is empty"
        # Explicit golden (drift guardrail): the applier location must be **exactly** the module in this table.
        # `APPLIER_MODULES.get(id) == applier_module_name(id)` is `X == X`, so moving an id to another
        # applier module would **silently** pass.
        assert APPLIER_MODULES.get(patch_id) == GOLDEN_APPLIER_MODULES[patch_id], (
            f"{patch_id}: applier location drifted, got {APPLIER_MODULES.get(patch_id)!r}, "
            f"golden {GOLDEN_APPLIER_MODULES[patch_id]!r}"
        )
        assert applier_module_name(patch_id) == GOLDEN_APPLIER_MODULES[patch_id]
        assert registry.is_applied(patch_id), f"{patch_id} is not applied"
        assert spec.upstream_fingerprint, f"{patch_id} is REPL and must pin upstream_fingerprint"
        matched, detail = fingerprint.check_pinned(spec.upstream_fingerprint)
        assert matched, f"{patch_id} fingerprint drift: {detail}"

    # machine-checkable risk invariant (replaces the old prose assertion "risk text substring / non-empty"):
    # **every golden REPL must have a parseable upstream_fingerprint that matches the live upstream source** —
    # i.e. "the fingerprint drift check actually reaches every REPL", not only P56 / P57 in this file.
    derived_repl = {spec.id for spec in registry.dump_patches() if spec.kind == "REPL"}
    assert derived_repl == GOLDEN_REPL_IDS, (
        f"REPL set drift: got {sorted(derived_repl)}, golden {sorted(GOLDEN_REPL_IDS)}. "
        "Adding / removing / changing the kind of a REPL entry is a design change; "
        "GOLDEN_REPL_IDS must be updated explicitly."
    )
    reached = []
    problems = []
    for entry_id in sorted(GOLDEN_REPL_IDS):
        spec = registry.get(entry_id)
        assert spec is not None, f"{entry_id}: golden REPL id is not registered"
        assert spec.kind == "REPL", f"{entry_id}: kind={spec.kind!r} (golden requires REPL)"
        pinned = spec.upstream_fingerprint
        if not pinned or not str(pinned).strip():
            problems.append(f"{entry_id}: REPL missing upstream_fingerprint (fingerprint check cannot reach it)")
            continue
        matched, detail = fingerprint.check_pinned(pinned)
        if not matched:
            problems.append(f"{entry_id}: fingerprint drifted from upstream source -> {detail}")
            continue
        reached.append(entry_id)
    assert not problems, "golden REPL fingerprint problems: " + "; ".join(problems)
    assert sorted(reached) == sorted(GOLDEN_REPL_IDS), (
        f"fingerprint drift check must reach all {len(GOLDEN_REPL_IDS)} golden REPLs, got "
        f"{len(reached)}: {sorted(set(GOLDEN_REPL_IDS) - set(reached))}"
    )

    # id uniqueness invariant (replaces the old hard-coded EXISTING_IDS set and "new ids must not conflict").
    all_ids = [entry.id for entry in registry.dump()]
    duplicates = sorted({entry_id for entry_id in all_ids if all_ids.count(entry_id) > 1})
    assert not duplicates, f"registry has duplicate ids: {duplicates}"
    assert set(PATCH_IDS) <= set(
        all_ids
    ), f"ids in this file must all be registered: {sorted(set(PATCH_IDS) - set(all_ids))}"

    # On the generation path only W1's P68 may do zero-copy WRAP (only covers decode_text's max_micro_batch_size
    # kwarg); other entries must not patch generation/decode.py (statically check all registry targets).
    bad = [
        (spec.id, spec.target)
        for spec in registry.dump_patches()
        if "generation/decode.py" in (spec.target or "") and spec.id != "P68"
    ]
    assert not bad, f"only P68 may touch generation/decode.py; other entries: {bad}"
    p68 = registry.get("P68")
    assert p68 is not None, "P68 is not registered"
    assert p68.kind == "WRAP", f"P68 kind={p68.kind!r} (should be zero-copy WRAP)"
    assert p68.target == "generation/decode.py::decode_text", f"P68 target={p68.target!r}"
