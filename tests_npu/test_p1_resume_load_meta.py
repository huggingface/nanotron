"""step 7b4 (C15') unit cases -- ``load_meta`` migration on the resume path (**P58**).

Covered registry entries (``condition = NANOTRON_DEVICE==npu``)
----------------------------------------------------------
===========================================  ==========  ==========================================
case                                         registry id assertion points
===========================================  ==========  ==========================================
``test_p58_resume_load_meta_migrates``      P58         (1) the unwrapped upstream ``load_meta``
                                                         **raises AssertionError** on a legacy
                                                         dummy checkpoint (reproducing the C15'
                                                         blocker); (2) ``npu_resume_load_meta``
                                                         loads successfully through
                                                         ``load_meta_with_legacy_migration`` and
                                                         the stage's ``folder_accounting`` is
                                                         ``False``; (3) inside the window
                                                         ``nanotron.trainer.load_meta`` is
                                                         rebound, outside the window it is
                                                         **object-for-object restored** to upstream
``test_p58_registry_audit``                 P58         entry registered / condition / applier /
                                                         applied, and the call chain is
                                                         ``P58 -> P47 -> upstream``
``test_p47_restores_global_rng_state``      P47         P47 now additionally restores the
                                                         **process-wide** RNG snapshot saved by P31
                                                         (``global_state``), instead of only
                                                         replaying the per-key mapping
===========================================  ==========  ==========================================

Prerequisites
-------------
* ``-m npu`` (the session fixture in ``tests_npu/conftest.py`` has already called ``bootstrap.install()``).
* **No torch / torch_npu / nanotron imports at module import time**.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

PATCH_ID = "P58"
APPLIER_MODULE = "nanotron.npu.patches.trainer"


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def _legacy_checkpoint(root: Path, consumed_train_samples: int = 10, sequence_length: int = 512) -> Path:
    """Write a **legacy** ``checkpoint_metadata.json`` (no ``folder_accounting`` key anywhere).

    This is exactly what upstream ``save_meta`` produces for a dummy-data stage: ``asdict``
    never writes ``folder_accounting`` (it is not a dataclass field) and
    ``consumed_tokens_per_dataset_folder`` stays ``{}``.
    """
    root.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": "1.2",
        "tp": 1,
        "dp": 1,
        "cp": 1,
        "custom_metas": None,
        "metas": {
            "consumed_train_samples": consumed_train_samples,
            "consumed_tokens_total": consumed_train_samples * sequence_length,
            "last_train_step": 10,
            "last_stage_idx": 0,
            "data_stages": [
                {
                    "name": "stage_0",
                    "start_training_step": 1,
                    "consumed_train_samples": consumed_train_samples,
                    "sequence_length": sequence_length,
                    "consumed_tokens_per_dataset_folder": {},
                }
            ],
        },
    }
    with open(root / "checkpoint_metadata.json", mode="w") as fo:
        json.dump(payload, fo, indent=2, sort_keys=True)
    return root


def _dummy_data_config() -> SimpleNamespace:
    """A minimal ``config`` whose single stage uses ``dataset: null`` (dummy generator)."""
    return SimpleNamespace(data_stages=[SimpleNamespace(start_training_step=1, data=SimpleNamespace(dataset=None))])


# --------------------------------------------------------------------------- #
# P58
# --------------------------------------------------------------------------- #


@pytest.mark.npu
def test_p58_resume_load_meta_migrates(tmp_path):
    """C15'(a): the resume path must use the migration-aware loader; the unwrapped upstream
    ``load_meta`` must fail on the same input.
    """
    import nanotron.trainer as trainer_mod
    from nanotron.npu.patches import trainer as npu_trainer
    from nanotron.serialize.metadata import load_meta as upstream_load_meta

    assert npu_trainer.is_applied(PATCH_ID), "P58 not applied"

    root = _legacy_checkpoint(tmp_path / "ckpt10")
    parallel_context = SimpleNamespace(
        tp_pg=SimpleNamespace(size=lambda: 1),
        dp_pg=SimpleNamespace(size=lambda: 1),
        cp_pg=SimpleNamespace(size=lambda: 1),
    )

    # (1) Upstream (the one actually called at trainer.py:241) must raise on a legacy dummy checkpoint.
    with pytest.raises(AssertionError) as excinfo:
        upstream_load_meta(parallel_context=parallel_context, root_folder=root)
    message = str(excinfo.value)
    assert "consumed_train_samples=10" in message, message
    assert "consumed_tokens_per_dataset_folder={}" in message, message
    print(f"[P58] upstream load_meta -> AssertionError: {message}")

    # (2) The NPU-side migration loader must succeed, and the stage gets folder_accounting=False.
    fake_trainer = SimpleNamespace(config=_dummy_data_config())
    metadata = npu_trainer.npu_resume_load_meta(fake_trainer, parallel_context, root)
    stage = metadata.metas.data_stages[0]
    assert (
        getattr(stage, "folder_accounting", None) is False
    ), f"folder_accounting should be False, measured {getattr(stage, 'folder_accounting', 'MISSING')!r}"
    assert metadata.metas.consumed_train_samples == 10
    assert metadata.metas.consumed_tokens_total == 10 * 512
    assert metadata.metas.last_train_step == 10
    print(
        f"[P58] npu_resume_load_meta -> ok: last_train_step={metadata.metas.last_train_step} "
        f"stage.folder_accounting={stage.folder_accounting} "
        f"consumed_tokens_total={metadata.metas.consumed_tokens_total}"
    )

    # (3) Rebound inside the window / restored object-for-object outside the window.
    assert trainer_mod.load_meta is upstream_load_meta, "outside the window load_meta must be the upstream object"
    with npu_trainer.resume_load_meta_window(fake_trainer) as bound:
        assert trainer_mod.load_meta is bound
        assert getattr(bound, "__nanotron_npu_patch__", None) == PATCH_ID
        assert npu_trainer.REBOUND_EXPORTS[PATCH_ID] == ("nanotron.trainer.load_meta",)
        # Calling through the module global inside the window == migration-aware load
        # (the real resolution path at trainer.py:241).
        windowed = trainer_mod.load_meta(parallel_context=parallel_context, root_folder=root)
        assert getattr(windowed.metas.data_stages[0], "folder_accounting", None) is False
    assert (
        trainer_mod.load_meta is upstream_load_meta
    ), "after exiting the window it must be restored to the upstream object"
    assert npu_trainer.REBOUND_EXPORTS[PATCH_ID] == ()


@pytest.mark.npu
def test_p58_registry_audit():
    """P58: registry entry / applier / call chain."""
    import nanotron.trainer as trainer_mod
    from nanotron.npu import registry
    from nanotron.npu.patches import APPLIER_MODULES, applier_module_name
    from nanotron.npu.patches import trainer as npu_trainer

    spec = registry.get(PATCH_ID)
    assert spec.kind == "WRAP", spec.kind
    assert spec.enabled is True
    assert spec.condition == registry.CONDITION_NPU
    assert APPLIER_MODULES[PATCH_ID] == APPLIER_MODULE
    assert applier_module_name(PATCH_ID) == APPLIER_MODULE
    assert registry.is_applied(PATCH_ID) is True

    # Chain invariants (no longer pinned to "exactly these two: P58 -> P47"): P58 is **outermost**,
    # every link is an enabled patch, and P47 is still on the chain (P58 must not displace P47).
    chain = npu_trainer._chain_marks(trainer_mod.DistributedTrainer.__dict__["__init__"])
    assert chain, "no NPU wrapper marker on DistributedTrainer.__init__"
    assert chain[0] == PATCH_ID, f"{PATCH_ID} must be the outermost layer of the call chain, measured {chain}"
    enabled_ids = {spec.id for spec in registry.enabled_patches()}
    stray = sorted(set(chain) - enabled_ids)
    assert not stray, f"non-enabled-patch ids appeared on the call chain: {stray} (chain={chain})"
    assert "P47" in chain, f"{PATCH_ID} must not displace P47, measured {chain}"
    upstream = npu_trainer.UPSTREAM_TARGETS["P47"]
    assert (
        upstream.__module__ == "nanotron.trainer"
    ), f"the __module__ of the target symbol wrapped by P47 must still be upstream, measured {upstream.__module__}"
    print(f"[P58] chain={chain} upstream_module={upstream.__module__}")


# --------------------------------------------------------------------------- #
# P47 -- process-wide RNG restore (step 7b4)
# --------------------------------------------------------------------------- #


@pytest.mark.npu
def test_p47_restores_global_rng_state(tmp_path, monkeypatch):
    """P47 now additionally restores the process-wide RNG snapshot saved by P31 (``global_state``)."""
    import torch
    from nanotron import distributed as dist
    from nanotron.npu.patches import serialize as npu_serialize
    from nanotron.npu.patches import trainer as npu_trainer
    from nanotron.random import get_current_random_state, set_random_state

    # Single-process test: this case only needs the rank-0 filename, no real HCCL process group.
    monkeypatch.setattr(dist, "get_rank", lambda pg: 0, raising=True)

    root = tmp_path / "ckpt10"
    _legacy_checkpoint(root)
    random_dir = root / "random"
    random_dir.mkdir(parents=True, exist_ok=True)

    # Build a "from the checkpoint" process-wide snapshot and write it into the payload.
    saved_global = get_current_random_state()
    payload_cls = npu_serialize.checkpoint_random_states_class()
    payload = payload_cls(dict={"tp_synced": saved_global}, global_state=saved_global)
    torch.save(payload, random_dir / "tp-0-of-1_dp-0-of-1_pp-0-of-1.pt")

    # Dirty the process RNG, then let P47 restore it -> must return to the checkpoint snapshot.
    torch.manual_seed(12345)
    dirty = get_current_random_state()
    assert not torch.equal(dirty.torch_cpu, saved_global.torch_cpu)

    trainer = SimpleNamespace(
        init_checkpoint_path=root,
        parallel_context=SimpleNamespace(
            tp_pg=SimpleNamespace(size=lambda: 1),
            dp_pg=SimpleNamespace(size=lambda: 1),
            pp_pg=SimpleNamespace(size=lambda: 1),
        ),
    )
    report = npu_trainer.load_checkpoint_random_states(trainer)
    assert report["loaded"] is True, report
    assert report["global_state"] is True, report
    assert npu_serialize.GLOBAL_RNG_KEY in report["keys"], report

    restored = get_current_random_state()
    assert torch.equal(restored.torch_cpu, saved_global.torch_cpu), "process-wide torch CPU RNG was not restored"
    assert torch.equal(restored.torch_cuda, saved_global.torch_cuda), "accelerator (torch_npu) RNG was not restored"
    print(
        f"[P47] restored keys={report['keys']} torch_cpu_equal=True "
        f"device_rng_equal=True device={restored.torch_cuda.device}"
    )

    # Restore the state to avoid affecting other cases in the same session.
    set_random_state(dirty)
