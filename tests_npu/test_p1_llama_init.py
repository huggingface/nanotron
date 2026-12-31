"""Step 7b unit cases -- P54 / P55 (two npu-side fixes for training-init blockers).

Covered registry entries (all `condition = NANOTRON_DEVICE==npu`)
--------------------------------------------------------------
======================================  ==========  ==================================================
case                                    registry id assertion points
======================================  ==========  ==================================================
``test_llama_init_model_randomly_...``  P54 (REPL)  upstream passes ``config.model`` (ModelArgs) to
                                                    ``StandardParametrizator(config: Config)`` ->
                                                    ``AttributeError: 'ModelArgs' object has no
                                                    attribute 'model'``; after the patch the full
                                                    ``config`` is passed and the parameters are really
                                                    re-initialized (std ~= configured value, finite)
``test_load_model_checkpoint_no_grad``  P55 (WRAP)  upstream runs an in-place
                                                    ``dist.all_reduce(AVG)`` on a requires_grad leaf
                                                    param, which autograd rejects; after the patch the
                                                    same path succeeds, and at all_reduce time
                                                    ``torch.is_grad_enabled() is False``
``test_step7b_registry_audit``          P54/P55     entries registered / applier present / applied /
                                                    REPL fingerprint matched
======================================  ==========  ==================================================

Prerequisites
-------------
* An available NPU with the active backend set to NPU (`NANOTRON_DEVICE=npu`) -- guarded by the
  `require_npu` fixture in `conftest.py` (the fixture also triggers `bootstrap.install()`, one of
  the five sanctioned activation points).
* **No torch / torch_npu / nanotron imports at module import time**: keeps `--collect-only` free
  of side effects and errors.
* Both the negative and positive P55 cases run a **real** ``dist.all_reduce`` (single-rank HCCL
  group, world_size=1), not a mock -- the original error message matches what step 7a measured.
"""

from __future__ import annotations

import os
import socket

import pytest

#: Registry ids covered by this file (kept in sync with `nanotron.npu.registry`).
PATCH_IDS = ("P54", "P55")
#: Modules implementing these two appliers.
MODELS_APPLIER = "nanotron.npu.patches.models"
TRAINER_APPLIER = "nanotron.npu.patches.trainer"

#: **Explicit golden (intentional drift guard)** -- id -> applier module target audited by this file.
#: The original `APPLIER_MODULES.get(id) == applier_module_name(id)` is `X == X` (two reads of the
#: same dict), so moving an id to another applier module would pass **silently**. This table is
#: **deliberately** hard-coded: an applier target change is a design change and must be edited here
#: explicitly.
GOLDEN_APPLIER_MODULES = {
    "P54": MODELS_APPLIER,
    "P55": TRAINER_APPLIER,
}


def _free_port() -> int:
    """Pick a currently free local port (test-only, writes no files into the repo)."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture(scope="module")
def single_rank_pg():
    """A real single-rank HCCL process group (world_size=1), reused module-wide, destroyed at teardown.

    Both ``log_rank`` and P55's ``dist.all_reduce`` need a default process group; this fixture
    guarantees two things: (1) the case exercises a **real** collective (not a mock); (2) it is
    restored at the end, so the only leaked group is the one this module created.
    """
    import torch
    import torch.distributed as torch_dist

    if not hasattr(torch, "npu"):
        pytest.skip("torch.npu is unavailable on this machine, cannot create an HCCL process group")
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


def _minimal_config():
    """A real ``nanotron.config.Config`` (RandomInit) with only the fields P54 needs."""
    from nanotron.config import Config, GeneralArgs, LlamaConfig, ModelArgs
    from nanotron.config.models_config import RandomInit
    from nanotron.config.parallelism_config import ParallelismArgs
    from nanotron.config.utils_config import InitScalingMethod

    return Config(
        general=GeneralArgs(project="p1_step7b", run="unit"),
        parallelism=ParallelismArgs(dp=1, pp=1, tp=1),
        model=ModelArgs(
            model_config=LlamaConfig(
                hidden_size=32,
                num_attention_heads=4,
                num_key_value_heads=4,
                num_hidden_layers=2,
                intermediate_size=64,
                max_position_embeddings=64,
                vocab_size=64,
            ),
            init_method=RandomInit(std=0.02, scaling_method=InitScalingMethod.NUM_LAYERS),
        ),
    )


def _stub_model(device: str):
    """A minimal ``nn.Module``: the parameter is a ``NanotronParameter``, the submodule an ``nn.Linear``.

    ``StandardParametrizator.MODULE_TO_PARAMETRIZE`` looks up by ``type(module)``; ``nn.Linear``
    hits ``_parametrize_column_linear``, so this path is isomorphic to real llama parameter init.
    """
    import torch
    from nanotron.parallel.parameters import NanotronParameter
    from torch import nn

    class _StubModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(64, 64, bias=False)
            self.lin.weight = NanotronParameter(torch.zeros(64, 64, device=device), requires_grad=True)

    return _StubModel()


# --------------------------------------------------------------------------- #
# P54 -- llama parametrizator argument
# --------------------------------------------------------------------------- #


@pytest.mark.npu
def test_llama_init_model_randomly_parametrizator(require_npu, single_rank_pg):
    """P54: llama `init_model_randomly` must pass the **full config** to the parametrizator."""
    import torch
    from nanotron.models import llama as llama_module
    from nanotron.npu.device import get_device_str
    from nanotron.npu.patches import models as npu_models

    assert npu_models.is_applied("P54"), "P54 not applied (bootstrap not activated?)"
    assert llama_module.LlamaForTraining.init_model_randomly is npu_models.npu_llama_init_model_randomly

    config = _minimal_config()
    device = get_device_str()

    # ---- negative: the upstream function must fail (step 7a C12'/C14'/C15' measured error) ----
    upstream = npu_models.UPSTREAM_TARGETS["P54"]
    assert upstream is not npu_models.npu_llama_init_model_randomly
    negative_model = _stub_model(device)
    with pytest.raises(AttributeError) as excinfo:
        upstream(negative_model, config)
    message = str(excinfo.value)
    assert "'ModelArgs' object has no attribute 'model'" in message, message

    # ---- positive: after the patch the parametrizator really runs and re-initializes params ----
    model = _stub_model(device)
    before = model.lin.weight.detach().clone()
    assert float(before.abs().sum()) == 0.0, "precondition: weights should be all zeros"

    npu_models.npu_llama_init_model_randomly(model, config)

    after = model.lin.weight.detach()
    std = float(after.float().std())
    assert std > 0.0, "parametrizator wrote nothing"
    assert 0.005 < std < 0.05, f"std should be close to the configured 0.02, measured {std}"
    assert bool(torch.isfinite(after).all()), "weights contain NaN/Inf after initialization"
    # The window is restored: the no_grad inside the REPL must not leak to the caller.
    assert torch.is_grad_enabled() is True, "no_grad window was not restored"


# --------------------------------------------------------------------------- #
# P55 -- _load_model_checkpoint no_grad window
# --------------------------------------------------------------------------- #


@pytest.mark.npu
def test_load_model_checkpoint_no_grad_window(require_npu, single_rank_pg, monkeypatch):
    """P55: the `_load_model_checkpoint` call window must be inside `torch.no_grad()`."""
    import torch
    from nanotron import distributed as nanotron_dist
    from nanotron.npu.device import get_device_str
    from nanotron.npu.patches import trainer as npu_trainer
    from nanotron.trainer import DistributedTrainer

    assert npu_trainer.is_applied("P55"), "P55 not applied (bootstrap not activated?)"

    device = get_device_str()
    config = _minimal_config()
    group = single_rank_pg

    # Record grad mode at every all_reduce call (real call, not a mock).
    real_all_reduce = nanotron_dist.all_reduce
    grad_states: list[bool] = []

    def _recording_all_reduce(*args, **kwargs):
        grad_states.append(bool(torch.is_grad_enabled()))
        return real_all_reduce(*args, **kwargs)

    monkeypatch.setattr(nanotron_dist, "all_reduce", _recording_all_reduce, raising=True)

    class _FakeParallelContext:
        context_parallel_size = 1

        def __init__(self, dp_pg) -> None:
            self.dp_pg = dp_pg
            self.world_ranks_to_pg = {}

    class _FakeTrainer:
        def __init__(self, cfg, parallel_context) -> None:
            self.config = cfg
            self.parallel_context = parallel_context
            self.init_checkpoint_path = None

    class _SyncModel(torch.nn.Module):
        """Minimal model: leaf param with requires_grad=True, `init_model_randomly` just fills a constant."""

        def __init__(self) -> None:
            super().__init__()
            from nanotron.parallel.parameters import NanotronParameter

            self.lin = torch.nn.Linear(8, 8, bias=False)
            self.lin.weight = NanotronParameter(torch.zeros(8, 8, device=device), requires_grad=True)

        def init_model_randomly(self, config):
            with torch.no_grad():
                self.lin.weight.fill_(1.0)

    trainer = _FakeTrainer(config, _FakeParallelContext(group))

    # ---- negative: the upstream function must fail (step 7a C13' measured error) --------------
    upstream = npu_trainer.UPSTREAM_TARGETS["P55"]
    assert upstream is not DistributedTrainer._load_model_checkpoint
    with pytest.raises(RuntimeError) as excinfo:
        upstream(trainer, _SyncModel())
    message = str(excinfo.value)
    assert "a leaf Variable that requires grad is being used in an in-place operation" in message, message
    assert grad_states == [
        True
    ], f"in the negative case all_reduce should be called with grad enabled, measured {grad_states}"

    # ---- positive: after the patch the same path succeeds and all_reduce runs under no_grad ---
    grad_states.clear()
    model = _SyncModel()
    returned = DistributedTrainer._load_model_checkpoint(trainer, model)
    assert returned is model
    assert grad_states, "all_reduce was never called"
    assert all(
        state is False for state in grad_states
    ), f"grad should be disabled at all_reduce time, measured {grad_states}"
    assert float(model.lin.weight.detach().float().sum()) == 64.0, "all_reduce(AVG) did not take effect"
    assert torch.is_grad_enabled() is True, "no_grad window was not restored"


# --------------------------------------------------------------------------- #
# registry audit
# --------------------------------------------------------------------------- #


@pytest.mark.npu
def test_step7b_registry_audit(require_npu):
    """P54 / P55 must be auditable in the registry: condition / applier / applied / REPL fingerprint."""
    from nanotron.npu import fingerprint, registry
    from nanotron.npu.patches import APPLIER_MODULES, applier_module_name

    problems = registry.validate()
    assert problems == [], problems

    for patch_id in PATCH_IDS:
        spec = registry.get(patch_id)
        assert spec is not None, f"{patch_id} is not registered"
        assert spec.condition == registry.CONDITION_NPU, spec.condition
        assert spec.enabled, f"{patch_id} should be enabled"
        assert spec.target and spec.risk and spec.test, f"{patch_id}: target/risk/test must be non-empty"
        # work_item only needs to be non-empty (don't pin "7b"): renaming process metadata
        # must not cause a false audit failure.
        assert spec.work_item.strip(), f"{patch_id}: work_item is empty"
        # Explicit golden (drift guard): the applier target must be **exactly** the module in this table.
        # `APPLIER_MODULES.get(id) == applier_module_name(id)` is `X == X` (two reads of the same
        # dict), so moving an id to another applier module would pass **silently**.
        assert APPLIER_MODULES.get(patch_id) == GOLDEN_APPLIER_MODULES[patch_id], (
            f"{patch_id}: applier target drifted, measured {APPLIER_MODULES.get(patch_id)!r}, "
            f"golden {GOLDEN_APPLIER_MODULES[patch_id]!r}"
        )
        assert applier_module_name(patch_id) == GOLDEN_APPLIER_MODULES[patch_id]
        assert registry.is_applied(patch_id), f"{patch_id} is not applied"

    # P54 is REPL -> must pin the upstream fingerprint and it must match the current source
    # (same source as selfcheck repl-fingerprint-match).
    spec = registry.get("P54")
    assert spec.kind == "REPL", spec.kind
    assert spec.upstream_fingerprint, "P54 REPL is missing upstream_fingerprint"
    matched, detail = fingerprint.check_pinned(spec.upstream_fingerprint)
    assert matched, f"P54 fingerprint drifted: {detail}"

    # P55 is WRAP (zero-copy) -> must not carry "pseudo-REPL" semantics.
    assert registry.get("P55").kind == "WRAP"
    assert registry.get("P55").upstream_fingerprint is None

    # New ids must not collide with existing entries -- expressed as an id-uniqueness
    # invariant (no hard-coded id list comparison anymore).
    all_ids = [entry.id for entry in registry.dump()]
    duplicates = sorted({entry_id for entry_id in all_ids if all_ids.count(entry_id) > 1})
    assert not duplicates, f"registry contains duplicate ids: {duplicates}"
    assert set(PATCH_IDS) <= set(
        all_ids
    ), f"the ids of this file must all be registered: {sorted(set(PATCH_IDS) - set(all_ids))}"

    # P02 stays untouched (registered + applied). **The "zero callers" exemption reason must be machine-checkable**:
    # its target is `coverage.ALLOW_LIST["P02"]` -- without this allow-list entry,
    # "P02 has no caller on the training path" would just be prose, and `assert p02.risk.strip()` would catch nothing.
    from nanotron.npu import coverage

    p02 = registry.get("P02")
    assert p02 is not None and p02.enabled and registry.is_applied("P02")
    assert p02.risk.strip(), "P02: risk is empty"
    assert (
        "P02" in coverage.ALLOW_LIST
    ), "the 'zero callers on the training path' exemption for P02 must be registered in coverage.ALLOW_LIST"
    reason = coverage.ALLOW_LIST["P02"]
    assert "initial_sync" in reason, f"ALLOW_LIST['P02'] must name initial_sync: {reason!r}"
    assert (
        "no caller" in reason.lower()
    ), f"ALLOW_LIST['P02'] must state that initial_sync has no caller on the training path: {reason!r}"
    assert (
        "training path" in reason.lower()
    ), f"ALLOW_LIST['P02'] must scope the 'zero callers' claim to the training path: {reason!r}"
    assert coverage._classification("P02") == "allow-listed"
