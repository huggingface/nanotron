"""W21 unit case — ``nanotron.trainer``'s P47 / P48 / **P51** / **P52**.

Covered registry entries (``condition = NANOTRON_DEVICE==npu``)
----------------------------------------------------------
======================================  ==========  ===============================================
Case                                    registry id  Assertion points
======================================  ==========  ===============================================
``test_after_init_wraps``               P47         after-wrap installed; ``npu_after_init`` appends the
                                                    determinism log / ``configured_lrs`` snapshot /
                                                    two instance methods; ``_restore_configured_lrs`` is
                                                    a no-op without drift and restores with drift
``test_pp_nonlast_stage_logs``          P48 + P52   **PP>1 non-last stage** (``loss_avg=None``)
                                                    ``train_step_logs`` does not crash; ``lm_loss`` recorded as 0.0;
                                                    upstream function raises AttributeError with the same inputs
                                                    (proves coerce required); P52 chain on P48 (P48 intact)
``test_init_model_sites_on_npu``        P51         **real call** to ``_init_model`` (:1117/:1118
                                                    ``torch.tensor(device="cuda")`` + :1142-1144
                                                    ``memory_*``); upstream raises with same inputs
``test_train_and_step_logs_window``     P52         ``train`` / ``train_step_logs`` both installed;
                                                    inside the window :549 ``empty_cache`` and :927/:930
                                                    ``memory_*`` go through NPU; fully restored on exit
``test_trainer_registry_audit``         P47..P52    entries registered / condition / applier / applied
======================================  ==========  ===============================================

Runtime prerequisites
---------------------
* Requires an available NPU with the active backend set to NPU (``NANOTRON_DEVICE=npu``).
* ``train_step_logs`` / ``_init_model`` internally need ``dist.barrier()`` / ``dist.all_reduce``, so this file
  uses a module-level fixture to build an **HCCL process group + ParallelContext**:
  single process runs ``pp=1``; ``torchrun --nproc_per_node=2`` runs ``pp=2`` (**PP>1 non-last stage** coverage).
* **Does not touch torch / torch_npu / nanotron at module import time**.
"""

from __future__ import annotations

import functools
import os
import socket
from types import SimpleNamespace

import pytest

APPLIER_MODULE = "nanotron.npu.patches.trainer"


def _module_patch_ids() -> tuple:
    """Registry ids audited by this file — **derived** from ``patches.APPLIER_MODULES``.

    Root-cause fix: previously hard-coded ``("P47", "P48", "P51", "P52", "P58")``, so the later-added P55
    in the applier module was no longer covered by this audit (and did not fail).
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


def _wrapper_marked(obj, patch_id: str, limit: int = 16):
    """Walk the wrapper chain to find the layer tagged with ``patch_id`` (return ``None`` if not found)."""
    current = obj
    for _ in range(limit):
        if current is None:
            return None
        if getattr(current, "__nanotron_npu_patch__", None) == patch_id:
            return current
        current = getattr(current, "__nanotron_npu_wrapped__", None)
    return None


def _assert_chain_invariants(chain, outermost: str, registry) -> None:
    """Call-chain invariant: id is **outermost**, all layers enabled patches (no fixed order/length)."""
    assert chain, f"{outermost} expected wrapper chain is empty (not applied?)"
    assert chain[0] == outermost, f"{outermost} must be the outermost layer of the call chain, got {chain}"
    enabled_ids = {spec.id for spec in registry.enabled_patches()}
    stray = sorted(set(chain) - enabled_ids)
    assert not stray, f"call chain contains ids of non-enabled patches: {stray} (chain={chain})"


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
def trainer_ctx():
    """HCCL process group + ``ParallelContext`` (``pp = world_size``).

    Single process → ``pp=1``; ``torchrun --nproc_per_node=2`` → ``pp=2`` (PP>1 non-last stage coverage).
    """
    if not _npu_available():
        pytest.skip("NPU unavailable (torch_npu cannot be imported or torch.npu.is_available() is False)")

    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(_free_port()))

    from nanotron.npu import bootstrap

    bootstrap.install()  # sanctioned activation (same entry as conftest.require_npu, idempotent)

    import nanotron.distributed as dist
    import torch.distributed as torch_dist
    from nanotron.parallel import ParallelContext

    initialized_here = not torch_dist.is_initialized()
    if initialized_here:
        dist.initialize_torch_distributed()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    parallel_context = ParallelContext(
        tensor_parallel_size=1,
        pipeline_parallel_size=world_size,
        data_parallel_size=1,
    )
    try:
        yield SimpleNamespace(
            parallel_context=parallel_context,
            world_size=world_size,
            pp_size=parallel_context.pp_pg.size(),
            pp_rank=dist.get_rank(parallel_context.pp_pg),
            world_rank=dist.get_rank(parallel_context.world_pg),
        )
    finally:
        if initialized_here:
            torch_dist.destroy_process_group()


class _RecordingWriter:
    """Minimal stand-in for ``LoggerWriter`` that records what ``train_step_logs`` produced."""

    def __init__(self) -> None:
        self.calls = []

    def add_scalars_from_list(self, log_entries, iteration_step):
        self.calls.append((list(log_entries), iteration_step))


def _fake_trainer(ctx, *, timer_name):
    """The subset of ``DistributedTrainer`` state ``train_step_logs`` reads."""
    import torch
    from nanotron.logging.timers import TimerRecord, TimerType
    from torch.optim.lr_scheduler import LambdaLR

    parameter = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.SGD([parameter], lr=1e-3)
    scheduler = LambdaLR(optimizer, lr_lambda=[lambda step: 1.0])

    timer = TimerRecord(name=timer_name, timer_type=TimerType.CUDA, cuda_sync=False, enabled=True)
    timer.start()

    return SimpleNamespace(
        parallel_context=ctx.parallel_context,
        config=SimpleNamespace(
            tokens=SimpleNamespace(train_steps=10),
            global_batch_size_in_tokens=64,
            optimizer=SimpleNamespace(clip_grad=None),
        ),
        iteration_step=1,
        metadata=SimpleNamespace(consumed_tokens_total=0),
        global_batch_size=2,
        sequence_length=8,
        unwrapped_model=SimpleNamespace(get_flops_per_sec=lambda **kwargs: (0.0, 0.0)),
        lr_scheduler=scheduler,
        optimizer=SimpleNamespace(get_base_optimizer=lambda: optimizer),
        logger_ranks=list(range(ctx.world_size)),
        loggerwriter=_RecordingWriter(),
        metrics_logging=SimpleNamespace(log_level=0, log_detail_interval=10**9),
        current_base_dl=object(),
        num_params={"total": 0, "local": 0},
        iteration_timer=timer,
    )


# --------------------------------------------------------------------------- #
# P47
# --------------------------------------------------------------------------- #


@pytest.mark.npu
def test_after_init_wraps(trainer_ctx):
    """P47: after-wrap installed; the four-step side effects of ``npu_after_init`` are assertable."""
    import nanotron.trainer as trainer_mod
    import torch
    from nanotron.npu import registry as npu_registry
    from nanotron.npu.patches import trainer as npu_trainer
    from torch.optim.lr_scheduler import LambdaLR

    assert npu_trainer.is_applied("P47"), "P47 is not applied"
    # step 7b4: P58 chains on top of P47's after-wrap — the invariant is "P58 is outermost, all layers are
    # enabled patches, P47 is still on the chain and still wraps upstream", not "exactly P58 -> P47".
    wrapper = trainer_mod.DistributedTrainer.__dict__["__init__"]
    chain = npu_trainer._chain_marks(wrapper)
    _assert_chain_invariants(chain, "P58", npu_registry)
    p47_wrapper = _wrapper_marked(wrapper, "P47")
    assert p47_wrapper is not None, f"P58 must not displace P47, got {chain}"
    upstream = npu_trainer.UPSTREAM_TARGETS["P47"]
    assert p47_wrapper.__nanotron_npu_wrapped__ is upstream
    assert upstream.__module__ == "nanotron.trainer"

    # consistent (no drift) → _restore_configured_lrs must be a no-op.
    parameter = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.SGD([parameter], lr=1e-3)
    scheduler = LambdaLR(optimizer, lr_lambda=[lambda step: 1.0])
    fake = SimpleNamespace(
        optimizer=SimpleNamespace(get_base_optimizer=lambda: optimizer),
        lr_scheduler=scheduler,
        init_checkpoint_path=None,
        parallel_context=trainer_ctx.parallel_context,
    )
    report = npu_trainer.npu_after_init(fake)
    assert report["lr"] == {"restored": False, "reason": "no drift", "groups": []}
    assert report["rng"] == {"loaded": False, "reason": "no init_checkpoint_path (fresh run)"}
    assert fake.configured_lrs == [1e-3]
    assert callable(fake._load_checkpoint_random_states)
    assert callable(fake._restore_configured_lrs)
    assert "applied" in report["determinism"]

    # simulate "the loaded scheduler replaced base_lrs with old checkpoint values" → must restore.
    scheduler.base_lrs = [5e-4]
    drifted = fake._restore_configured_lrs()
    assert drifted["restored"] is True and drifted["groups"] == [0]
    assert scheduler.base_lrs == [1e-3]
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-3)


# --------------------------------------------------------------------------- #
# P48 + P52
# --------------------------------------------------------------------------- #


@pytest.mark.npu
def test_pp_nonlast_stage_logs(trainer_ctx):
    """P48: PP>1 non-last stage (``loss_avg=None``) does not crash; upstream crashes with the same inputs."""
    import nanotron.trainer as trainer_mod
    from nanotron.npu import registry as npu_registry
    from nanotron.npu.patches import trainer as npu_trainer

    assert npu_trainer.is_applied("P48"), "P48 is not applied"
    assert npu_trainer.is_applied("P52"), "P52 is not applied"

    # v4.1 §8 fix 9: P48's coerce must never be overwritten by P52 — the invariant is "P52 is outermost, P48 is
    # still on the chain, all layers are enabled patches", not "exactly P52 -> P48".
    chain = npu_trainer._chain_marks(trainer_mod.DistributedTrainer.__dict__["train_step_logs"])
    _assert_chain_invariants(chain, "P52", npu_registry)
    assert "P48" in chain, f"P48's coerce must not be displaced by P52, got {chain}"

    ctx = trainer_ctx
    assert ctx.pp_size == ctx.world_size
    is_non_last_stage = ctx.pp_size > 1 and ctx.pp_rank != ctx.pp_size - 1
    print(
        f"[P48] world_rank={ctx.world_rank} pp_rank={ctx.pp_rank} pp_size={ctx.pp_size} "
        f"non_last_stage={is_non_last_stage} loss_avg=None"
    )

    fake = _fake_trainer(ctx, timer_name=f"p1_trainer_iter_{ctx.world_rank}")
    trainer_mod.DistributedTrainer.train_step_logs(fake, outputs=[], loss_avg=None, z_loss_avg=None, tbi_logs=None)

    assert fake.loggerwriter.calls, "loggerwriter was not called (logger_ranks convention wrong?)"
    entries, step = fake.loggerwriter.calls[-1]
    assert step == 1
    tags = {item.tag: item.scalar_value for item in entries}
    assert "lm_loss" in tags, sorted(tags)
    assert tags["lm_loss"] == 0.0, f"P48 coerce should turn None into a 0 tensor, got lm_loss={tags['lm_loss']!r}"
    assert "tokens_per_sec" in tags and "time_per_iteration_ms" in tags
    # P45's NPU event timer really completed (otherwise elapsed would be 0).
    assert tags["time_per_iteration_ms"] >= 0.0

    # Negative case: upstream function must crash when loss_avg=None (proves coerce is necessary, not decorative).
    upstream = npu_trainer.UPSTREAM_TARGETS["P48"]
    negative = _fake_trainer(ctx, timer_name=f"p1_trainer_neg_{ctx.world_rank}")
    with pytest.raises(AttributeError) as excinfo:
        upstream(negative, outputs=[], loss_avg=None, z_loss_avg=None, tbi_logs=None)
    assert "item" in str(excinfo.value), str(excinfo.value)


@pytest.mark.npu
def test_train_and_step_logs_window(trainer_ctx):
    """P52: the call windows of ``train`` (:549) and ``train_step_logs`` (:927/:930) both switch to NPU semantics."""
    import nanotron.trainer as trainer_mod
    import torch
    from nanotron.npu.patches import trainer as npu_trainer
    from nanotron.npu.patches._torch_proxy import assert_restored, get_engine, torch_identity_baseline

    assert npu_trainer.is_applied("P52"), "P52 is not applied"
    cls = trainer_mod.DistributedTrainer
    assert getattr(cls.__dict__["train"], "__nanotron_npu_patch__", None) == "P52"
    assert getattr(cls.__dict__["train_step_logs"], "__nanotron_npu_patch__", None) == "P52"
    assert npu_trainer.UPSTREAM_TARGETS["P52:train"].__module__ == "nanotron.trainer"
    assert npu_trainer.UPSTREAM_TARGETS["P52:train_step_logs"].__module__ == "nanotron.trainer"

    baseline = torch_identity_baseline()
    with get_engine().scope(trainer_mod) as proxy:
        # expression form at trainer.py:549.
        proxy.cuda.empty_cache()
        # expression form at trainer.py:927 / :930.
        assert proxy.cuda.memory_allocated() >= 0
        assert proxy.cuda.max_memory_reserved() >= 0
        # expression form at trainer.py:1117 / :1118 (covered by P51, same window capability).
        probe = proxy.tensor(7, device="cuda")
        assert probe.device.type == "npu", f"probe.device={probe.device}"
        assert int(probe.item()) == 7
        assert proxy.cuda is torch.npu
    evidence = assert_restored(trainer_mod, baseline)
    assert evidence["module_torch_is_torch"] and evidence["engine_depth"] == 0


# --------------------------------------------------------------------------- #
# P51
# --------------------------------------------------------------------------- #


@pytest.mark.npu
def test_init_model_sites_on_npu(trainer_ctx):
    """P51: **real call** to ``_init_model`` (:1117/:1118 + :1142-1144); upstream raises with same inputs."""
    import nanotron.trainer as trainer_mod
    import torch
    from nanotron.config import LlamaConfig
    from nanotron.config.parallelism_config import ParallelismArgs
    from nanotron.models.llama import LlamaForTraining
    from nanotron.npu.patches import trainer as npu_trainer

    assert npu_trainer.is_applied("P51"), "P51 is not applied"
    wrapper = trainer_mod.DistributedTrainer.__dict__["_init_model"]
    assert getattr(wrapper, "__nanotron_npu_patch__", None) == "P51"
    upstream = npu_trainer.UPSTREAM_TARGETS["P51"]
    assert wrapper.__nanotron_npu_wrapped__ is upstream
    assert upstream.__module__ == "nanotron.trainer"

    parallel_context = trainer_ctx.parallel_context
    model_config = LlamaConfig(
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_hidden_layers=1,
        intermediate_size=64,
        max_position_embeddings=32,
        vocab_size=64,
    )
    parallel_config = ParallelismArgs(
        dp=1,
        pp=trainer_ctx.pp_size,
        tp=1,
        expert_parallel_size=1,
        context_parallel_size=1,
    )

    def model_builder():
        return LlamaForTraining(
            config=model_config, parallel_context=parallel_context, parallel_config=parallel_config
        )

    fake = SimpleNamespace(
        config=SimpleNamespace(
            parallelism=parallel_config,
            model=SimpleNamespace(dtype=torch.bfloat16, ddp_bucket_cap_mb=1),
            optimizer=SimpleNamespace(accumulate_grad_in_fp32=False, zero_stage=0),
        ),
        parallel_context=parallel_context,
        _mark_tied_parameters=functools.partial(trainer_mod.DistributedTrainer._mark_tied_parameters, None),
    )

    model = trainer_mod.DistributedTrainer._init_model(fake, model_builder=model_builder, target_pp_ranks=None)
    assert type(model).__name__ == "LlamaForTraining"
    assert fake.num_params["total"] > 0
    assert fake.num_params["local"] > 0
    # parameters really land on NPU (the all_reduce after :1117/:1118 needs NPU tensors).
    devices = {parameter.device.type for parameter in model.parameters()}
    assert devices == {"npu"}, f"model parameter devices: {devices}"

    # Negative case: upstream _init_model's :1117 torch.tensor(..., device="cuda") must raise on this machine.
    negative = SimpleNamespace(
        config=fake.config,
        parallel_context=parallel_context,
        _mark_tied_parameters=functools.partial(trainer_mod.DistributedTrainer._mark_tied_parameters, None),
    )
    with pytest.raises(Exception) as excinfo:
        upstream(negative, model_builder=model_builder, target_pp_ranks=None)
    assert "cuda" in str(excinfo.value).lower(), str(excinfo.value)


# --------------------------------------------------------------------------- #
# registry audit
# --------------------------------------------------------------------------- #


@pytest.mark.npu
def test_trainer_registry_audit(require_npu):
    """Every id declared by ``patches.trainer`` is registered / condition / applier / applied."""
    from nanotron.npu import registry
    from nanotron.npu.patches import APPLIER_MODULES, applier_module_name

    patch_ids = _module_patch_ids()
    for patch_id in patch_ids:
        spec = registry.get(patch_id)
        assert spec is not None, f"{patch_id} is not registered"
        assert spec.condition == registry.CONDITION_NPU
        assert spec.enabled is True
        assert spec.kind in registry.PATCH_KINDS, f"{patch_id} kind={spec.kind!r}"
        assert applier_module_name(patch_id) == APPLIER_MODULE
        assert APPLIER_MODULES[patch_id] == APPLIER_MODULE
        assert registry.is_applied(patch_id), f"{patch_id} is not applied"

    assert registry.get("P47").kind == "WRAP"
    assert registry.get("P48").kind == "WRAP-COERCE"
    assert registry.get("P51").kind == "WRAP-PROXY"
    assert registry.get("P52").kind == "WRAP-PROXY"
    assert registry.get("P58").kind == "WRAP"
    # P48 and P52 register different targets (one ID one target); P52 registers train.
    assert registry.get("P48").target != registry.get("P52").target
    assert registry.get("P52").target.endswith("DistributedTrainer.train")
    assert registry.get("P48").target.endswith("DistributedTrainer.train_step_logs")
    # P47 and P58 are both registered on `DistributedTrainer.__init__` (exception to one ID one target: both are
    # chained WRAP, P58 chains on top of P47); P58 is the step 7b4 resume load_meta migration window.
    assert registry.get("P47").target.endswith("DistributedTrainer.__init__")
    assert registry.get("P58").target.endswith("DistributedTrainer.__init__")
    # P61 is the step 7b6 real-corpus-path compensation (WRAP, zero-copy -> no upstream_fingerprint).
    assert registry.get("P61").kind == "WRAP"
    assert registry.get("P61").upstream_fingerprint is None
    assert registry.get("P61").target.endswith("DistributedTrainer._update_dataloader_based_on_training_stages")

    assert registry.validate() == []


# --------------------------------------------------------------------------- #
# P61 -- real-data path: the unguarded get_consumption_stats() call (trainer.py:576)
# --------------------------------------------------------------------------- #


class _BlendableLikeDataset:
    """Minimal stand-in for ``BlendableDataset`` (the only class that implements the method)."""

    def __init__(self) -> None:
        self.calls = 0

    def __len__(self) -> int:
        return 4

    def __getitem__(self, index):  # pragma: no cover - never iterated in this test
        return {"input_ids": [0, 1]}

    def get_consumption_stats(self):
        self.calls += 1
        return {"s3://bucket/folder": {"tokens": 5}}


@pytest.mark.npu
def test_p61_consumption_stats_guard(require_npu):
    """P61: the unguarded ``get_consumption_stats()`` call at ``trainer.py:576`` no longer raises ``AttributeError``.

    Upstream defect #2 (public file, also present in ``origin/main``, device-independent): ``trainer.py:576``
    calls ``current_base_dl.dataset.get_consumption_stats()`` without a ``hasattr`` guard (the adjacent :565
    ``update_consumption_metrics`` has one), while only ``BlendableDataset`` implements it.

    Assertions:
      * negative case — after executing the **uncompensated** upstream method body the dataset still lacks the
        method, so calling it raises ``AttributeError``;
      * after compensation — no error is raised, and it returns a mapping with the **same shape** as
        ``BlendableDataset`` (``Dict[str, Dict[str, int]]``, i.e. ``{folder_path: {"tokens": int}}``) with
        **zero entries** (HF datasets have no ``folder_path``), so the loop at ``:580`` writes not a single byte
        (verbatim same result as upstream's ``hasattr`` guard; no fabricated folder key);
      * datasets that already implement the method (Nanoset path) are **never touched**;
      * idempotent: repeated calls do not re-attach.
    """
    import datasets
    import nanotron.trainer as trainer_mod
    from nanotron.npu import registry as npu_registry
    from nanotron.npu.patches import trainer as npu_trainer
    from torch.utils.data import DataLoader

    assert npu_trainer.is_applied("P61") is True, "P61 is not applied (bootstrap inactive?)"
    patched = trainer_mod.DistributedTrainer.__dict__["_update_dataloader_based_on_training_stages"]
    assert getattr(patched, "__nanotron_npu_patch__", None) == "P61"
    upstream = npu_trainer.UPSTREAM_TARGETS["P61"]
    assert patched.__nanotron_npu_wrapped__ is upstream
    assert upstream.__module__ == "nanotron.trainer"

    def _fake_self():
        # ``config`` has no ``data_stages`` → upstream takes the first branch (:428-437) and assigns the
        # dataloader as-is to ``current_base_dl``; ``sanity_check_dataloader`` is a generator function, calling
        # it consumes no batch.
        return SimpleNamespace(
            config=SimpleNamespace(),
            parallel_context=None,
            current_dataloader=None,
            current_base_dl=None,
        )

    def _consume_like_trainer(dataloader, stage):
        """The loop at ``trainer.py:575-581``, copied verbatim (reads the dataset only, modifies nothing)."""
        stats = dataloader.dataset.get_consumption_stats()
        for folder_path, entry in stats.items():
            stage.consumed_tokens_per_dataset_folder[folder_path] = entry["tokens"]
        return stats

    # ---- (a) negative case: uncompensated upstream method body ------------------------------------------
    dataset = datasets.Dataset.from_dict({"input_ids": [[1, 2, 3, 4]] * 4})
    loader = DataLoader(dataset, batch_size=2)
    assert not hasattr(dataset, "get_consumption_stats"), "the CLM dataset should not have this method at all"

    uncompensated = _fake_self()
    upstream(uncompensated, loader)
    assert uncompensated.current_base_dl is loader
    assert not hasattr(uncompensated.current_base_dl.dataset, "get_consumption_stats")
    with pytest.raises(AttributeError):
        uncompensated.current_base_dl.dataset.get_consumption_stats()

    # ---- (b) after compensation: no error + same-shape zero entries + no accounting bytes written --------
    npu_trainer.ATTACH_LOG.clear()
    compensated = _fake_self()
    patched(compensated, loader)

    stage = SimpleNamespace(consumed_tokens_per_dataset_folder={})
    stats = _consume_like_trainer(compensated.current_base_dl, stage)
    assert stats == {}, f"the stand-in must return zero entries (HF dataset has no folder_path), got {stats}"
    assert isinstance(stats, dict), "shape must match BlendableDataset (Dict[str, Dict[str, int]])"
    for folder_path, entry in stats.items():  # pragma: no cover - empty loop when zero entries
        assert isinstance(folder_path, str) and isinstance(entry, dict) and isinstance(entry["tokens"], int)
    assert (
        stage.consumed_tokens_per_dataset_folder == {}
    ), "compensation must not change per-folder accounting (upstream hasattr guard also yields {})"
    assert [entry for entry in npu_trainer.ATTACH_LOG if entry.get("attached")] == [
        {"attached": True, "dataset": "Dataset"}
    ], f"ATTACH_LOG does not match expectations: {npu_trainer.ATTACH_LOG}"

    # ---- (c) idempotent: repeated calls do not re-attach (once the method exists it is not touched) ---------
    patched(compensated, loader)
    assert compensated.current_base_dl.dataset.get_consumption_stats() == {}
    assert len([entry for entry in npu_trainer.ATTACH_LOG if entry.get("attached")]) == 1

    # ---- (d) positive case: datasets that already implement the method (Nanoset's BlendableDataset) are never touched
    blendable = _BlendableLikeDataset()
    blendable_loader = DataLoader(blendable, batch_size=1)
    blended = _fake_self()
    patched(blended, blendable_loader)

    assert "get_consumption_stats" not in vars(blended.current_base_dl.dataset), (
        "datasets that already implement the method must not get a stand-in attached "
        "(instance __dict__ must be empty)"
    )
    blendable_stage = SimpleNamespace(consumed_tokens_per_dataset_folder={})
    blendable_stats = _consume_like_trainer(blended.current_base_dl, blendable_stage)
    assert blendable_stats == {"s3://bucket/folder": {"tokens": 5}}
    assert blendable_stage.consumed_tokens_per_dataset_folder == {
        "s3://bucket/folder": 5
    }, "per-folder accounting on the Nanoset path must match upstream verbatim"
    assert blendable.calls == 1

    # ---- (e) dummy path (generator without dataset attribute) unaffected --------------------------------
    dummy = _fake_self()
    patched(dummy, (batch for batch in ()))  # a generator, not a DataLoader
    assert dummy.current_base_dl is None or not hasattr(dummy.current_base_dl, "dataset")

    assert npu_registry.validate() == [], f"registry.validate() reported problems: {npu_registry.validate()}"


# --------------------------------------------------------------------------- #
# R6 -- P61's `{}` stand-in is load-bearing ONLY together with P33 + P34 + P58
# --------------------------------------------------------------------------- #


#: P61 leaves ``current_stage.consumed_tokens_per_dataset_folder`` as ``{}`` (no folder key written).
#: **P33 / P34** rewrite the ``folder_accounting``-related metadata assertions (``save_meta`` /
#: ``load_meta`` / ``sanity_consumed_train_samples``), and **P58** makes the resume path's ``load_meta``
#: go through ``load_meta_with_legacy_migration`` and rebuild ``folder_accounting`` from the current config.
#: The four form one unit: enabling P61 alone without P33 / P34 / P58 makes the empty per-folder mapping hit the
#: **unrewritten** strict per-folder assertion (``AssertionError: Mismatch between the total consumed samples and the
#: sum of consumed samples across dataset folders!``).
P61_COUPLED_IDS = ("P61", "P33", "P34", "P58")


@pytest.mark.npu
def test_p61_requires_p33_p34_p58(require_npu):
    """R6: P61 is meaningful only when P33 + P34 + P58 are all active together (all four must be enabled + applied).

    Also asserts the metadata assertion path is really covered: ``patches.serialize`` must expose the
    folder-accounting assertion rewrite anchors of P33 / P34, and ``patches.trainer`` must route resume's
    ``load_meta`` to ``load_meta_with_legacy_migration`` (P58).
    """
    from nanotron.npu import registry as npu_registry
    from nanotron.npu.patches import serialize as npu_serialize
    from nanotron.npu.patches import trainer as npu_trainer

    for entry_id in P61_COUPLED_IDS:
        spec = npu_registry.get(entry_id)
        assert spec is not None, f"{entry_id} is not registered (P61's coupling precondition does not hold)"
        assert spec.enabled is True, f"{entry_id} must be enabled — P61 alone will hit the strict per-folder assertion"
        assert npu_registry.is_applied(entry_id), f"{entry_id} is not applied"

    # the metadata assertion path is really covered (P33 / P34 live in patches.serialize).
    assert npu_serialize.is_applied("P33"), "P33 (save_meta folder_accounting) is not applied"
    assert npu_serialize.is_applied("P34"), "P34 (load_meta / sanity assertion rewrite) is not applied"
    assert hasattr(
        npu_serialize, "build_stage_folder_accounting"
    ), "patches.serialize no longer exposes build_stage_folder_accounting (P33/P34/P58 coupling point disappeared)"
    assert hasattr(
        npu_serialize, "load_meta_with_legacy_migration"
    ), "patches.serialize no longer exposes load_meta_with_legacy_migration (P58 routing target disappeared)"

    # resume path is really taken over by P58 (load_meta rebound inside the __init__ window).
    assert npu_trainer.is_applied("P58"), "P58 is not applied"
    assert "nanotron.trainer.load_meta" in npu_trainer.REBOUND_EXPORTS or hasattr(
        npu_trainer, "resume_load_meta_window"
    ), "P58 no longer rebinds nanotron.trainer.load_meta"

    # P61's stand-in really returns zero entries (this is why it depends on P33/P34/P58).
    assert npu_trainer.npu_empty_consumption_stats() == {}

    assert npu_registry.validate() == [], f"registry.validate() reported problems: {npu_registry.validate()}"
