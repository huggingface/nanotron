"""W19 unit tests -- P39 / P40 / **P41** of ``nanotron.helpers``.

Covered registry entries (``condition = NANOTRON_DEVICE==npu``)
--------------------------------------------------------------
======================================  ==========  ===============================================
Test                                    registry id What is asserted
======================================  ==========  ===============================================
``test_pair_to_pair_proxy``              P39         wrapper is installed; inside the window the
                                                     ``torch.device("cuda")`` value form at :592
                                                     resolves to NPU, ``torch.cuda`` -> ``torch.npu``;
                                                     the exit fully restores everything
``test_create_table_log_proxy``          P40         **real call** to ``create_table_log``: :635
                                                     ``device_count()`` and :643/:644
                                                     ``max_memory_*`` go to NPU and return LogItems
``test_profiler_backend_npu``            P41 (REPL)  ``get_profiler`` returns a profile from
                                                     ``torch_npu.profiler`` with NPU in activities;
                                                     ``config.profiler is None`` -> nullcontext; the
                                                     REPL fingerprint matches the live source
``test_helpers_registry_audit``          P39..P41    entries are registered / condition / applier /
                                                     applied
======================================  ==========  ===============================================

Preconditions
-------------
* requires a usable NPU with the NPU active backend (``NANOTRON_DEVICE=npu``).
* ``get_profiler`` calls ``dist.get_rank()`` internally, so this file uses a **single-rank HCCL process
  group** (module-scoped fixture, destroyed on exit).
* **module import time touches neither torch / torch_npu / nanotron**.
"""

from __future__ import annotations

import contextlib
import os
import socket
from types import SimpleNamespace

import pytest

PATCH_IDS = ("P39", "P40", "P41")
APPLIER_MODULE = "nanotron.npu.patches.helpers"
REPL_IDS = ("P41",)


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
def npu_pg():
    """Single-rank HCCL process group (``get_profiler`` needs ``dist.get_rank()``)."""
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


@pytest.mark.npu
def test_pair_to_pair_proxy(npu_pg):
    """P39: ``test_all_pair_to_pair`` goes through the W11 proxy; both the value form and the ``torch.cuda`` mapping
    work."""
    import nanotron.helpers as helpers
    import torch
    from nanotron.npu.patches import helpers as npu_helpers
    from nanotron.npu.patches._torch_proxy import assert_restored, get_engine, torch_identity_baseline

    assert npu_helpers.is_applied("P39"), "P39 is not applied"
    wrapper = helpers.test_all_pair_to_pair
    assert getattr(wrapper, "__nanotron_npu_patch__", None) == "P39"
    upstream = npu_helpers.UPSTREAM_TARGETS["P39"]
    assert wrapper.__nanotron_npu_wrapped__ is upstream
    assert upstream.__module__ == "nanotron.helpers"

    baseline = torch_identity_baseline()
    with get_engine().scope(helpers) as proxy:
        # The expression form at helpers.py:592 (torch.device value form, G-F).
        probe = proxy.zeros((4,), dtype=torch.uint8, device=torch.device("cuda"))
        assert probe.device.type == "npu", f"probe.device={probe.device}"
        assert probe.dtype == torch.uint8
        # The torch.cuda.* calls at helpers.py:595 / :600 / :604.
        assert proxy.cuda is torch.npu, f"torch.cuda must map to torch.npu, observed {proxy.cuda!r}"
        proxy.cuda.synchronize()
        proxy.cuda.empty_cache()
    evidence = assert_restored(helpers, baseline)
    assert evidence["module_torch_is_torch"] and evidence["engine_depth"] == 0


@pytest.mark.npu
def test_create_table_log_proxy(npu_pg):
    """P40: a **real call** to ``create_table_log`` (:635 ``device_count()`` / :643-644 ``max_memory_*``)."""
    import nanotron.helpers as helpers
    import torch
    from nanotron.npu.patches import helpers as npu_helpers

    assert npu_helpers.is_applied("P40"), "P40 is not applied"
    wrapper = helpers.create_table_log
    assert getattr(wrapper, "__nanotron_npu_patch__", None) == "P40"

    model_config = SimpleNamespace(
        hidden_size=32,
        hidden_act="gelu",
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=64,
        vocab_size=64,
        tie_word_embeddings=False,
    )
    config = SimpleNamespace(
        general=SimpleNamespace(run="p1_helpers"),
        tokens=SimpleNamespace(sequence_length=8, micro_batch_size=2, batch_accumulation_per_replica=1),
        global_batch_size=2,
        parallelism=SimpleNamespace(
            dp=1,
            pp=1,
            tp=1,
            context_parallel_size=1,
            expert_parallel_size=1,
            pp_engine="1f1b",
            tp_mode="all_reduce",
            tp_linear_async_communication=False,
            recompute_layer=False,
        ),
        model=SimpleNamespace(model_config=model_config, dtype=torch.bfloat16, ddp_bucket_cap_mb=1),
        optimizer=SimpleNamespace(zero_stage=0, accumulate_grad_in_fp32=False),
    )
    parallel_context = SimpleNamespace(world_pg=npu_pg)

    items = helpers.create_table_log(
        config=config,
        parallel_context=parallel_context,
        model_tflops=1.0,
        hardware_tflops=2.0,
        tokens_per_sec=3.0,
        bandwidth=4.0,
        num_params={"total": 14432, "local": 14432},
        slurm_job_id="0",
    )
    tags = {item.tag: item.scalar_value for item in items}
    assert "nodes" in tags and "Mem Alloc (GB)" in tags and "Mem Res (GB)" in tags, sorted(tags)
    assert isinstance(
        tags["Mem Alloc (GB)"], float
    ), f"Mem Alloc should be a float, observed {tags['Mem Alloc (GB)']!r}"
    assert isinstance(tags["Mem Res (GB)"], float)
    assert tags["nodes"] >= 1
    assert tags["Total Params"] == 14432

    # Without the patch the upstream function's :643/:644 torch.cuda.max_memory_* is unavailable on this
    # machine -- recorded as a structural conclusion.
    upstream = npu_helpers.UPSTREAM_TARGETS["P40"]
    assert upstream.__module__ == "nanotron.helpers"
    assert upstream is not wrapper


@pytest.mark.npu
def test_profiler_backend_npu(npu_pg):
    """P41 (REPL): ``get_profiler`` uses ``torch_npu.profiler``, with NPU in activities."""
    import nanotron.helpers as helpers
    import torch
    from nanotron.npu import fingerprint, registry
    from nanotron.npu.patches import helpers as npu_helpers

    assert npu_helpers.is_applied("P41"), "P41 is not applied"
    assert helpers.get_profiler is npu_helpers.npu_get_profiler
    upstream = npu_helpers.UPSTREAM_TARGETS["P41"]
    assert upstream is not npu_helpers.npu_get_profiler
    assert upstream.__module__ == "nanotron.helpers"
    # The trainer's import-time capture must already be rebound.
    import nanotron.trainer as trainer_mod

    assert trainer_mod.get_profiler is npu_helpers.npu_get_profiler

    profiler_args = SimpleNamespace(
        profiler_export_path=None,
        wait=0,
        warmup=0,
        active=1,
        repeat=1,
        skip_first=0,
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
    )

    # (a) config.profiler is None -> nullcontext (same as upstream).
    no_profiler = helpers.get_profiler(SimpleNamespace(profiler=None, general=SimpleNamespace(run="x")))
    assert isinstance(no_profiler, contextlib.nullcontext), type(no_profiler)

    # (b) config.profiler is set -> a torch_npu.profiler profile, with NPU in activities.
    config = SimpleNamespace(profiler=profiler_args, general=SimpleNamespace(run="p1_helpers"))
    prof = helpers.get_profiler(config)
    assert not isinstance(
        prof, contextlib.nullcontext
    ), "with an explicit profiler config it must not silently fall back to nullcontext"
    assert (
        "torch_npu" in type(prof).__module__
    ), f"the profiler should come from torch_npu, observed {type(prof).__module__}"

    from torch_npu import profiler as npu_profiler

    # ``torch_npu.profiler.profile`` keeps activities on ``prof_if`` (it is not a subclass of
    # ``torch.profiler.profile`` and has no ``activities`` attribute).
    activities = set(getattr(getattr(prof, "prof_if", None), "activities", ()))
    assert npu_profiler.ProfilerActivity.NPU in activities, f"activities must include NPU, observed {activities}"
    assert npu_profiler.ProfilerActivity.CPU in activities

    # Control against upstream: the upstream function returns a torch.profiler.profile + {CPU, CUDA} (no NPU sampling).
    upstream_prof = upstream(SimpleNamespace(profiler=profiler_args, general=SimpleNamespace(run="p1_helpers")))
    assert type(upstream_prof).__module__ == "torch.profiler.profiler"
    assert torch.profiler.ProfilerActivity.CUDA in set(upstream_prof.activities)
    assert type(prof).__module__ != type(upstream_prof).__module__

    # (c) The REPL fingerprint must match the live source (v4.1 W11b).
    spec = registry.get("P41")
    assert spec.kind == "REPL"
    assert spec.upstream_fingerprint
    matched, detail = fingerprint.check_pinned(spec.upstream_fingerprint)
    assert matched, detail
    assert spec.upstream_fingerprint == fingerprint.compute("nanotron/helpers.py", "get_profiler")

    with prof:
        probe = torch.zeros(4, device="npu")
        assert probe.device.type == "npu"


@pytest.mark.npu
def test_helpers_registry_audit(require_npu):
    """P39 / P40 / P41 are registered / condition / applier / applied."""
    from nanotron.npu import registry
    from nanotron.npu.patches import APPLIER_MODULES, applier_module_name

    for patch_id in PATCH_IDS:
        spec = registry.get(patch_id)
        assert spec is not None, f"{patch_id} is not registered"
        assert spec.condition == registry.CONDITION_NPU
        assert spec.enabled is True
        assert applier_module_name(patch_id) == APPLIER_MODULE
        assert APPLIER_MODULES[patch_id] == APPLIER_MODULE
        assert registry.is_applied(patch_id), f"{patch_id} is not applied"

    assert registry.get("P39").kind == "WRAP-PROXY"
    assert registry.get("P40").kind == "WRAP-PROXY"
    assert registry.get("P41").kind == "REPL"
    for patch_id in REPL_IDS:
        assert registry.get(patch_id).upstream_fingerprint

    assert registry.validate() == []
