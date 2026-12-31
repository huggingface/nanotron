"""W16 unit cases -- P21 / P22 / P23 / P24 in ``nanotron.random``.

Covered registry entries (``condition = NANOTRON_DEVICE==npu``)
----------------------------------------------------------
========================================  ==========  ==========================================
case                                      registry id assertion points
========================================  ==========  ==========================================
``test_set_random_seed_npu``               P21         the NPU generator is explicitly seeded;
                                                        trainer / dataloader import-time captures
                                                        are rebound
``test_set_random_state_npu``              P22         ``set_rng_state`` goes through NPU (the
                                                        location string ``"cuda"`` can only be a
                                                        REPL); the round-trip is bit-for-bit equal
``test_get_current_random_state_npu``      P23         the ``torch_cuda`` snapshot ==
                                                        ``torch.npu.get_rng_state()``; helpers
                                                        re-export is rebound
``test_get_synced_random_state_proxy``     P24         ``device=torch.device("cuda")`` is rewritten
                                                        to npu inside the window; single-rank
                                                        broadcast result is consistent; fully
                                                        restored on exit
``test_random_registry_audit``             P21..P24    entries registered / condition / applier /
                                                        applied
========================================  ==========  ==========================================

Prerequisites
-------------
* An available NPU with the active backend set to NPU (``NANOTRON_DEVICE=npu``).
* ``get_synced_random_state`` needs a process group -> **single-rank HCCL process group**
  (module-scoped fixture).
* **No torch / torch_npu / nanotron imports at module import time**.
"""

from __future__ import annotations

import os
import socket

import pytest

PATCH_IDS = ("P21", "P22", "P23", "P24")
APPLIER_MODULE = "nanotron.npu.patches.random"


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
def test_set_random_seed_npu(require_npu):
    """P21: the NPU generator is explicitly seeded (``torch.manual_seed`` does not cover the Ascend generator)."""
    import nanotron.data.dataloader as dataloader
    import nanotron.random as npr
    import nanotron.trainer as trainer
    import torch
    from nanotron.npu.patches import random as npu_random

    assert npu_random.is_applied("P21")
    assert npr.set_random_seed is npu_random.npu_set_random_seed
    assert trainer.set_random_seed is npu_random.npu_set_random_seed
    assert dataloader.set_random_seed is npu_random.npu_set_random_seed

    npr.set_random_seed(0)
    first = torch.npu.get_rng_state()
    npr.set_random_seed(0)
    second = torch.npu.get_rng_state()
    assert torch.equal(first, second), "the same seed must reproduce the same NPU RNG state"

    npr.set_random_seed(1)
    third = torch.npu.get_rng_state()
    assert not torch.equal(first, third), "a different seed must change the NPU RNG state"

    npr.set_random_seed(0)
    x0 = torch.randn(4, device="npu")
    npr.set_random_seed(0)
    x1 = torch.randn(4, device="npu")
    assert torch.equal(x0, x1)


@pytest.mark.npu
def test_set_random_state_npu(require_npu):
    """P22: ``set_random_state`` restores the NPU generator to the snapshot state (bit-for-bit)."""
    import nanotron.random as npr
    import torch
    from nanotron.npu.patches import random as npu_random

    assert npu_random.is_applied("P22")
    assert npr.set_random_state is npu_random.npu_set_random_state

    npr.set_random_seed(1234)
    snapshot = npr.get_current_random_state()
    expected = torch.randn(3, device="npu")

    npr.set_random_state(snapshot)
    got = torch.randn(3, device="npu")
    assert torch.equal(expected, got), "the P22 round-trip must reproduce NPU random numbers bit-for-bit"

    # The CPU / numpy / python generators are restored too.
    assert torch.equal(npr.get_current_random_state().torch_cpu, snapshot.torch_cpu)


@pytest.mark.npu
def test_get_current_random_state_npu(require_npu):
    """P23: the ``torch_cuda`` field carries the NPU RNG snapshot; the helpers re-export is rebound."""
    import nanotron.helpers as helpers
    import nanotron.random as npr
    import torch
    from nanotron.npu.patches import random as npu_random

    assert npu_random.is_applied("P23")
    assert npr.get_current_random_state is npu_random.npu_get_current_random_state
    assert helpers.get_current_random_state is npu_random.npu_get_current_random_state

    npr.set_random_seed(7)
    state = npr.get_current_random_state()
    assert state.torch_cuda is not None, "an NPU process must capture the accelerator RNG"
    assert torch.equal(state.torch_cuda, torch.npu.get_rng_state())
    assert state.torch_cuda.dtype == torch.uint8

    # Same seed -> equal snapshots (RandomState.__eq__ compares field by field).
    npr.set_random_seed(7)
    assert npr.get_current_random_state() == state


@pytest.mark.npu
def test_get_synced_random_state_proxy(npu_process_group):
    """P24: ``device=torch.device("cuda")`` is rewritten to npu inside the window; single-rank broadcast agrees."""
    import nanotron.helpers as helpers
    import nanotron.random as npr
    import torch
    from nanotron.npu.patches import random as npu_random
    from nanotron.npu.patches._torch_proxy import assert_restored, get_engine, torch_identity_baseline

    assert npu_random.is_applied("P24")
    wrapper = npr.get_synced_random_state
    assert getattr(wrapper, "__nanotron_npu_patch__", None) == "P24"
    assert helpers.get_synced_random_state is wrapper
    upstream = npu_random.UPSTREAM_TARGETS["P24"]
    assert wrapper.__nanotron_npu_wrapped__ is upstream
    assert upstream.__module__ == "nanotron.random"

    npr.set_random_seed(42)
    snapshot = npr.get_current_random_state()
    synced = npr.get_synced_random_state(snapshot, npu_process_group)
    assert synced == snapshot, "a single-rank broadcast must return the same RandomState unchanged"

    baseline = torch_identity_baseline()
    with get_engine().scope(npr) as proxy:
        probe = proxy.device("cuda")
        assert probe == torch.device("npu"), f"probe={probe}"
        assert npr.torch is proxy
    evidence = assert_restored(npr, baseline)
    assert evidence["module_torch_is_torch"] and evidence["engine_depth"] == 0


@pytest.mark.npu
def test_random_registry_audit(require_npu):
    """P21-P24 registered / condition / applier / applied; REPL fingerprints non-empty and not drifted."""
    from nanotron.npu import fingerprint, registry
    from nanotron.npu.patches import APPLIER_MODULES, applier_module_name

    expected_kinds = {"P21": "REPL", "P22": "REPL", "P23": "REPL", "P24": "WRAP-PROXY"}
    for patch_id in PATCH_IDS:
        spec = registry.get(patch_id)
        assert spec is not None, f"{patch_id} is not registered"
        assert spec.condition == registry.CONDITION_NPU
        assert spec.kind == expected_kinds[patch_id], f"{patch_id} kind={spec.kind}"
        assert spec.enabled is True
        assert applier_module_name(patch_id) == APPLIER_MODULE
        assert APPLIER_MODULES[patch_id] == APPLIER_MODULE
        assert registry.is_applied(patch_id), f"{patch_id} is not applied"
        if spec.kind == "REPL":
            assert spec.upstream_fingerprint, f"{patch_id} is a REPL and must pin upstream_fingerprint"
            matched, detail = fingerprint.check_pinned(spec.upstream_fingerprint)
            assert matched, f"{patch_id} fingerprint drifted: {detail}"

    assert registry.validate() == []
