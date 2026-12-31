"""W12 unit cases -- P01 / P02 / P03 / P04 (the four NPU patches in ``nanotron.parallel``).

This file is part of landing the W22 artifacts early (v4.1 §7 step 4: W12 lands first, the
P01-P04 assertions live here).
**Only additions: no changes to any `src/nanotron/**` shared file and no changes to upstream `tests/`.**

Covered registry entries (all `condition = NANOTRON_DEVICE==npu`)
--------------------------------------------------------------
=================================  ==========  ==================================================
case                               registry id assertion points
=================================  ==========  ==================================================
``test_set_device_npu``            P01 (REPL)  upstream `torch.cuda.set_device` raises
                                               AttributeError on this machine; after the patch
                                               `torch.npu.current_device() == LOCAL_RANK`
``test_initial_sync_no_grad``      P02 (WRAP)  upstream's in-place write to a requires_grad leaf
                                               param is rejected by autograd; after the patch the
                                               call window has `grad_enabled is False`
``test_memory_buffer_device``      P03 (PROXY) `MemoryBuffer.get` allocates on `npu`; the proxy
                                               scope is fully restored
``test_ep_world_size_assert``      P04 (REPL)  upstream `__init__` rejects EP>1; after the patch
                                               it accepts; wrong non-EP configs are still
                                               rejected (the assert was not removed)
``test_parallel_registry_audit``   P01-P04     entries registered / applier present / applied /
                                               REPL fingerprint matched
=================================  ==========  ==================================================

Prerequisites
-------------
* An available NPU with the active backend set to NPU (`NANOTRON_DEVICE=npu`) -- guarded by the
  `require_npu` fixture in `conftest.py` (the fixture also triggers `bootstrap.install()`, one of
  the five sanctioned activation points). When NPU is unavailable, `pytest.skip` (an environment
  issue, not a numeric conclusion).
* **No torch / torch_npu / nanotron imports at module import time**: keeps `--collect-only` free
  of side effects and errors, and does not disturb the existing `tests_npu/` collection surface.
* Runs single-process; real 2-card HCCL / EP>1 end-to-end assertions are done by torchrun scripts
  (see `p1_step4a/two_rank_torchrun.txt` / `w13_e2e.txt` / `ep_gt1.txt`).

Scope notes
-----------
* No assertion depends on real CUDA hardware behavior: torch on this machine is `2.14.0+cpu`, so
  every runtime call to `torch.cuda.*` fails; the upstream function's "unusable" status is a
  static/structural conclusion evidenced by the **exception type**, not a CUDA hardware check.
"""

from __future__ import annotations

import pytest

#: Registry ids covered by this file (kept in sync with `nanotron.npu.registry`).
PATCH_IDS = ("P01", "P02", "P03", "P04")
#: Module implementing these four appliers (single W12 target).
APPLIER_MODULE = "nanotron.npu.patches.parallel"


@pytest.mark.npu
def test_set_device_npu(require_npu, monkeypatch):
    """P01: `ParallelContext.set_device` must be the NPU version and really set the device to `LOCAL_RANK`."""
    import torch
    from nanotron.npu.patches import parallel as npu_parallel
    from nanotron.parallel import ParallelContext

    assert npu_parallel.is_applied("P01"), "P01 not applied (bootstrap not activated?)"
    assert ParallelContext.set_device is npu_parallel.npu_set_device

    upstream = npu_parallel.UPSTREAM_TARGETS["P01"]
    assert upstream is not npu_parallel.npu_set_device

    monkeypatch.setenv("LOCAL_RANK", "0")
    instance = ParallelContext.__new__(ParallelContext)

    # The upstream version is unusable on this machine (torch 2.14.0+cpu): the attribute lookup fails right away.
    with pytest.raises(AttributeError) as excinfo:
        upstream(instance)
    assert "_cuda_setDevice" in str(excinfo.value), str(excinfo.value)

    # Patched version: goes through torch.npu.
    ParallelContext.set_device(instance)
    assert torch.npu.current_device() == 0, f"current_device={torch.npu.current_device()}"


@pytest.mark.npu
def test_initial_sync_no_grad(require_npu, monkeypatch):
    """P02: the `initial_sync` call window must be inside `torch.no_grad()` (required for HCCL in-place all_reduce)."""
    import nanotron.distributed as dist
    import nanotron.parallel.utils as utils
    import torch
    from nanotron.npu.patches import parallel as npu_parallel
    from nanotron.parallel.parameters import NanotronParameter
    from torch import nn

    assert npu_parallel.is_applied("P02"), "P02 not applied (bootstrap not activated?)"
    assert getattr(utils.initial_sync, "__nanotron_npu_patch__", None) == "P02"

    upstream = npu_parallel.UPSTREAM_TARGETS["P02"]

    class _Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.p = NanotronParameter(torch.ones(4, device="npu"))

    class _ParallelContext:
        dp_pg = None
        world_ranks_to_pg: dict = {}

    model = _Model()
    assert model.p.is_leaf and model.p.requires_grad
    grad_modes = []

    def in_place_all_reduce(tensor, op=None, group=None):
        # all_reduce semantics = an in-place write to the target tensor (exactly what HCCL/NCCL does).
        grad_modes.append(torch.is_grad_enabled())
        tensor.add_(1.0)
        return None

    monkeypatch.setattr(dist, "all_reduce", in_place_all_reduce)

    # Upstream: in-place write to a requires_grad leaf under grad mode is rejected by autograd.
    with pytest.raises(RuntimeError) as excinfo:
        upstream(model, _ParallelContext())
    assert "leaf Variable that requires grad" in str(excinfo.value), str(excinfo.value)
    assert grad_modes == [True], grad_modes

    # Patched: the same in-place write is legal inside the no_grad window and changes values as expected.
    grad_modes.clear()
    utils.initial_sync(model, _ParallelContext())
    assert grad_modes == [False], f"initial_sync call window grad mode={grad_modes} (expected False)"
    assert torch.equal(model.p.detach(), torch.full((4,), 2.0, device="npu")), model.p.detach()


@pytest.mark.npu
def test_memory_buffer_device(require_npu):
    """P03: `MemoryBuffer.get` must allocate on NPU and the proxy scope must be fully restored."""
    import nanotron.parallel.utils as utils
    import torch
    from nanotron.npu.patches import _torch_proxy
    from nanotron.npu.patches import parallel as npu_parallel

    assert npu_parallel.is_applied("P03"), "P03 not applied (bootstrap not activated?)"
    upstream_get = npu_parallel.UPSTREAM_TARGETS["P03"]

    buffer = utils.MemoryBuffer()

    # The upstream version is unusable on this machine (torch.cuda.current_device() raises on CPU torch).
    with pytest.raises((AssertionError, AttributeError, RuntimeError)) as excinfo:
        upstream_get(buffer, "p1_parallel_upstream", (2, 3))
    assert "CUDA" in str(excinfo.value) or "_cuda" in str(excinfo.value), str(excinfo.value)

    tensor = buffer.get("p1_parallel_p03", (2, 3))
    assert tensor.device.type == "npu", tensor.device
    assert tuple(tensor.shape) == (2, 3), tuple(tensor.shape)
    assert tensor.dtype is torch.bfloat16, tensor.dtype
    assert tensor.requires_grad is False

    # W11 proxy: after the call returns, the module torch global and the engine state must be fully restored.
    assert utils.torch is torch, "WRAP-PROXY did not restore module.torch"
    assert _torch_proxy.get_engine().depth == 0
    assert _torch_proxy.get_engine().active_modules() == ()

    # Same name and dtype reuses the same cached allocation.
    again = buffer.get("p1_parallel_p03", (2, 3))
    assert again.data_ptr() == tensor.data_ptr()


@pytest.mark.npu
def test_ep_world_size_assert(require_npu, monkeypatch):
    """P04: EP>1 topologies must be accepted by the patched `__init__`; the upstream version rejects them."""
    import nanotron.distributed as dist
    from nanotron.npu.patches import parallel as npu_parallel
    from nanotron.parallel import ParallelContext

    assert npu_parallel.is_applied("P04"), "P04 not applied (bootstrap not activated?)"
    assert ParallelContext.__init__ is npu_parallel.npu_parallel_context_init
    upstream_init = npu_parallel.UPSTREAM_TARGETS["P04"]

    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")

    # The unit case does not create a real process group: stub out collectives and group init.
    sentinel = object()
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "new_group", lambda *args, **kwargs: sentinel)
    monkeypatch.setattr(dist, "get_backend", lambda: "hccl")
    monkeypatch.setattr(ParallelContext, "_init_parallel_groups", lambda self: None)

    # (1) Upstream: TP*PP*CP*DP=1 != WORLD_SIZE=2 -> EP>1 is rejected by the upstream assert.
    victim = ParallelContext.__new__(ParallelContext)
    with pytest.raises(AssertionError) as excinfo:
        upstream_init(victim, 1, 1, 1, context_parallel_size=1, expert_parallel_size=2)
    assert "TP*CP*DP*PP" in str(excinfo.value), str(excinfo.value)

    # (2) Patched: once EP is included in the product, the same config is accepted.
    context = ParallelContext.__new__(ParallelContext)
    ParallelContext.__init__(context, 1, 1, 1, context_parallel_size=1, expert_parallel_size=2)
    assert context.expert_parallel_size == 2
    assert context.world_size == 2
    assert context.world_pg is sentinel

    # (3) The assert was "relaxed" rather than "removed": genuinely mismatching configs are still rejected.
    wrong = ParallelContext.__new__(ParallelContext)
    with pytest.raises(AssertionError):
        ParallelContext.__init__(wrong, 1, 1, 1)  # 1*1*1*1*1 != 2


@pytest.mark.npu
def test_parallel_registry_audit(require_npu):
    """P01-P04 must be auditable in the registry: condition / applier / applied / REPL fingerprint."""
    from nanotron.npu import fingerprint, registry
    from nanotron.npu.patches import APPLIER_MODULES

    problems = registry.validate()
    assert problems == [], problems

    for patch_id in PATCH_IDS:
        spec = registry.get(patch_id)
        assert spec is not None, f"{patch_id} is not registered"
        assert spec.condition == registry.CONDITION_NPU, spec.condition
        assert spec.enabled, f"{patch_id} should be enabled"
        assert spec.target and spec.risk and spec.test and spec.work_item == "W12"
        assert APPLIER_MODULES.get(patch_id) == APPLIER_MODULE, APPLIER_MODULES.get(patch_id)
        assert registry.is_applied(patch_id), f"{patch_id} is not applied"

    # REPL entries must pin their upstream fingerprint and it must match the current source
    # (same source as selfcheck repl-fingerprint-match).
    for patch_id in ("P01", "P04"):
        spec = registry.get(patch_id)
        assert spec.kind == "REPL", spec.kind
        matched, detail = fingerprint.check_pinned(spec.upstream_fingerprint)
        assert matched, f"{patch_id} fingerprint drifted: {detail}"

    # Non-REPL entries must not carry "pseudo-REPL" semantics.
    assert registry.get("P02").kind == "WRAP"
    assert registry.get("P03").kind == "WRAP-PROXY"
