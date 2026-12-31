"""W17 unit cases -- P25 / P26 / **P26b** / P28 in ``nanotron.optim``.

Covered registry entries (``condition = NANOTRON_DEVICE==npu``)
----------------------------------------------------------
=========================================  ==========  =========================================
case                                       registry id assertion points
=========================================  ==========  =========================================
``test_clip_grad_norm_matches_torch``      P25         ``clip_grad_norm`` matches
                                                       ``torch.nn.utils.clip_grad_norm_``
                                                       bit-for-bit with **rtol=0 / atol=0**
                                                       (total_norm and the scaled gradients)
``test_clip_grad_norm_empty_grads_npu``    P25         the empty-gradient branch (:60/:72
                                                       ``torch.zeros([], device=torch.device("cuda"))``)
                                                       lands on NPU
``test_fp32_gradient_accumulator_init``    P26         ``FP32GradientAccumulator.__init__``
                                                       constructs successfully on NPU (fp32 flat
                                                       buffer on npu)
``test_build_grad_buffers_npu``            **P26b**    ``build_grad_buffers`` (:174 inside :159)
                                                       does not crash on NPU, is still a
                                                       staticmethod, and shares storage
``test_merge_dp_shard_proxy``              P28         wrapper installed + re-export rebound +
                                                       rewritten inside the window / fully
                                                       restored on exit
``test_optim_registry_audit``              P25..P28    entries registered / condition / applier /
                                                       applied
=========================================  ==========  =========================================

Prerequisites
-------------
* An available NPU with the active backend set to NPU (``NANOTRON_DEVICE=npu``).
* ``clip_grad_norm`` needs ``dist.get_rank()`` and ``dist.all_reduce`` internally, so this file uses
  a **single-rank HCCL process group** (module-scoped fixture, destroyed at teardown, does not
  pollute other cases).
* **No torch / torch_npu / nanotron imports at module import time**.
"""

from __future__ import annotations

import os
import socket

import pytest

PATCH_IDS = ("P25", "P26", "P26b", "P28")
APPLIER_MODULE = "nanotron.npu.patches.optim"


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
def npu_mp_pg():
    """Single-rank HCCL process group (``clip_grad_norm`` needs rank and all_reduce)."""
    if not _npu_available():
        pytest.skip("NPU unavailable (torch_npu cannot be imported or torch.npu.is_available() is False)")

    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(_free_port()))

    from nanotron.npu import bootstrap

    bootstrap.install()  # sanctioned activation (same entry point as conftest.require_npu, idempotent)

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


def _make_named_parameters(values):
    from nanotron.parallel.parameters import NanotronParameter

    named = []
    for index, value in enumerate(values):
        param = NanotronParameter(value.clone(), requires_grad=True)
        param.grad = value.clone()
        named.append((f"p{index}", param))
    return named


@pytest.mark.npu
def test_clip_grad_norm_matches_torch(npu_mp_pg):
    """P25: ``clip_grad_norm`` matches ``torch.nn.utils.clip_grad_norm_`` bit-for-bit (rtol=0, atol=0)."""
    import torch
    from nanotron.optim.clip_grads import clip_grad_norm

    # A 3-4-5 right triangle: the norm is exactly representable in fp32, avoiding mixing
    # "implementation differences" with "rounding differences".
    values = [torch.tensor([3.0, 4.0], device="npu"), torch.tensor([0.0], device="npu")]
    named = _make_named_parameters(values)

    total_norm = clip_grad_norm(
        mp_pg=npu_mp_pg, named_parameters=named, max_norm=1.0, grad_accumulator=None, norm_type=2.0
    )
    nanotron_grads = [param.grad.clone() for _, param in named]

    reference_params = []
    for value in values:
        param = torch.nn.Parameter(torch.zeros_like(value))
        param.grad = value.clone()
        reference_params.append(param)
    torch_total = torch.nn.utils.clip_grad_norm_(reference_params, max_norm=1.0, norm_type=2.0)

    assert total_norm.device.type == "npu", f"total_norm.device={total_norm.device}"
    # rtol=0 / atol=0: bit-for-bit equality.
    torch.testing.assert_close(total_norm, torch_total, rtol=0, atol=0)
    assert torch.equal(total_norm, torch_total)
    for index, (left, right) in enumerate(zip(nanotron_grads, reference_params)):
        torch.testing.assert_close(left, right.grad, rtol=0, atol=0)
        assert torch.equal(left, right.grad), f"grad[{index}] is not bit-for-bit equal"

    # Clipping really happened (proving this is not a vacuous "neither side changed" pass).
    assert total_norm.item() == 5.0, f"total_norm={total_norm.item()}"
    assert nanotron_grads[0].abs().sum().item() < 5.0


@pytest.mark.npu
def test_clip_grad_norm_empty_grads_npu(npu_mp_pg):
    """P25: the empty-gradient branch goes through ``torch.zeros([], device=torch.device("cuda"))`` at :60/:72."""
    import torch
    from nanotron.optim.clip_grads import clip_grad_norm

    total_norm = clip_grad_norm(
        mp_pg=npu_mp_pg, named_parameters=[], max_norm=1.0, grad_accumulator=None, norm_type=2.0
    )
    assert (
        total_norm.device.type == "npu"
    ), f"total_norm of the empty-gradient branch must land on NPU, measured {total_norm.device}"
    assert total_norm.dtype == torch.float32
    assert float(total_norm.item()) == 0.0


@pytest.mark.npu
def test_fp32_gradient_accumulator_init(require_npu):
    """P26: ``FP32GradientAccumulator.__init__`` (:95 ``device="cuda"``) constructs successfully on NPU."""
    import torch
    from nanotron.npu.patches import optim as npu_optim
    from nanotron.optim.gradient_accumulator import FP32GradientAccumulator
    from nanotron.parallel.parameters import NanotronParameter

    assert npu_optim.is_applied("P26"), "P26 not applied"
    assert getattr(FP32GradientAccumulator.__init__, "__nanotron_npu_patch__", None) == "P26"

    named = [
        ("w0", NanotronParameter(torch.randn(4, 4, dtype=torch.bfloat16, device="npu"), requires_grad=True)),
        ("w1", NanotronParameter(torch.randn(8, dtype=torch.bfloat16, device="npu"), requires_grad=True)),
    ]
    accumulator = FP32GradientAccumulator(named_parameters=list(named))

    assert accumulator._contiguous_fp32_grad_buffer.device.type == "npu"
    assert accumulator._contiguous_fp32_grad_buffer.dtype == torch.float32
    assert accumulator._contiguous_fp32_grad_buffer.numel() == 16 + 8
    for name, elt in accumulator.parameters.items():
        assert elt["fp32"].device.type == "npu", f"{name} fp32 parameter is not on NPU"
        assert elt["fp32"].dtype == torch.float32
    for name in ("w0", "w1"):
        buffer = accumulator.get_grad_buffer(name)
        assert buffer.device.type == "npu" and buffer.dtype == torch.float32


@pytest.mark.npu
def test_build_grad_buffers_npu(require_npu):
    """**P26b**: ``build_grad_buffers`` (:174 inside :159) does not crash on NPU and is still a staticmethod."""
    import inspect

    import torch
    from nanotron.npu.patches import optim as npu_optim
    from nanotron.optim.gradient_accumulator import FP32GradientAccumulator
    from nanotron.parallel.parameters import NanotronParameter

    assert npu_optim.is_applied("P26b"), "P26b not applied"
    wrapper = FP32GradientAccumulator.build_grad_buffers
    assert getattr(wrapper, "__nanotron_npu_patch__", None) == "P26b"
    # staticmethod semantics must be preserved: otherwise self would be taken as the first argument.
    assert isinstance(
        inspect.getattr_static(FP32GradientAccumulator, "build_grad_buffers"), staticmethod
    ), "P26b must be installed back as a staticmethod"

    named = [
        ("w0", NanotronParameter(torch.randn(4, 4, dtype=torch.bfloat16, device="npu"), requires_grad=True)),
        ("w1", NanotronParameter(torch.randn(8, dtype=torch.bfloat16, device="npu"), requires_grad=True)),
    ]
    buffers, contiguous = FP32GradientAccumulator.build_grad_buffers(named_parameters=named)

    assert contiguous.device.type == "npu" and contiguous.dtype == torch.float32
    assert contiguous.numel() == 24
    assert sorted(buffers) == ["w0", "w1"]
    for name, elt in buffers.items():
        grad_buffer = elt["fp32_grad"]
        assert grad_buffer.device.type == "npu", f"{name} fp32 gradient buffer is not on NPU"
        assert grad_buffer.dtype == torch.float32
    # Slices share one storage (upstream semantics: they must be on the same device to share).
    assert buffers["w0"]["fp32_grad"].data_ptr() == contiguous.data_ptr()

    # Calling through the class must also work (staticmethod not broken).
    buffers2, _ = FP32GradientAccumulator.build_grad_buffers(named_parameters=list(named))
    assert sorted(buffers2) == ["w0", "w1"]


@pytest.mark.npu
def test_merge_dp_shard_proxy(require_npu):
    """P28: wrapper installed + ``nanotron.serialize.optimizer`` re-export rebound + window fully restored."""

    import nanotron.optim.zero as zero
    import nanotron.serialize.optimizer as serialize_optimizer
    from nanotron.npu.patches import optim as npu_optim
    from nanotron.npu.patches._torch_proxy import assert_restored, get_engine, torch_identity_baseline

    assert npu_optim.is_applied("P28"), "P28 not applied"
    wrapper = zero.merge_dp_shard_in_zero1_optimizer
    assert getattr(wrapper, "__nanotron_npu_patch__", None) == "P28"
    upstream = npu_optim.UPSTREAM_TARGETS["P28"]
    assert wrapper.__nanotron_npu_wrapped__ is upstream
    assert upstream.__module__ == "nanotron.optim.zero"
    assert (
        serialize_optimizer.merge_dp_shard_in_zero1_optimizer is wrapper
    ), "nanotron.serialize.optimizer captured the upstream object at import time, must be rebound"

    baseline = torch_identity_baseline()
    with get_engine().scope(zero) as proxy:
        # Expression form at zero.py:453.
        probe = proxy.zeros(3, device="cuda")
        assert probe.device.type == "npu", f"probe.device={probe.device}"
    evidence = assert_restored(zero, baseline)
    assert evidence["module_torch_is_torch"] and evidence["engine_depth"] == 0


@pytest.mark.npu
def test_optim_registry_audit(require_npu):
    """P25 / P26 / P26b / P28 registered / condition / applier / applied."""
    from nanotron.npu import registry
    from nanotron.npu.patches import APPLIER_MODULES, applier_module_name

    for patch_id in PATCH_IDS:
        spec = registry.get(patch_id)
        assert spec is not None, f"{patch_id} is not registered"
        assert spec.condition == registry.CONDITION_NPU
        assert spec.kind == "WRAP-PROXY", f"{patch_id} kind={spec.kind}"
        assert spec.enabled is True
        assert applier_module_name(patch_id) == APPLIER_MODULE
        assert APPLIER_MODULES[patch_id] == APPLIER_MODULE
        assert registry.is_applied(patch_id), f"{patch_id} is not applied"

    # P26b must be an independent target, not an extension of P26.
    assert registry.get("P26b").target.endswith("build_grad_buffers")
    assert registry.get("P26").target.endswith("__init__")

    assert registry.validate() == []
