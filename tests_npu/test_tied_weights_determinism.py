"""**Fixed-seed reproducibility evidence** for tied-weights clip-grad (NPU).

This case is fixed-seed reproducible evidence; upstream `tests/test_clip_grads.py` sets no seed.

Why this file is needed
-----------------------
* Upstream `tests/test_clip_grads.py::test_clip_grads_tied_weights` **does not set a seed**: model initialization and
  input tensors come from the process's current RNG state, so it only proves "nanotron's `clip_grad_norm` matches
  `torch.nn.utils.clip_grad_norm_`", **not** "the same seed yields bitwise-identical results across two runs".
* This file adds that axis: explicit `torch.manual_seed(seed)` (fixed seed list `SEEDS`), **two rounds** in the
  same worker with bitwise comparison, plus comparison with the reference implementation under upstream tolerances.

Assertion conventions
---------------------
* **Determinism (same-seed reproducibility): bitwise `torch.equal`, no relaxation.** Run `REPEAT_ROUNDS` rounds in
  the same worker, compare `total_norm` / `weight.grad` / `bias.grad` bitwise between rounds; any differing bit
  fails. This is the **sole purpose** of this file and is never relaxed.
* **Comparison with the torch reference is split in two** (`total_norm` vs `ref_total_norm`):
  1. **Same-reduction-kernel reference** (`torch.nn.utils.clip_grad_norm_(..., foreach=False)`)
     — keeps upstream's **strict** convention `rtol=0.0, atol=0.0`. It uses **the same** per-tensor
     `torch.linalg.vector_norm` kernel as nanotron, so it must be bitwise equal.
  2. **Default reference** (`foreach=None`) — torch on NPU uses `torch._foreach_norm` (multi-tensor **fused**
     reduction kernel), whose **fp32 accumulation tree differs** from nanotron's per-tensor kernel; this is a
     **cross-implementation rounding path difference** (observed max 1 ULP). This item is asserted against
     `MAX_CROSS_IMPL_ULP` (a justified ULP bound, see below) and **explicitly records** the observed bit pattern /
     ULP / relative difference.
* **Fail truthfully**: this file adds no `xfail`, does not rewrite failures as skips, and does not relax the
  **determinism** assertion.

Why the default reference differs by 1 ULP (observed conclusion, not a determinism defect)
-----------------------------------------------------------------------------------------
`nanotron.optim.clip_grads.clip_grad_norm`'s computation chain is
`vector_norm(stack([per-tensor norms]), p).pow(p)` → `all_reduce(SUM)` → `pow_(1/p)`;
`torch.nn.utils.clip_grad_norm_`'s computation chain is
`vector_norm(stack([per-tensor norms]), p)` (no pow round trip, no all_reduce).
Step-by-step decomposition observation (`reports/p1_step5b/`, full coverage of 5 seed × 3 norm_type × 2 rank) shows:

* The difference appears **only** in the **inner per-tensor norm**: the reference uses `torch._foreach_norm`
  (fused kernel), nanotron uses `torch.linalg.vector_norm` (per-tensor kernel); their accumulation trees on
  100-element fp32 vectors differ → at most 1 ULP.
* Nanotron's extra `pow(p)` → `all_reduce(+0.0)` → `pow_(1/p)` round trip is **bitwise exact**
  (`roundtrip_ulp == 0`, 15/15 combinations) — **not** the source of the difference.
* After forcing the reference onto the same kernel (`foreach=False`), nanotron and the reference are
  **bitwise equal in all 15/15 combinations × 2 ranks**.

Runtime prerequisites
---------------------
* Requires an available NPU with the active backend set to NPU (`NANOTRON_DEVICE=npu`) — enforced by the
  `require_npu` fixture in `conftest.py`; when NPU is unavailable `pytest.skip` (environment issue, not a numeric
  result).
* tied weights need pp=2, so **2 visible NPUs** are needed; when insufficient, `pytest.skip` with a reason.
  The visible card count is provided **at runtime** by conftest's `upstream_available_gpus_on_npu` fixture
  (upstream `tests/helpers/utils.py::available_gpus()` uses `torch.cuda.*`, always 0 on NPU hosts; R1 forbids
  modifying that public file); the patch has function scope and restores automatically at case end.
* As upstream, workers are launched by `torch.multiprocessing.spawn` with 2 processes (argument wiring identical
  to upstream `helpers.utils.init_distributed(tp=1, dp=1, pp=2)`), but the entry point is changed to
  `_installing_global_wrapper`: **call `bootstrap.install()` first, then hand off to upstream `global_wrapper`**
  (the upstream order builds `ParallelContext` first → P01 not installed → `torch.cuda.set_device` blows up);
  **the seed must be set inside the worker** (each rank is a fresh interpreter);
  **the worker must call `bootstrap.install()` itself** (v4.1 V4-04: spawn does not inherit conftest's lazy
  activation, and shim / patch do not cross process boundaries).
* **HCCL socket port**: both ranks by default bind the NPU network adapter's **16666**; the second one hits
  `Communication_Error_Bind_IP_Port(EI0020)` / `hcclCommInitRootInfoConfig ... error code is 7 (resource unavailable)`.
  Therefore `_launch` calls `conftest.ensure_hccl_npu_socket_port_range()` in the **parent process** **before**
  `mp.spawn` (`spawn` inherits `os.environ`), deriving a port window `>= 64` from the pid. **This is only port
  allocation and relaxes no assertion.**

Boundary declaration
--------------------
* This file only **adds**; it does not modify `tests/test_clip_grads.py` or any `src/**` file.
* Module import time does not touch torch / torch_npu / nanotron (ensures `--collect-only` has zero side effects,
  zero errors).
"""

from __future__ import annotations

import math

import pytest

# Fixed seed list (user decision 4: fixed-seed reproducible evidence).
SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
# Same norm_type set as the upstream tied-weights case.
NORM_TYPES: tuple[float, ...] = (math.inf, 1.0, 2.0)
# Repeat rounds in the same worker: >1 is needed to prove "same-seed reproducible".
REPEAT_ROUNDS = 2

# ---------------------------------------------------------------------------
# ULP bound for cross-implementation comparison (nanotron vs **default** torch reference) — the **only**
# non-bitwise assertion in this file. **The determinism assertion (`torch.equal`) is unrelated and never relaxed.**
#
# Basis (observed; evidence under the **out-of-repo** reports root `p1_step5b/`, full coverage of
# 5 seed × 3 norm_type × 2 rank):
#   1. The difference comes **only** from kernel selection for the inner per-tensor p-norm: the default
#      reference on NPU uses `torch._foreach_norm` (multi-tensor fused reduction kernel), nanotron uses
#      `torch.linalg.vector_norm` (per-tensor kernel); their accumulation trees on 100-element fp32 vectors
#      differ. Observed inner diff = 1 ULP (2/15 combinations) / 0 ULP (13/15 combinations).
#   2. nanotron's extra `pow(p)` → `all_reduce(SUM, +0.0)` → `pow_(1/p)` round trip is **bitwise exact**
#      (`roundtrip_ulp == 0`, 15/15) → contributes no error.
#   3. After forcing the reference onto the same kernel (`foreach=False`), nanotron and the reference are
#      **bitwise equal in 15/15 × 2 ranks** (asserted strictly with `rtol=0.0, atol=0.0` in `_run_once` B-2).
#
# Bound: each "independent rounding stage" is at most 1 ULP, 3 stages total (inner cross-kernel / outer merge /
#       pow round trip + cross-rank SUM) → 3 ULP theoretical upper bound; choose 8 ULP for ~2.7x margin.
# 8 ULP at this case's magnitude ≈ 5e-7 relative error, orders of magnitude smaller than any real defect
# (wrong reduction op / missing `all_reduce` / tied gradient sync error would cause >> 1e-6 deviation).
MAX_CROSS_IMPL_ULP = 8


def _fp32_ordered_int(tensor) -> int:
    """Map a 0-dim / single-element tensor's fp32 bit pattern to a comparable ordered integer.

    Mapping rule (sign-magnitude → ordered): positive numbers use the signed integer of their IEEE-754 bit
    pattern; negative numbers use `-0x80000000 - bits`, so adjacent representable floats differ by exactly 1
    in integer space (i.e. 1 ULP).
    """
    import struct

    value = float(tensor.detach().reshape(-1)[0].item())
    ordered = struct.unpack(">i", struct.pack(">f", value))[0]
    if ordered < 0:
        ordered = -0x80000000 - ordered
    return ordered


def _ulp_distance(left, right) -> int:
    """fp32 ULP distance between two scalar tensors."""
    return abs(_fp32_ordered_int(left) - _fp32_ordered_int(right))


def _fp32_bits_hex(tensor) -> str:
    """Hexadecimal representation of the fp32 bit pattern (for explicit recording)."""
    import struct

    value = float(tensor.detach().reshape(-1)[0].item())
    return "0x%08X" % struct.unpack(">I", struct.pack(">f", value))[0]


def _enable_and_assert_determinism() -> None:
    """Enable and read back-verify the determinism switch **inside the worker process that actually computes**.

    The upstream tied-weights case relies on CANN determinism level under strict tolerances (`rtol=0.0`/`atol=0.0`);
    `configure_npu_determinism` is normally called by `trainer.py` / `run_train.py`, while a bare pytest process
    does not call it. Make that precondition explicit here: **only enable the switch and read it back; no
    assertion is relaxed**.
    """
    from nanotron.npu.determinism import assert_determinism_enabled, configure_npu_determinism
    from nanotron.npu.device import is_npu_available

    configure_npu_determinism()
    if is_npu_available():
        assert_determinism_enabled()


def _run_once(parallel_context, seed: int, norm_type: float) -> dict:
    """Run one round of tied-weights clip-grad and return tensor snapshots for comparison.

    The structure aligns with upstream `_test_clip_grads_tied_weights` (pp=2, dense0/dense1 tied across
    ranks); the only addition is the **explicit fixed seed**.
    """
    import torch
    from nanotron import distributed as dist
    from nanotron.npu.device import get_device_str
    from nanotron.optim.clip_grads import clip_grad_norm
    from nanotron.parallel.parameters import NanotronParameter
    from nanotron.parallel.tied_parameters import sync_tied_weights_gradients, tie_parameters
    from nanotron.parallel.utils import initial_sync
    from torch import nn

    # Reseed every round: same seed ⇒ same weights/inputs ⇒ results must be bitwise identical.
    torch.manual_seed(seed)

    device = get_device_str()
    pp_rank = dist.get_rank(parallel_context.pp_pg)
    if pp_rank == 0:
        model = nn.ModuleDict({"dense0": nn.Linear(10, 10, device=device)})
    else:
        model = nn.ModuleDict({"dense1": nn.Linear(10, 10, device=device)})

    tie_parameters(
        root_module=model,
        ties=[("dense0.weight", (0,)), ("dense1.weight", (1,))],
        parallel_context=parallel_context,
        reduce_op=dist.ReduceOp.SUM,
    )
    tie_parameters(
        root_module=model,
        ties=[("dense0.bias", (0,)), ("dense1.bias", (1,))],
        parallel_context=parallel_context,
        reduce_op=dist.ReduceOp.SUM,
    )

    if pp_rank == 0:
        weight = model.dense0.weight
        bias = model.dense0.bias
    else:
        weight = model.dense1.weight
        bias = model.dense1.bias

    assert isinstance(weight, NanotronParameter), type(weight)
    assert weight.is_tied, "weight should be marked as tied"
    assert isinstance(bias, NanotronParameter), type(bias)
    assert bias.is_tied, "bias should be marked as tied"

    initial_sync(model=model, parallel_context=parallel_context)

    input_ = torch.randn(13, 10, device=device)
    out = model.dense0(input_) if pp_rank == 0 else model.dense1(input_)
    out.sum().backward()

    sync_tied_weights_gradients(model, parallel_context=parallel_context, grad_accumulator=None)

    # independent copy for the reference implementation (same as upstream: clone + attach grad separately).
    ref_weight = weight.clone()
    ref_weight.grad = weight.grad.clone()
    ref_bias = bias.clone()
    ref_bias.grad = bias.grad.clone()

    # Independent copies for the **same-reduction-kernel** reference (`foreach=False` → per-tensor
    # `torch.linalg.vector_norm`, same kernel as nanotron). They must be **numerically identical** to the group
    # above and **also take gradients before clip**.
    sp_weight = weight.detach().clone()
    sp_weight.grad = weight.grad.detach().clone()
    sp_bias = bias.detach().clone()
    sp_bias.grad = bias.grad.detach().clone()

    old_grad = weight.grad.clone()
    total_norm = clip_grad_norm(
        mp_pg=parallel_context.mp_pg,
        named_parameters=model.named_parameters(),
        grad_accumulator=None,
        max_norm=1.0,
        norm_type=norm_type,
    )
    ref_total_norm = torch.nn.utils.clip_grad_norm_([ref_weight, ref_bias], max_norm=1.0, norm_type=norm_type)
    ref_samepath = torch.nn.utils.clip_grad_norm_(
        [sp_weight, sp_bias], max_norm=1.0, norm_type=norm_type, foreach=False
    )

    assert not torch.allclose(old_grad, weight.grad), "gradients should change after clip"

    # ---- B-1: cross-implementation comparison with the **default** torch reference (foreach fused kernel) -------
    # Explicitly record the observed difference + justified ULP bound (`MAX_CROSS_IMPL_ULP` justified at module top).
    cross_ulp = _ulp_distance(total_norm, ref_total_norm)
    ref_record = {
        "seed": seed,
        "norm_type": norm_type,
        "pp_rank": pp_rank,
        "nanotron_total_norm": float(total_norm.detach().reshape(-1)[0].item()),
        "torch_ref_default": float(ref_total_norm.detach().reshape(-1)[0].item()),
        "torch_ref_samepath": float(ref_samepath.detach().reshape(-1)[0].item()),
        "nanotron_bits": _fp32_bits_hex(total_norm),
        "torch_ref_default_bits": _fp32_bits_hex(ref_total_norm),
        "torch_ref_samepath_bits": _fp32_bits_hex(ref_samepath),
        "cross_impl_ulp": cross_ulp,
        "samepath_ulp": _ulp_distance(total_norm, ref_samepath),
        "max_cross_impl_ulp": MAX_CROSS_IMPL_ULP,
    }
    assert cross_ulp <= MAX_CROSS_IMPL_ULP, (
        f"seed={seed} norm_type={norm_type} rank={pp_rank}: "
        f"nanotron total_norm={total_norm!r} [{ref_record['nanotron_bits']}] vs "
        f"torch reference={ref_total_norm!r} [{ref_record['torch_ref_default_bits']}] "
        f"differs by {cross_ulp} ULP > bound {MAX_CROSS_IMPL_ULP} (cross-implementation rounding upper limit)"
    )

    # ---- B-2: comparison with the **same-reduction-kernel** torch reference — keep upstream strict convention ----
    # rtol=0.0 / atol=0.0, **no relaxation**: proves differences come only from the reference's foreach fused kernel.
    assert torch.allclose(total_norm, ref_samepath, rtol=0.0, atol=0.0), (
        f"seed={seed} norm_type={norm_type} rank={pp_rank}: "
        f"nanotron total_norm={total_norm!r} [{ref_record['nanotron_bits']}] vs "
        f"torch reference(foreach=False)={ref_samepath!r} "
        f"[{ref_record['torch_ref_samepath_bits']}] — must be bitwise equal under same reduction kernel"
    )

    return {
        "total_norm": total_norm.detach().clone(),
        "ref_total_norm": ref_total_norm.detach().clone(),
        "ref_samepath": ref_samepath.detach().clone(),
        "weight_grad": weight.grad.detach().clone(),
        "bias_grad": bias.grad.detach().clone(),
        "ref_record": ref_record,
    }


def _worker(parallel_context, seed: int, norm_type: float) -> None:
    """`mp.spawn` worker entry: run `REPEAT_ROUNDS` rounds and compare bitwise.

    **The worker must install by itself** (v4.1 V4-04): `mp.spawn` starts a fresh interpreter,
    `tests_npu/conftest.py`'s lazy activation does not cross processes, and shim / patch are not inherited.
    """
    import torch
    from nanotron.npu import bootstrap

    bootstrap.install()
    assert (
        bootstrap.is_installed()
    ), "bootstrap.install() in the mp.spawn worker did not take effect (should be a NANOTRON_DEVICE=npu process)"

    _enable_and_assert_determinism()

    rounds = [_run_once(parallel_context, seed=seed, norm_type=norm_type) for _ in range(REPEAT_ROUNDS)]
    first = rounds[0]

    # Explicitly record the observed cross-implementation values (printed every time for audit; visible with `-s`).
    record = first["ref_record"]
    print(
        "[REF-DIFF] "
        f"seed={record['seed']} norm_type={record['norm_type']} rank={record['pp_rank']} | "
        f"nanotron={record['nanotron_total_norm']!r}[{record['nanotron_bits']}] "
        f"torch_default={record['torch_ref_default']!r}[{record['torch_ref_default_bits']}] "
        f"torch_samepath={record['torch_ref_samepath']!r}[{record['torch_ref_samepath_bits']}] | "
        f"cross_impl_ulp={record['cross_impl_ulp']} (<= {record['max_cross_impl_ulp']}) "
        f"samepath_ulp={record['samepath_ulp']}",
        flush=True,
    )

    for index, other in enumerate(rounds[1:], start=2):
        assert torch.equal(first["total_norm"], other["total_norm"]), (
            f"seed={seed} norm_type={norm_type}: round 1 and round {index} total_norm mismatch "
            f"({first['total_norm']!r} vs {other['total_norm']!r}) — not reproducible under fixed seed"
        )
        assert torch.equal(
            first["weight_grad"], other["weight_grad"]
        ), f"seed={seed} norm_type={norm_type}: round 1 and round {index} weight.grad mismatch"
        assert torch.equal(
            first["bias_grad"], other["bias_grad"]
        ), f"seed={seed} norm_type={norm_type}: round 1 and round {index} bias.grad mismatch"

    parallel_context.destroy()


def _installing_global_wrapper(rank, func, tp, pp, dp, port, kwargs):
    """**Pre-install** version of upstream `helpers.utils.global_wrapper` (W22 fix).

    Why we cannot use upstream `init_distributed` directly:
    upstream `global_wrapper`'s order is `setup_dist_env(...)` → **construct `ParallelContext`** →
    call worker; and `ParallelContext.__init__` immediately calls `set_device()` (P01's target).
    The worker's `bootstrap.install()` happens **after** `ParallelContext`, when P01 is not installed yet,
    so `nanotron/parallel/context.py::set_device` is still `torch.cuda.set_device(...)`
    → on NPU hosts `AttributeError: module 'torch._C' has no attribute '_cuda_setDevice'`.

    This wrapper only prepends one `bootstrap.install()` and otherwise **reuses upstream `global_wrapper` verbatim**
    (env setup / ParallelContext construction / worker invocation semantics fully unchanged).
    """
    from nanotron.npu import bootstrap

    bootstrap.install()
    assert (
        bootstrap.is_installed()
    ), "bootstrap.install() in the spawn worker did not take effect (should be a NANOTRON_DEVICE=npu process)"

    from helpers.utils import global_wrapper

    global_wrapper(rank, func, tp, pp, dp, port, kwargs)


def _launch(seed: int, norm_type: float) -> None:
    """Parent-process side: launch pp=2 distributed workers (imports inside the function; no collection side effects).

    Argument wiring is exactly the same as upstream `helpers.utils.init_distributed(tp=1, dp=1, pp=2)`
    (`args = (func, tp, pp, dp, port, kwargs)`, `nprocs = tp * pp * dp`);
    the only difference is the spawn entry point, changed to :func:`_installing_global_wrapper` (install first, then
    build the group).

    `HCCL_NPU_SOCKET_PORT_RANGE` must be set in the **parent process** **before** `mp.spawn`
    (`spawn` starts a fresh interpreter, but `os.environ` is inherited): both ranks by default bind the NPU network
    adapter's port 16666, and the second hits `Communication_Error_Bind_IP_Port(EI0020)` /
    `hcclCommInitRootInfoConfig ... error code is 7 (resource unavailable)`.
    """
    import torch.multiprocessing as mp
    from conftest import ensure_hccl_npu_socket_port_range
    from nanotron.utils import find_free_port

    # BEFORE any init_process_group: give this multiprocess session a non-colliding HCCL port window.
    port_range = ensure_hccl_npu_socket_port_range()
    assert "-" in port_range, f"HCCL_NPU_SOCKET_PORT_RANGE should be a range, got {port_range!r}"

    tp, dp, pp = 1, 1, 2
    world_size = tp * pp * dp
    port = find_free_port()
    args = (_worker, tp, pp, dp, port, {"seed": seed, "norm_type": norm_type})
    mp.spawn(_installing_global_wrapper, args=args, nprocs=world_size)


@pytest.mark.npu
@pytest.mark.parametrize("norm_type", NORM_TYPES)
@pytest.mark.parametrize("seed", SEEDS)
def test_tied_weights_clip_grad_reproducible_fixed_seed(
    require_npu, upstream_available_gpus_on_npu, seed: int, norm_type: float
):
    """Under a fixed seed, tied-weights clip-grad must be reproducible and match the reference implementation.

    * Fixed seeds: `SEEDS` (5), with `torch.manual_seed(seed)` inside the worker.
    * **Reproducible (determinism, the sole purpose of this case)**: run `REPEAT_ROUNDS` rounds in the same worker;
      `torch.equal` compares `total_norm` / `weight.grad` / `bias.grad` **bitwise**, **no relaxation**.
    * Match the reference implementation in two parts (see B-1 / B-2 in `_run_once`):
      - B-2 **same-reduction-kernel** reference (`clip_grad_norm_(..., foreach=False)`):
        `rtol=0.0, atol=0.0` **strictly bitwise**, same convention as the upstream tied-weights case, no relaxation.
      - B-1 **default** reference (`foreach=None` → on NPU uses `torch._foreach_norm` fused kernel):
        this is a **cross-implementation rounding path difference** (not a determinism defect); assert against the
        `MAX_CROSS_IMPL_ULP` ULP bound and **explicitly record** the observed bit pattern / ULP (`[REF-DIFF]` line).
    * `upstream_available_gpus_on_npu` (conftest fixture) temporarily replaces upstream `helpers.utils.available_gpus`
      with the visible NPU card count; does not modify upstream files and restores automatically at case end.
    """
    from nanotron.npu.device import is_npu_available

    if not is_npu_available():
        pytest.skip("active backend is not NPU: run this case with NANOTRON_DEVICE=npu")

    from helpers.utils import available_gpus, rerun_if_address_is_in_use

    device_count = available_gpus()
    if device_count < 2:
        pytest.skip(f"tied weights need pp=2 (2 visible NPUs), current available_gpus()={device_count}")

    rerun_if_address_is_in_use()(_launch)(seed=seed, norm_type=norm_type)


@pytest.mark.npu
def test_available_gpus_patch_is_scoped_and_restored(require_npu):
    """conftest's `available_gpus` replacement must be an in-process patch that **restores automatically**.

    * Before replacement: the upstream implementation (`torch.cuda.*`) always returns 0 on this machine — this is
      the root cause of all tied-weights cases silently skipping (R1 forbids modifying `tests/helpers/utils.py`).
    * Inside the replacement window: returns the actual visible NPU card count (≥1).
    * After the window exits: `helpers.utils.available_gpus` **identity returns to the upstream original**.
    """
    import helpers.utils as upstream_helpers
    import torch
    from conftest import visible_npu_device_count

    original = upstream_helpers.available_gpus
    assert original is not visible_npu_device_count, "before replacement it must not already be the conftest version"
    assert original.__module__ == "helpers.utils"

    if not torch.cuda.is_available():
        assert (
            original() == 0
        ), f"when there is no CUDA on this machine upstream available_gpus() should be 0, got {original()}"

    expected = visible_npu_device_count()
    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(upstream_helpers, "available_gpus", visible_npu_device_count, raising=True)
        assert upstream_helpers.available_gpus is visible_npu_device_count
        assert (
            upstream_helpers.available_gpus() == expected
        ), f"inside the window it should return the visible NPU card count {expected}"

    assert (
        upstream_helpers.available_gpus is original
    ), "after MonkeyPatch exits the upstream implementation must be restored automatically"
    assert expected >= 1, f"this case needs at least 1 visible NPU, got {expected}"
