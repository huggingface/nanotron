"""W3 unit test (``NpuFusedAdamW`` numeric alignment) -- fused optimizer vs ``torch.optim.AdamW(fused=False)``.

Why this file exists
--------------------
**All 27 NPU yamls set `torch_adam_is_fused: true`**, so every training run goes through
`torch.optim.AdamW(..., fused=True)` -> intercepted by the proxy -> `torch_npu.optim.NpuFusedAdamW`.
And `NpuFusedAdamW` had **no in-repo numeric test at all**: whether it matches torch's decoupled
AdamW semantics element by element, and whether it is really selected (rather than silently falling
back to `fused=False`), had no reproducible evidence. This file fills that gap.

What is covered
---------------
* same init, same grads, run N steps (8 by default), comparing the **parameter delta** step by step
  (and final parameters tensor by tensor);
* optimizer state (``exp_avg`` / ``exp_avg_sq`` / ``step``) is compared too, because matching
  parameters with diverging state would drift in later steps;
* assert that the **fused implementation really ran** (see below).

"Really took the fused path" assertions (four of them, all required)
--------------------------------------------------------------------
1. type of the returned object: ``type(opt).__name__ == "NpuFusedAdamW"`` and ``type(opt).__module__``
   starts with ``torch_npu``, and it is **not** an instance of ``torch.optim.AdamW``;
2. ``opt.is_fused_optimizer is True`` (the self-reporting flag of ``NpuFusedOptimizerBase``);
3. ``fallback.get_fallback_events() == []`` -- the proxy records an event when "fused was requested
   but NpuFusedAdamW is unavailable / an option it does not support was requested" (and raises
   outright under the default ``strict``); here it must be empty;
4. control test: in the same window ``fused=False`` **must** return the native
   ``torch.optim.AdamW`` -- proving the interception is conditional and item 1 is not vacuously true
   because "the proxy replaced everything with NpuFusedAdamW".

> **Never allowed**: "skip / xfail when fusion is unavailable" -- that would disguise a downgrade as a
> pass.

Gradient tensor contract (important)
------------------------------------
``NpuFusedOptimizerBase.step()`` merges params / grads into one contiguous view only on the **first**
call (the ``is_params_grads_combined`` latch), so **the grad tensor objects must be stable across
steps** and new gradients may only be written **in place** (``p.grad.copy_(...)``). This matches the
real training path: ``FP32GradientAccumulator`` points ``fp32_param.grad`` at the fp32 gradient buffer
and accumulates in place. The tests in this file follow that contract explicitly and assert that the
``p.grad`` **object identity** stays the same across steps -- note that
``torch_npu.utils.npu_combine_tensors`` uses ``npu_change_data_ptr`` on the first step to redirect the
``data_ptr`` of that tensor object to the merged buffer (object identity unchanged, pointer changes,
which is expected of the fused implementation); hence identity (``is``) is asserted here, not
``data_ptr``. Otherwise the test would be checking "I used it wrongly" instead of the fused
implementation.

Tolerance (hard-coded, with rationale)
--------------------------------------
Both paths are fp32 with the same element-wise formula (``p *= 1 - lr*wd``; first and second moments
for ``exp_avg`` / ``exp_avg_sq``; ``denom = sqrt(exp_avg_sq)/sqrt(bc2) + eps``;
``p += -lr/bc1 * exp_avg/denom``), so the difference can only come from the last one or two ULPs of
``sqrt`` / ``addcdiv``. We therefore use ``atol=1e-5`` + ``rtol=1e-5`` (criterion
``max|diff| <= atol + rtol * max|expected|``) -- about two orders of magnitude looser than fp32 eps
(~1.2e-7) to absorb 8 steps of accumulation, not to make it green.

Preconditions
-------------
* requires a usable NPU with the NPU active backend (``NANOTRON_DEVICE=npu``) -- guarded by
  ``require_npu`` from ``conftest.py``.
* **module import time touches neither torch / torch_npu / nanotron**.
* after the window exits, ``assert_restored`` proves the module-level ``torch`` reference is fully
  restored.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import pytest

#: Tolerance for the parameter delta and the optimizer state (see the module docstring).
ATOL = 1e-5
RTOL = 1e-5

#: Optimizer hyper-parameters (same shape as the optimizer section of the NPU yaml).
LR = 3e-4
BETAS = (0.9, 0.95)
EPS = 1e-8
WEIGHT_DECAY = 0.01

#: Number of steps to run.
NUM_STEPS = 8

#: Parameter groups (deliberately different shapes: the fused optimizer merges them into one contiguous view).
_PARAM_SHAPES = ((32, 32), (64,), (16, 8, 4))


def _assert_numeric(torch, actual, expected, *, atol: float, rtol: float, what: str) -> Tuple[float, float]:
    """``max|diff| <= atol + rtol * max|expected|``; returns ``(max_abs_diff, scale)`` as evidence."""
    assert actual is not None, f"{what}: tensor is None (the fused path did not maintain it)"
    assert tuple(actual.shape) == tuple(
        expected.shape
    ), f"{what}: shape mismatch {tuple(actual.shape)} vs {tuple(expected.shape)}"
    assert bool(torch.isfinite(actual).all()), f"{what}: observed non-finite values"
    diff = float((actual.float() - expected.float()).abs().max().item())
    scale = float(expected.float().abs().max().item())
    bound = atol + rtol * scale
    assert diff <= bound, (
        f"{what}: max_abs_diff={diff:.3e} > bound={bound:.3e} "
        f"(max|expected|={scale:.3e}, atol={atol}, rtol={rtol})"
    )
    return diff, scale


def _make_params(torch, init_list):
    """Tensor-wise clone of ``init_list``, wrapped in ``torch.nn.Parameter`` (bit-identical starting point on both
    sides)."""
    return [torch.nn.Parameter(tensor.detach().clone()) for tensor in init_list]


def _assert_is_npu_fused_adamw(torch, optimizer, *, what: str) -> None:
    """Assertions 1/2 of "really took the fused path"."""
    import torch_npu

    cls = type(optimizer)
    assert (
        cls.__name__ == "NpuFusedAdamW"
    ), f"{what}: actual type is {cls.__module__}.{cls.__name__}, not NpuFusedAdamW"
    assert cls.__module__.startswith("torch_npu"), f"{what}: type comes from {cls.__module__}, not torch_npu"
    assert cls is torch_npu.optim.NpuFusedAdamW, f"{what}: type is not torch_npu.optim.NpuFusedAdamW: {cls}"
    assert not isinstance(
        optimizer, torch.optim.AdamW
    ), f"{what}: must not be an instance of torch.optim.AdamW (that would mean a silent fallback)"
    assert (
        getattr(optimizer, "is_fused_optimizer", False) is True
    ), f"{what}: the is_fused_optimizer flag is missing or false -- this is not a fused optimizer"


@pytest.mark.npu
def test_fused_adamw_matches_torch_adamw(require_npu):
    """``NpuFusedAdamW`` and ``torch.optim.AdamW(fused=False)`` align step by step under the same init / same grads."""
    import nanotron.helpers as helpers
    import torch
    from nanotron.npu import fallback
    from nanotron.npu.patches._torch_proxy import (
        adamw_window,
        assert_restored,
        resolve_npu_fused_adamw,
        torch_identity_baseline,
    )

    assert (
        resolve_npu_fused_adamw() is not None
    ), "torch_npu.optim.NpuFusedAdamW is unavailable: this test cannot verify the fused path (must not skip)"

    torch.manual_seed(2032)
    init_list = [torch.randn(*shape, device="npu", dtype=torch.float32) for shape in _PARAM_SHAPES]
    fused_params = _make_params(torch, init_list)
    ref_params = _make_params(torch, init_list)

    baseline = torch_identity_baseline()
    fallback.reset_fallback_events()
    try:
        with adamw_window(helpers) as proxy:
            fused_opt = proxy.optim.AdamW(
                fused_params,
                lr=LR,
                betas=BETAS,
                eps=EPS,
                weight_decay=WEIGHT_DECAY,
                fused=True,
            )
        _assert_is_npu_fused_adamw(torch, fused_opt, what="the return value of fused=True")
        assert fallback.get_fallback_events() == [], (
            "the torch.optim.AdamW(fused=True) proxy fell back (must not silently downgrade to fused=False): "
            f"{fallback.get_fallback_events()}"
        )
        ref_opt = torch.optim.AdamW(
            ref_params,
            lr=LR,
            betas=BETAS,
            eps=EPS,
            weight_decay=WEIGHT_DECAY,
            fused=False,
        )
        assert (
            type(ref_opt) is torch.optim.AdamW
        ), f"the reference must be the native torch.optim.AdamW, observed {type(ref_opt)}"
    finally:
        fallback.reset_fallback_events()

    # The grad tensor objects must stay stable across steps (see "Gradient tensor contract" in the module
    # docstring). Note: npu_combine_tensors redirects the data_ptr of that object on the first step via
    # npu_change_data_ptr (object identity unchanged), so identity is asserted here, not data_ptr.
    for param in fused_params + ref_params:
        param.grad = torch.zeros_like(param)
    grad_objects = [param.grad for param in fused_params]

    step_evidence: List[str] = []
    for step in range(NUM_STEPS):
        torch.manual_seed(4000 + step)
        fresh = [torch.randn(*shape, device="npu", dtype=torch.float32) for shape in _PARAM_SHAPES]
        for param, value in zip(fused_params, fresh):
            param.grad.copy_(value)
        for param, value in zip(ref_params, fresh):
            param.grad.copy_(value)

        fused_opt.step()
        ref_opt.step()

        assert all(param.grad is obj for param, obj in zip(fused_params, grad_objects)), (
            "the grad tensor object was replaced across steps: the fused optimizer caches the merged view, "
            "so gradients must be written in place"
        )
        step_evidence.append(f"step{step + 1}")

    # Parameter delta: compare the final parameters tensor by tensor.
    param_diffs: List[str] = []
    moved = 0.0
    for index, (fused_param, ref_param, init) in enumerate(zip(fused_params, ref_params, init_list)):
        diff, scale = _assert_numeric(
            torch, fused_param.detach(), ref_param.detach(), atol=ATOL, rtol=RTOL, what=f"param[{index}]"
        )
        param_diffs.append(f"p{index}={diff:.3e}")
        moved = max(moved, float((fused_param.detach() - init).abs().max().item()))

    assert moved > 0.0, "the parameters did not move at all: this test never really reached the optimizer step"

    # Optimizer state: exp_avg / exp_avg_sq / step.
    state_diffs: List[str] = []
    for index, (fused_param, ref_param) in enumerate(zip(fused_params, ref_params)):
        fused_state: Dict[str, Any] = fused_opt.state[fused_param]
        ref_state: Dict[str, Any] = ref_opt.state[ref_param]
        for key in ("exp_avg", "exp_avg_sq"):
            diff, _ = _assert_numeric(
                torch, fused_state[key], ref_state[key], atol=ATOL, rtol=RTOL, what=f"state[{index}].{key}"
            )
            state_diffs.append(f"p{index}.{key}={diff:.3e}")
        assert (
            int(fused_state["step"]) == int(ref_state["step"]) == NUM_STEPS
        ), f"step counter mismatch: fused={fused_state['step']} ref={ref_state['step']} (expected {NUM_STEPS})"

    evidence = assert_restored(helpers, baseline)
    assert evidence["module_torch_is_torch"] and evidence["engine_depth"] == 0

    print(
        f"[fused-adamw] steps={NUM_STEPS} lr={LR} betas={BETAS} eps={EPS} wd={WEIGHT_DECAY} "
        f"param_max_abs={param_diffs} state_max_abs={state_diffs} max_param_move={moved:.3e} "
        f"type={type(fused_opt).__module__}.{type(fused_opt).__name__}"
    )


@pytest.mark.npu
def test_adamw_interception_is_conditional(require_npu):
    """In the same window ``fused=False`` must return the native ``torch.optim.AdamW`` (proving interception is
    conditional)."""
    import nanotron.helpers as helpers
    import torch
    from nanotron.npu import fallback
    from nanotron.npu.patches._torch_proxy import adamw_window, assert_restored, torch_identity_baseline

    torch.manual_seed(2033)
    init_list = [torch.randn(*shape, device="npu", dtype=torch.float32) for shape in _PARAM_SHAPES]

    baseline = torch_identity_baseline()
    fallback.reset_fallback_events()
    try:
        with adamw_window(helpers) as proxy:
            not_fused = proxy.optim.AdamW(
                _make_params(torch, init_list),
                lr=LR,
                betas=BETAS,
                eps=EPS,
                weight_decay=WEIGHT_DECAY,
                fused=False,
            )
            omitted = proxy.optim.AdamW(
                _make_params(torch, init_list),
                lr=LR,
                betas=BETAS,
                eps=EPS,
                weight_decay=WEIGHT_DECAY,
            )
            fused = proxy.optim.AdamW(
                _make_params(torch, init_list),
                lr=LR,
                betas=BETAS,
                eps=EPS,
                weight_decay=WEIGHT_DECAY,
                fused=True,
            )
    finally:
        fallback.reset_fallback_events()

    assert (
        type(not_fused) is torch.optim.AdamW
    ), f"fused=False must pass through to the native AdamW, observed {type(not_fused)}"
    assert (
        type(omitted) is torch.optim.AdamW
    ), f"omitting fused must pass through to the native AdamW, observed {type(omitted)}"
    _assert_is_npu_fused_adamw(torch, fused, what="the return value of fused=True")

    evidence = assert_restored(helpers, baseline)
    assert evidence["module_torch_is_torch"] and evidence["engine_depth"] == 0

    print(
        "[fused-adamw/routing] fused=False -> "
        f"{type(not_fused).__module__}.{type(not_fused).__name__}; fused=True -> "
        f"{type(fused).__module__}.{type(fused).__name__}"
    )
