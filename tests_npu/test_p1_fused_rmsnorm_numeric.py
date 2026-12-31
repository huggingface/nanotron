"""W3 unit test (fused RMSNorm numeric alignment) -- fused ``npu_add_rms_norm`` / ``npu_rms_norm`` vs
``layer_norm_fn_ref``.

Why this file exists
--------------------
`_fused_rms_norm: true` is the default in **every** NPU yaml, and the backward of fused RMSNorm is
**hand-written** in `kernels/layer_norm.py::_NpuRmsNormFn` (torch_npu 2.14 does not register a
derivative for `npu_add_rms_norm`: "derivative for npu::npu_add_rms_norm is not implemented"). That
hand-written backward had **no in-repo numeric test at all** -- this file fills the gap: both forward
and backward are aligned against the pure-torch reference ``layer_norm_fn_ref`` in the same module.

Coverage matrix
---------------
* dtype: ``bfloat16`` + ``float32``.
* residual: **with / without** (the training hot path is "without", `TritonRMSNorm(hidden_states)`).
* ``residual_in_fp32``: True / False (including the "no residual but residual_in_fp32=True" combination,
  which upcasts the input to fp32 before entering the fused kernel).
* ``prenorm=True`` has a dedicated test: compares both ``out`` and ``residual_out`` (flash-attn
  contract).
* backward: ``dx`` / ``dweight`` / ``dresidual`` (when residual is present) are all compared.

oracle
------
Only the ``layer_norm_fn_ref`` **in the same module** (pure torch, never calls the fused kernel, never
records a fallback).

"Really took the fused path" assertions (three of them, all required)
--------------------------------------------------------------------
1. ``fused_rms_norm_supported(x, gamma, addend, bias) is True`` -- the precondition holds;
2. ``fallback.get_fallback_events() == []`` -- no fused->torch fallback was recorded (the assertion
   message names the kernel);
3. a spy wraps ``torch_npu.npu_rms_norm`` / ``torch_npu.npu_add_rms_norm`` /
   ``torch_npu.npu_rms_norm_backward``: **both the forward and the backward kernel must really be
   called** (calling only the forward kernel means the backward took another path).

> **Never allowed**: "skip / xfail when fusion fails" -- the default fallback mode is ``strict``, so a
> missed precondition raises ``FusedKernelFallbackError`` and fails the test; even if someone used
> ``NANOTRON_NPU_FUSED_FALLBACK=record`` to make the fallback silent, assertions 2/3 would still catch
> it.

Tolerance (hard-coded, with rationale)
--------------------------------------
* ``bf16``: ``atol=2e-2`` + ``rtol=2e-2``. bf16 relative eps is ~7.8e-3; the fused kernel and the
  reference both accumulate in fp32, so the difference comes from bf16 storage rounding. ``dweight`` has
  magnitude O(rows) (128 rows here -> magnitude ~10), so a relative term is required or the absolute
  bound would falsely reject it; the criterion is ``max|diff| <= atol + rtol * max|expected|``.
* ``fp32``: ``atol=1e-5`` + ``rtol=1e-5``. Both paths are fp32, so the difference only comes from the
  reduction order.

Preconditions
-------------
* requires a usable NPU with the NPU active backend (``NANOTRON_DEVICE=npu``) -- guarded by
  ``require_npu`` from ``conftest.py``.
* **module import time touches neither torch / torch_npu / nanotron**.
* ``reset_fallback_events()`` is called before and after every test.
"""

from __future__ import annotations

import contextlib
from typing import Any, Dict, List, Sequence, Tuple

import pytest

#: (atol, rtol) for bf16 / fp32; criterion = ``max|diff| <= atol + rtol * max|expected|``.
BF16_TOL = (2e-2, 2e-2)
FP32_TOL = (1e-5, 1e-5)

_DTYPES: Dict[str, Tuple[str, Tuple[float, float]]] = {
    "bf16": ("bfloat16", BF16_TOL),
    "fp32": ("float32", FP32_TOL),
}

#: Names of the fused kernels wrapped by the spy (forward / backward).
_FWD_KERNELS = ("npu_rms_norm", "npu_add_rms_norm")
_BWD_KERNELS = ("npu_rms_norm_backward",)


@contextlib.contextmanager
def _spy_torch_npu_kernels():
    """Wrap the fused RMSNorm kernels on ``torch_npu`` and record call counts.

    ``_NpuRmsNormFn`` does ``import torch_npu`` inside the function and then calls by attribute name, so
    patching the module attribute is enough to intercept; the spy forwards to the real implementation
    unchanged and alters no return value.
    """
    from unittest import mock

    import torch_npu

    counts: Dict[str, int] = {}
    targets = [name for name in _FWD_KERNELS + _BWD_KERNELS if hasattr(torch_npu, name)]
    assert len(targets) == len(_FWD_KERNELS) + len(
        _BWD_KERNELS
    ), f"torch_npu is missing one of the fused RMSNorm kernels: observed available {targets}"

    with contextlib.ExitStack() as stack:
        for name in targets:
            real = getattr(torch_npu, name)

            def make(real_fn, kernel_name):
                def spy(*args: Any, **kwargs: Any):
                    counts[kernel_name] = counts.get(kernel_name, 0) + 1
                    return real_fn(*args, **kwargs)

                return spy

            stack.enter_context(mock.patch.object(torch_npu, name, make(real, name)))
        yield counts


def _assert_fused_path(counts: Dict[str, int], *, with_residual: bool, backward: bool) -> None:
    """The three "really took the fused path" assertions (see the module docstring)."""
    from nanotron.npu import fallback

    expected_fwd = "npu_add_rms_norm" if with_residual else "npu_rms_norm"
    assert (
        counts.get(expected_fwd, 0) >= 1
    ), f"the fused forward kernel torch_npu.{expected_fwd} was **never called**: observed call counts {counts}"
    other_fwd = [name for name in _FWD_KERNELS if name != expected_fwd and counts.get(name)]
    assert not other_fwd, f"an unexpected forward kernel was called: {other_fwd} (counts {counts})"
    if backward:
        assert counts.get("npu_rms_norm_backward", 0) >= 1, (
            f"the fused kernel of the hand-written backward torch_npu.npu_rms_norm_backward was **never called**: "
            f"observed call counts {counts}"
        )

    events = fallback.get_fallback_events()
    assert events == [], f"fused RMSNorm fell back (no silent downgrade to the torch path allowed): {events}"


def _assert_numeric(torch, actual, expected, *, atol: float, rtol: float, what: str) -> Tuple[float, float]:
    """``max|diff| <= atol + rtol * max|expected|``; returns ``(max_abs_diff, scale)`` as evidence."""
    assert actual is not None, f"{what}: gradient is None (that path did not return a gradient)"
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


def _run(torch, fn, leaves: Sequence[Any], grad_outs: Sequence[Any]):
    """Run ``fn`` on clones of ``leaves`` and backpropagate ``(output * grad_out).sum()``.

    ``fn`` returns a single tensor or a tuple; for a tuple each element is weighted by its entry in
    ``grad_outs`` (both prenorm outputs need a gradient).
    """
    cloned = [tensor.detach().clone().requires_grad_(True) for tensor in leaves]
    result = fn(*cloned)
    if isinstance(result, tuple):
        assert len(result) == len(
            grad_outs
        ), f"output count {len(result)} does not match grad_out count {len(grad_outs)}"
        loss = sum((out.float() * grad.float()).sum() for out, grad in zip(result, grad_outs))
        outputs = [out.detach() for out in result]
    else:
        loss = (result.float() * grad_outs[0].float()).sum()
        outputs = [result.detach()]
    loss.backward()
    return outputs, [tensor.grad for tensor in cloned]


# --------------------------------------------------------------------------- #
# 1. prenorm=False (the training hot-path shape)
# --------------------------------------------------------------------------- #

#: ``(id, dtype, with_residual, residual_in_fp32)``
CASES = (
    pytest.param("bf16", False, False, id="bf16-no-residual"),
    pytest.param("bf16", True, False, id="bf16-residual"),
    pytest.param("bf16", True, True, id="bf16-residual-in-fp32"),
    pytest.param("bf16", False, True, id="bf16-no-residual-in-fp32"),
    pytest.param("fp32", False, False, id="fp32-no-residual"),
    pytest.param("fp32", True, False, id="fp32-residual"),
    pytest.param("fp32", True, True, id="fp32-residual-in-fp32"),
    pytest.param("fp32", False, True, id="fp32-no-residual-in-fp32"),
)

_BATCH, _SEQ, _HIDDEN = 2, 64, 128
_EPS = 1e-5


@pytest.mark.npu
@pytest.mark.parametrize("dtype_name,with_residual,residual_in_fp32", CASES)
def test_fused_rms_norm_matches_reference(require_npu, dtype_name, with_residual, residual_in_fp32):
    """Fused RMSNorm aligns with ``layer_norm_fn_ref`` forward/backward (prenorm=False)."""
    import torch
    from nanotron.npu import fallback
    from nanotron.npu.kernels import layer_norm as npu_layer_norm

    dtype = getattr(torch, _DTYPES[dtype_name][0])
    atol, rtol = _DTYPES[dtype_name][1]

    torch.manual_seed(2026)
    x = torch.randn(_BATCH, _SEQ, _HIDDEN, device="npu", dtype=dtype)
    weight = torch.randn(_HIDDEN, device="npu", dtype=dtype)
    residual = torch.randn(_BATCH, _SEQ, _HIDDEN, device="npu", dtype=dtype) if with_residual else None
    grad_out = torch.randn(_BATCH, _SEQ, _HIDDEN, device="npu", dtype=dtype)

    # Precondition check identical to `_npu_layer_norm_fn` (gamma is the weight after upcasting to the compute dtype).
    compute_dtype = torch.float32 if residual_in_fp32 else dtype
    gamma = weight.to(compute_dtype)
    addend = None if residual is None else residual.to(compute_dtype)
    assert npu_layer_norm.fused_rms_norm_supported(x.to(compute_dtype), gamma, addend, None) is True, (
        "this test's shape/dtype must satisfy the fusion precondition, "
        "otherwise npu_add_rms_norm / npu_rms_norm is not reached"
    )

    leaves = [x, weight] + ([residual] if with_residual else [])

    def fused(a, w, r=None):
        return npu_layer_norm.layer_norm_fn(
            a,
            w,
            None,
            residual=r,
            eps=_EPS,
            prenorm=False,
            residual_in_fp32=residual_in_fp32,
            is_rms_norm=True,
        )

    def reference(a, w, r=None):
        return npu_layer_norm.layer_norm_fn_ref(
            a,
            w,
            None,
            residual=r,
            eps=_EPS,
            prenorm=False,
            residual_in_fp32=residual_in_fp32,
            is_rms_norm=True,
        )

    fallback.reset_fallback_events()
    try:
        with _spy_torch_npu_kernels() as counts:
            fused_out, fused_grads = _run(torch, fused, leaves, [grad_out])
        _assert_fused_path(counts, with_residual=with_residual, backward=True)

        ref_out, ref_grads = _run(torch, reference, leaves, [grad_out])
    finally:
        fallback.reset_fallback_events()

    out_diff, out_scale = _assert_numeric(
        torch, fused_out[0], ref_out[0], atol=atol, rtol=rtol, what="rmsnorm forward"
    )
    names = ["dx", "dweight"] + (["dresidual"] if with_residual else [])
    grad_diffs: List[str] = []
    for name, actual, expected in zip(names, fused_grads, ref_grads):
        diff, _ = _assert_numeric(torch, actual, expected, atol=atol, rtol=rtol, what=f"rmsnorm {name}")
        grad_diffs.append(f"{name}={diff:.3e}")

    print(
        f"[fused-rmsnorm] dtype={dtype_name} residual={with_residual} residual_in_fp32={residual_in_fp32} "
        f"kernels={counts} fwd_max_abs={out_diff:.3e} (|ref|max={out_scale:.3e}) grads={grad_diffs}"
    )


# --------------------------------------------------------------------------- #
# 2. prenorm=True (the two outputs of the flash-attn contract)
# --------------------------------------------------------------------------- #


@pytest.mark.npu
@pytest.mark.parametrize("dtype_name", ("bf16", "fp32"))
def test_fused_rms_norm_prenorm_matches_reference(require_npu, dtype_name):
    """``prenorm=True``: both ``out`` and ``residual_out``, plus their gradients, must align."""
    import torch
    from nanotron.npu import fallback
    from nanotron.npu.kernels import layer_norm as npu_layer_norm

    dtype = getattr(torch, _DTYPES[dtype_name][0])
    atol, rtol = _DTYPES[dtype_name][1]

    torch.manual_seed(2027)
    x = torch.randn(_BATCH, _SEQ, _HIDDEN, device="npu", dtype=dtype)
    weight = torch.randn(_HIDDEN, device="npu", dtype=dtype)
    residual = torch.randn(_BATCH, _SEQ, _HIDDEN, device="npu", dtype=dtype)
    grad_out = torch.randn(_BATCH, _SEQ, _HIDDEN, device="npu", dtype=dtype)
    grad_res = torch.randn(_BATCH, _SEQ, _HIDDEN, device="npu", dtype=dtype)

    leaves = [x, weight, residual]

    def fused(a, w, r):
        return npu_layer_norm.layer_norm_fn(
            a, w, None, residual=r, eps=_EPS, prenorm=True, residual_in_fp32=False, is_rms_norm=True
        )

    def reference(a, w, r):
        return npu_layer_norm.layer_norm_fn_ref(
            a, w, None, residual=r, eps=_EPS, prenorm=True, residual_in_fp32=False, is_rms_norm=True
        )

    fallback.reset_fallback_events()
    try:
        with _spy_torch_npu_kernels() as counts:
            fused_outs, fused_grads = _run(torch, fused, leaves, [grad_out, grad_res])
        _assert_fused_path(counts, with_residual=True, backward=True)

        ref_outs, ref_grads = _run(torch, reference, leaves, [grad_out, grad_res])
    finally:
        fallback.reset_fallback_events()

    assert len(fused_outs) == 2 and len(ref_outs) == 2, "prenorm=True must return (out, residual_out)"
    out_diff, out_scale = _assert_numeric(torch, fused_outs[0], ref_outs[0], atol=atol, rtol=rtol, what="prenorm out")
    res_diff, res_scale = _assert_numeric(
        torch, fused_outs[1], ref_outs[1], atol=atol, rtol=rtol, what="prenorm residual_out"
    )

    grad_diffs: List[str] = []
    for name, actual, expected in zip(("dx", "dweight", "dresidual"), fused_grads, ref_grads):
        diff, _ = _assert_numeric(torch, actual, expected, atol=atol, rtol=rtol, what=f"prenorm {name}")
        grad_diffs.append(f"{name}={diff:.3e}")

    print(
        f"[fused-rmsnorm/prenorm] dtype={dtype_name} kernels={counts} "
        f"out_max_abs={out_diff:.3e} (|ref|max={out_scale:.3e}) "
        f"residual_out_max_abs={res_diff:.3e} (|ref|max={res_scale:.3e}) grads={grad_diffs}"
    )
