"""W3 unit cases (MoE ``gmm`` backward numeric alignment).

Compares fused ``npu_grouped_matmul`` against ``gmm_ref`` / per-expert matmul.

Why this file exists
--------------------
`test_p1_moe.py::test_gmm_matches_per_expert_matmul` only covers **forward**, while the backward of
`kernels/moe_grouped.py::_NpuGroupedMatmul` is **hand-written** (torch_npu 2.14 does not register a
derivative for ``npu_grouped_matmul``: forward runs but produces no gradients). That hand-written
backward previously had **no in-repo numeric test case at all**, yet both ``ops.gmm`` calls in
`nn/moe.py::GroupedMLP` sit on the training hot path. This file fills the gap:

* both forward **and** backward (``da`` / ``db``) are compared;
* ``bfloat16`` + ``float32``;
* ``trans_b=False`` / ``True``;
* includes **empty expert groups** (a 0 in counts) -- the hand-written backward keeps
  ``grad_weight[expert]`` at 0 for empty groups, which is the easiest thing to get wrong;
* one extra case first validates the **oracle itself** (``gmm_ref`` == autograd of the per-expert
  ``torch.matmul``), avoiding "validating others with an unvalidated reference".

oracle
------
``moe_grouped.gmm_ref`` (same module, pure torch, native autograd, never calls the fused kernel,
never records a fallback) + an independent hand-written per-expert matmul reference in this file.

"really took the fused path" assertions (three-fold, none may be skipped)
-------------------------------------------------------------------------
1. ``grouped_matmul_supported(a, b, num_experts) is True`` -- the precondition holds;
2. ``fallback.get_fallback_events() == []`` -- no fused->torch fallback was recorded;
3. a spy wraps ``moe_grouped._npu_grouped_gemm_forward``: one forward + backward must call it
   **at least 2 times** (once for forward + once for ``grad_x`` in backward); fewer than 2 means
   backward did not go through the fused kernel.

> **Never allowed**: "skip / xfail if fusion fails". Both ``record_fallback`` calls in `gmm` omit an
> explicit ``escalate=``, so under the default ``strict`` mode a fallback **raises**
> ``FusedKernelFallbackError`` directly; even if someone silences it with
> ``NANOTRON_NPU_FUSED_FALLBACK=record``, assertions 2/3 still catch it.

Tolerances (hard-coded, with rationale)
---------------------------------------
* ``fp32``: ``atol=1e-5`` + ``rtol=1e-5`` -- both paths accumulate in fp32, differences come only
  from grouped reduction order.
* ``bf16``: ``atol=2e-2`` + ``rtol=2e-2`` -- bf16 relative eps is ~7.8e-3, and ``db`` has magnitude
  O(num_rows * |x| * |dy|), so a relative term is required; criterion is
  ``max|Δ| ≤ atol + rtol * max|expected|``.

Prerequisites
-------------
* An available NPU with the active backend set to NPU (``NANOTRON_DEVICE=npu``) -- guarded by the
  ``require_npu`` fixture in ``conftest.py``.
* **No torch / torch_npu / nanotron imports at module import time**.
* ``reset_fallback_events()`` runs before and after every case.
"""

from __future__ import annotations

import contextlib
from typing import Any, Dict, List, Sequence, Tuple

import pytest

#: (atol, rtol) for bf16 / fp32, criterion = ``max|Δ| ≤ atol + rtol * max|expected|``.
BF16_TOL = (2e-2, 2e-2)
FP32_TOL = (1e-5, 1e-5)

_DTYPES: Dict[str, Tuple[str, Tuple[float, float]]] = {
    "bf16": ("bfloat16", BF16_TOL),
    "fp32": ("float32", FP32_TOL),
}


@contextlib.contextmanager
def _spy_grouped_gemm_forward():
    """Wrap ``moe_grouped._npu_grouped_gemm_forward`` and record the call count."""
    from unittest import mock

    from nanotron.npu.kernels import moe_grouped

    counts = {"calls": 0}
    real = moe_grouped._npu_grouped_gemm_forward

    def spy(*args: Any, **kwargs: Any):
        counts["calls"] += 1
        return real(*args, **kwargs)

    with mock.patch.object(moe_grouped, "_npu_grouped_gemm_forward", spy):
        yield counts


def _assert_numeric(torch, actual, expected, *, atol: float, rtol: float, what: str) -> Tuple[float, float]:
    """``max|Δ| ≤ atol + rtol * max|expected|``; returns ``(max_abs_diff, scale)`` as evidence."""
    assert actual is not None, f"{what}: gradient is None (this path did not pass the gradient back)"
    assert tuple(actual.shape) == tuple(
        expected.shape
    ), f"{what}: shape mismatch {tuple(actual.shape)} vs {tuple(expected.shape)}"
    assert bool(torch.isfinite(actual).all()), f"{what}: measured non-finite values"
    diff = float((actual.float() - expected.float()).abs().max().item())
    scale = float(expected.float().abs().max().item())
    bound = atol + rtol * scale
    assert diff <= bound, (
        f"{what}: max_abs_diff={diff:.3e} > bound={bound:.3e} "
        f"(max|expected|={scale:.3e}, atol={atol}, rtol={rtol})"
    )
    return diff, scale


def _run(torch, fn, leaves: Sequence[Any], grad_out):
    """Run ``fn`` on clones of ``leaves`` and backpropagate; returns ``(out, grads)``."""
    cloned = [tensor.detach().clone().requires_grad_(True) for tensor in leaves]
    out = fn(*cloned)
    out.backward(grad_out)
    return out.detach(), [tensor.grad for tensor in cloned]


def _per_expert_reference(torch, a, b, counts: Sequence[int], trans_b: bool):
    """Independent hand-written per-expert matmul reference (does not go through ``gmm_ref``)."""
    b_eff = b.transpose(1, 2) if trans_b else b
    chunks: List[Any] = []
    start = 0
    for expert, count in enumerate(counts):
        if count:
            chunks.append(torch.matmul(a[start : start + count], b_eff[expert]))
        start += count
    if not chunks:
        return a.new_zeros((0, b_eff.shape[-1]))
    return torch.cat(chunks, dim=0)


# --------------------------------------------------------------------------- #
# 1. oracle self-check: gmm_ref == per-expert matmul
# --------------------------------------------------------------------------- #


@pytest.mark.npu
@pytest.mark.parametrize("dtype_name,trans_b", (("fp32", False), ("bf16", True)))
def test_gmm_ref_equals_per_expert_matmul(require_npu, dtype_name, trans_b):
    """``gmm_ref`` itself must equal the per-expert ``torch.matmul`` (backward included), else it is no oracle."""
    import torch
    from nanotron.npu.kernels import moe_grouped

    dtype = getattr(torch, _DTYPES[dtype_name][0])
    atol, rtol = _DTYPES[dtype_name][1]
    counts = [3, 0, 5, 2]
    num_experts, k, n = len(counts), 16, 8
    total = sum(counts)

    torch.manual_seed(2030)
    a = torch.randn(total, k, device="npu", dtype=dtype)
    b = (
        torch.randn(num_experts, n, k, device="npu", dtype=dtype)
        if trans_b
        else torch.randn(num_experts, k, n, device="npu", dtype=dtype)
    )
    grad_out = torch.randn(total, n, device="npu", dtype=dtype)

    ref_out, ref_grads = _run(torch, lambda x, w: moe_grouped.gmm_ref(x, w, counts, trans_b=trans_b), [a, b], grad_out)
    manual_out, manual_grads = _run(
        torch, lambda x, w: _per_expert_reference(torch, x, w, counts, trans_b), [a, b], grad_out
    )

    out_diff, out_scale = _assert_numeric(torch, ref_out, manual_out, atol=atol, rtol=rtol, what="gmm_ref forward")
    grad_diffs: List[str] = []
    for name, actual, expected in zip(("da", "db"), ref_grads, manual_grads):
        diff, _ = _assert_numeric(torch, actual, expected, atol=atol, rtol=rtol, what=f"gmm_ref {name}")
        grad_diffs.append(f"{name}={diff:.3e}")

    print(
        f"[moe-gmm/oracle] dtype={dtype_name} trans_b={trans_b} counts={counts} "
        f"fwd_max_abs={out_diff:.3e} (|ref|max={out_scale:.3e}) grads={grad_diffs}"
    )


# --------------------------------------------------------------------------- #
# 2. fused gmm vs gmm_ref (forward + backward)
# --------------------------------------------------------------------------- #

#: ``(id, dtype, counts, k, n, trans_b)``
CASES = (
    pytest.param("fp32", (3, 0, 5, 2), 16, 8, False, id="fp32-empty-group"),
    pytest.param("bf16", (3, 0, 5, 2), 16, 8, False, id="bf16-empty-group"),
    pytest.param("fp32", (4, 4, 4, 4), 64, 32, False, id="fp32-even-groups"),
    pytest.param("bf16", (4, 4, 4, 4), 64, 32, False, id="bf16-even-groups"),
    pytest.param("fp32", (4, 4, 4, 4), 64, 32, True, id="fp32-trans-b"),
    pytest.param("bf16", (4, 4, 4, 4), 64, 32, True, id="bf16-trans-b"),
    pytest.param("fp32", (0, 0, 7, 0), 32, 16, False, id="fp32-single-expert"),
    pytest.param("bf16", (0, 0, 7, 0), 32, 16, False, id="bf16-single-expert"),
)


@pytest.mark.npu
@pytest.mark.parametrize("dtype_name,counts,k,n,trans_b", CASES)
def test_fused_gmm_backward_matches_reference(require_npu, dtype_name, counts, k, n, trans_b):
    """Fused ``gmm`` (``npu_grouped_matmul`` + hand-written backward) aligns with ``gmm_ref`` forward/backward."""
    import torch
    from nanotron.npu import fallback
    from nanotron.npu.kernels import moe_grouped

    dtype = getattr(torch, _DTYPES[dtype_name][0])
    atol, rtol = _DTYPES[dtype_name][1]
    counts = list(counts)
    num_experts = len(counts)
    total = sum(counts)

    torch.manual_seed(2031)
    a = torch.randn(total, k, device="npu", dtype=dtype)
    b = (
        torch.randn(num_experts, n, k, device="npu", dtype=dtype)
        if trans_b
        else torch.randn(num_experts, k, n, device="npu", dtype=dtype)
    )
    grad_out = torch.randn(total, n, device="npu", dtype=dtype)

    b_eff = b.transpose(1, 2) if trans_b else b
    assert moe_grouped.grouped_matmul_supported(a, b_eff, num_experts) is True, (
        "the shape/dtype of this case must satisfy the fusion precondition, "
        "otherwise torch_npu.npu_grouped_matmul is not exercised"
    )

    fallback.reset_fallback_events()
    try:
        with _spy_grouped_gemm_forward() as spy:
            fused_out, fused_grads = _run(
                torch, lambda x, w: moe_grouped.gmm(x, w, counts, trans_b=trans_b), [a, b], grad_out
            )

        # Once for forward + once for computing grad_x in backward.
        assert spy["calls"] >= 2, (
            "fused kernel torch_npu.npu_grouped_matmul called < 2 times: "
            f"measured {spy['calls']} -- the hand-written backward did not go through the fused kernel "
            "(grad_x should call it once more)"
        )
        events = fallback.get_fallback_events()
        assert events == [], f"fused gmm fell back (must not silently degrade to per-expert matmul): {events}"

        ref_out, ref_grads = _run(
            torch, lambda x, w: moe_grouped.gmm_ref(x, w, counts, trans_b=trans_b), [a, b], grad_out
        )
    finally:
        fallback.reset_fallback_events()

    out_diff, out_scale = _assert_numeric(torch, fused_out, ref_out, atol=atol, rtol=rtol, what="gmm forward")
    grad_diffs: List[str] = []
    for name, actual, expected in zip(("da", "db"), fused_grads, ref_grads):
        diff, _ = _assert_numeric(torch, actual, expected, atol=atol, rtol=rtol, what=f"gmm {name}")
        grad_diffs.append(f"{name}={diff:.3e}")

    # db for an empty expert group must be exactly 0 (the hand-written backward starts from
    # zeros_like; the autograd reference is also 0).
    for expert, count in enumerate(counts):
        if count == 0:
            assert float(fused_grads[1][expert].float().abs().max().item()) == 0.0, (
                f"db for empty expert group {expert} must be 0, measured "
                f"{fused_grads[1][expert].float().abs().max().item()}"
            )

    print(
        f"[moe-gmm] dtype={dtype_name} counts={counts} k={k} n={n} trans_b={trans_b} "
        f"fused_calls={spy['calls']} fwd_max_abs={out_diff:.3e} (|ref|max={out_scale:.3e}) grads={grad_diffs}"
    )
