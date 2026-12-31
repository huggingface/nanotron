"""W3 unit test (fused attention numeric alignment) -- fused ``npu_fusion_attention`` vs the in-module
dense oracle.

Why this file exists
--------------------
In-repo numeric tests previously existed only for rotary / MoE ``gmm`` forward / ``clip_grad_norm``;
**the only numeric evidence for fused attention came from an ad-hoc script in a deleted venv**, yet it
sits on the hot path of every training run (`flash_attn_varlen_kvpacked_func` ->
`npu_fusion_attention_varlen_kvpacked` -> `npu_fusion_attention_varlen` ->
`torch_npu.npu_fusion_attention`). This file turns that evidence into a **reproducible in-repo**
test.

Coverage matrix (every test compares forward **and** backward)
--------------------------------------------------------------
* three entry points: ``npu_fusion_attention_varlen`` / ``npu_fusion_attention_padded`` /
  ``npu_fusion_attention_varlen_kvpacked`` (the last one is qwen.py's real hot path).
* dtype: ``bfloat16`` + ``float32``.
* modes: causal (``sparse_mode=2``) / window (``sparse_mode=4``) / neither (``sparse_mode=0``).
* head_dim: 32 / 64 / 128; MHA, GQA (nheads=8/nheads_kv=2), MQA (nheads_kv=1).
* **seq >= 2048**: one test each for 2048 and 2304 -- the 2048x2048 compressed mask heuristic in
  `attention.py` + ``sparse_mode`` 2/4 are the kernel's biggest risk (max abs error ~3.0 in bf16
  without a mask, ~8e-3 with a mask).

oracle
------
Only the ``dense_attention_varlen`` / ``dense_attention_padded`` **in the same module** (pure torch,
fp32 accumulation, never calls the fused kernel, never records a fallback). No external reference
implementation is used.

"Really took the fused path" assertions (three of them, all required)
--------------------------------------------------------------------
1. ``fused_attention_supported(q, k, v) is True`` -- the precondition holds;
2. ``fallback.get_fallback_events() == []`` -- this call recorded no fused->torch fallback (the
   assertion message names the kernel: ``torch_npu.npu_fusion_attention``);
3. a spy wraps ``attention._call_fused``: **at least one actual call and every call returns a
   non-None value**, plus check that ``sparse_mode`` equals the value derived by
   ``sparse_params(causal, window_size)``.

> **Never allowed**: "skip / xfail when fusion fails" -- the default fallback mode is ``strict``, so a
> missed fusion precondition raises ``FusedKernelFallbackError`` and makes the test **fail**; even if
> someone used ``NANOTRON_NPU_FUSED_FALLBACK=record`` to make the fallback silent, assertions 2/3 would
> still catch it (otherwise dense-vs-dense would masquerade as "aligned").

Tolerance (hard-coded, with rationale)
--------------------------------------
* ``bf16``: ``atol=2e-2``. bf16 has only 8 mantissa bits (relative eps ~7.8e-3), and the module
  docstring of `attention.py` records a **correct** fused path max abs error of **~8e-3** ("~3.0 without
  a compressed mask, ~8e-3 with a mask"). 2e-2 is about 2.5x that observed value, used to absorb the
  extra rounding from 2048/2304 long sequences and GQA/MQA combinations, **not** to make the test green.
* ``fp32``: ``atol=1e-5``. Both paths accumulate in fp32, so the difference only comes from the
  summation order of softmax / reductions.
* The relative term ``rtol`` equals ``atol``: the criterion is
  ``max|diff| <= atol + rtol * max|expected|``. In the current tests the gradient magnitude is < 1, so
  the effective bound is the absolute one; the relative term only matters for future tests whose
  magnitude is far above 1 (written here so that "gradients an order of magnitude larger than the
  output" are not falsely rejected by the absolute bound).

Preconditions
-------------
* requires a usable NPU with the NPU active backend (``NANOTRON_DEVICE=npu``) -- guarded by the
  ``require_npu`` fixture from ``conftest.py`` (which also triggers ``bootstrap.install()``).
* **module import time touches neither torch / torch_npu / nanotron**: ``--collect-only`` has zero side
  effects.
* ``reset_fallback_events()`` is called before and after every test: the ledger is module-level state,
  so tests must not pollute each other.
"""

from __future__ import annotations

import contextlib
from typing import Any, Dict, List, Sequence, Tuple

import pytest

# --------------------------------------------------------------------------- #
# Tolerance (hard-coded)
# --------------------------------------------------------------------------- #

#: Max abs error bound for bf16 (see the module docstring: ~8e-3 observed on the fused path).
BF16_ATOL = 2e-2
#: Max abs error bound for fp32.
FP32_ATOL = 1e-5

#: How dtype is spelled in the case tables -> (torch dtype name, atol, rtol).
_DTYPES: Dict[str, Tuple[str, float, float]] = {
    "bf16": ("bfloat16", BF16_ATOL, BF16_ATOL),
    "fp32": ("float32", FP32_ATOL, FP32_ATOL),
}


# --------------------------------------------------------------------------- #
# helpers (all import torch / nanotron inside the function)
# --------------------------------------------------------------------------- #


@contextlib.contextmanager
def _spy_call_fused():
    """Wrap ``attention._call_fused`` and record ``(op, sparse_mode, returned_none)`` for each call.

    The dispatcher calls the module-level global name ``_call_fused``, so patching the module attribute
    is enough to intercept it (the return semantics are untouched: the spy forwards to the real
    implementation unchanged).
    """
    from unittest import mock

    from nanotron.npu.kernels import attention as npu_attention

    calls: List[Dict[str, Any]] = []
    real = npu_attention._call_fused

    def spy(*args: Any, **kwargs: Any):
        out = real(*args, **kwargs)
        # Positional argument layout (see attention.py::_call_fused):
        # (q, k, v, input_layout, scale, dropout_p, sparse_mode, pre, next, actual_q, actual_kv, op, details)
        calls.append(
            {
                "op": args[11] if len(args) > 11 else kwargs.get("op"),
                "input_layout": args[3] if len(args) > 3 else kwargs.get("input_layout"),
                "sparse_mode": args[6] if len(args) > 6 else kwargs.get("sparse_mode"),
                "returned_none": out is None,
            }
        )
        return out

    with mock.patch.object(npu_attention, "_call_fused", spy):
        yield calls


def _assert_fused_path(calls: Sequence[Dict[str, Any]], *, expected_ops, expected_sparse_mode: int) -> None:
    """The three "really took the fused path" assertions (see the module docstring)."""
    from nanotron.npu import fallback

    assert calls, (
        "the fused kernel torch_npu.npu_fusion_attention was **never called** (_call_fused was never entered): "
        "this test did not exercise the fused path"
    )
    for call in calls:
        assert call["returned_none"] is False, (
            f"the fused kernel torch_npu.npu_fusion_attention rejected the call (_call_fused returned None), "
            f"after which the dense path runs silently: {call}"
        )
        assert (
            call["op"] in expected_ops
        ), f"dispatcher name of the fused call mismatch: {call} (expected {expected_ops})"
        assert call["sparse_mode"] == expected_sparse_mode, (
            f"sparse_mode disagrees with the sparse_params() derivation: observed {call['sparse_mode']}, "
            f"expected {expected_sparse_mode} (the 2048x2048 compressed mask rule depends on it)"
        )

    events = fallback.get_fallback_events()
    assert (
        events == []
    ), f"the fused kernel torch_npu.npu_fusion_attention fell back (no silent downgrade allowed): {events}"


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


def _forward_backward(torch, call, leaves, grad_out):
    """Run ``call`` once on clones of ``leaves`` and backpropagate; returns ``(out, grads)``."""
    cloned = [tensor.detach().clone().requires_grad_(True) for tensor in leaves]
    out = call(*cloned)
    out.backward(grad_out)
    grads = [tensor.grad for tensor in cloned]
    return out.detach(), grads


def _dtype_of(torch, name: str):
    return getattr(torch, _DTYPES[name][0])


# --------------------------------------------------------------------------- #
# 1. varlen entry point
# --------------------------------------------------------------------------- #

#: ``(id, dtype, seqlens, nheads, nheads_kv, head_dim, causal, window)``
VARLEN_CASES = (
    pytest.param("fp32", (64, 48), 4, 4, 32, True, (-1, -1), id="fp32-mha-causal-d32"),
    pytest.param("fp32", (64, 48), 4, 4, 64, False, (-1, -1), id="fp32-mha-noncausal-d64"),
    pytest.param("fp32", (96, 64), 8, 2, 64, True, (32, 0), id="fp32-gqa-causal-window-d64"),
    pytest.param("fp32", (48, 64), 4, 1, 128, False, (16, 16), id="fp32-mqa-bidir-window-d128"),
    pytest.param("bf16", (128, 96), 4, 4, 32, True, (-1, -1), id="bf16-mha-causal-d32"),
    pytest.param("bf16", (128, 96), 8, 2, 64, True, (-1, -1), id="bf16-gqa-causal-d64"),
    pytest.param("bf16", (96, 128), 4, 1, 128, False, (-1, -1), id="bf16-mqa-noncausal-d128"),
    pytest.param("bf16", (96, 64), 8, 2, 64, True, (32, 0), id="bf16-gqa-causal-window-d64"),
    pytest.param("bf16", (64, 32), 4, 4, 128, False, (16, 16), id="bf16-mha-bidir-window-d128"),
    # seq >= 2048: the biggest risk for the compressed mask + sparse_mode 2/4.
    pytest.param("bf16", (2048,), 2, 2, 64, True, (-1, -1), id="bf16-mha-causal-d64-seq2048"),
    pytest.param("fp32", (2048,), 2, 2, 32, True, (-1, -1), id="fp32-mha-causal-d32-seq2048"),
    pytest.param("bf16", (2304,), 2, 1, 32, True, (64, 0), id="bf16-mqa-causal-window-d32-seq2304"),
)


@pytest.mark.npu
@pytest.mark.parametrize(
    "dtype_name,seqlens,nheads,nheads_kv,head_dim,causal,window",
    VARLEN_CASES,
)
def test_fused_attention_varlen_matches_dense_oracle(
    require_npu, dtype_name, seqlens, nheads, nheads_kv, head_dim, causal, window
):
    """varlen: fused ``npu_fusion_attention`` vs ``dense_attention_varlen`` forward/backward alignment."""
    import torch
    from nanotron.npu import fallback
    from nanotron.npu.kernels import attention as npu_attention

    dtype = _dtype_of(torch, dtype_name)
    atol, rtol = _DTYPES[dtype_name][1], _DTYPES[dtype_name][2]

    torch.manual_seed(2026)
    total = int(sum(seqlens))
    cu_seqlens = [0]
    for length in seqlens:
        cu_seqlens.append(cu_seqlens[-1] + int(length))
    q = torch.randn(total, nheads, head_dim, device="npu", dtype=dtype)
    k = torch.randn(total, nheads_kv, head_dim, device="npu", dtype=dtype)
    v = torch.randn(total, nheads_kv, head_dim, device="npu", dtype=dtype)
    grad_out = torch.randn(total, nheads, head_dim, device="npu", dtype=dtype)

    assert npu_attention.fused_attention_supported(q, k, v) is True, (
        "this test's shape/dtype must satisfy the fusion precondition, "
        "otherwise torch_npu.npu_fusion_attention is not reached"
    )

    fallback.reset_fallback_events()
    try:
        with _spy_call_fused() as calls:
            fused_out, fused_grads = _forward_backward(
                torch,
                lambda a, b, c: npu_attention.npu_fusion_attention_varlen(
                    a,
                    b,
                    c,
                    cu_seqlens,
                    cu_seqlens,
                    causal=causal,
                    window_size=window,
                ),
                [q, k, v],
                grad_out,
            )

        ref_out, ref_grads = _forward_backward(
            torch,
            lambda a, b, c: npu_attention.dense_attention_varlen(
                a,
                b,
                c,
                cu_seqlens,
                cu_seqlens,
                causal=causal,
                window_size=window,
            ),
            [q, k, v],
            grad_out,
        )

        expected_sparse = npu_attention.sparse_params(causal, window)[0]
        _assert_fused_path(
            calls,
            expected_ops=("npu_fusion_attention_varlen",),
            expected_sparse_mode=expected_sparse,
        )
    finally:
        fallback.reset_fallback_events()

    out_diff, out_scale = _assert_numeric(torch, fused_out, ref_out, atol=atol, rtol=rtol, what="varlen forward")
    grad_diffs = []
    for name, actual, expected in zip(("dq", "dk", "dv"), fused_grads, ref_grads):
        diff, _ = _assert_numeric(torch, actual, expected, atol=atol, rtol=rtol, what=f"varlen {name}")
        grad_diffs.append(f"{name}={diff:.3e}")

    print(
        f"[fused-attention/varlen] dtype={dtype_name} seqlens={seqlens} heads={nheads}/{nheads_kv} "
        f"head_dim={head_dim} causal={causal} window={window} sparse_mode={expected_sparse} "
        f"calls={len(calls)} fwd_max_abs={out_diff:.3e} (|ref|max={out_scale:.3e}) grads={grad_diffs}"
    )


# --------------------------------------------------------------------------- #
# 2. padded entry point
# --------------------------------------------------------------------------- #

#: ``(id, dtype, batch, seqlen, nheads, nheads_kv, head_dim, causal, window)``
PADDED_CASES = (
    pytest.param("bf16", 1, 128, 4, 4, 64, True, (-1, -1), id="bf16-mha-causal-d64-s128"),
    pytest.param("fp32", 2, 64, 4, 2, 32, False, (-1, -1), id="fp32-gqa-noncausal-d32-b2"),
    pytest.param("bf16", 1, 96, 4, 1, 128, True, (32, 0), id="bf16-mqa-causal-window-d128"),
    pytest.param("bf16", 1, 2048, 2, 2, 64, True, (-1, -1), id="bf16-mha-causal-d64-s2048"),
)


@pytest.mark.npu
@pytest.mark.parametrize(
    "dtype_name,batch,seqlen,nheads,nheads_kv,head_dim,causal,window",
    PADDED_CASES,
)
def test_fused_attention_padded_matches_dense_oracle(
    require_npu, dtype_name, batch, seqlen, nheads, nheads_kv, head_dim, causal, window
):
    """padded (BSND): fused vs ``dense_attention_padded`` forward/backward alignment."""
    import torch
    from nanotron.npu import fallback
    from nanotron.npu.kernels import attention as npu_attention

    dtype = _dtype_of(torch, dtype_name)
    atol, rtol = _DTYPES[dtype_name][1], _DTYPES[dtype_name][2]

    torch.manual_seed(2027)
    q = torch.randn(batch, seqlen, nheads, head_dim, device="npu", dtype=dtype)
    k = torch.randn(batch, seqlen, nheads_kv, head_dim, device="npu", dtype=dtype)
    v = torch.randn(batch, seqlen, nheads_kv, head_dim, device="npu", dtype=dtype)
    grad_out = torch.randn(batch, seqlen, nheads, head_dim, device="npu", dtype=dtype)

    assert npu_attention.fused_attention_supported(q, k, v) is True, (
        "this test's shape/dtype must satisfy the fusion precondition, "
        "otherwise torch_npu.npu_fusion_attention is not reached"
    )

    fallback.reset_fallback_events()
    try:
        with _spy_call_fused() as calls:
            fused_out, fused_grads = _forward_backward(
                torch,
                lambda a, b, c: npu_attention.npu_fusion_attention_padded(a, b, c, causal=causal, window_size=window),
                [q, k, v],
                grad_out,
            )

        ref_out, ref_grads = _forward_backward(
            torch,
            lambda a, b, c: npu_attention.dense_attention_padded(a, b, c, causal=causal, window_size=window),
            [q, k, v],
            grad_out,
        )

        expected_sparse = npu_attention.sparse_params(causal, window)[0]
        _assert_fused_path(
            calls,
            expected_ops=("npu_fusion_attention_padded",),
            expected_sparse_mode=expected_sparse,
        )
    finally:
        fallback.reset_fallback_events()

    out_diff, out_scale = _assert_numeric(torch, fused_out, ref_out, atol=atol, rtol=rtol, what="padded forward")
    grad_diffs = []
    for name, actual, expected in zip(("dq", "dk", "dv"), fused_grads, ref_grads):
        diff, _ = _assert_numeric(torch, actual, expected, atol=atol, rtol=rtol, what=f"padded {name}")
        grad_diffs.append(f"{name}={diff:.3e}")

    print(
        f"[fused-attention/padded] dtype={dtype_name} batch={batch} seqlen={seqlen} "
        f"heads={nheads}/{nheads_kv} head_dim={head_dim} causal={causal} window={window} "
        f"sparse_mode={expected_sparse} calls={len(calls)} fwd_max_abs={out_diff:.3e} "
        f"(|ref|max={out_scale:.3e}) grads={grad_diffs}"
    )


# --------------------------------------------------------------------------- #
# 3. varlen kv-packed entry point (qwen.py's real hot path)
# --------------------------------------------------------------------------- #

#: ``(id, dtype, seqlens, nheads, nheads_kv, head_dim, causal, window)``
KVPACKED_CASES = (
    pytest.param("bf16", (128, 96), 8, 2, 64, True, (-1, -1), id="bf16-gqa-causal-d64"),
    pytest.param("fp32", (64, 48), 4, 4, 32, False, (-1, -1), id="fp32-mha-noncausal-d32"),
    pytest.param("bf16", (96, 64), 4, 1, 128, True, (32, 0), id="bf16-mqa-causal-window-d128"),
    pytest.param("bf16", (2048,), 2, 2, 64, True, (-1, -1), id="bf16-mha-causal-d64-seq2048"),
)


@pytest.mark.npu
@pytest.mark.parametrize(
    "dtype_name,seqlens,nheads,nheads_kv,head_dim,causal,window",
    KVPACKED_CASES,
)
def test_fused_attention_varlen_kvpacked_matches_dense_oracle(
    require_npu, dtype_name, seqlens, nheads, nheads_kv, head_dim, causal, window
):
    """kv-packed: fused entry point vs dense oracle forward/backward alignment (gradients compared on ``kv``)."""
    import torch
    from nanotron.npu import fallback
    from nanotron.npu.kernels import attention as npu_attention

    dtype = _dtype_of(torch, dtype_name)
    atol, rtol = _DTYPES[dtype_name][1], _DTYPES[dtype_name][2]

    torch.manual_seed(2028)
    total = int(sum(seqlens))
    cu_seqlens = [0]
    for length in seqlens:
        cu_seqlens.append(cu_seqlens[-1] + int(length))
    q = torch.randn(total, nheads, head_dim, device="npu", dtype=dtype)
    kv = torch.randn(total, 2, nheads_kv, head_dim, device="npu", dtype=dtype)
    grad_out = torch.randn(total, nheads, head_dim, device="npu", dtype=dtype)

    assert npu_attention.fused_attention_supported(q, kv[:, 0], kv[:, 1]) is True, (
        "this test's shape/dtype must satisfy the fusion precondition, "
        "otherwise torch_npu.npu_fusion_attention is not reached"
    )

    fallback.reset_fallback_events()
    try:
        with _spy_call_fused() as calls:
            fused_out, (fused_dq, fused_dkv) = _forward_backward(
                torch,
                lambda a, packed: npu_attention.npu_fusion_attention_varlen_kvpacked(
                    a,
                    packed,
                    cu_seqlens,
                    cu_seqlens,
                    causal=causal,
                    window_size=window,
                ),
                [q, kv],
                grad_out,
            )

        def dense(a, packed):
            return npu_attention.dense_attention_varlen(
                a,
                packed[:, 0],
                packed[:, 1],
                cu_seqlens,
                cu_seqlens,
                causal=causal,
                window_size=window,
            )

        ref_out, (ref_dq, ref_dkv) = _forward_backward(torch, dense, [q, kv], grad_out)

        expected_sparse = npu_attention.sparse_params(causal, window)[0]
        # The kv-packed entry forwards to the varlen dispatcher internally, hence the op name is varlen.
        _assert_fused_path(
            calls,
            expected_ops=("npu_fusion_attention_varlen",),
            expected_sparse_mode=expected_sparse,
        )
    finally:
        fallback.reset_fallback_events()

    out_diff, out_scale = _assert_numeric(torch, fused_out, ref_out, atol=atol, rtol=rtol, what="kvpacked forward")
    dq_diff, _ = _assert_numeric(torch, fused_dq, ref_dq, atol=atol, rtol=rtol, what="kvpacked dq")
    dkv_diff, _ = _assert_numeric(torch, fused_dkv, ref_dkv, atol=atol, rtol=rtol, what="kvpacked dkv")

    print(
        f"[fused-attention/kvpacked] dtype={dtype_name} seqlens={seqlens} heads={nheads}/{nheads_kv} "
        f"head_dim={head_dim} causal={causal} window={window} sparse_mode={expected_sparse} "
        f"calls={len(calls)} fwd_max_abs={out_diff:.3e} (|ref|max={out_scale:.3e}) "
        f"dq={dq_diff:.3e} dkv={dkv_diff:.3e}"
    )


# --------------------------------------------------------------------------- #
# 4. Structural tests: sparse-parameter derivation + the spy is not vacuously true
# --------------------------------------------------------------------------- #


@pytest.mark.npu
def test_sparse_params_cover_the_three_modes(require_npu):
    """The three modes of ``sparse_params`` must match this file's case tables (prevents vacuous spy assertions)."""
    from nanotron.npu.kernels import attention as npu_attention

    assert npu_attention.sparse_params(True, (-1, -1))[0] == 2, "causal -> sparse_mode 2 (leftUpCausal)"
    assert npu_attention.sparse_params(False, (-1, -1))[0] == 0, "no causal, no window -> sparse_mode 0"
    assert npu_attention.sparse_params(True, (32, 0))[0] == 4, "window -> sparse_mode 4 (band)"
    assert npu_attention.sparse_params(False, (16, 16))[0] == 4, "bidirectional window -> sparse_mode 4 (band)"

    # The compressed mask size is 2048: the seq >= 2048 tests depend on it.
    import torch

    mask = npu_attention.compressed_causal_mask(torch.device("npu:0"))
    assert tuple(mask.shape) == (2048, 2048), f"compressed mask size drifted: {tuple(mask.shape)}"
    assert mask.dtype == torch.bool
