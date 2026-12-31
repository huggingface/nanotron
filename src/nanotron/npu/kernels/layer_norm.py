"""LayerNorm / RMSNorm for Ascend NPU -- ``flash_attn.ops.triton.layer_norm`` (W08, R04).

Location / wiring
-----------------
This module is the NPU implementation of ``layer_norm_fn``, exposed to shared code by
the ``sys.modules`` shadow shim **S8** of W10 (``flash_attn.ops.triton.layer_norm``).
``src/nanotron/nn/layer_norm.py`` stays byte-identical to base: ``TritonLayerNorm`` and
``TritonRMSNorm`` call ``layer_norm_fn(input, self.weight, self.bias, residual=...,
eps=..., dropout_p=..., prenorm=..., residual_in_fp32=..., is_rms_norm=...,
return_dropout_mask=...)`` -- all by keyword, so the signature below is the contract.

Two norm flavours, one entry point
----------------------------------
* ``is_rms_norm=True``  -> fused ``torch_npu.npu_add_rms_norm`` (Add + RMSNorm) with an
  explicit autograd wrapper (:class:`_NpuRmsNormFn`) whose backward calls
  ``torch_npu.npu_rms_norm_backward``.  torch_npu 2.14 registers **no** derivative for
  ``npu_add_rms_norm`` ("derivative for npu::npu_add_rms_norm is not implemented"), so
  the wrapper is what makes the training path work.
* ``is_rms_norm=False`` -> ``torch.nn.functional.layer_norm`` (bias supported).  This is
  a native NPU op, **not** a fused-kernel fallback, so it is not reported to
  :mod:`nanotron.npu.fallback` -- StarCoder2 uses it on purpose.

Semantics mirrored from ``flash_attn.ops.triton.layer_norm.layer_norm_fn``
-------------------------------------------------------------------------
* ``residual`` is added to ``x`` **before** the norm; ``prenorm=True`` additionally
  returns that sum (``residual_out``).
* ``residual_in_fp32=True`` -> the sum and the norm are computed in fp32 and
  ``residual_out`` is fp32.
* ``out`` is returned in the **input dtype** of ``x``.
* ``dropout_p > 0`` scales the normalised output by a keep-mask and
  ``return_dropout_mask=True`` returns that mask.  nanotron never passes ``dropout_p`` to
  this entry point (both norm classes default it to ``0.0``); the mask is applied to the
  normalised tensor, which is the behaviour of the previous NPU implementation.
* Return value: ``out`` / ``(out, residual_out)`` / ``(out, dropout_mask)`` /
  ``(out, residual_out, dropout_mask)`` depending on ``prenorm`` / ``return_dropout_mask``.

Fallback observability
----------------------
Whenever an NPU tensor cannot take the fused RMSNorm path (unsupported dtype, a bias on
an RMSNorm, a non-NPU weight, ...) the call is reported to :mod:`nanotron.npu.fallback`
(W04) and continues on the torch path, which stays the correctness path.
**The default mode is ``strict``**: :func:`~nanotron.npu.fallback.record_fallback` records
the event and then raises
:class:`~nanotron.npu.fallback.FusedKernelFallbackError`, so an unsupported shape **aborts by
default**.  ``NANOTRON_NPU_FUSED_FALLBACK=record`` is the documented escape hatch for a host
or call shape that is known to need the torch path.  This site does **not** pass an explicit
``escalate=`` decision, so it always escalates.
:func:`layer_norm_fn_ref` is the pure-torch reference: it never touches a fused kernel
and never records a fallback, so it is the oracle the fused path is validated against.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple, Union

import torch
import torch.nn.functional as F

from nanotron.npu.device import is_npu_available, is_npu_tensor
from nanotron.npu.fallback import record_fallback

__all__ = [
    "layer_norm_fn",
    "layer_norm_fn_ref",
    "rms_norm_ref",
    "fused_rms_norm_supported",
]

_FUSED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_MIN_DIMS = 2
_MAX_DIMS = 8


def _unsupported(what: str) -> NotImplementedError:
    return NotImplementedError(f"nanotron.npu.kernels.layer_norm does not implement {what}.")


class _NpuRmsNormFn(torch.autograd.Function):
    """Autograd wrapper around ``npu_add_rms_norm`` / ``npu_rms_norm``.

    Forward returns ``(y, residual_out)`` where ``y = rms_norm(x + addend) * gamma`` and
    ``residual_out = x + addend`` (``x`` itself when no addend was given) -- the flash-attn
    ``prenorm=True`` contract.  Backward delegates to ``npu_rms_norm_backward`` and adds
    the incoming residual gradient to ``d(x + addend)``:

    * ``d(x + addend)`` is the same tensor for both inputs;
    * ``dgamma`` is returned by the kernel in fp32 and cast back to ``gamma.dtype``.
    """

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        addend: Optional[torch.Tensor],
        gamma: torch.Tensor,
        eps: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        import torch_npu  # local import: this class only runs on the NPU branch

        # Keep undefined output gradients as ``None`` so a ``prenorm=False`` call (which
        # drops ``residual_out``) does not push a materialized zero tensor into ``dx``.
        ctx.set_materialize_grads(False)
        if addend is None:
            y, rstd = torch_npu.npu_rms_norm(x, gamma, epsilon=eps)
            residual_out = x
        else:
            y, rstd, residual_out = torch_npu.npu_add_rms_norm(x, addend, gamma, eps)
        ctx.has_addend = addend is not None
        ctx.save_for_backward(residual_out, gamma, rstd)
        return y, residual_out

    @staticmethod
    def backward(ctx: Any, dy: Optional[torch.Tensor], dres: Optional[torch.Tensor]):
        import torch_npu  # local import: this class only runs on the NPU branch

        residual_out, gamma, rstd = ctx.saved_tensors
        dx: Optional[torch.Tensor] = None
        dgamma: Optional[torch.Tensor] = None
        if dy is not None:
            dx, dgamma = torch_npu.npu_rms_norm_backward(dy.contiguous(), residual_out.contiguous(), gamma, rstd)
            dgamma = dgamma.to(gamma.dtype)
        if dres is not None:
            dx = dres if dx is None else dx + dres
        d_addend = dx if ctx.has_addend else None
        if not ctx.needs_input_grad[0]:
            dx = None
        if not ctx.needs_input_grad[1]:
            d_addend = None
        if not ctx.needs_input_grad[2]:
            dgamma = None
        return dx, d_addend, dgamma, None


def fused_rms_norm_supported(
    x: torch.Tensor,
    gamma: torch.Tensor,
    addend: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
) -> bool:
    """True when the fused ``npu_add_rms_norm`` / ``npu_rms_norm`` path may be used."""
    if bias is not None:
        return False
    if not is_npu_available() or not is_npu_tensor(x) or not is_npu_tensor(gamma):
        return False
    if x.dtype not in _FUSED_DTYPES or gamma.dtype != x.dtype:
        return False
    if not (_MIN_DIMS <= x.dim() <= _MAX_DIMS):
        return False
    if gamma.dim() != 1 or gamma.shape[0] != x.shape[-1]:
        return False
    if addend is not None:
        if not is_npu_tensor(addend) or addend.dtype != x.dtype or addend.shape != x.shape:
            return False
    return True


def rms_norm_ref(x: torch.Tensor, gamma: torch.Tensor, eps: float) -> torch.Tensor:
    """Pure-torch RMSNorm (``y = x / rms(x) * gamma``), accumulated in fp32."""
    xf = x.float()
    variance = xf.pow(2).mean(-1, keepdim=True)
    xf = xf * torch.rsqrt(variance + eps)
    return (gamma.float() * xf).to(x.dtype)


def _prepare(
    x: torch.Tensor,
    weight: torch.Tensor,
    residual: Optional[torch.Tensor],
    residual_in_fp32: bool,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.dtype, torch.dtype]:
    """Align dtypes: returns ``(x, addend, compute_dtype, out_dtype)``."""
    out_dtype = x.dtype
    if x.dtype != weight.dtype:
        x = x.to(weight.dtype)
    compute_dtype = torch.float32 if residual_in_fp32 else x.dtype
    if x.dtype != compute_dtype:
        x = x.to(compute_dtype)
    addend = residual
    if addend is not None and addend.dtype != compute_dtype:
        addend = addend.to(compute_dtype)
    return x, addend, compute_dtype, out_dtype


def _finish(
    y: torch.Tensor,
    residual_out: torch.Tensor,
    out_dtype: torch.dtype,
    dropout_p: float,
    prenorm: bool,
    return_dropout_mask: bool,
) -> Union[torch.Tensor, Tuple[torch.Tensor, ...]]:
    """Cast, apply dropout and build the flash-attn shaped return value."""
    y = y.to(out_dtype)
    dropout_mask: Optional[torch.Tensor] = None
    if dropout_p > 0.0:
        keep_prob = 1.0 - dropout_p
        dropout_mask = torch.rand_like(y) >= dropout_p
        y = y * dropout_mask.to(y.dtype) / keep_prob
    if return_dropout_mask:
        return (y, residual_out, dropout_mask) if prenorm else (y, dropout_mask)
    return (y, residual_out) if prenorm else y


def _torch_layer_norm_fn(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    residual: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
    dropout_p: float = 0.0,
    prenorm: bool = False,
    residual_in_fp32: bool = False,
    is_rms_norm: bool = False,
    return_dropout_mask: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, ...]]:
    """Pure-torch implementation (autograd-native; never calls a fused kernel)."""
    x, addend, compute_dtype, out_dtype = _prepare(x, weight, residual, residual_in_fp32)
    residual_out = x if addend is None else x + addend
    if is_rms_norm:
        y = rms_norm_ref(residual_out, weight.to(compute_dtype), eps)
    else:
        norm_bias = None if bias is None else bias.to(compute_dtype)
        y = F.layer_norm(residual_out, weight.shape, weight.to(compute_dtype), norm_bias, eps)
    if residual_in_fp32 and residual_out.dtype != torch.float32:
        residual_out = residual_out.float()
    return _finish(y, residual_out, out_dtype, dropout_p, prenorm, return_dropout_mask)


def _npu_layer_norm_fn(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    residual: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
    dropout_p: float = 0.0,
    prenorm: bool = False,
    residual_in_fp32: bool = False,
    is_rms_norm: bool = False,
    return_dropout_mask: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, ...]]:
    """NPU implementation: fused RMSNorm when possible, torch path otherwise."""
    x, addend, compute_dtype, out_dtype = _prepare(x, weight, residual, residual_in_fp32)

    if is_rms_norm:
        gamma = weight.to(compute_dtype)
        if fused_rms_norm_supported(x, gamma, addend, bias):
            y, residual_out = _NpuRmsNormFn.apply(x, addend, gamma, eps)
            return _finish(y, residual_out, out_dtype, dropout_p, prenorm, return_dropout_mask)
        record_fallback(
            "layer_norm_fn",
            "fused precondition not met",
            dtype=str(x.dtype),
            device=str(x.device),
            weight_dtype=str(weight.dtype),
            addend=None if addend is None else str(addend.dtype),
            bias=bias is not None,
            ndim=int(x.dim()),
        )
        residual_out = x if addend is None else x + addend
        y = rms_norm_ref(residual_out, gamma, eps)
    else:
        residual_out = x if addend is None else x + addend
        norm_bias = None if bias is None else bias.to(compute_dtype)
        y = F.layer_norm(residual_out, weight.shape, weight.to(compute_dtype), norm_bias, eps)

    if residual_in_fp32 and residual_out.dtype != torch.float32:
        residual_out = residual_out.float()
    return _finish(y, residual_out, out_dtype, dropout_p, prenorm, return_dropout_mask)


def layer_norm_fn_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    residual: Optional[torch.Tensor] = None,
    x1: Optional[torch.Tensor] = None,
    weight1: Optional[torch.Tensor] = None,
    bias1: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
    dropout_p: float = 0.0,
    rowscale: bool = False,
    prenorm: bool = False,
    residual_in_fp32: bool = False,
    is_rms_norm: bool = False,
    return_dropout_mask: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, ...]]:
    """Pure-torch reference of ``layer_norm_fn`` (never records a fallback).

    This is the oracle the fused path is validated against; it shares the argument
    validation of :func:`layer_norm_fn` so a test can call both with the same arguments.
    """
    _reject_unsupported_variants(x1, weight1, bias1, rowscale, is_rms_norm, bias)
    return _torch_layer_norm_fn(
        x,
        weight,
        bias,
        residual=residual,
        eps=eps,
        dropout_p=dropout_p,
        prenorm=prenorm,
        residual_in_fp32=residual_in_fp32,
        is_rms_norm=is_rms_norm,
        return_dropout_mask=return_dropout_mask,
    )


def _reject_unsupported_variants(
    x1: Optional[torch.Tensor],
    weight1: Optional[torch.Tensor],
    bias1: Optional[torch.Tensor],
    rowscale: bool,
    is_rms_norm: bool,
    bias: Optional[torch.Tensor],
) -> None:
    if x1 is not None or weight1 is not None or bias1 is not None or rowscale:
        raise _unsupported("the gated (x1 / weight1 / bias1) and rowscale variants")
    if is_rms_norm and bias is not None:
        raise _unsupported("a bias on an RMSNorm (flash-attn requires bias=None for is_rms_norm=True)")


def layer_norm_fn(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    residual: Optional[torch.Tensor] = None,
    x1: Optional[torch.Tensor] = None,
    weight1: Optional[torch.Tensor] = None,
    bias1: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
    dropout_p: float = 0.0,
    rowscale: bool = False,
    prenorm: bool = False,
    residual_in_fp32: bool = False,
    is_rms_norm: bool = False,
    return_dropout_mask: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, ...]]:
    """flash-attn ``layer_norm_fn`` equivalent (NPU branch).

    Dispatches **per tensor**: an NPU tensor goes to :func:`_npu_layer_norm_fn` (fused
    RMSNorm when its preconditions hold), any other tensor to the torch implementation,
    so a CPU tensor can never enter an NPU kernel on a mixed host.

    Args:
        x: ``(..., hidden_size)``.
        weight / bias: ``(hidden_size,)``; ``bias`` must be ``None`` when
            ``is_rms_norm=True``.
        residual: optional ``(..., hidden_size)`` added to ``x`` before the norm.
        x1 / weight1 / bias1 / rowscale: gated / rowscale variants -- not implemented.
        eps: norm epsilon.
        dropout_p: dropout probability applied to the normalised output.
        prenorm: also return the pre-norm residual.
        residual_in_fp32: compute the residual add (and the norm) in fp32.
        is_rms_norm: RMSNorm instead of LayerNorm.
        return_dropout_mask: also return the dropout keep-mask.

    Returns:
        ``out``; ``(out, residual_out)`` when ``prenorm``; ``(out, dropout_mask)`` when
        ``return_dropout_mask``; ``(out, residual_out, dropout_mask)`` when both.
    """
    _reject_unsupported_variants(x1, weight1, bias1, rowscale, is_rms_norm, bias)
    if is_npu_tensor(x):
        return _npu_layer_norm_fn(
            x,
            weight,
            bias,
            residual=residual,
            eps=eps,
            dropout_p=dropout_p,
            prenorm=prenorm,
            residual_in_fp32=residual_in_fp32,
            is_rms_norm=is_rms_norm,
            return_dropout_mask=return_dropout_mask,
        )
    return _torch_layer_norm_fn(
        x,
        weight,
        bias,
        residual=residual,
        eps=eps,
        dropout_p=dropout_p,
        prenorm=prenorm,
        residual_in_fp32=residual_in_fp32,
        is_rms_norm=is_rms_norm,
        return_dropout_mask=return_dropout_mask,
    )
