"""Attention for Ascend NPU -- flash-attn training symbols (W07, R01).

Location / wiring
-----------------
This module is the NPU implementation behind the ``flash_attn`` symbols that shared
code imports.  It is exposed by the ``sys.modules`` shadow shims of W10:

* **S1** ``flash_attn``                  -> ``flash_attn_func`` / ``flash_attn_varlen_func`` /
                                            ``flash_attn_varlen_kvpacked_func`` /
                                            ``flash_attn_with_kvcache``
* **S4** ``flash_attn.flash_attn_interface`` -> the same symbols plus the raw
                                            ``_flash_attn_varlen_{forward,backward}``
* **S6** ``flash_attn.modules.mha``      -> ``flash_attn_varlen_kvpacked_func``

``src/nanotron/nn/attention.py``, ``models/llama.py``, ``models/starcoder2.py`` and
``models/qwen.py`` stay byte-identical to base; they only ever see flash-attn-shaped
signatures.

Dispatchers
-----------
``npu_fusion_attention_varlen`` / ``_padded`` / ``_varlen_kvpacked`` route to the fused
CANN kernel ``torch_npu.npu_fusion_attention`` (TND for varlen, BSND for padded) and
keep a pure-torch dense equivalent as the **correctness path**.  Every time the fused
kernel is not used -- precondition not met, or the kernel rejected the call -- the event
is reported to :mod:`nanotron.npu.fallback` (W04).  **The default mode is ``strict``**, so
an unsupported shape **aborts by default**; ``NANOTRON_NPU_FUSED_FALLBACK=record`` is the
documented escape hatch.

Which of the three call sites in this module escalates:

* ``_call_fused`` -- the *"fused kernel raised"* path passes **no** explicit ``escalate=``
  decision, so it always escalates (fatal under the default ``strict`` mode);
* ``_record_precondition_fallback`` -- forwards the caller's explicit ``escalate`` decision;
* both precondition dispatchers (``npu_fusion_attention_varlen`` / ``_padded``) pass
  ``escalate=escalate_for_unsupported(unsupported_kwargs)``, i.e. an explicit decision:
  they escalate unless every requested unsupported keyword already raises an explicit
  :class:`NotImplementedError`.

Empirical rules of this CANN / torch_npu build (verified against a torch reference,
see the W07 evidence file) -- the fused call is only correct when they are respected:

1. **The 2048x2048 compressed causal mask is mandatory** whenever ``sparse_mode`` is
   2, 3 or 4.  Without it the kernel silently computes *full* attention (max abs error
   ~3.0 on bf16 instead of ~8e-3).  A smaller ``SS`` mask is rejected outright, and the
   compressed mask keeps working for sequences longer than 2048.
2. **causal -> ``sparse_mode=2`` (leftUpCausal)**, *not* 3 (rightDownCausal): flash-attn
   causal means "query ``i`` attends keys ``j <= i``" measured from the start of each
   sequence, which is the left-up alignment.  With ``cu_seqlens_q != cu_seqlens_k``
   ``sparse_mode=3`` is off by ``skv - sq`` positions (max abs error ~3.5).
3. **window -> ``sparse_mode=4`` (band)** with ``pre_tockens = window_size[0]`` and
   ``next_tockens = window_size[1]`` (``-1`` means "unbounded" -> ``2147483647`` /
   ``0``).  Band mode also needs the compressed mask and then reproduces flash-attn's
   ``window_size=(left, right)`` semantics for causal *and* bidirectional bands.
4. **no causal / no window -> ``sparse_mode=0``** with ``atten_mask=None``.
5. GQA / MQA is native (no ``repeat_interleave`` on the fused path); fp16 / bf16 / fp32
   are accepted, head dim ``1..768``, GQA ratio ``<= 256``.

``flash_attn_varlen_func`` keeps a ``window_size`` parameter on purpose:
``models/starcoder2.py:225`` probes it with ``inspect.signature`` and refuses to build a
sliding-window model when it is missing.

Not restored (training-only scope, plan §3)
-------------------------------------------
``flash_attn_with_kvcache`` and the raw ``_flash_attn_varlen_{forward,backward}`` raise
:class:`NotImplementedError`: inference / KV-cache and the ring-attention raw kernels are
deliberately not part of P1.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F

from nanotron.npu.device import is_npu_available, is_npu_tensor
from nanotron.npu.fallback import escalate_for_unsupported, record_fallback

__all__ = [
    "npu_fusion_attention_varlen",
    "npu_fusion_attention_padded",
    "npu_fusion_attention_varlen_kvpacked",
    "flash_attn_func",
    "flash_attn_varlen_func",
    "flash_attn_varlen_kvpacked_func",
    "flash_attn_with_kvcache",
    "_flash_attn_varlen_forward",
    "_flash_attn_varlen_backward",
    "dense_attention_varlen",
    "dense_attention_padded",
    "fused_attention_supported",
    "compressed_causal_mask",
    "sparse_params",
]

#: dtypes ``npu_fusion_attention`` accepts.
_FUSED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
#: head dim upper bound of the fused kernel (inclusive).
_MAX_HEAD_DIM = 768
#: maximum ``nheads // nheads_kv`` (GQA ratio) the fused kernel accepts.
_MAX_GQA_RATIO = 256
#: size of the compressed causal mask required by sparse modes 2 / 3 / 4.
_COMPRESSED_MASK_SIZE = 2048
#: "unbounded" sentinel of ``pre_tockens`` / ``next_tockens``.
_NO_LIMIT = 2147483647

_COMPRESSED_MASKS: Dict[Tuple[str, Optional[int]], torch.Tensor] = {}


def _not_restored(what: str) -> NotImplementedError:
    return NotImplementedError(
        f"nanotron.npu.kernels.attention does not implement {what}: inference / KV-cache and the raw "
        "ring-attention kernels are out of the training-only scope of P1 (plan §3)."
    )


def _unsupported(what: str) -> NotImplementedError:
    return NotImplementedError(f"nanotron.npu.kernels.attention does not implement {what}.")


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def compressed_causal_mask(device: torch.device) -> torch.Tensor:
    """``2048x2048`` upper-triangular bool mask required by sparse modes 2 / 3 / 4.

    ``True`` means "this position does not take part in the computation", which is the
    convention of ``npu_fusion_attention``.  The tensor is cached per device: it is a
    constant, and rebuilding it on every layer would be pure overhead.
    """
    key = (device.type, device.index)
    mask = _COMPRESSED_MASKS.get(key)
    if mask is None or mask.device != device:
        mask = torch.triu(torch.ones(_COMPRESSED_MASK_SIZE, _COMPRESSED_MASK_SIZE, dtype=torch.bool), diagonal=1)
        mask = mask.to(device)
        _COMPRESSED_MASKS[key] = mask
    return mask


def _normalize_window(window_size: Optional[Sequence[int]]) -> Tuple[int, int]:
    """flash-attn ``window_size`` -> ``(left, right)`` with ``-1`` meaning unbounded."""
    if window_size is None:
        return -1, -1
    if len(window_size) != 2:
        raise ValueError(f"window_size must be a (left, right) pair, got {window_size!r}")
    left, right = int(window_size[0]), int(window_size[1])
    if left < -1 or right < -1:
        raise ValueError(f"window_size entries must be >= -1, got {(left, right)}")
    return left, right


def sparse_params(causal: bool, window_size: Optional[Sequence[int]]) -> Tuple[int, int, int]:
    """flash-attn ``(causal, window_size)`` -> ``(sparse_mode, pre_tockens, next_tockens)``.

    ==================  ============  ==============
    request             sparse_mode   band
    ==================  ============  ==============
    window (any side)   ``4`` band    ``pre=left``, ``next=right``
    causal              ``2``         ``pre=inf``, ``next=0``
    neither             ``0``         ``pre=inf``, ``next=0``
    ==================  ============  ==============

    ``-1`` on one side of a window means "unbounded on that side": ``left=-1`` becomes
    ``pre_tockens=2147483647`` and ``right=-1`` becomes ``next_tockens=0`` (a right
    window of ``0`` is exactly "no future", which is what flash-attn's ``(-1, 0)``
    causal window means).
    """
    left, right = _normalize_window(window_size)
    if left >= 0 or right >= 0:
        pre = left if left >= 0 else _NO_LIMIT
        nxt = right if right >= 0 else 0
        return 4, pre, nxt
    if causal:
        return 2, _NO_LIMIT, 0
    return 0, _NO_LIMIT, 0


def _actual_seq_lengths(cu_seqlens: Union[torch.Tensor, Sequence[int]]) -> Tuple[int, ...]:
    """``cu_seqlens`` -> cumulative lengths expected by ``actual_seq_*len``."""
    values = cu_seqlens[1:].tolist() if torch.is_tensor(cu_seqlens) else list(cu_seqlens)[1:]
    return tuple(int(v) for v in values)


def _validate_cu_seqlens(cu_seqlens: Union[torch.Tensor, Sequence[int]], total: int, name: str) -> None:
    values = cu_seqlens.tolist() if torch.is_tensor(cu_seqlens) else list(cu_seqlens)
    if len(values) < 2:
        raise ValueError(f"{name} must hold at least 2 entries (batch + 1), got {len(values)}")
    if int(values[0]) != 0:
        raise ValueError(f"{name} must start at 0, got {int(values[0])}")
    if int(values[-1]) != total:
        raise ValueError(f"{name} ends at {int(values[-1])} but the tensor holds {total} rows")
    for previous, current in zip(values, values[1:]):
        if int(current) < int(previous):
            raise ValueError(f"{name} must be non-decreasing, got {values}")


def _validate_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: Union[torch.Tensor, Sequence[int]],
    cu_seqlens_k: Union[torch.Tensor, Sequence[int]],
) -> None:
    if q.dim() != 3:
        raise _unsupported(f"a {q.dim()}-D query in the varlen layout (expected [total, nheads, headdim])")
    if k.dim() != 3 or v.dim() != 3:
        raise _unsupported("3-D key / value in the varlen layout (expected [total, nheads_kv, headdim])")
    if k.shape[:2] != v.shape[:2] or k.shape[-1] != v.shape[-1]:
        raise ValueError(f"key / value shapes disagree: {tuple(k.shape)} vs {tuple(v.shape)}")
    if q.shape[-1] != k.shape[-1]:
        raise ValueError(f"query head dim {q.shape[-1]} != key head dim {k.shape[-1]}")
    if q.device != k.device or q.device != v.device:
        raise ValueError(f"q / k / v must live on the same device, got {q.device} / {k.device} / {v.device}")
    _validate_cu_seqlens(cu_seqlens_q, q.shape[0], "cu_seqlens_q")
    _validate_cu_seqlens(cu_seqlens_k, k.shape[0], "cu_seqlens_k")


def fused_attention_supported(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, dropout_p: float = 0.0) -> bool:
    """Cheap precondition check for ``torch_npu.npu_fusion_attention``.

    Checks the *shape / dtype / device* contract only; whether the kernel then accepts
    the call is decided by the kernel itself (a rejection is reported as a fallback).
    """
    if not is_npu_available() or not is_npu_tensor(q) or not is_npu_tensor(k) or not is_npu_tensor(v):
        return False
    if q.dtype not in _FUSED_DTYPES or q.dtype != k.dtype or q.dtype != v.dtype:
        return False
    if not (0.0 <= dropout_p < 1.0):
        return False
    head_dim = q.shape[-1]
    if not (1 <= head_dim <= _MAX_HEAD_DIM) or head_dim != k.shape[-1] or head_dim != v.shape[-1]:
        return False
    nheads, nheads_kv = q.shape[-2], k.shape[-2]
    if nheads_kv <= 0 or nheads % nheads_kv != 0 or nheads // nheads_kv > _MAX_GQA_RATIO:
        return False
    return True


# --------------------------------------------------------------------------- #
# torch references (correctness path, also the oracle the fused path is checked against)
# --------------------------------------------------------------------------- #
def _window_mask(
    sq: int, sk: int, causal: bool, window: Tuple[int, int], device: torch.device
) -> torch.Tensor:
    """Boolean ``[sq, sk]`` mask: ``True`` = the query may attend the key."""
    left, right = window
    qi = torch.arange(sq, device=device)[:, None]
    kj = torch.arange(sk, device=device)[None, :]
    mask = torch.ones(sq, sk, dtype=torch.bool, device=device)
    if causal:
        mask &= kj <= qi
    if left >= 0:
        mask &= (qi - kj) <= left
    if right >= 0:
        mask &= (kj - qi) <= right
    return mask


def dense_attention_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: Union[torch.Tensor, Sequence[int]],
    cu_seqlens_k: Union[torch.Tensor, Sequence[int]],
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Optional[Sequence[int]] = (-1, -1),
    dropout_p: float = 0.0,
) -> torch.Tensor:
    """Pure-torch varlen attention (never calls a fused kernel, never records a fallback).

    ``q`` is ``[total_q, nheads, headdim]``, ``k`` / ``v`` are
    ``[total_kv, nheads_kv, headdim]`` (GQA / MQA handled by ``repeat_interleave``) and the
    result is ``[total_q, nheads, headdim]``.  Scores are accumulated in fp32 so the
    reference is usable for fp16 / bf16 as well.  ``max_seqlen_*`` are accepted for
    signature compatibility and ignored.
    """
    _validate_varlen(q, k, v, cu_seqlens_q, cu_seqlens_k)
    window = _normalize_window(window_size)
    nheads, nheads_kv = q.shape[1], k.shape[1]
    scale = softmax_scale if softmax_scale is not None else (1.0 / math.sqrt(q.shape[-1]))
    cu_q = cu_seqlens_q.tolist() if torch.is_tensor(cu_seqlens_q) else list(cu_seqlens_q)
    cu_k = cu_seqlens_k.tolist() if torch.is_tensor(cu_seqlens_k) else list(cu_seqlens_k)

    out = torch.zeros_like(q)
    for i in range(len(cu_q) - 1):
        qs, qe = int(cu_q[i]), int(cu_q[i + 1])
        ks, ke = int(cu_k[i]), int(cu_k[i + 1])
        if qe == qs:
            continue
        qq = q[qs:qe].transpose(0, 1).float()  # [nheads, sq, d]
        kk = k[ks:ke].transpose(0, 1).float()
        vv = v[ks:ke].transpose(0, 1).float()
        if nheads != nheads_kv:
            kk = kk.repeat_interleave(nheads // nheads_kv, dim=0)
            vv = vv.repeat_interleave(nheads // nheads_kv, dim=0)
        scores = torch.matmul(qq, kk.transpose(-1, -2)) * scale
        mask = _window_mask(scores.shape[-2], scores.shape[-1], causal, window, q.device)
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        probs = torch.softmax(scores, dim=-1)
        if dropout_p:
            probs = F.dropout(probs, p=dropout_p, training=True)
        out[qs:qe] = torch.matmul(probs, vv).transpose(0, 1).to(q.dtype)
    return out


def dense_attention_padded(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Optional[Sequence[int]] = (-1, -1),
    dropout_p: float = 0.0,
) -> torch.Tensor:
    """Pure-torch padded attention (never calls a fused kernel, never records a fallback).

    ``q`` / ``k`` / ``v`` are ``[batch, seqlen, nheads, headdim]`` and the result has the
    shape of ``q``.
    """
    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        raise _unsupported("4-D padded inputs (expected [batch, seqlen, nheads, headdim])")
    if q.shape[-1] != k.shape[-1] or k.shape[:2] != v.shape[:2]:
        raise ValueError(f"inconsistent padded shapes: q={tuple(q.shape)} k={tuple(k.shape)} v={tuple(v.shape)}")
    window = _normalize_window(window_size)
    nheads, nheads_kv = q.shape[2], k.shape[2]
    if nheads % nheads_kv != 0:
        raise ValueError(f"nheads ({nheads}) must be divisible by nheads_kv ({nheads_kv})")
    if nheads != nheads_kv:
        k = k.repeat_interleave(nheads // nheads_kv, dim=2)
        v = v.repeat_interleave(nheads // nheads_kv, dim=2)
    scale = softmax_scale if softmax_scale is not None else (1.0 / math.sqrt(q.shape[-1]))
    qh = q.transpose(1, 2).float()  # [b, h, s, d]
    kh = k.transpose(1, 2).float()
    vh = v.transpose(1, 2).float()
    scores = torch.matmul(qh, kh.transpose(-1, -2)) * scale
    mask = _window_mask(scores.shape[-2], scores.shape[-1], causal, window, q.device)
    scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
    probs = torch.softmax(scores, dim=-1)
    if dropout_p:
        probs = F.dropout(probs, p=dropout_p, training=True)
    return torch.matmul(probs, vh).transpose(1, 2).to(q.dtype)


def _call_fused(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    input_layout: str,
    scale: float,
    dropout_p: float,
    sparse_mode: int,
    pre_tockens: int,
    next_tockens: int,
    actual_seq_qlen: Optional[Tuple[int, ...]],
    actual_seq_kvlen: Optional[Tuple[int, ...]],
    op: str,
    details: Dict[str, Any],
) -> Optional[torch.Tensor]:
    """Call ``npu_fusion_attention``; ``None`` when the kernel rejected the call.

    A rejection is recorded as a fallback (fatal in ``strict`` mode) and the caller then
    continues on the torch path, which stays the correctness path.
    """
    import torch_npu

    atten_mask = compressed_causal_mask(q.device) if sparse_mode in (2, 3, 4) else None
    try:
        return torch_npu.npu_fusion_attention(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            q.shape[-2],
            input_layout,
            pse=None,
            atten_mask=atten_mask,
            scale=scale,
            keep_prob=1.0 - dropout_p,
            pre_tockens=pre_tockens,
            next_tockens=next_tockens,
            actual_seq_qlen=actual_seq_qlen,
            actual_seq_kvlen=actual_seq_kvlen,
            sparse_mode=sparse_mode,
        )[0]
    except Exception as exc:  # noqa: BLE001 - the torch path below is the correctness path
        record_fallback(
            op,
            "fused kernel raised",
            error=f"{type(exc).__name__}: {exc}",
            **details,
        )
        return None


def _record_precondition_fallback(op: str, escalate: bool = True, **details: Any) -> None:
    """Record a "fused precondition not met" fallback.

    ``escalate`` is forwarded to :func:`~nanotron.npu.fallback.record_fallback`: a caller
    that already raises an explicit :class:`NotImplementedError` for the offending keyword
    arguments passes ``escalate=False`` (nothing silent left to escalate), so ``strict``
    mode still fails fast for a genuine silent torch fallback.
    """
    record_fallback(op, "fused precondition not met", escalate=escalate, **details)


# --------------------------------------------------------------------------- #
# NPU dispatchers (fused kernel first, torch fallback always available)
# --------------------------------------------------------------------------- #
def npu_fusion_attention_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: Union[torch.Tensor, Sequence[int]],
    cu_seqlens_k: Union[torch.Tensor, Sequence[int]],
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Optional[Sequence[int]] = (-1, -1),
    dropout_p: float = 0.0,
    softcap: float = 0.0,
    alibi_slopes: Optional[torch.Tensor] = None,
    block_table: Optional[torch.Tensor] = None,
    return_attn_probs: bool = False,
    return_softmax_lse: bool = False,
) -> torch.Tensor:
    """flash-attn varlen semantics on NPU (``TND`` layout, fused kernel first).

    Args:
        q: ``[total_q, nheads, headdim]``.
        k / v: ``[total_kv, nheads_kv, headdim]`` (GQA / MQA native on the fused path).
        cu_seqlens_q / cu_seqlens_k: ``[batch + 1]`` cumulative lengths (int32 / int64
            tensor or a plain sequence); ``actual_seq_*len`` of the fused kernel is
            ``cu_seqlens[1:]``.
        max_seqlen_q / max_seqlen_k: accepted for flash-attn compatibility, unused.
        softmax_scale: defaults to ``1 / sqrt(headdim)``.
        causal: flash-attn causal (left-up aligned, see the module docstring).
        window_size: ``(left, right)``, ``-1`` = unbounded.
        dropout_p: mapped to ``keep_prob = 1 - dropout_p``.
        softcap / alibi_slopes / block_table / return_attn_probs / return_softmax_lse:
            accepted for signature compatibility; not implemented.

    Returns:
        ``[total_q, nheads, headdim]`` (flash-attn returns the same tensor, not a tuple,
        when ``return_attn_probs`` is false).
    """
    _validate_varlen(q, k, v, cu_seqlens_q, cu_seqlens_k)
    unsupported_kwargs = {
        "softcap": bool(softcap),
        "alibi_slopes": alibi_slopes is not None,
        "block_table": block_table is not None,
        "return_attn_probs": bool(return_attn_probs),
        "return_softmax_lse": bool(return_softmax_lse),
    }
    fused_ok = fused_attention_supported(q, k, v, dropout_p) and not any(unsupported_kwargs.values())
    details = dict(
        dtype=str(q.dtype),
        device=str(q.device),
        head_dim=int(q.shape[-1]),
        nheads=int(q.shape[-2]),
        nheads_kv=int(k.shape[-2]),
        fused_supported=fused_attention_supported(q, k, v, dropout_p),
        **unsupported_kwargs,
    )
    if not fused_ok:
        # Escalate only when this call would otherwise continue *silently* on the torch
        # path: every requested unsupported keyword already raises an explicit
        # NotImplementedError below, so there is nothing silent left to escalate.
        _record_precondition_fallback(
            "npu_fusion_attention_varlen",
            escalate=escalate_for_unsupported(unsupported_kwargs),
            **details,
        )
    if fused_ok:
        scale = softmax_scale if softmax_scale is not None else (1.0 / math.sqrt(q.shape[-1]))
        sparse_mode, pre_tockens, next_tockens = sparse_params(causal, window_size)
        out = _call_fused(
            q,
            k,
            v,
            "TND",
            scale,
            dropout_p,
            sparse_mode,
            pre_tockens,
            next_tockens,
            _actual_seq_lengths(cu_seqlens_q),
            _actual_seq_lengths(cu_seqlens_k),
            "npu_fusion_attention_varlen",
            details,
        )
        if out is not None:
            return out

    if any(unsupported_kwargs.values()):
        raise _unsupported(
            "flash_attn_varlen_func(" + ", ".join(name for name, used in unsupported_kwargs.items() if used) + ")"
        )
    return dense_attention_varlen(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        dropout_p=dropout_p,
    )


def npu_fusion_attention_padded(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Optional[Sequence[int]] = (-1, -1),
    dropout_p: float = 0.0,
    softcap: float = 0.0,
    alibi_slopes: Optional[torch.Tensor] = None,
    return_attn_probs: bool = False,
    return_softmax_lse: bool = False,
) -> torch.Tensor:
    """flash-attn padded semantics on NPU (``BSND`` layout, fused kernel first).

    ``q`` / ``k`` / ``v`` are ``[batch, seqlen, nheads, headdim]``; the result has the
    shape of ``q``.
    """
    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        raise _unsupported("4-D padded inputs (expected [batch, seqlen, nheads, headdim])")
    unsupported_kwargs = {
        "softcap": bool(softcap),
        "alibi_slopes": alibi_slopes is not None,
        "return_attn_probs": bool(return_attn_probs),
        "return_softmax_lse": bool(return_softmax_lse),
    }
    fused_ok = fused_attention_supported(q, k, v, dropout_p) and not any(unsupported_kwargs.values())
    details = dict(
        dtype=str(q.dtype),
        device=str(q.device),
        head_dim=int(q.shape[-1]),
        nheads=int(q.shape[-2]),
        nheads_kv=int(k.shape[-2]),
        fused_supported=fused_attention_supported(q, k, v, dropout_p),
        **unsupported_kwargs,
    )
    if not fused_ok:
        # Same conditional escalation as the varlen dispatcher (see above).
        _record_precondition_fallback(
            "npu_fusion_attention_padded",
            escalate=escalate_for_unsupported(unsupported_kwargs),
            **details,
        )
    if fused_ok:
        scale = softmax_scale if softmax_scale is not None else (1.0 / math.sqrt(q.shape[-1]))
        sparse_mode, pre_tockens, next_tockens = sparse_params(causal, window_size)
        out = _call_fused(
            q,
            k,
            v,
            "BSND",
            scale,
            dropout_p,
            sparse_mode,
            pre_tockens,
            next_tockens,
            None,
            None,
            "npu_fusion_attention_padded",
            details,
        )
        if out is not None:
            return out

    if any(unsupported_kwargs.values()):
        raise _unsupported(
            "flash_attn_func(" + ", ".join(name for name, used in unsupported_kwargs.items() if used) + ")"
        )
    return dense_attention_padded(
        q,
        k,
        v,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        dropout_p=dropout_p,
    )


def npu_fusion_attention_varlen_kvpacked(
    q: torch.Tensor,
    kv: torch.Tensor,
    cu_seqlens_q: Union[torch.Tensor, Sequence[int]],
    cu_seqlens_k: Union[torch.Tensor, Sequence[int]],
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    dropout_p: float = 0.0,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Optional[Sequence[int]] = (-1, -1),
    softcap: float = 0.0,
    alibi_slopes: Optional[torch.Tensor] = None,
    return_attn_probs: bool = False,
) -> torch.Tensor:
    """flash-attn ``flash_attn_varlen_kvpacked_func`` on NPU.

    ``kv`` is ``[total_kv, 2, nheads_kv, headdim]`` = ``[key, value]``; the packed pair is
    split and routed through :func:`npu_fusion_attention_varlen`.
    """
    if kv.dim() != 4 or kv.shape[1] != 2:
        raise _unsupported(
            f"a kv-packed tensor of shape [total, 2, nheads_kv, headdim] (got {tuple(kv.shape)})"
        )
    if softcap or alibi_slopes is not None or return_attn_probs:
        raise _unsupported("flash_attn_varlen_kvpacked_func(softcap / alibi_slopes / return_attn_probs)")
    k, v = kv[:, 0], kv[:, 1]
    return npu_fusion_attention_varlen(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        dropout_p=dropout_p,
    )


# --------------------------------------------------------------------------- #
# flash-attn compatible entry points
# --------------------------------------------------------------------------- #
def flash_attn_varlen_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: Union[torch.Tensor, Sequence[int]],
    cu_seqlens_k: Union[torch.Tensor, Sequence[int]],
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    dropout_p: float = 0.0,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Optional[Sequence[int]] = (-1, -1),
    softcap: float = 0.0,
    alibi_slopes: Optional[torch.Tensor] = None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
    block_table: Optional[torch.Tensor] = None,
    return_softmax_lse: bool = False,
) -> torch.Tensor:
    """flash-attn varlen signature -> NPU fused TND kernel (torch fallback).

    ``window_size`` is part of the signature on purpose: ``models/starcoder2.py:225``
    probes it with ``inspect.signature`` before enabling sliding-window attention.
    ``deterministic`` is accepted and ignored (the fused kernel has no such switch).
    """
    return npu_fusion_attention_varlen(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        dropout_p=dropout_p,
        softcap=softcap,
        alibi_slopes=alibi_slopes,
        block_table=block_table,
        return_attn_probs=return_attn_probs,
        return_softmax_lse=return_softmax_lse,
    )


def flash_attn_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout_p: float = 0.0,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Optional[Sequence[int]] = (-1, -1),
    softcap: float = 0.0,
    alibi_slopes: Optional[torch.Tensor] = None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
    return_softmax_lse: bool = False,
) -> torch.Tensor:
    """flash-attn padded signature -> NPU fused BSND kernel (torch fallback)."""
    return npu_fusion_attention_padded(
        q,
        k,
        v,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        dropout_p=dropout_p,
        softcap=softcap,
        alibi_slopes=alibi_slopes,
        return_attn_probs=return_attn_probs,
        return_softmax_lse=return_softmax_lse,
    )


def flash_attn_varlen_kvpacked_func(
    q: torch.Tensor,
    kv: torch.Tensor,
    cu_seqlens_q: Union[torch.Tensor, Sequence[int]],
    cu_seqlens_k: Union[torch.Tensor, Sequence[int]],
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    dropout_p: float = 0.0,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Optional[Sequence[int]] = (-1, -1),
    softcap: float = 0.0,
    alibi_slopes: Optional[torch.Tensor] = None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
) -> torch.Tensor:
    """flash-attn kv-packed varlen signature -> NPU fused TND kernel (torch fallback).

    ``models/qwen.py:309`` calls this **positionally**
    (``q, kv, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, 0.0``), hence the argument
    order mirrors flash-attn exactly.
    """
    return npu_fusion_attention_varlen_kvpacked(
        q,
        kv,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        softcap=softcap,
        alibi_slopes=alibi_slopes,
        return_attn_probs=return_attn_probs,
    )


def flash_attn_with_kvcache(*args: Any, **kwargs: Any) -> Any:
    """Not restored: inference / KV-cache is out of the training-only scope (plan §3)."""
    raise _not_restored("flash_attn_with_kvcache")


def _flash_attn_varlen_forward(*args: Any, **kwargs: Any) -> Any:
    """Not restored: raw varlen kernels are only used by ring attention (NPU disabled)."""
    raise _not_restored("_flash_attn_varlen_forward")


def _flash_attn_varlen_backward(*args: Any, **kwargs: Any) -> Any:
    """Not restored: raw varlen kernels are only used by ring attention (NPU disabled)."""
    raise _not_restored("_flash_attn_varlen_backward")
