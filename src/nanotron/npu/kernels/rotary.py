"""Rotary position embeddings for Ascend NPU (W06, R03).

Location / wiring
-----------------
This module is the NPU implementation of the ``flash_attn.layers.rotary`` symbol pair
(``apply_rotary_emb`` / ``RotaryEmbedding``).  It is exposed to shared code by the
``sys.modules`` shadow shim **S3** of W10; ``src/nanotron/nn/rotary.py`` itself stays
byte-identical to base (decision 7) and ``RotaryEmbedding.__init__`` of that module is
re-implemented separately by patch **P07**.

* ``apply_rotary_emb`` -- dispatcher: fused ``torch_npu.npu_rotary_mul`` when its
  preconditions hold, plain torch otherwise.  Every fall back to torch is reported to
  :mod:`nanotron.npu.fallback` (W04).  **The default mode is ``strict``**, so this site
  records the event and then raises
  :class:`~nanotron.npu.fallback.FusedKernelFallbackError`: an unsupported shape **aborts by
  default**.  ``NANOTRON_NPU_FUSED_FALLBACK=record`` is the documented escape hatch.  Neither
  of the two ``record_fallback`` calls in this module passes an explicit ``escalate=``
  decision, so both always escalate.
* ``apply_rotary_emb_ref`` -- the pure-torch reference (never touches a fused kernel,
  never records a fallback); it is the oracle the fused path is validated against.
* ``RotaryEmbedding`` -- ``flash_attn.layers.rotary.RotaryEmbedding`` equivalent,
  including the ``_cos_cached`` / ``_sin_cached`` / ``inv_freq`` / ``scale`` attribute
  contract that ``nanotron.nn.rotary.FlashRotaryEmbedding`` subclasses and overrides
  ``_update_cos_sin_cache`` on.

Positional-argument sniffing (why ``forward`` takes ``*args``)
-------------------------------------------------------------
``flash_attn.layers.rotary.RotaryEmbedding.forward`` is
``(qkv, kv=None, seqlen_offset=0, cu_seqlens=None, max_seqlen=None)`` and
``nanotron/models/qwen.py:274`` calls it **positionally**::

    q, kv = self.rotary_emb(q, kv, seqlen_offset=seqlen_offset, max_seqlen=...)

A naive NPU re-implementation with the signature ``(x, seqlen_offset=0, cu_seqlens=None,
max_seqlen=None, kv=None)`` silently binds that ``kv`` tensor to ``seqlen_offset``
(upstream bug).  This module therefore resolves the extra positional arguments **by
type instead of by position**:

============================  ====================================================
positional argument            resolved as
============================  ====================================================
5-D tensor ``(b, s, 2, h, d)``  ``kv`` (kv-packed key/value; only the key rotates)
1-D tensor                      ``cu_seqlens``
1st integer                     ``seqlen_offset`` (if still at its default ``0``)
2nd integer                     ``max_seqlen`` (if still ``None``)
``None``                        ignored (keeps the keyword/default)
anything else                   :class:`TypeError` (never a silent mis-binding)
============================  ====================================================

Keyword arguments keep working unchanged (``models/llama.py:683`` passes
``kv=key_value_states``), and binding the same slot twice raises.  The resolution of
the last call is exposed as ``RotaryEmbedding.last_forward_binding`` (audit / test
evidence).  Because of this, NPU and CUDA can disagree on ``models/qwen.py`` rotary
results: the CUDA path runs real flash-attn, the NPU path resolves the positional
``kv`` correctly.

Partial rotary (NPU-only capability)
------------------------------------
``cos`` / ``sin`` follow the flash-attn convention ``(seqlen, rotary_dim // 2)``.  Only
the first ``rotary_dim`` channels are rotated; channels beyond it pass through
unchanged (``x[..., rotary_dim:]``), which is what ``rotary_dim < head_dim`` models
need -- the base ``nanotron.nn.rotary.RotaryEmbedding.apply_rotary_pos_emb`` never
takes that branch (``freqs.shape[-1] != rotary_dim`` compares a value with itself).

Fused-kernel preconditions (``torch_npu.npu_rotary_mul``, jit_compile=False)
----------------------------------------------------------------------------
NPU device, 4-D input (``BSND``), dtype fp16/bf16/fp32, ``0 < rotary_dim < 896`` and
``rotary_dim % 2 == 0``; ``half`` mode additionally requires ``B < 1000`` and
``N < 1000`` (and ``B * N <= 1024`` when ``cos`` / ``sin`` need a gradient),
``interleave`` mode requires ``B * N < 1000`` and strictly ``1S1D`` ``r1`` / ``r2``
(which is what this module builds).  A kernel-side rejection is caught and reported as
a fallback, so the torch path always stays the correctness path.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch

from nanotron.npu.device import get_device, is_npu_available
from nanotron.npu.fallback import record_fallback

__all__ = [
    "apply_rotary_emb",
    "apply_rotary_emb_ref",
    "rotate_half",
    "fused_rotary_supported",
    "RotaryEmbedding",
]

_FUSED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_MAX_ROTARY_DIM = 896  # exclusive upper bound from the npu_rotary_mul API doc
_MAX_DIM = 1000  # exclusive upper bound for B / N
_MAX_BN_WITH_COS_GRAD = 1024  # inclusive, half mode only


def _unsupported(what: str) -> NotImplementedError:
    return NotImplementedError(
        f"nanotron.npu.kernels.rotary does not implement {what}. "
        "Training paths use the 4-D padded layout (batch, seqlen, nheads, headdim)."
    )


def rotate_half(x: torch.Tensor, interleaved: bool = False) -> torch.Tensor:
    """Torch reference of flash-attn's ``rotate_half`` (matches both npu modes)."""
    if interleaved:
        x1 = x[..., ::2]
        x2 = x[..., 1::2]
        return torch.stack((-x2, x1), dim=-1).flatten(-2)
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


#: Alias kept for the plan's verification wording (``_rotate_half_ref``).
_rotate_half_ref = rotate_half


def _prepare_cos_sin(
    cos: torch.Tensor,
    sin: torch.Tensor,
    seqlen: int,
    seqlen_offsets: int,
    dtype: torch.dtype,
    interleaved: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Slice ``cos`` / ``sin`` for this call and expand ``rotary_dim // 2 -> rotary_dim``."""
    cos_s = cos[seqlen_offsets : seqlen_offsets + seqlen]
    sin_s = sin[seqlen_offsets : seqlen_offsets + seqlen]
    if cos_s.shape[0] != seqlen or sin_s.shape[0] != seqlen:
        raise ValueError(
            "apply_rotary_emb: cos/sin do not cover the requested window "
            f"(need {seqlen} rows from offset {seqlen_offsets}, got cos={tuple(cos.shape)}, sin={tuple(sin.shape)})"
        )
    cos_s = cos_s.to(dtype)
    sin_s = sin_s.to(dtype)
    if interleaved:
        return cos_s.repeat_interleave(2, dim=-1), sin_s.repeat_interleave(2, dim=-1)
    return torch.cat([cos_s, cos_s], dim=-1), torch.cat([sin_s, sin_s], dim=-1)


def fused_rotary_supported(
    x: torch.Tensor,
    rotary_dim: int,
    interleaved: bool = False,
    cos: Optional[torch.Tensor] = None,
    sin: Optional[torch.Tensor] = None,
) -> bool:
    """True when ``torch_npu.npu_rotary_mul`` may be called for this input."""
    if not is_npu_available() or x.device.type != "npu":
        return False
    if x.dim() != 4 or x.dtype not in _FUSED_DTYPES:
        return False
    if not (0 < rotary_dim < _MAX_ROTARY_DIM and rotary_dim % 2 == 0):
        return False
    batch, _, heads = x.shape[0], x.shape[1], x.shape[2]
    if interleaved:
        if batch * heads >= _MAX_DIM:
            return False
    else:
        if batch >= _MAX_DIM or heads >= _MAX_DIM:
            return False
        needs_cos_grad = (cos is not None and cos.requires_grad) or (sin is not None and sin.requires_grad)
        if needs_cos_grad and batch * heads > _MAX_BN_WITH_COS_GRAD:
            return False
    return True


def _validate_call(x: torch.Tensor, seqlen_offsets: Any, cu_seqlens: Any) -> None:
    if cu_seqlens is not None:
        raise _unsupported("varlen (cu_seqlens) rotary")
    if isinstance(seqlen_offsets, torch.Tensor):
        raise _unsupported("tensor `seqlen_offsets`")
    if x.dim() != 4:
        raise _unsupported(f"a {x.dim()}-D input")


def _split_rotary(x: torch.Tensor, rotary_dim: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Split ``x`` into the rotated part and the pass-through part (partial rotary)."""
    if rotary_dim > x.shape[-1]:
        raise ValueError(
            f"apply_rotary_emb: rotary_dim={rotary_dim} exceeds the last dim of x ({x.shape[-1]}); "
            "cos/sin must have shape (seqlen, rotary_dim // 2) like flash-attn."
        )
    return x[..., :rotary_dim], x[..., rotary_dim:]


def apply_rotary_emb_ref(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    interleaved: bool = False,
    inplace: bool = False,
    seqlen_offsets: int = 0,
    cu_seqlens: Optional[torch.Tensor] = None,
    max_seqlen: Optional[int] = None,
) -> torch.Tensor:
    """Pure-torch reference (never calls a fused kernel, never records a fallback).

    ``inplace`` / ``max_seqlen`` are accepted for flash-attn signature compatibility and
    ignored: the reference always returns a new tensor.
    """
    _validate_call(x, seqlen_offsets, cu_seqlens)
    seqlen = x.shape[1]
    cos_full, sin_full = _prepare_cos_sin(cos, sin, seqlen, seqlen_offsets, x.dtype, interleaved)
    x_rot, x_pass = _split_rotary(x, cos_full.shape[-1])
    out = x_rot * cos_full[None, :, None, :] + rotate_half(x_rot, interleaved) * sin_full[None, :, None, :]
    if x_pass.shape[-1]:
        out = torch.cat([out, x_pass], dim=-1)
    return out


def apply_rotary_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    interleaved: bool = False,
    inplace: bool = False,
    seqlen_offsets: int = 0,
    cu_seqlens: Optional[torch.Tensor] = None,
    max_seqlen: Optional[int] = None,
) -> torch.Tensor:
    """flash-attn ``apply_rotary_emb`` equivalent (NPU branch).

    ``cos`` / ``sin`` are ``(seqlen, rotary_dim // 2)`` exactly like flash-attn; only the
    first ``rotary_dim`` channels are rotated and the rest passes through.  ``inplace``
    is accepted for signature compatibility but ignored (the fused kernel returns a new
    tensor).  Every time the fused kernel is not used the event is reported to
    :mod:`nanotron.npu.fallback`, which raises under the **default** ``strict`` mode
    (``NANOTRON_NPU_FUSED_FALLBACK=record`` is the documented escape hatch).
    """
    _validate_call(x, seqlen_offsets, cu_seqlens)
    seqlen = x.shape[1]
    cos_full, sin_full = _prepare_cos_sin(cos, sin, seqlen, seqlen_offsets, x.dtype, interleaved)
    rotary_dim = cos_full.shape[-1]
    x_rot, x_pass = _split_rotary(x, rotary_dim)

    out = None
    if fused_rotary_supported(x_rot, rotary_dim, interleaved=interleaved, cos=cos, sin=sin):
        try:
            import torch_npu

            out = torch_npu.npu_rotary_mul(
                x_rot.contiguous(),
                cos_full[None, :, None, :].contiguous(),
                sin_full[None, :, None, :].contiguous(),
                rotary_mode="interleave" if interleaved else "half",
            )
        except RuntimeError as exc:
            record_fallback(
                "apply_rotary_emb",
                "fused kernel raised",
                error=f"{type(exc).__name__}: {exc}",
                dtype=str(x_rot.dtype),
                device=str(x_rot.device),
                rotary_dim=int(rotary_dim),
                interleaved=bool(interleaved),
            )
            out = None
    else:
        record_fallback(
            "apply_rotary_emb",
            "fused precondition not met",
            dtype=str(x_rot.dtype),
            device=str(x_rot.device),
            ndim=int(x_rot.dim()),
            rotary_dim=int(rotary_dim),
            interleaved=bool(interleaved),
        )

    if out is None:
        out = x_rot * cos_full[None, :, None, :] + rotate_half(x_rot, interleaved) * sin_full[None, :, None, :]
    if x_pass.shape[-1]:
        out = torch.cat([out, x_pass], dim=-1)
    return out


def _sniff_forward_args(
    args: Tuple[Any, ...],
    seqlen_offset: Any,
    cu_seqlens: Any,
    max_seqlen: Any,
    kv: Any,
) -> Tuple[Any, Any, Any, Any, Dict[str, str]]:
    """Resolve the extra positional arguments of ``forward`` by type (see module doc)."""
    binding = {
        "kv": "kwarg" if kv is not None else "none",
        "seqlen_offset": "kwarg" if seqlen_offset != 0 else "default",
        "cu_seqlens": "kwarg" if cu_seqlens is not None else "none",
        "max_seqlen": "kwarg" if max_seqlen is not None else "default",
    }
    integers = []
    for arg in args:
        if arg is None:
            continue
        if torch.is_tensor(arg):
            if arg.dim() == 5:  # (batch, seqlen, 2, nheads, headdim)
                if kv is not None:
                    raise TypeError("RotaryEmbedding.forward: `kv` was passed both positionally and by keyword")
                kv = arg
                binding["kv"] = "positional"
            elif arg.dim() == 1:
                if cu_seqlens is not None:
                    raise TypeError(
                        "RotaryEmbedding.forward: `cu_seqlens` was passed both positionally and by keyword"
                    )
                cu_seqlens = arg
                binding["cu_seqlens"] = "positional"
            else:
                raise TypeError(
                    "RotaryEmbedding.forward: unsupported positional tensor of shape "
                    f"{tuple(arg.shape)}; expected a 5-D kv-packed tensor (batch, seqlen, 2, nheads, headdim) "
                    "or a 1-D cu_seqlens."
                )
        elif isinstance(arg, bool) or not isinstance(arg, int):
            raise TypeError(
                f"RotaryEmbedding.forward: unsupported positional argument of type {type(arg).__name__} "
                "(expected a kv-packed tensor, a 1-D cu_seqlens, an int offset or None)."
            )
        else:
            integers.append(arg)

    free_slots = []
    if binding["seqlen_offset"] == "default":
        free_slots.append("seqlen_offset")
    if binding["max_seqlen"] == "default":
        free_slots.append("max_seqlen")
    if len(integers) > len(free_slots):
        raise TypeError(
            f"RotaryEmbedding.forward: {len(integers)} positional integer(s) but only "
            f"{len(free_slots)} free slot(s) ({', '.join(free_slots) or 'none'})."
        )
    for slot, value in zip(free_slots, integers):
        if slot == "seqlen_offset":
            seqlen_offset = value
        else:
            max_seqlen = value
        binding[slot] = "positional"
    return seqlen_offset, cu_seqlens, max_seqlen, kv, binding


class RotaryEmbedding(torch.nn.Module):
    """``flash_attn.layers.rotary.RotaryEmbedding`` equivalent (NPU branch).

    ``device=None`` resolves to :func:`nanotron.npu.device.get_device` (base upstream
    hardcodes ``"cuda"``).  ``forward`` takes ``*args`` and resolves the positional
    arguments by type -- see the module docstring for the rules and for the upstream
    ``kv`` -> ``seqlen_offset`` mis-binding this replaces.
    """

    def __init__(
        self,
        dim: int,
        base: float = 10000.0,
        interleaved: bool = False,
        scale_base: Optional[float] = None,
        pos_idx_in_fp32: bool = True,
        device: Optional[torch.device] = None,
        seq_len_interpolation_factor: Optional[float] = None,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.base = float(base)
        self.interleaved = interleaved
        self.scale_base = scale_base
        self.pos_idx_in_fp32 = pos_idx_in_fp32
        self.seq_len_interpolation_factor = seq_len_interpolation_factor
        self._seq_len_cached = 0
        self._cos_cached: Optional[torch.Tensor] = None
        self._sin_cached: Optional[torch.Tensor] = None
        self._cos_k_cached: Optional[torch.Tensor] = None
        self._sin_k_cached: Optional[torch.Tensor] = None
        self._last_binding: Dict[str, str] = {}
        if device is None:
            device = get_device()
        self.register_buffer("inv_freq", self._compute_inv_freq(device), persistent=False)
        self.register_buffer(
            "scale",
            None if scale_base is None else torch.ones(dim // 2, dtype=torch.float32, device=device),
            persistent=False,
        )

    @property
    def last_forward_binding(self) -> Dict[str, str]:
        """How the arguments of the last :meth:`forward` call were resolved (audit view)."""
        return dict(self._last_binding)

    def _compute_inv_freq(self, device: Optional[torch.device] = None) -> torch.Tensor:
        return 1.0 / (self.base ** (torch.arange(0, self.dim, 2, device=device, dtype=torch.float32) / self.dim))

    def _update_cos_sin_cache(
        self,
        seqlen: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        if (
            seqlen > self._seq_len_cached
            or self._cos_cached is None
            or self._cos_cached.device != device
            or self._cos_cached.dtype != dtype
            or (self.training and self._cos_cached.is_inference())
        ):
            self._seq_len_cached = seqlen
            if self.pos_idx_in_fp32:
                t = torch.arange(seqlen, device=device, dtype=torch.float32)
                inv_freq = (
                    self._compute_inv_freq(device=device) if self.inv_freq.dtype != torch.float32 else self.inv_freq
                )
            else:
                t = torch.arange(seqlen, device=device, dtype=self.inv_freq.dtype)
                inv_freq = self.inv_freq
            if inv_freq.device != device:
                inv_freq = inv_freq.to(device)
            if self.seq_len_interpolation_factor is not None:
                t = t * (1 / self.seq_len_interpolation_factor)
            freqs = torch.outer(t, inv_freq.to(torch.float32))
            if self.scale is None:
                self._cos_cached = torch.cos(freqs).to(dtype)
                self._sin_cached = torch.sin(freqs).to(dtype)
            else:
                power = (
                    torch.arange(seqlen, dtype=self.scale.dtype, device=self.scale.device) - seqlen // 2
                ) / self.scale_base
                scale = self.scale.to(device=power.device) ** power.unsqueeze(-1)
                self._cos_cached = (torch.cos(freqs) * scale).to(dtype)
                self._sin_cached = (torch.sin(freqs) * scale).to(dtype)
                self._cos_k_cached = (torch.cos(freqs) / scale).to(dtype)
                self._sin_k_cached = (torch.sin(freqs) / scale).to(dtype)

    def forward(
        self,
        x: torch.Tensor,
        *args: Any,
        seqlen_offset: int = 0,
        cu_seqlens: Optional[torch.Tensor] = None,
        max_seqlen: Optional[int] = None,
        kv: Optional[torch.Tensor] = None,
    ) -> Any:
        """Rotate ``q`` (and the key half of ``kv``), resolving positional args by type.

        Returns ``(q, kv)`` with ``kv`` stacked as ``(batch, seqlen, 2, nheads, headdim)``,
        or just the rotated ``q`` when no ``kv`` was given and ``x`` is 4-D.
        """
        seqlen_offset, cu_seqlens, max_seqlen, kv, binding = _sniff_forward_args(
            args, seqlen_offset, cu_seqlens, max_seqlen, kv
        )
        self._last_binding = binding
        if isinstance(seqlen_offset, torch.Tensor):
            raise _unsupported("tensor `seqlen_offset`")

        if kv is None:
            if x.dim() == 5:  # qkv-packed (batch, seqlen, 3, nheads, headdim)
                q, k, v = x.unbind(dim=2)
            elif x.dim() == 4:  # NPU-side convenience: rotate q only
                q, k, v = x, None, None
            else:
                raise _unsupported(f"a {x.dim()}-D input without `kv`")
        else:
            if x.dim() != 4 or kv.dim() != 5:
                raise ValueError(
                    "RotaryEmbedding.forward: expected q of shape (batch, seqlen, nheads, headdim) and kv of "
                    f"shape (batch, seqlen, 2, nheads, headdim), got {tuple(x.shape)} and {tuple(kv.shape)}"
                )
            q = x
            k, v = kv.unbind(dim=2)

        seqlen = q.shape[1]
        cache_len = seqlen + int(seqlen_offset)
        if max_seqlen is not None:
            cache_len = max(cache_len, int(max_seqlen))
        self._update_cos_sin_cache(cache_len, device=q.device, dtype=q.dtype)
        cos_k = self._cos_cached if self.scale is None else self._cos_k_cached
        sin_k = self._sin_cached if self.scale is None else self._sin_k_cached

        q_out = apply_rotary_emb(
            q,
            self._cos_cached,
            self._sin_cached,
            interleaved=self.interleaved,
            inplace=True,
            seqlen_offsets=seqlen_offset,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
        )
        if k is None:
            return q_out
        k_out = apply_rotary_emb(
            k,
            cos_k,
            sin_k,
            interleaved=self.interleaved,
            inplace=True,
            seqlen_offsets=seqlen_offset,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
        )
        return q_out, torch.stack((k_out, v), dim=2)
