"""Torch equivalents of ``flash_attn.bert_padding`` (W05, R05).

Why this module exists
----------------------
``nanotron`` imports ``from flash_attn import bert_padding`` at module level
(``models/llama.py:20``, ``models/starcoder2.py:683`` / ``:963``) and calls
``unpad_input`` / ``pad_input`` around the varlen attention.  flash-attn is CUDA-only,
so on NPU those symbols are provided by the shadow shim of W10, which maps
``sys.modules["flash_attn.bert_padding"]`` to this module.

Semantics mirrored from ``flash_attn.bert_padding`` so call sites can switch between
the two implementations without touching shapes / dtypes::

    unpad_input(hidden_states [b, s, ...], attention_mask [b, s] bool)
        -> (hidden_states [total_nnz, ...], indices [total_nnz] int64,
            cu_seqlens [b + 1] int32, max_seqlen_in_batch int)

    pad_input(hidden_states [total_nnz, ...], indices, batch, seqlen)
        -> hidden_states [batch, seqlen, ...]

Both are plain torch ops (no fused kernel, no flash-attn dependency) and therefore
bitwise-identical on every backend; ``pad_input`` zero-fills the masked-out positions,
exactly like flash-attn.

Note: ``unpad_input`` -> ``pad_input`` is only an identity round-trip when the padded
positions of the input are already zero -- the masked-out rows are dropped by
``unpad_input`` and come back as zeros.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F

__all__ = ["index_first_axis", "unpad_input", "pad_input"]


def index_first_axis(x: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Select the rows of ``x`` given by ``indices`` (the unpad primitive)."""
    return x.index_select(0, indices)


def unpad_input(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
    unused_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Remove the padded tokens from ``hidden_states`` (torch equivalent, R05).

    Args:
        hidden_states: ``[batch, seqlen, ...]``.
        attention_mask: ``[batch, seqlen]`` -- truthy entries are kept.
        unused_mask: accepted for flash-attn >= 2.7 call-site compatibility; the
            "unused token" semantics are **not implemented**, so a non-``None`` value
            raises instead of silently returning wrong numbers.

    Returns:
        ``(unpadded [total_nnz, ...], indices [total_nnz] int64, cu_seqlens [batch + 1]
        int32, max_seqlen_in_batch int)``.
    """
    if unused_mask is not None:
        raise NotImplementedError(
            "nanotron.npu.kernels.bert_padding.unpad_input does not implement flash-attn's "
            "`unused_mask` argument; pass None (or omit it)."
        )
    if hidden_states.shape[:2] != attention_mask.shape:
        raise ValueError(
            "unpad_input: hidden_states "
            f"{tuple(hidden_states.shape[:2])} and attention_mask {tuple(attention_mask.shape)} disagree"
        )

    seqlens_in_batch = attention_mask.sum(dim=-1, dtype=torch.int32)
    indices = torch.nonzero(attention_mask.flatten(), as_tuple=False).flatten()
    max_seqlen_in_batch = int(seqlens_in_batch.max().item()) if seqlens_in_batch.numel() > 0 else 0
    cu_seqlens = F.pad(torch.cumsum(seqlens_in_batch, dim=0, dtype=torch.int32), (1, 0))

    batch_size, seqlen = hidden_states.shape[:2]
    hidden_states = hidden_states.reshape(batch_size * seqlen, *hidden_states.shape[2:])
    hidden_states = index_first_axis(hidden_states, indices)
    return hidden_states, indices, cu_seqlens, max_seqlen_in_batch


def pad_input(hidden_states: torch.Tensor, indices: torch.Tensor, batch: int, seqlen: int) -> torch.Tensor:
    """Inverse of :func:`unpad_input` (torch equivalent, R05).

    Args:
        hidden_states: ``[total_nnz, ...]``.
        indices: ``[total_nnz]`` int64 -- the row positions returned by ``unpad_input``.
        batch: target batch size.
        seqlen: target sequence length.

    Returns:
        ``[batch, seqlen, ...]`` with zeros at every position that was not selected.
    """
    output = torch.zeros(
        batch * seqlen,
        *hidden_states.shape[1:],
        device=hidden_states.device,
        dtype=hidden_states.dtype,
    )
    output.index_copy_(0, indices, hidden_states)
    return output.reshape(batch, seqlen, *hidden_states.shape[1:])
