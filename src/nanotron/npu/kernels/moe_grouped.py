"""Grouped expert GEMM + token routing for Ascend NPU -- ``grouped_gemm.ops`` (W09, R06).

Location / wiring
-----------------
This module is the NPU implementation behind the ``grouped_gemm.ops`` symbols
(``gmm`` / ``permute`` / ``unpermute``), exposed to shared code by the ``sys.modules``
shadow shim **S9** of W10.  ``src/nanotron/nn/moe.py`` stays byte-identical to base:
its ``try: import grouped_gemm.ops as ops`` then succeeds, and ``GroupedMLP.forward`` /
``Qwen2MoELayer._dispatch_tokens`` / ``._combine_expert_outputs`` call the three symbols
unchanged.

* :func:`gmm` -- expert-grouped GEMM.  Fused ``torch_npu.npu_grouped_matmul``
  (single x / single y, int64 cumsum ``group_list``) wrapped in :class:`_NpuGroupedMatmul`
  because torch_npu 2.14 registers **no** autograd derivative for it.  The per-expert
  ``torch.matmul`` loop is the correctness path and the oracle the fused path is checked
  against; taking it is reported to :mod:`nanotron.npu.fallback` (W04) and is **fatal under
  the default ``strict`` mode** (neither ``record_fallback`` call in :func:`gmm` passes an
  explicit ``escalate=`` decision, so both always escalate).  ``NANOTRON_NPU_FUSED_FALLBACK=record``
  is the documented escape hatch.
* :func:`permute` -- token routing.  ``routing_indices`` is ``[num_tokens, top_k]``
  (int32 in nanotron); rows are sorted **stably** by expert so that the expert blocks are
  contiguous and, inside a block, tokens keep their original order -- the same ordering
  the CUDA kernel produces.  Returns the dispatched rows and the mapping that
  :func:`unpermute` needs.
* :func:`unpermute` -- weighted scatter-back over the ``top_k`` slots of each token.

``grouped_gemm`` (CUDA) wants ``batch_sizes`` on the CPU; the fused NPU op wants the
*cumulative* group list on the device.  :func:`gmm` accepts either and converts, so the
base call site (``num_tokens_per_expert.to("cpu")``) keeps working untouched.
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple, Union

import torch

from nanotron.npu.device import is_npu_available, is_npu_tensor
from nanotron.npu.fallback import record_fallback

__all__ = [
    "gmm",
    "gmm_ref",
    "permute",
    "unpermute",
    "grouped_matmul_supported",
]

_FUSED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
#: ``npu_grouped_matmul`` accepts at most 128 groups.
_MAX_GROUPS = 128


def _unsupported(what: str) -> NotImplementedError:
    return NotImplementedError(f"nanotron.npu.kernels.moe_grouped does not implement {what}.")


def _counts_to_group_list(
    batch_sizes: Union[torch.Tensor, Sequence[int]], device: torch.device
) -> torch.Tensor:
    """Per-expert row counts -> int64 cumsum ``group_list`` on ``device``.

    The conversion stays on the accelerator: the counts are never copied back to the
    host in the forward path (``grouped_gemm`` on CUDA instead requires CPU counts).
    """
    counts = batch_sizes if torch.is_tensor(batch_sizes) else torch.tensor(list(batch_sizes))
    if counts.device != device:
        counts = counts.to(device)
    return torch.cumsum(counts.to(torch.int64), dim=0)


def _counts_list(batch_sizes: Union[torch.Tensor, Sequence[int]]) -> List[int]:
    return [int(v) for v in (batch_sizes.tolist() if torch.is_tensor(batch_sizes) else list(batch_sizes))]


def _validate_gmm(
    a: torch.Tensor,
    b: torch.Tensor,
    batch_sizes: Union[torch.Tensor, Sequence[int]],
    trans_a: bool,
    trans_b: bool,
) -> Tuple[torch.Tensor, torch.Tensor, List[int]]:
    if a.dim() != 2:
        raise _unsupported(f"a {a.dim()}-D left matrix (expected [rows, k])")
    if b.dim() != 3:
        raise _unsupported(f"a {b.dim()}-D expert weight (expected [num_experts, k, n])")
    counts = _counts_list(batch_sizes)
    if len(counts) != b.shape[0]:
        raise ValueError(f"batch_sizes has {len(counts)} entries but there are {b.shape[0]} experts")
    if any(c < 0 for c in counts):
        raise ValueError(f"batch_sizes must be non-negative, got {counts}")
    if sum(counts) != a.shape[0]:
        raise ValueError(f"batch_sizes sums to {sum(counts)} but the left matrix has {a.shape[0]} rows")
    a_eff = a.t() if trans_a else a
    b_eff = b.transpose(1, 2) if trans_b else b
    if a_eff.shape[1] != b_eff.shape[1]:
        raise ValueError(
            f"inner dimensions disagree: a={tuple(a_eff.shape)} (trans_a={trans_a}) vs "
            f"b={tuple(b_eff.shape)} (trans_b={trans_b})"
        )
    return a_eff, b_eff, counts


def grouped_matmul_supported(a: torch.Tensor, b: torch.Tensor, num_experts: int) -> bool:
    """Cheap precondition check for ``torch_npu.npu_grouped_matmul``."""
    if not is_npu_available() or not is_npu_tensor(a) or not is_npu_tensor(b):
        return False
    if a.dtype not in _FUSED_DTYPES or b.dtype != a.dtype:
        return False
    if not (1 <= num_experts <= _MAX_GROUPS):
        return False
    if a.dim() != 2 or b.dim() != 3:
        return False
    return True


def _npu_grouped_gemm_forward(x: torch.Tensor, weight: torch.Tensor, group_list: torch.Tensor) -> torch.Tensor:
    """Single-call expert-grouped GEMM (``split_item=3``: single x, single y)."""
    import torch_npu  # local import: only reached on the NPU branch

    return torch_npu.npu_grouped_matmul(
        [x],
        [weight],
        group_list=group_list,
        split_item=3,
        group_type=0,
        group_list_type=0,
        output_dtype=x.dtype,
    )[0]


class _NpuGroupedMatmul(torch.autograd.Function):
    """Autograd wrapper around ``torch_npu.npu_grouped_matmul``.

    torch_npu 2.14 has no autograd kernel for the grouped GEMM (the forward runs but
    produces no gradients), so the backward is explicit:

    * ``dX`` = grouped GEMM of ``dY`` with the transposed expert weights (same
      ``group_list``, no host synchronisation);
    * ``dW`` = per-expert ``x_e^T @ dy_e``; the rows are sorted by expert, so the block
      boundaries come from ``group_list`` (read on the host in the backward pass only).
    """

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, weight: torch.Tensor, group_list: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x, weight, group_list)
        return _npu_grouped_gemm_forward(x, weight, group_list)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        x, weight, group_list = ctx.saved_tensors
        grad_output = grad_output.contiguous()

        grad_x = _npu_grouped_gemm_forward(grad_output, weight.transpose(1, 2).contiguous(), group_list)

        grad_weight = torch.zeros_like(weight)
        end_offsets = group_list.detach().to("cpu").tolist()
        start = 0
        previous = 0
        for expert, end in enumerate(end_offsets):
            count = int(end) - previous
            previous = int(end)
            if count > 0:
                grad_weight[expert] = x[start : start + count].t() @ grad_output[start : start + count]
            start += count
        return grad_x, grad_weight, None


def gmm_ref(
    a: torch.Tensor,
    b: torch.Tensor,
    batch_sizes: Union[torch.Tensor, Sequence[int]],
    trans_a: bool = False,
    trans_b: bool = False,
) -> torch.Tensor:
    """Per-expert ``torch.matmul`` reference (autograd-native, never fused, never recorded)."""
    a_eff, b_eff, counts = _validate_gmm(a, b, batch_sizes, trans_a, trans_b)
    chunks = []
    start = 0
    for expert, count in enumerate(counts):
        if count == 0:
            continue
        chunks.append(torch.matmul(a_eff[start : start + count], b_eff[expert]))
        start += count
    if not chunks:
        return a_eff.new_zeros((0, b_eff.shape[-1]))
    return torch.cat(chunks, dim=0)


def gmm(
    a: torch.Tensor,
    b: torch.Tensor,
    batch_sizes: Union[torch.Tensor, Sequence[int]],
    trans_a: bool = False,
    trans_b: bool = False,
    c: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``grouped_gemm.ops.gmm`` equivalent (NPU branch).

    Args:
        a: ``[total_rows, k]`` (or ``[k, total_rows]`` with ``trans_a=True``).
        b: ``[num_experts, k, n]`` (or ``[num_experts, n, k]`` with ``trans_b=True``).
        batch_sizes: per-expert row counts (``[num_experts]``, CPU or device tensor, or a
            plain sequence).  ``grouped_gemm`` requires it on the CPU; this
            implementation accepts both and converts to the device cumsum the fused op
            wants.
        trans_a / trans_b: transpose the corresponding operand first.
        c: out-variant of ``grouped_gemm`` -- not implemented.

    Returns:
        ``[total_rows, n]``.
    """
    if c is not None:
        raise _unsupported("the out-variant argument `c` of grouped_gemm.ops.gmm")
    a_eff, b_eff, counts = _validate_gmm(a, b, batch_sizes, trans_a, trans_b)
    details = dict(
        dtype=str(a_eff.dtype),
        device=str(a_eff.device),
        num_experts=len(counts),
        rows=int(a_eff.shape[0]),
        k=int(a_eff.shape[1]),
        n=int(b_eff.shape[-1]),
    )
    if grouped_matmul_supported(a_eff, b_eff, len(counts)):
        group_list = _counts_to_group_list(batch_sizes, a_eff.device)
        try:
            return _NpuGroupedMatmul.apply(a_eff.contiguous(), b_eff.contiguous(), group_list)
        except Exception as exc:  # noqa: BLE001 - the torch path below is the correctness path
            record_fallback("gmm", "fused kernel raised", error=f"{type(exc).__name__}: {exc}", **details)
    else:
        record_fallback("gmm", "fused precondition not met", **details)
    return gmm_ref(a, b, batch_sizes, trans_a=trans_a, trans_b=trans_b)


def permute(x: torch.Tensor, indices: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """``grouped_gemm.ops.permute`` equivalent.

    Args:
        x: ``[num_tokens, hidden_size]``.
        indices: ``[num_tokens, top_k]`` expert id per (token, slot); int32 in nanotron.

    Returns:
        ``(dispatched_inputs, inverse_permute_mapping)`` where ``dispatched_inputs`` is
        ``[num_tokens * top_k, hidden_size]`` sorted by expert (stably, so tokens keep
        their order inside an expert block) and ``inverse_permute_mapping`` maps a
        dispatched row back to its flat ``token * top_k + slot`` position.
    """
    if x.dim() != 2:
        raise _unsupported(f"a {x.dim()}-D token matrix (expected [num_tokens, hidden_size])")
    if indices.dim() != 2:
        raise _unsupported(f"{indices.dim()}-D routing indices (expected [num_tokens, top_k])")
    if indices.shape[0] != x.shape[0]:
        raise ValueError(
            f"routing indices describe {indices.shape[0]} tokens but x has {x.shape[0]} rows"
        )
    top_k = indices.shape[1]
    flattened = indices.flatten()
    # ``stable`` keeps the original token order inside each expert group, exactly like the
    # CUDA kernel's sort semantics.
    inverse_permute_mapping = torch.argsort(flattened, stable=True)
    dispatched_inputs = x.index_select(0, (inverse_permute_mapping // top_k).to(torch.int64))
    return dispatched_inputs, inverse_permute_mapping


def unpermute(
    expert_outputs: torch.Tensor,
    inverse_mapping: torch.Tensor,
    routing_weights: torch.Tensor,
) -> torch.Tensor:
    """``grouped_gemm.ops.unpermute`` equivalent.

    Scatters the dispatched rows back to their original ``(token, slot)`` position,
    weights them with the routing probabilities and sums over ``top_k``.  The weighting
    is done in fp32 and cast back to the token dtype, like the CUDA kernel.
    """
    if expert_outputs.dim() != 2:
        raise _unsupported(f"a {expert_outputs.dim()}-D expert output (expected [rows, hidden_size])")
    if routing_weights.dim() != 2:
        raise _unsupported(f"{routing_weights.dim()}-D routing weights (expected [num_tokens, top_k])")
    num_tokens, top_k = routing_weights.shape
    if inverse_mapping.numel() != num_tokens * top_k:
        raise ValueError(
            f"inverse_mapping has {inverse_mapping.numel()} entries but "
            f"routing_weights describes {num_tokens} x {top_k} slots"
        )
    if expert_outputs.shape[0] != inverse_mapping.numel():
        raise ValueError(
            f"expert_outputs has {expert_outputs.shape[0]} rows but the mapping describes "
            f"{inverse_mapping.numel()} slots"
        )
    mapping = inverse_mapping.to(torch.int64)
    flat_weights = routing_weights.flatten().to(torch.float32)
    weighted = expert_outputs.to(torch.float32) * flat_weights[mapping][:, None]
    combined = torch.zeros(
        num_tokens,
        expert_outputs.shape[-1],
        dtype=expert_outputs.dtype,
        device=expert_outputs.device,
    )
    return torch.index_add(combined, 0, mapping // top_k, weighted.to(expert_outputs.dtype))
