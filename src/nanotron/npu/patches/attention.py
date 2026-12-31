"""P19 -- ``nn/attention.py::ALL_ATTENTION_FUNCTIONS`` value replacement (W15).

Target
------
``src/nanotron/nn/attention.py::ALL_ATTENTION_FUNCTIONS`` -- **DICT-VALUE**: four of the
six entries get a new value, **the keys (and their order) are never touched**
(plan §1.4 row P19).  ``AttentionImplementation = Literal[tuple(keys)]`` is computed at
import time and ``config/models_config.py`` only tests membership, so a key change would
silently invalidate configs -- hence the hard ``keys unchanged`` assertion in :func:`apply`.

Replacements
------------
=========================  ==============================================================
key                        NPU value
=========================  ==============================================================
``flex_attention``         :func:`npu_dense_attention_forward` (dense SDPA, no Triton)
``ring_flash_triton``      ``NotImplementedError`` raiser
``ring``                   ``NotImplementedError`` raiser
``llama3_ring_attention``  ``NotImplementedError`` raiser
=========================  ==============================================================

``flash_attention_2`` and ``sdpa`` keep their upstream values (the former is served by the
W07/W10 ``flash_attn`` shim, the latter is already a dense path).

Why flex -> dense SDPA
----------------------
``torch.nn.attention.flex_attention`` is a Triton-compiled path; the NPU side has no
equivalent in P1 (plan §3: ring attention / flex block masks are not restored).  The
dense ``scaled_dot_product_attention`` path that already exists in the same module
(``sdpa_attention_forward``) is numerically the same operation, so the entry is routed
there instead of raising.

What this entry deliberately does **not** do
--------------------------------------------
Document masking (``flex_attention_mask="document"``, ``document_ids`` / ``position_ids``)
needs the dense document mask that **W14 / P16** owns (``_dense_causal_document_mask`` in
``Qwen2Attention.forward``, which early-returns before this table).  Silently falling back
to plain causal attention would produce wrong numbers for multi-document batches, so this
entry raises :class:`NotImplementedError` instead of downgrading silently.
"""

from __future__ import annotations

import importlib
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

from nanotron.npu import coverage as _coverage
from nanotron.npu.patches import PatchError, require_npu_opt_in

__all__ = [
    "PATCH_ID",
    "TARGET_MODULE",
    "TABLE_NAME",
    "FLEX_KEY",
    "RING_KEYS",
    "REPLACED_KEYS",
    "npu_dense_attention_forward",
    "ring_not_implemented",
    "apply",
    "is_applied",
]

PATCH_ID = "P19"
TARGET_MODULE = "nanotron.nn.attention"
TABLE_NAME = "ALL_ATTENTION_FUNCTIONS"

FLEX_KEY = "flex_attention"
#: the three ring / context-parallel dispatch keys that are not restored on NPU (plan §3).
RING_KEYS: Tuple[str, ...] = ("ring_flash_triton", "ring", "llama3_ring_attention")
#: every key whose value this patch replaces.
REPLACED_KEYS: Tuple[str, ...] = (FLEX_KEY,) + RING_KEYS


def _target_module():
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError as exc:  # pragma: no cover - defensive
        raise PatchError(f"{PATCH_ID}: target module {TARGET_MODULE} is not importable: {exc}") from exc


def ring_not_implemented(key: str) -> Callable[..., Any]:
    """Build the ``NotImplementedError`` raiser installed on a ring dispatch key."""

    def _raise(*args: Any, **kwargs: Any) -> Any:
        _coverage.record_hit(PATCH_ID)  # L3 observability (additive)
        raise NotImplementedError(
            f"ALL_ATTENTION_FUNCTIONS[{key!r}] is not available on Ascend NPU: ring / context-parallel "
            "attention is deliberately not restored in P1 (plan §3). Use 'flash_attention_2' (NPU fused "
            "kernel) or 'sdpa' / 'flex_attention' (dense SDPA) instead."
        )

    _raise.__name__ = f"npu_{key}_not_implemented"
    _raise.__qualname__ = _raise.__name__
    _raise.__doc__ = f"Not restored on NPU: raises NotImplementedError for the {key!r} dispatch key."
    return _raise


def _sliding_window_causal_mask(seq_len: int, sliding_window: int, device: torch.device) -> torch.Tensor:
    """Dense ``[1, 1, seq_len, seq_len]`` bool mask: causal **and** ``q - k <= sliding_window``."""
    positions = torch.arange(seq_len, device=device)
    delta = positions[:, None] - positions[None, :]
    mask = (delta >= 0) & (delta <= sliding_window)
    return mask[None, None, :, :]


def _reject_document_masking(
    flex_attention_mask: Optional[str],
    position_ids: Optional[torch.Tensor],
    document_ids: Optional[torch.Tensor],
) -> None:
    """Fail loudly instead of silently computing plain causal attention for a document batch."""
    if flex_attention_mask == "document" or document_ids is not None or position_ids is not None:
        raise NotImplementedError(
            "ALL_ATTENTION_FUNCTIONS['flex_attention'] on Ascend NPU only implements the dense "
            "causal / explicit-mask / sliding-window paths. Document masking (flex_attention_mask="
            f"{flex_attention_mask!r}, document_ids={'set' if document_ids is not None else None}, "
            f"position_ids={'set' if position_ids is not None else None}) is owned by W14 / P16 "
            "(_dense_causal_document_mask); it is not downgraded silently here."
        )


def npu_dense_attention_forward(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    sliding_window: Optional[int] = None,
    scaling: Optional[float] = None,
    softcap: Optional[float] = None,
    position_ids: Optional[torch.Tensor] = None,
    document_ids: Optional[torch.Tensor] = None,
    flex_attention_mask: Optional[str] = None,
    max_seqlen: Optional[int] = None,
    dropout: float = 0.0,
    **kwargs: Any,
) -> Tuple[torch.Tensor, None]:
    """NPU stand-in for ``flex_attention_forward``: dense ``scaled_dot_product_attention``.

    Accepts the upstream flex call convention used by ``models/qwen.py::CoreAttention``
    (``module, q, k, v, attention_mask`` positionally, everything else by keyword,
    including ``max_seqlen`` which upstream flex swallows through ``**kwargs``).

    Mask resolution:

    ==========================  =====================================================
    input                       behaviour
    ==========================  =====================================================
    ``attention_mask`` given    used as ``attn_mask`` (upstream sdpa semantics)
    ``sliding_window`` given    dense causal band mask built here
    neither                     ``is_causal=True``
    ==========================  =====================================================

    ``softcap`` is accepted and ignored -- upstream sets ``score_mod = None`` as well, so
    the base flex path ignores it too.

    Note on ``attention_mask``: upstream *flex* slices the mask and then never uses it (the
    block mask is rebuilt from ``sliding_window`` / document ids), while upstream *sdpa*
    passes it straight to ``attn_mask``.  This entry follows the **sdpa** semantics: an
    explicitly supplied mask is honoured, because ignoring it would silently attend to
    masked-out positions.

    Returns ``(attn_output, None)`` with ``attn_output`` in ``[batch, seq_len, heads, dim]``
    (same layout as both upstream entries; callers only use element ``[0]``).
    """
    _coverage.record_hit(PATCH_ID)  # L3 observability (additive)
    _reject_document_masking(flex_attention_mask, position_ids, document_ids)

    if flex_attention_mask is not None and flex_attention_mask not in ("causal", "sliding_window"):
        raise ValueError(
            f"Unknown flex_attention_mask type: {flex_attention_mask}. "
            "Supported types are: 'causal', 'sliding_window', 'document'"
        )
    if flex_attention_mask == "sliding_window" and (sliding_window is None or sliding_window <= 0):
        raise ValueError(
            f"For 'sliding_window' mask type, sliding_window must be provided and > 0, got {sliding_window}"
        )

    target = _target_module()
    upstream_sdpa = getattr(target, "sdpa_attention_forward", None)
    if upstream_sdpa is None:  # pragma: no cover - defensive against upstream drift
        raise PatchError(f"{PATCH_ID}: {TARGET_MODULE} no longer provides sdpa_attention_forward()")

    if query.dim() == 3:
        if max_seqlen is None:
            raise ValueError(
                "ALL_ATTENTION_FUNCTIONS['flex_attention'] received a 3-D [b*s, heads, dim] query without "
                "max_seqlen; the dense SDPA path needs it to rebuild the [b, s, heads, dim] layout."
            )
        if attention_mask is None and sliding_window is not None:
            attention_mask = _sliding_window_causal_mask(int(max_seqlen), int(sliding_window), query.device)
        # Delegate: the reshape + SDPA call is exactly upstream's dense path (zero drift).
        return upstream_sdpa(
            module,
            query,
            key,
            value,
            attention_mask,
            max_seqlen,
            dropout=dropout,
            scaling=scaling,
        )

    if query.dim() != 4:
        raise ValueError(
            f"ALL_ATTENTION_FUNCTIONS['flex_attention'] expects a 3-D [b*s, heads, dim] or 4-D "
            f"[b, heads, s, dim] query, got shape {tuple(query.shape)}"
        )

    # 4-D input: already [batch, heads, seq_len, head_dim] (the layout the upstream flex
    # docstring documents).  Mirror upstream sdpa semantics without the view() reshuffle.
    if attention_mask is None and sliding_window is not None:
        attention_mask = _sliding_window_causal_mask(int(query.shape[-2]), int(sliding_window), query.device)
    is_causal = attention_mask is None
    attn_output = torch.nn.functional.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=attention_mask,
        dropout_p=dropout,
        scale=scaling,
        is_causal=is_causal,
        enable_gqa=query.shape[1] != key.shape[1],
    )
    attn_output = attn_output.transpose(1, 2).contiguous()  # [batch, seq_len, heads, dim]
    return attn_output, None


def apply() -> None:
    """Replace the four dispatch values in place; keys and their order stay untouched."""
    require_npu_opt_in(PATCH_ID)
    module = _target_module()
    table: Optional[Dict[str, Any]] = getattr(module, TABLE_NAME, None)
    if not isinstance(table, dict):
        raise PatchError(f"{PATCH_ID}: {TARGET_MODULE}.{TABLE_NAME} is not a dict (got {type(table)!r})")

    missing: List[str] = [key for key in REPLACED_KEYS if key not in table]
    if missing:
        raise PatchError(
            f"{PATCH_ID}: {TARGET_MODULE}.{TABLE_NAME} lost the keys {missing} (upstream drift); "
            "refusing to patch a dispatch table this patch does not fully understand."
        )

    if table[FLEX_KEY] is npu_dense_attention_forward and all(
        getattr(table[key], "__name__", "") == f"npu_{key}_not_implemented" for key in RING_KEYS
    ):
        return  # already applied

    keys_before = list(table.keys())
    originals = {key: table[key] for key in REPLACED_KEYS}
    try:
        table[FLEX_KEY] = npu_dense_attention_forward
        for key in RING_KEYS:
            table[key] = ring_not_implemented(key)
        if list(table.keys()) != keys_before:
            raise PatchError(
                f"{PATCH_ID}: {TABLE_NAME} keys changed while patching "
                f"({keys_before} -> {list(table.keys())}); keys must stay identical."
            )
    except Exception:
        for key, value in originals.items():  # never leave a half-patched table behind
            table[key] = value
        raise


def is_applied() -> bool:
    """True when the four NPU values are the live entries of the dispatch table.

    Safe to call from any process: a target module that cannot be imported (e.g. a CUDA
    process without ``flash_attn``) simply means "not applied".
    """
    try:
        table = getattr(_target_module(), TABLE_NAME, None)
    except PatchError:
        return False
    if not isinstance(table, dict) or FLEX_KEY not in table:
        return False
    return table[FLEX_KEY] is npu_dense_attention_forward and all(
        getattr(table[key], "__name__", "") == f"npu_{key}_not_implemented" for key in RING_KEYS
    )
