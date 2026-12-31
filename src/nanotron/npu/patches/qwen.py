"""W14 (qwen half) -- NPU patches for ``nanotron.models.qwen``: P14 / P15 / P16.

Targets (plan §1.4 rows P14-P16)
--------------------------------
=========  ==================  ==========================================================
id         kind                target
=========  ==================  ==========================================================
``P14``    WRAP-PROXY          ``models/qwen.py::Qwen2Model.__init__``
``P15``    **REPL**            ``models/qwen.py::Qwen2Model.forward``
``P16``    **REPL**            ``models/qwen.py::Qwen2Attention.forward``
=========  ==================  ==========================================================

Why each one is needed on NPU
-----------------------------
* **P14 (WRAP-PROXY)** -- ``Qwen2Model.__init__`` builds
  ``P2P(parallel_context.pp_pg, device=torch.device("cuda"))`` (``qwen.py:692``).  This is the
  ``torch.device`` **value form** of v4.1 G-F; ``P2P.__init__`` allocates its metadata
  buffers on that device immediately, so it must already be ``torch.device("npu")`` when
  the constructor runs.  The W11 engine rewrites it with **zero copy** of the upstream body.
* **P15 (REPL)** -- ``Qwen2Model.forward`` (``qwen.py:758-811``, ~54 lines) starts with
  ``if position_ids.numel() > 0:``.  With **PP>1** the non-first pipeline stage receives a
  :class:`~nanotron.parallel.pipeline_parallel.tensor_pointer.TensorPointer`, which has no
  ``numel()`` -- the upstream body would raise ``AttributeError`` before a single tensor is
  computed.  v3 §1.4 row P15 asks exactly for the
  ``if isinstance(position_ids, TensorPointer): cu_seqlens = TensorPointer(group_rank=position_ids.group_rank)``
  branch.  A module-global ``torch`` proxy cannot add a branch, so this is a REPL.
* **P16 (REPL)** -- ``Qwen2Attention.forward`` (``qwen.py:221-264``, ~44 lines) delegates to
  ``self._forward_packed(...)``, whose ``llama3_ring_attention`` / ``flash_attn_varlen_kvpacked_func``
  branches are the **ring / flash-attn** paths.  On NPU the dense backends
  (``_attn_implementation in {"sdpa", "flex_attention"}``) must never reach them, so this
  REPL inserts a **dense early-return** *before* that call: packed qkv -> rotary -> dense
  ``scaled_dot_product_attention`` -> ``o_proj``.  Document masking is **rejected loudly**
  (``NotImplementedError``) instead of being silently downgraded to plain causal attention,
  which would attend across document boundaries and produce wrong numbers.

What P16 deliberately does **not** do
-------------------------------------
* it does **not** restore ring / context-parallel attention -- the ring dispatch keys stay
  ``NotImplementedError`` raisers (P19, W15), and the ring branch inside ``_forward_packed``
  stays reachable but still ends in the ``flash_attn`` shim's ``_flash_attn_varlen_forward``
  ``NotImplementedError``;
* it does **not** implement document masking: ``flex_attention_mask`` containing
  ``"document"``, ``_use_doc_masking=True`` or a ``cu_seqlens`` describing **more than one**
  document all raise :class:`NotImplementedError` (v3 §1.4 row P16 asks for
  ``_dense_causal_document_mask``; this step refuses to ship an unverified mask, so the
  capability is explicitly *not* claimed rather than silently approximated);
* it does **not** support the unpacked (``_use_qkv_packed=False``) rotary layout -- that
  combination raises :class:`NotImplementedError` as well.

REPL drift protection (v4.1 V4-08 / W11b)
-----------------------------------------
``P15`` and ``P16`` copy upstream bodies, so both registry entries pin an
``upstream_fingerprint`` (git blob id of ``nanotron/models/qwen.py`` + AST digest of the
target method).  ``bootstrap.selfcheck`` (``repl-fingerprint-match``) fails fast when the
upstream file / method drifts (C7' / C17').

Activation guard
----------------
Every applier calls :func:`nanotron.npu.patches.require_npu_opt_in` **before** anything
else (including before ``torch`` and ``nanotron.models.qwen`` are imported), so a CUDA/CPU
process that calls ``apply_patch`` is refused with
:class:`~nanotron.npu.patches.PatchError` and nothing is patched.  This module is
**torch-free at import time** (D1 ①, C2' / C4').

Multi-patch module
------------------
This module implements three registry ids, so it exposes the :data:`APPLYERS` mapping
consumed by :func:`nanotron.npu.patches.apply_patch`.
"""

from __future__ import annotations

import importlib
from typing import Any, Callable, Dict, Optional, Tuple

from nanotron.npu import coverage as _coverage
from nanotron.npu.patches import PatchError, require_npu_opt_in

__all__ = [
    "PATCH_IDS",
    "APPLYERS",
    "P14",
    "P15",
    "P16",
    "QWEN_MODULE",
    "DENSE_ATTENTION_IMPLS",
    "UPSTREAM_TARGETS",
    "npu_qwen2_model_forward",
    "npu_qwen2_attention_forward",
    "apply_p14",
    "apply_p15",
    "apply_p16",
    "apply",
    "is_applied",
]


P14 = "P14"
P15 = "P15"
P16 = "P16"

#: registry ids implemented by this module, in apply order.
PATCH_IDS = (P14, P15, P16)

QWEN_MODULE = "nanotron.models.qwen"

#: attention implementations served by the P16 dense early-return (v3 §1.4 row P16).
DENSE_ATTENTION_IMPLS: Tuple[str, ...] = ("sdpa", "flex_attention")

#: Marker attribute stamped on every wrapper installed by this module.
_PATCH_MARK = "__nanotron_npu_patch__"

#: ``patch id -> the upstream object that was replaced / wrapped`` (audit + test evidence).
UPSTREAM_TARGETS: "Dict[str, Any]" = {}


# --------------------------------------------------------------------------- #
# target resolution helpers
# --------------------------------------------------------------------------- #


def _import(module_name: str, patch_id: str):
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:  # pragma: no cover - defensive
        raise PatchError(f"{patch_id}: target module {module_name} is not importable: {exc}") from exc


def _class_attr(module_name: str, class_name: str, attribute: str, patch_id: str) -> Tuple[Any, Any]:
    """Resolve ``module.class.attribute`` and return ``(cls, current_value)``."""
    module = _import(module_name, patch_id)
    cls = getattr(module, class_name, None)
    if cls is None:
        raise PatchError(f"{patch_id}: {module_name} does not provide {class_name}")
    current = getattr(cls, attribute, None)
    if current is None:
        raise PatchError(f"{patch_id}: {class_name} does not provide {attribute}()")
    return cls, current


def _already_applied(obj: Any, patch_id: str) -> bool:
    return getattr(obj, _PATCH_MARK, None) == patch_id


# --------------------------------------------------------------------------- #
# P14 -- Qwen2Model.__init__ (WRAP-PROXY)
# --------------------------------------------------------------------------- #


def apply_p14() -> None:
    """Route ``Qwen2Model.__init__`` through the W11 proxy (zero copy).

    Covers ``P2P(parallel_context.pp_pg, device=torch.device("cuda"))`` (``qwen.py:692``)
    -- the ``torch.device`` value form (v4.1 G-F).  ``P2P.__init__`` allocates its
    metadata buffers on that device immediately.
    """
    require_npu_opt_in(P14)
    from nanotron.npu.patches._torch_proxy import wrap_call

    module = _import(QWEN_MODULE, P14)
    cls, current = _class_attr(QWEN_MODULE, "Qwen2Model", "__init__", P14)
    if _already_applied(current, P14):
        return
    UPSTREAM_TARGETS[P14] = current

    wrapper = wrap_call(current, module=module)
    setattr(wrapper, _PATCH_MARK, P14)
    wrapper.__nanotron_npu_wrapped__ = current  # type: ignore[attr-defined]
    setattr(cls, "__init__", wrapper)


# --------------------------------------------------------------------------- #
# P15 -- Qwen2Model.forward (REPL, upstream body copied, PP>1 TensorPointer branch)
# --------------------------------------------------------------------------- #


def npu_qwen2_model_forward(self, input_ids, position_ids):
    """NPU replacement of ``nanotron.models.qwen.Qwen2Model.forward``.

    Byte-for-byte the upstream body (``qwen.py:758-811``) **except** for one added branch
    right where upstream does ``if position_ids.numel() > 0:``::

        if isinstance(position_ids, TensorPointer):
            cu_seqlens = TensorPointer(group_rank=position_ids.group_rank)

    With PP>1 the non-first pipeline stage never receives ``position_ids`` data -- it gets a
    :class:`TensorPointer`, which has no ``numel()``, so the upstream body raises
    ``AttributeError`` before anything is computed.  The pointer is forwarded as the
    ``cu_seqlens`` pointer instead (v3 §1.4 row P15).  Everything else -- the cu_seqlens
    computation, the ``llama3_ring_attention`` preparation block, the decoder loop, the final
    norm and the LM head -- is copied verbatim.
    """
    # Imported inside the function on purpose: this module must stay torch-free at import.
    import torch

    from nanotron.parallel.pipeline_parallel.tensor_pointer import TensorPointer

    _coverage.record_hit(P15)  # L3 observability (additive)
    qwen = importlib.import_module(QWEN_MODULE)

    output = self.token_position_embeddings(input_ids=input_ids, position_ids=position_ids)
    # Compute cu_seqlens
    cu_seqlens: Optional[Any] = None
    # P15: the **only** change vs base -- PP>1 hands us a TensorPointer, not data.
    if isinstance(position_ids, TensorPointer):
        cu_seqlens = TensorPointer(group_rank=position_ids.group_rank)
    elif position_ids.numel() > 0:
        start_indices = torch.where(position_ids.view(-1) == 0)[0]
        cu_seqlens = torch.cat(
            [start_indices, torch.tensor([position_ids.numel()], dtype=torch.int32, device=start_indices.device)]
        ).to(torch.int32)

        # llama3 ring attention
        if self.config._attn_implementation == "llama3_ring_attention":
            local_sequence_length = input_ids.shape[1]
            sequence_length = position_ids.shape[1]
            assert (
                sequence_length == local_sequence_length * self.parallel_context.cp_pg.size()
            ), f"sequence_length={sequence_length} must be equal to local_sequence_length={local_sequence_length} * cp_pg.size()={self.parallel_context.cp_pg.size()}"
            assert (
                sequence_length % (2 * self.parallel_context.cp_pg.size()) == 0
            ), f"Sequence length {sequence_length} must be divisible by {2 * self.parallel_context.cp_pg.size()} when using llama3 ring attention"
            (
                cu_seqlens_q,
                cu_seqlens_k,
                max_seqlen_q,
                max_seqlen_k,
                local_k_slice,
            ) = qwen.llama3_flash_attn_prepare_cu_seqlens(
                cu_seqlens,  # global cu_seqlens
                causal=True,
                rank=self.parallel_context.cp_pg.rank(),
                world_size=self.parallel_context.cp_pg.size(),
            )
            cu_seqlens = {
                "cu_seqlens_q": cu_seqlens_q,
                "cu_seqlens_k": cu_seqlens_k,
                "max_seqlen_q": max_seqlen_q,
                "max_seqlen_k": max_seqlen_k,
                "local_k_slice": local_k_slice,
            }

    decoder_states = {
        "hidden_states": output["input_embeds"],
        "position_ids": output["position_ids"],
        "cu_seqlens": cu_seqlens,
    }

    for decoder_layer in self.decoder:
        decoder_states = decoder_layer(**decoder_states)

    hidden_states = self.final_layer_norm(input=decoder_states["hidden_states"])["hidden_states"]

    sharded_logits = self.lm_head(x=hidden_states)["logits"]

    return sharded_logits


def apply_p15() -> None:
    """Replace ``Qwen2Model.forward`` with the NPU version (idempotent)."""
    require_npu_opt_in(P15)
    cls, current = _class_attr(QWEN_MODULE, "Qwen2Model", "forward", P15)
    if current is npu_qwen2_model_forward:
        return  # already applied
    UPSTREAM_TARGETS[P15] = current
    cls.forward = npu_qwen2_model_forward  # type: ignore[assignment]


# --------------------------------------------------------------------------- #
# P16 -- Qwen2Attention.forward (REPL, dense early-return before the ring branch)
# --------------------------------------------------------------------------- #


def _reject_document_masking(module: Any, cu_seqlens: Any) -> None:
    """Fail loudly instead of silently running plain causal attention on a document batch.

    Triggers (v3 §1.4 row P16 asks for ``_dense_causal_document_mask``; this step refuses to
    ship an unverified mask, so document masking is an explicit *unsupported* capability):

    * ``config.flex_attention_mask`` / ``attention.flex_attention_mask`` containing
      ``"document"`` (``"document"`` / ``"sliding_window_document"``);
    * ``config._use_doc_masking is True``;
    * a ``cu_seqlens`` tensor describing **more than one** document (``numel() > 2``) --
      a dense causal mask would let tokens attend across document boundaries.

    ``cu_seqlens`` being a ``TensorPointer`` (PP>1, non-first stage) is *not* a rejection:
    there is nothing to inspect and no document information available on that rank.
    """
    config = getattr(module, "config", None)
    attention = getattr(module, "attention", None)
    flex_mask = getattr(config, "flex_attention_mask", None)
    attention_flex_mask = getattr(attention, "flex_attention_mask", None) if attention is not None else None
    use_doc_masking = bool(getattr(config, "_use_doc_masking", False))

    num_documents: Optional[int] = None
    if cu_seqlens is not None and hasattr(cu_seqlens, "numel"):
        try:
            num_documents = int(cu_seqlens.numel()) - 1
        except Exception:  # pragma: no cover - defensive (e.g. a TensorPointer-like object)
            num_documents = None

    document_requested = (
        use_doc_masking
        or (flex_mask is not None and "document" in str(flex_mask))
        or (attention_flex_mask is not None and "document" in str(attention_flex_mask))
        or (num_documents is not None and num_documents > 1)
    )
    if document_requested:
        raise NotImplementedError(
            "Qwen2Attention dense backend on Ascend NPU does not implement document masking "
            f"(flex_attention_mask={flex_mask!r}, attention.flex_attention_mask={attention_flex_mask!r}, "
            f"_use_doc_masking={use_doc_masking}, documents_in_cu_seqlens={num_documents}). "
            "It is rejected explicitly instead of being silently downgraded to plain causal "
            "attention, which would attend across document boundaries and produce wrong numbers "
            "(v3 §1.4 row P16)."
        )


def _npu_dense_attention(module: Any, qkv: Any, seq_length: int) -> Any:
    """Dense SDPA over the packed ``qkv`` produced by ``module.qkv_proj``.

    Mirrors the prologue of upstream ``_forward_packed`` (split / view / rotary / view) and
    then replaces the ``flash_attn_varlen_kvpacked_func`` / ``llama3_flash_attn_varlen_kvpacked_func``
    call with ``torch.nn.functional.scaled_dot_product_attention``.  Returns
    ``[batch * seq_length, local_num_heads * head_dim]`` -- the exact layout the upstream
    flash-attn branch returns.
    """
    import torch

    from nanotron import distributed as dist

    if not getattr(module, "_use_qkv_packed", False):
        raise NotImplementedError(
            "Qwen2Attention dense backend on Ascend NPU only implements the packed qkv layout "
            "(_use_qkv_packed=True); the unpacked rotary layout is not supported by P16."
        )

    q = qkv[..., : module.local_num_heads * module.head_dim]  # Not contiguous, like flash_attn
    kv = qkv[..., module.local_num_heads * module.head_dim :]
    q = q.view(-1, seq_length, module.local_num_heads, module.head_dim)
    kv = kv.view(-1, seq_length, 2, module.local_num_kv_heads, module.head_dim)

    if module.config.no_rope_layer is None or (module.layer_idx + 1) % module.config.no_rope_layer != 0:
        seqlen_offset = dist.get_rank(module.cp_pg) * seq_length
        q, kv = module.rotary_emb(q, kv, seqlen_offset=seqlen_offset, max_seqlen=seq_length * module.cp_pg_size)
    else:
        module.sliding_window_size = None  # WARNING: upstream skips sliding window for no-rope

    q = q.view(-1, module.local_num_heads, module.head_dim)
    kv = kv.view(-1, 2, module.local_num_kv_heads, module.head_dim)
    key, value = kv[:, 0], kv[:, 1]

    batch_size = q.shape[0] // seq_length
    query = q.view(batch_size, seq_length, module.local_num_heads, module.head_dim).transpose(1, 2).contiguous()
    key = key.view(batch_size, seq_length, module.local_num_kv_heads, module.head_dim).transpose(1, 2).contiguous()
    value = value.view(batch_size, seq_length, module.local_num_kv_heads, module.head_dim).transpose(1, 2).contiguous()

    attention_mask = None
    sliding_window = module.sliding_window_size
    if sliding_window is not None:
        from nanotron.npu.patches.attention import _sliding_window_causal_mask

        attention_mask = _sliding_window_causal_mask(int(seq_length), int(sliding_window), query.device)

    attn_output = torch.nn.functional.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=attention_mask,
        dropout_p=0.0,
        is_causal=attention_mask is None,
        enable_gqa=query.shape[1] != key.shape[1],
    )
    # [b, heads, s, dim] -> [b, s, heads, dim] -> [b*s, heads*dim]
    return attn_output.transpose(1, 2).reshape(-1, module.local_num_heads * module.head_dim)


def npu_qwen2_attention_forward(self, hidden_states, position_ids, cu_seqlens=None):
    """NPU replacement of ``nanotron.models.qwen.Qwen2Attention.forward``.

    The upstream prologue (``seq_length`` / ``position_ids.view(-1)`` / ``qkv_proj``) and
    epilogue (``o_proj`` + the returned dict) are copied verbatim from ``qwen.py:221-264``.

    The one addition is a **dense early-return** placed *before* the ring / flash-attn
    branch (``self._forward_packed(...)``): when ``config._attn_implementation`` is
    ``"sdpa"`` or ``"flex_attention"`` the attention is computed with dense
    ``scaled_dot_product_attention`` and the function returns immediately, so the
    ``llama3_ring_attention`` / ``flash_attn_varlen_kvpacked_func`` branches are never
    reached.  Document masking is rejected explicitly (see :func:`_reject_document_masking`).

    Every other attention implementation keeps the exact upstream behaviour (ring stays
    ``NotImplementedError`` through P19 / the ``flash_attn`` shim).
    """
    _coverage.record_hit(P16)  # L3 observability (additive)
    attn_implementation = self.config._attn_implementation
    dense = attn_implementation in DENSE_ATTENTION_IMPLS
    if dense:
        # Fail fast, before any compute is spent on a batch we cannot serve correctly.
        _reject_document_masking(self, cu_seqlens)

    seq_length = position_ids.shape[1] // self.cp_pg_size  # in CP, position_ids are global
    # Keep original position_ids shape for return, flatten for internal use
    position_ids = position_ids.view(-1)  # [batch_size*seq_length]

    qkv = self.qkv_proj(hidden_states)

    if dense:
        attn_output = _npu_dense_attention(self, qkv, seq_length)
        output = self.o_proj(attn_output)
        # Return original position_ids shape
        return {"hidden_states": output, "position_ids": position_ids.view(-1, seq_length)}

    if self._use_qkv_packed:
        attn_output = self._forward_packed(qkv, seq_length, position_ids, cu_seqlens)
    output = self.o_proj(attn_output)
    # Return original position_ids shape
    return {"hidden_states": output, "position_ids": position_ids.view(-1, seq_length)}


def apply_p16() -> None:
    """Replace ``Qwen2Attention.forward`` with the NPU version (idempotent)."""
    require_npu_opt_in(P16)
    cls, current = _class_attr(QWEN_MODULE, "Qwen2Attention", "forward", P16)
    if current is npu_qwen2_attention_forward:
        return  # already applied
    UPSTREAM_TARGETS[P16] = current
    cls.forward = npu_qwen2_attention_forward  # type: ignore[assignment]


# --------------------------------------------------------------------------- #
# applier wiring
# --------------------------------------------------------------------------- #

#: registry id -> applier, consumed by :func:`nanotron.npu.patches.apply_patch`.
APPLYERS: "Dict[str, Callable[[], None]]" = {
    P14: apply_p14,
    P15: apply_p15,
    P16: apply_p16,
}


def apply(patch_id: Optional[str] = None) -> None:
    """Apply one (or every) patch of this module -- convenience entry point."""
    ids = PATCH_IDS if patch_id is None else (patch_id,)
    for entry_id in ids:
        applier = APPLYERS.get(entry_id)
        if applier is None:
            raise PatchError(f"unknown patch id {entry_id!r} (known: {list(PATCH_IDS)})")
        applier()


#: ``patch id -> (module, class, attribute)`` for :func:`is_applied`.
_TARGETS: "Dict[str, Tuple[str, str, str]]" = {
    P14: (QWEN_MODULE, "Qwen2Model", "__init__"),
    P15: (QWEN_MODULE, "Qwen2Model", "forward"),
    P16: (QWEN_MODULE, "Qwen2Attention", "forward"),
}


def is_applied(patch_id: str) -> bool:
    """True when the NPU version is the live target of ``patch_id``.

    Safe on any process: a target module that cannot be imported simply means "not applied".
    """
    target = _TARGETS.get(patch_id)
    if target is None:
        raise PatchError(f"unknown patch id {patch_id!r} (known: {list(PATCH_IDS)})")
    module_name, class_name, attribute = target
    try:
        _, current = _class_attr(module_name, class_name, attribute, patch_id)
    except PatchError:
        return False
    if patch_id == P15:
        return current is npu_qwen2_model_forward
    if patch_id == P16:
        return current is npu_qwen2_attention_forward
    return _already_applied(current, patch_id)
