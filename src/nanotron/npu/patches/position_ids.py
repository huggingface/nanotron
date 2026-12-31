"""P62-P67 -- ``position_ids`` threading for the NPU **generation** path (REPL).

Why this module exists
----------------------
``nanotron/generation/decode.py`` calls the model with ``position_ids`` in **all three**
generation call sites (``decode.py:297`` / ``:309`` / ``:619``)::

    position_ids = get_position_ids(batch_generated_ids, tokenizer)   # decode.py:308
    sharded_logits = model(input_ids=batch_generated_ids, position_ids=position_ids)
    sharded_logits = sharded_logits.view(*position_ids.shape, -1)    # decode.py:314

but the upstream model entry point never accepted the argument::

    src/nanotron/models/llama.py:907   LlamaModel.forward(self, input_ids, input_mask)
    src/nanotron/models/llama.py:914   LlamaModel.forward_with_hidden_states(self, input_ids, input_mask)

so every text generation run dies with
``TypeError: LlamaModel.forward() got an unexpected keyword argument 'position_ids'``
(``decode.py:309``).  The feature is *half wired* upstream: the rotary layer already
supports it --

* ``llama.py:92-123`` ``RotaryEmbedding.forward(self, x, position_ids)`` --
  ``position_ids is None`` -> ``self.freqs_cis[None, :seq_length, None, :]``,
  otherwise -> ``self.freqs_cis[position_ids][:, :, None, :]``;
* ``llama.py:147-165`` ``LlamaRotaryEmbedding.forward(self, x, position_ids)`` -- builds
  ``cos`` / ``sin`` from ``position_ids``;

-- but nothing between the model entry point and that call ever passes it down.

What this module does (option "b": real wiring, never a shim that drops the argument)
------------------------------------------------------------------------------------
Six REPL entries copy the upstream bodies and add ``position_ids`` as an **optional**
parameter, threading it to the rotary call:

============  ==========================================================  ==============
id            target (``nanotron/models/llama.py``)                       change
============  ==========================================================  ==============
``P62``       ``LlamaModel.forward``                                      + ``position_ids`` (and optional ``input_mask``)
``P63``       ``LlamaModel.forward_with_hidden_states``                   + ``position_ids``, forwarded to every decoder block
``P64``       ``LlamaDecoderLayer.forward``                               + ``position_ids``
``P65``       ``LlamaDecoderLayer._core_forward``                         + ``position_ids`` -> ``self.attn``
``P66``       ``CausalSelfAttention.forward``                             + ``position_ids``
``P67``       ``CausalSelfAttention._forward_training``                   + ``position_ids`` -> **the rotary call**
============  ==========================================================  ==============

**Training path is untouched**: every training call passes ``position_ids=None``
(``LlamaForTraining.forward`` -> ``self.model(input_ids=..., input_mask=...)``,
``llama.py:1067-1070``), and with ``None`` every copied body executes exactly the
upstream statements -- including ``_forward_training``'s
``self.flash_rotary_embedding(query_states, kv=key_value_states)`` (``llama.py:683``).

The PipelineBlock obstacle (why ``P63`` bypasses it, and when it refuses)
-----------------------------------------------------------------------
A decoder block is a ``PipelineBlock`` whose ``forward(**kwargs)`` asserts an **exact**
key set (``parallel/pipeline_parallel/block.py:69-71``)::

    assert self.module_input_keys == set(kwargs.keys())

and its ``module_input_keys`` is ``{"hidden_states", "sequence_mask"}`` (``llama.py:866``).
Carrying ``position_ids`` through that call would therefore require editing an **upstream**
file, which this project forbids.  ``P63`` therefore calls the block's own module
(``block.pp_block``) directly -- **only** in the ``position_ids is not None`` branch, and
**only** when the block really computes on this rank and both inputs are real tensors.
Anything else (PP > 1, ``TensorPointer`` inputs, a block that is not built here) raises
``NotImplementedError`` -- the argument is never silently dropped.

int32 ``position_ids`` (the trap)
---------------------------------
``decode.get_position_ids`` returns **int32** (``decode.py:182``) while
``RotaryEmbedding.forward`` indexes ``self.freqs_cis[position_ids]`` (advanced indexing).
Measured on this branch: int32 index tensors are accepted by torch 2.14 on **both** CPU and
NPU (``torch_npu`` 2.14), but the accepted index dtypes are a version-dependent detail, so
``_as_long_position_ids`` normalises to ``torch.long`` at the single NPU entry point.  The
**shape** ``[batch_size, seq_length]`` is preserved (``decode.py:314`` uses
``position_ids.shape`` for the logits view), and no value is changed.

Missing ``input_mask`` (second upstream gap)
-------------------------------------------
The generation call sites pass **no** ``input_mask`` at all (``decode.py:297`` / ``:309`` /
``:619``), while ``LlamaModel.forward`` declares it as a required positional parameter.
``P62`` / ``P63`` therefore make ``input_mask`` optional and derive
``torch.ones_like(input_ids, dtype=torch.bool)`` when it is absent -- i.e. every token of
the row participates in attention, which is exactly the situation ``get_position_ids`` was
written for ("positions before the last padding token are forced to 0").  The derived mask
is logged once.  Training never hits this branch (it always passes ``input_mask``).

KV cache stays unsupported
--------------------------
``decode.py:293-294`` raises ``NotImplementedError`` for ``use_cache=True`` before the model
is called, and ``CausalSelfAttention.forward``'s ``store is not None`` branch
(``_forward_inference``) is unchanged.  ``P66`` explicitly refuses ``position_ids`` on that
branch instead of ignoring it.

REPL drift protection (v4.1 V4-08 / W11b)
-----------------------------------------
All six entries are ``kind="REPL"`` and pin an ``upstream_fingerprint``;
``bootstrap.selfcheck`` (``repl-fingerprint-match``) fails fast when the upstream file or
function drifts.

Activation guard
----------------
Every applier calls :func:`nanotron.npu.patches.require_npu_opt_in` **before** anything
else, so a CUDA/CPU process is refused without importing ``torch`` or the target module.
This module is **torch-free at import time** (D1 (1), C2' / C4').

Branch-level observability (W4)
-------------------------------
Every REPL keeps its unconditional **entry** counter (``record_hit(P6x)``) and additionally
records a **branch-level** counter (``record_hit("P6x/position_ids")``, see
:data:`BRANCH_HIT_IDS`) **only** when ``position_ids is not None``.  Both are pure counter
bumps: no return value, no argument and no control flow is changed, and
:func:`nanotron.npu.coverage.record_hit` never raises.  The entry counter cannot distinguish
"patch installed and called" from "the ``position_ids`` branch was really taken" -- measured
on this branch a plain **training** run hits P62-P67 -- so only the branch-level counter can,
and :mod:`nanotron.npu.coverage` asserts it must stay **zero** in a training report.
"""

from __future__ import annotations

import importlib
from typing import Any, Callable, Dict, Optional, Tuple

from nanotron.npu import coverage as _coverage
from nanotron.npu.patches import PatchError, require_npu_opt_in

__all__ = [
    "PATCH_IDS",
    "APPLYERS",
    "BRANCH_HIT_SUFFIX",
    "BRANCH_HIT_IDS",
    "P62",
    "P63",
    "P64",
    "P65",
    "P66",
    "P67",
    "LLAMA_MODULE",
    "UPSTREAM_TARGETS",
    "POSITION_IDS_PARAM",
    "npu_llama_model_forward",
    "npu_llama_model_forward_with_hidden_states",
    "npu_llama_decoder_layer_forward",
    "npu_llama_decoder_layer_core_forward",
    "npu_causal_self_attention_forward",
    "npu_causal_self_attention_forward_training",
    "apply_p62",
    "apply_p63",
    "apply_p64",
    "apply_p65",
    "apply_p66",
    "apply_p67",
    "apply",
    "is_applied",
]


P62 = "P62"
P63 = "P63"
P64 = "P64"
P65 = "P65"
P66 = "P66"
P67 = "P67"

#: registry ids implemented by this module, in apply order.
PATCH_IDS = (P62, P63, P64, P65, P66, P67)

LLAMA_MODULE = "nanotron.models.llama"

#: the single keyword every patched signature gained.
POSITION_IDS_PARAM = "position_ids"

#: Suffix of the **branch-level** hit ids (see :data:`BRANCH_HIT_IDS`).
BRANCH_HIT_SUFFIX = "/" + POSITION_IDS_PARAM

#: ``patch id -> branch-level hit id`` (``"P62" -> "P62/position_ids"``).
#:
#: Why a second, *narrower* counter exists (W4)
#: -------------------------------------------
#: The **entry** counter (``record_hit(P62)`` ... ``record_hit(P67)``) sits at the very top
#: of each REPL body and therefore fires on **every** call -- including a training run, where
#: ``position_ids`` is always ``None``.  Measured on this branch: a pure training run records
#: hits for P62-P67, so the entry counter can **not** answer the only question these six ids
#: actually carry risk for: *was the ``position_ids`` branch really taken?*
#:
#: The branch-level counter answers exactly that: it is recorded **only** when the REPL really
#: entered the ``position_ids is not None`` branch.  It is purely additive (a counter bump, no
#: return value / argument / exception is changed) and it is consumed by
#: :mod:`nanotron.npu.coverage`, which asserts that a **training** report must show **zero**
#: branch hits.
#:
#: The id format ``"<patch id>/position_ids"`` is machine-parsable: it is the registry id, a
#: single ``/`` and the keyword name -- see ``coverage.POSITION_IDS_BRANCH_SUFFIX``.
BRANCH_HIT_IDS: "Dict[str, str]" = {patch_id: f"{patch_id}{BRANCH_HIT_SUFFIX}" for patch_id in PATCH_IDS}

#: Marker attribute stamped on nothing here (plain REPL replacement) -- kept for parity with
#: the other appliers' audit helpers.
_PATCH_MARK = "__nanotron_npu_patch__"

#: ``patch id -> the upstream object that was replaced`` (audit + test evidence).
UPSTREAM_TARGETS: "Dict[str, Any]" = {}

#: ``patch id -> (class name, attribute)`` -- the six REPL targets.
TARGETS: "Dict[str, Tuple[str, str]]" = {
    P62: ("LlamaModel", "forward"),
    P63: ("LlamaModel", "forward_with_hidden_states"),
    P64: ("LlamaDecoderLayer", "forward"),
    P65: ("LlamaDecoderLayer", "_core_forward"),
    P66: ("CausalSelfAttention", "forward"),
    P67: ("CausalSelfAttention", "_forward_training"),
}

#: ``patch id -> the replacement function``.
_REPLACEMENTS: "Dict[str, Any]" = {}

#: set once the derived-``input_mask`` branch has been explained in the log.
_DERIVED_MASK_LOGGED = False


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def _import_llama(patch_id: str):
    try:
        return importlib.import_module(LLAMA_MODULE)
    except ImportError as exc:  # pragma: no cover - defensive
        raise PatchError(f"{patch_id}: target module {LLAMA_MODULE} is not importable: {exc}") from exc


def _class_attr(patch_id: str) -> Tuple[Any, Any]:
    class_name, attribute = TARGETS[patch_id]
    module = _import_llama(patch_id)
    cls = getattr(module, class_name, None)
    if cls is None:
        raise PatchError(f"{patch_id}: {LLAMA_MODULE} does not provide {class_name}")
    current = getattr(cls, attribute, None)
    if current is None:
        raise PatchError(f"{patch_id}: {class_name} does not provide {attribute}()")
    return cls, current


def _as_long_position_ids(position_ids: Any) -> Any:
    """Validate + normalise ``position_ids`` (int32 -> int64), shape preserved.

    ``decode.get_position_ids`` returns ``torch.int32`` (``decode.py:182``); advanced
    indexing (``self.freqs_cis[position_ids]``, ``llama.py:120``) accepts int32 on torch
    2.14 CPU *and* NPU, but the accepted index dtypes are a version detail, so the single
    NPU entry point normalises to ``torch.long``.  ``decode.py:314`` only uses
    ``position_ids.shape`` (``[batch_size, seq_length]``), which is preserved here.
    """
    import torch

    if not isinstance(position_ids, torch.Tensor):
        raise TypeError(
            f"position_ids must be a torch.Tensor, got {type(position_ids).__name__} "
            "(decode.py passes the tensor returned by get_position_ids)"
        )
    if position_ids.dim() != 2:
        raise ValueError(
            "position_ids must be [batch_size, seq_length] -- decode.py:314 does "
            f"sharded_logits.view(*position_ids.shape, -1); got {tuple(position_ids.shape)}"
        )
    if position_ids.dtype != torch.long:
        position_ids = position_ids.to(dtype=torch.long)
    return position_ids


def _derive_input_mask(input_ids: Any) -> Any:
    """``input_mask=None`` (generation) -> ``ones_like(input_ids, dtype=bool)``.

    ``decode.py`` never passes ``input_mask`` (``:297`` / ``:309`` / ``:619``); the derived
    all-true mask keeps every token of the row inside one causal document, which is what
    ``get_position_ids`` assumes (pads stay in the sequence and are forced to position 0).
    """
    global _DERIVED_MASK_LOGGED

    import torch

    from nanotron.parallel.pipeline_parallel.tensor_pointer import TensorPointer

    if isinstance(input_ids, TensorPointer):
        raise NotImplementedError(
            "P62/P63: input_mask=None with a TensorPointer input_ids (PP > 1) is not "
            "supported -- pass input_mask explicitly. Nothing was patched around it."
        )
    mask = torch.ones_like(input_ids, dtype=torch.bool)
    if not _DERIVED_MASK_LOGGED:
        _DERIVED_MASK_LOGGED = True
        import logging as _stdlib_logging

        _stdlib_logging.getLogger("nanotron.npu.patches.position_ids").info(
            "nanotron.npu: generation called the model without input_mask (upstream "
            "decode.py:297/:309/:619); derived an all-true sequence_mask for "
            f"input_ids {tuple(input_ids.shape)}"
        )
    return mask


def _call_decoder_block_with_position_ids(block: Any, hidden_encoder_states: Dict[str, Any], position_ids: Any):
    """Call one decoder ``PipelineBlock``'s own module with ``position_ids``.

    ``PipelineBlock.forward`` asserts an exact key set (``block.py:69-71``) and
    ``module_input_keys == {"hidden_states", "sequence_mask"}`` (``llama.py:866``), so the
    argument cannot travel through it without editing an upstream file.  This helper calls
    ``block.pp_block`` directly and **refuses** (never silently drops) when the block does
    not compute on this rank or when an input is a ``TensorPointer``.
    """
    from nanotron.parallel.pipeline_parallel.tensor_pointer import TensorPointer

    hidden_states = hidden_encoder_states["hidden_states"]
    sequence_mask = hidden_encoder_states["sequence_mask"]
    for name, value in (("hidden_states", hidden_states), ("sequence_mask", sequence_mask)):
        if isinstance(value, TensorPointer):
            raise NotImplementedError(
                f"P63: cannot thread position_ids through a pipeline-parallel block "
                f"({name} is a TensorPointer). position_ids is single-card only; "
                "nothing was dropped."
            )

    module = getattr(block, "pp_block", None)
    if module is None:
        raise NotImplementedError(
            "P63: this decoder PipelineBlock has no local pp_block (PP > 1 or not built on "
            "this rank), so position_ids cannot be threaded. Nothing was dropped."
        )

    declared = set(getattr(block, "module_input_keys", ()) or ())
    if declared != {"hidden_states", "sequence_mask"}:
        raise PatchError(
            f"P63: unexpected decoder block module_input_keys {sorted(declared)} "
            "(expected {'hidden_states', 'sequence_mask'})"
        )

    output = module(hidden_states=hidden_states, sequence_mask=sequence_mask, position_ids=position_ids)
    if not isinstance(output, dict) or set(output) != {"hidden_states", "sequence_mask"}:
        raise PatchError(
            "P63: patched decoder layer must return {'hidden_states', 'sequence_mask'}, "
            f"got {sorted(output) if isinstance(output, dict) else type(output).__name__}"
        )
    return output


# --------------------------------------------------------------------------- #
# P62 -- LlamaModel.forward (REPL)
# --------------------------------------------------------------------------- #


def npu_llama_model_forward(self, input_ids, input_mask=None, position_ids=None):
    """NPU replacement of ``llama.LlamaModel.forward`` (``llama.py:907-912``).

    Upstream body is a single delegating call; the only change is that ``input_mask`` and
    ``position_ids`` became optional and are forwarded verbatim.
    """
    _coverage.record_hit(P62)
    if position_ids is not None:
        # branch-level counter (additive): the entry counter above fires on every call, this
        # one only when the position_ids branch is really taken -- see BRANCH_HIT_IDS.
        _coverage.record_hit(BRANCH_HIT_IDS[P62])
    return self.forward_with_hidden_states(input_ids=input_ids, input_mask=input_mask, position_ids=position_ids)[0]


# --------------------------------------------------------------------------- #
# P63 -- LlamaModel.forward_with_hidden_states (REPL)
# --------------------------------------------------------------------------- #


def npu_llama_model_forward_with_hidden_states(self, input_ids, input_mask=None, position_ids=None):
    """NPU replacement of ``llama.LlamaModel.forward_with_hidden_states`` (``llama.py:914-936``).

    Byte-for-byte the upstream body, plus:

    * ``input_mask`` optional (generation never passes it -> derived all-true mask);
    * ``position_ids`` optional, normalised to ``torch.long`` and threaded into every
      decoder block.  With ``position_ids is None`` the decoder loop is **exactly** the
      upstream ``encoder_block(**hidden_encoder_states)`` call, so the training path is
      behaviourally identical.
    """
    _coverage.record_hit(P63)
    if position_ids is not None:
        # branch-level counter (additive) -- see BRANCH_HIT_IDS.
        _coverage.record_hit(BRANCH_HIT_IDS[P63])
    if input_mask is None:
        input_mask = _derive_input_mask(input_ids)
    if position_ids is not None:
        position_ids = _as_long_position_ids(position_ids)

    # all tensors are optional as most ranks don't need anything from the dataloader.

    output = self.token_position_embeddings(input_ids=input_ids, input_mask=input_mask)

    hidden_encoder_states = {
        "hidden_states": output["input_embeds"],
        "sequence_mask": input_mask,
    }
    for encoder_block in self.decoder:
        if position_ids is None:
            hidden_encoder_states = encoder_block(**hidden_encoder_states)
        else:
            hidden_encoder_states = _call_decoder_block_with_position_ids(
                encoder_block, hidden_encoder_states, position_ids
            )

    hidden_states = self.final_layer_norm(input=hidden_encoder_states["hidden_states"])["hidden_states"]

    sharded_logits = self.lm_head(x=hidden_states)["logits"]

    fp32_sharded_logits = self.cast_to_fp32(x=sharded_logits)["output"]

    return fp32_sharded_logits, hidden_states


# --------------------------------------------------------------------------- #
# P64 / P65 -- LlamaDecoderLayer (REPL)
# --------------------------------------------------------------------------- #


def npu_llama_decoder_layer_forward(self, hidden_states, sequence_mask, position_ids=None):
    """NPU replacement of ``llama.LlamaDecoderLayer.forward`` (``llama.py:768-782``).

    Upstream body verbatim, plus the optional ``position_ids`` that is threaded into
    ``_core_forward``.  ``position_ids is None`` keeps the upstream
    ``self._checkpointed_forward(hidden_states, sequence_mask)`` call.
    """
    from nanotron.parallel.pipeline_parallel.tensor_pointer import TensorPointer

    _coverage.record_hit(P64)
    if position_ids is not None:
        # branch-level counter (additive) -- see BRANCH_HIT_IDS.
        _coverage.record_hit(BRANCH_HIT_IDS[P64])
    if self.recompute_layer and not isinstance(hidden_states, TensorPointer):
        if position_ids is None:
            hidden_states, sequence_mask = self._checkpointed_forward(hidden_states, sequence_mask)
        else:
            # position_ids is a generation-only argument (no backward pass), so the
            # recompute wrapper is bypassed instead of being given an extra tensor arg.
            hidden_states, sequence_mask = self._core_forward(hidden_states, sequence_mask, position_ids)
    else:
        hidden_states, sequence_mask = self._core_forward(hidden_states, sequence_mask, position_ids)

    return {
        "hidden_states": hidden_states,
        "sequence_mask": sequence_mask,
    }


def npu_llama_decoder_layer_core_forward(self, hidden_states, sequence_mask, position_ids=None):
    """NPU replacement of ``llama.LlamaDecoderLayer._core_forward`` (``llama.py:742-759``).

    Upstream body verbatim; the single change is that ``self.attn`` now also receives
    ``position_ids`` (``None`` on the training path).
    """
    _coverage.record_hit(P65)
    if position_ids is not None:
        # branch-level counter (additive) -- see BRANCH_HIT_IDS.
        _coverage.record_hit(BRANCH_HIT_IDS[P65])
    residual = hidden_states
    hidden_states = self.input_layernorm(hidden_states)

    output = self.attn(hidden_states=hidden_states, sequence_mask=sequence_mask, position_ids=position_ids)
    hidden_states = output["hidden_states"]
    hidden_states = hidden_states + residual

    residual = hidden_states
    hidden_states = self.post_attention_layernorm(hidden_states)
    hidden_states = self.mlp(hidden_states=hidden_states)["hidden_states"]
    hidden_states = hidden_states + residual

    return hidden_states, output["sequence_mask"]


# --------------------------------------------------------------------------- #
# P66 / P67 -- CausalSelfAttention (REPL)
# --------------------------------------------------------------------------- #


def npu_causal_self_attention_forward(self, hidden_states, sequence_mask, position_ids=None):
    """NPU replacement of ``llama.CausalSelfAttention.forward`` (``llama.py:437-481``).

    Upstream body verbatim (qkv projection, GQA / non-GQA split, store dispatch); the only
    change is that ``position_ids`` is accepted and handed to ``_forward_training``.  The
    KV-cache branch (``store is not None``) is **not** extended: it computes its own
    positions from the store, so passing ``position_ids`` there raises instead of being
    ignored.
    """
    import torch

    _coverage.record_hit(P66)
    if position_ids is not None:
        # branch-level counter (additive) -- see BRANCH_HIT_IDS.  Recorded before the
        # KV-cache refusal below: the branch *was* entered (and then honestly refused).
        _coverage.record_hit(BRANCH_HIT_IDS[P66])
    qkv_states = self.qkv_proj(
        hidden_states
    )  # [seq_length, batch_size, n_local_q_heads * d_qk + 2 * n_local_kv_heads * d_qk]
    q_length, batch_size, _ = qkv_states.shape

    # Split QKV states
    if self.is_gqa:
        query_states, key_states, value_states = torch.split(
            qkv_states,
            [
                self.n_local_q_heads * self.d_qk,
                self.n_local_kv_heads * self.d_qk,
                self.n_local_kv_heads * self.d_qk,
            ],
            dim=-1,
        )

        query_states = (
            query_states.transpose(0, 1).contiguous().view(batch_size, q_length, self.n_local_q_heads, self.d_qk)
        )
        key_states = (
            key_states.transpose(0, 1).contiguous().view(batch_size, q_length, self.n_local_kv_heads, self.d_qk)
        )
        value_states = (
            value_states.transpose(0, 1).contiguous().view(batch_size, q_length, self.n_local_kv_heads, self.d_qk)
        )
    else:
        query_states, key_states, value_states = (
            qkv_states.view(q_length, batch_size, 3, self.n_local_q_heads, self.d_qk)
            .permute(2, 1, 0, 3, 4)
            .contiguous()
        )  # [3, batch_size, seq_length, n_local_q_heads, d_qk]

    store = self.get_local_store()
    if store is not None:  # Inference case
        if position_ids is not None:
            raise NotImplementedError(
                "P66: position_ids is not supported on the KV-cache inference branch "
                "(llama.py:483 _forward_inference derives its own positions from the store). "
                "Nothing was dropped."
            )
        return self._forward_inference(
            query_states, key_states, value_states, sequence_mask, batch_size, q_length, store
        )
    else:  # Training case
        return self._forward_training(
            query_states, key_states, value_states, sequence_mask, batch_size, q_length, position_ids
        )


def npu_causal_self_attention_forward_training(
    self,
    query_states,
    key_states,
    value_states,
    sequence_mask,
    batch_size,
    q_length,
    position_ids=None,
):
    """NPU replacement of ``llama.CausalSelfAttention._forward_training`` (``llama.py:675-717``).

    * ``position_ids is None`` -> the upstream body **verbatim**, i.e.
      ``self.flash_rotary_embedding(query_states, kv=key_value_states)`` (``llama.py:683``).
      This is the training path and it is behaviourally untouched.
    * ``position_ids is not None`` -> the rotary is taken through ``self.rotary_embedding``,
      which is the **position-aware** module:

      - ``rope_interleaved=True``  -> ``RotaryEmbedding.forward`` takes the
        ``self.freqs_cis[position_ids]`` branch (``llama.py:116-120``);
      - ``rope_interleaved=False`` -> ``LlamaRotaryEmbedding.forward`` builds ``cos`` / ``sin``
        from ``position_ids`` (``llama.py:154-165``) and ``apply_rotary_pos_emb`` rotates q / k.

      Everything after the rotary (mask plumbing, flattening, ``self.attention(...)``,
      ``o_proj``) is the upstream code.
    """
    import torch

    _coverage.record_hit(P67)
    if position_ids is not None:
        # branch-level counter (additive) -- see BRANCH_HIT_IDS.  This is *the* id whose branch
        # changes the rotary call, so "was it taken?" is the question the training invariant in
        # nanotron.npu.coverage asks.
        _coverage.record_hit(BRANCH_HIT_IDS[P67])
    if position_ids is None:
        # Apply rotary embeddings to query/key states
        # NOTE: The layout is different from models/llama.py which is [batch_size, num_heads, seq_length, d_qk]
        # Here it is, [batch_size, seq_length, num_heads, d_qk]
        # [2, batch_size, seq_length, num_heads, d_qk]
        key_value_states = torch.cat([key_states.unsqueeze(0), value_states.unsqueeze(0)], dim=0)
        # [batch_size, seq_length, 2, num_heads, d_qk]
        key_value_states = key_value_states.permute(1, 2, 0, 3, 4).contiguous()
        query_states, key_value_states = self.flash_rotary_embedding(query_states, kv=key_value_states)
        # [batch_size, seq_length, num_heads, d_qk]
        key_states, value_states = torch.split(key_value_states, 1, dim=2)
    else:
        if self.rope_interleaved:
            query_states = self.rotary_embedding(query_states, position_ids=position_ids)
            key_states = self.rotary_embedding(key_states, position_ids=position_ids)
        else:
            cos, sin = self.rotary_embedding(value_states, position_ids)
            query_states, key_states = self.rotary_embedding.apply_rotary_pos_emb(
                query_states, key_states, cos, sin
            )
        query_states = query_states.contiguous()
        key_states = key_states.contiguous()
        value_states = value_states.contiguous()

    q_sequence_mask = sequence_mask
    kv_sequence_mask = sequence_mask

    kv_length = key_states.shape[1]
    # [batch_size, seq_length, num_heads, d_qk]
    # Shaping for use in `flash-attn` version of flash-attn: `flash_attn_unpadded_func`
    query_states = query_states.view(
        batch_size * q_length, self.n_local_q_heads, self.d_qk
    )  # [batch_size * q_length, self.n_heads, d_qk]

    key_states = key_states.view(
        batch_size * kv_length, self.n_local_kv_heads, self.d_qk
    )  # [batch_size * kv_length, self.n_heads, d_qk]
    value_states = value_states.view(
        batch_size * kv_length, self.n_local_kv_heads, self.d_v
    )  # [batch_size * kv_length, self.n_heads, d_qk]

    attention_output = self.attention(
        query_states=query_states,
        key_states=key_states,
        value_states=value_states,
        q_sequence_mask=q_sequence_mask,
        kv_sequence_mask=kv_sequence_mask,
    )

    attention_output = (
        attention_output.contiguous().view(batch_size, q_length, self.n_local_q_heads * self.d_v).transpose(0, 1)
    )
    output = self.o_proj(attention_output)

    return {"hidden_states": output, "sequence_mask": sequence_mask}


_REPLACEMENTS.update(
    {
        P62: npu_llama_model_forward,
        P63: npu_llama_model_forward_with_hidden_states,
        P64: npu_llama_decoder_layer_forward,
        P65: npu_llama_decoder_layer_core_forward,
        P66: npu_causal_self_attention_forward,
        P67: npu_causal_self_attention_forward_training,
    }
)


# --------------------------------------------------------------------------- #
# appliers
# --------------------------------------------------------------------------- #


def _apply(patch_id: str) -> None:
    """Replace ``llama.<class>.<attribute>`` with the NPU version (idempotent)."""
    require_npu_opt_in(patch_id)
    cls, current = _class_attr(patch_id)
    replacement = _REPLACEMENTS[patch_id]
    if current is replacement:
        return  # already applied
    UPSTREAM_TARGETS[patch_id] = current
    class_name, attribute = TARGETS[patch_id]
    setattr(cls, attribute, replacement)  # type: ignore[assignment]
    setattr(replacement, _PATCH_MARK, patch_id)


def apply_p62() -> None:
    """Replace ``llama.LlamaModel.forward`` with the NPU version."""
    _apply(P62)


def apply_p63() -> None:
    """Replace ``llama.LlamaModel.forward_with_hidden_states`` with the NPU version."""
    _apply(P63)


def apply_p64() -> None:
    """Replace ``llama.LlamaDecoderLayer.forward`` with the NPU version."""
    _apply(P64)


def apply_p65() -> None:
    """Replace ``llama.LlamaDecoderLayer._core_forward`` with the NPU version."""
    _apply(P65)


def apply_p66() -> None:
    """Replace ``llama.CausalSelfAttention.forward`` with the NPU version."""
    _apply(P66)


def apply_p67() -> None:
    """Replace ``llama.CausalSelfAttention._forward_training`` with the NPU version."""
    _apply(P67)


#: registry id -> applier, consumed by :func:`nanotron.npu.patches.apply_patch`.
APPLYERS: "Dict[str, Callable[[], None]]" = {
    P62: apply_p62,
    P63: apply_p63,
    P64: apply_p64,
    P65: apply_p65,
    P66: apply_p66,
    P67: apply_p67,
}


def apply(patch_id: Optional[str] = None) -> None:
    """Apply one (or every) patch of this module -- convenience entry point."""
    ids = PATCH_IDS if patch_id is None else (patch_id,)
    for entry_id in ids:
        applier = APPLYERS.get(entry_id)
        if applier is None:
            raise PatchError(f"unknown patch id {entry_id!r} (known: {list(PATCH_IDS)})")
        applier()


def is_applied(patch_id: str) -> bool:
    """True when the NPU version is the live target of ``patch_id``.

    Safe on any process: a target module that cannot be imported simply means "not applied".
    """
    if patch_id not in TARGETS:
        raise PatchError(f"unknown patch id {patch_id!r} (known: {list(PATCH_IDS)})")
    try:
        _, current = _class_attr(patch_id)
    except PatchError:
        return False
    return current is _REPLACEMENTS[patch_id]
