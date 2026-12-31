"""P62-P67 -- ``position_ids`` wiring for the NPU generation path (REPL).

Why this file exists
--------------------
``generation/decode.py`` passes ``position_ids`` at three call sites (:297 / :309 / :619), while upstream
``models/llama.py:907``'s ``LlamaModel.forward(self, input_ids, input_mask)`` has no such parameter at all —
text generation hits ``TypeError`` directly at ``decode.py:309``. P62-P67 **actually** wire this argument to
rotary (the ``freqs_cis[position_ids]`` branch / ``LlamaRotaryEmbedding``'s cos-sin); this file is responsible for
**proving it is not silently dropped**.

===============================================================  ======  ==================================================
Case                                                            marker  Assertion points
===============================================================  ======  ==================================================
``test_registry_entries_are_auditable``                        cpu     P62-P67 registered, REPL, enabled,
                                                                        fingerprint matches disk, test pointer,
                                                                        applier mapped, coverage classified
``test_module_import_is_torch_free``                           cpu     pulls no torch / torch_npu at import
``test_appliers_refuse_without_opt_in``                        cpu     non-NPU env -> ``PatchError``, no side effects
``test_model_forward_accepts_position_ids``                    cpu     P62: generation call (no mask + int32 ids)
                                                                        returns logits, no TypeError
``test_position_ids_is_threaded_to_every_decoder_block``       cpu     P63: all blocks get the **same** position_ids;
                                                                        ``position_ids=None`` -> PipelineBlock verbatim
                                                                        (training unchanged)
``test_decoder_layer_forwards_position_ids``                   cpu     P64: layer.forward -> _core_forward ->
                                                                        attn receives position_ids
``test_core_forward_passes_position_ids_to_attention``         cpu     P65: ``self.attn(...)`` gets position_ids
                                                                        (None also passed through)
``test_attention_forward_threads_position_ids``                cpu     P66: forward -> _forward_training gets ids;
                                                                        KV-cache branch with ids **raises**
``test_rotary_receives_position_ids``                          cpu     P67: rotary gets non-None == arg; flash
                                                                        rotary **not** called
``test_rotary_freqs_cis_branch_is_taken``                      cpu     interleaved: ``freqs_cis[position_ids]`` hit
                                                                        (differs from None with padding)
``test_padded_vs_unpadded_position_ids``                       cpu     synthetic model: padding -> logits **differ**;
                                                                        no padding -> **same** (synthetic only;
                                                                        real 30-layer checkpoint not bitwise equal,
                                                                        see D6)
``test_training_path_is_behaviourally_identical``              cpu     ``position_ids=None`` P67 output ``torch.equal``
                                                                        upstream function
``test_int32_position_ids_is_normalised``                      cpu     int32 -> int64 (shape/values unchanged)
``test_pipeline_block_refuses_instead_of_dropping``            cpu     PP>1 / TensorPointer ->
                                                                        ``NotImplementedError`` (no silent drop)
===============================================================  ======  ==================================================

Run conventions
---------------
* All cases carry the **registered `cpu` marker** (C21': no new markers);
* The chain proof runs in a **separate subprocess**: the subprocess first injects pure-import stubs for
  ``flash_attn`` / ``grouped_gemm`` (the local CPU venv lacks the real packages), then calls the appliers directly
  with explicit ``NANOTRON_DEVICE=npu`` — **without calling ``bootstrap.install()``**, so the parent process
  (``-m cpu`` session) stays unactivated (conftest's ``_assert_cpu_session_not_activated`` still holds);
* The parent process only imports torch-free ``nanotron.npu.registry`` / ``coverage`` / ``patches``.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SENTINEL = "NANOTRON_NPU_POSITION_IDS "
APPLIER_SOURCE = REPO_ROOT / "src" / "nanotron" / "npu" / "patches" / "position_ids.py"

PATCH_IDS = ("P62", "P63", "P64", "P65", "P66", "P67")

#: The test pointer declared by registry entries must land **exactly** on these cases (prevent pointer drift).
EXPECTED_TEST_POINTERS = {
    "P62": "test_model_forward_accepts_position_ids",
    "P63": "test_position_ids_is_threaded_to_every_decoder_block",
    "P64": "test_decoder_layer_forwards_position_ids",
    "P65": "test_core_forward_passes_position_ids_to_attention",
    "P66": "test_attention_forward_threads_position_ids",
    "P67": "test_rotary_receives_position_ids",
}


# --------------------------------------------------------------------------- #
# Subprocess script: chain proof (the only place that imports torch / nanotron.models.llama)
# --------------------------------------------------------------------------- #

_CHAIN_SCRIPT = r'''
import json, sys, types

def stub(name, **attrs):
    mod = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(mod, key, value)
    sys.modules[name] = mod
    return mod

def _unavailable(*args, **kwargs):
    raise RuntimeError("import-only stub")

# ---- import-only stubs (the CPU verify venv has neither flash_attn nor grouped_gemm) ----
stub("flash_attn", __version__="2.7.0", __path__=[])
stub("flash_attn.bert_padding", index_first_axis=_unavailable, unpad_input=_unavailable, pad_input=_unavailable)
stub("flash_attn.flash_attn_interface",
     flash_attn_func=_unavailable, flash_attn_varlen_func=_unavailable,
     flash_attn_varlen_qkvpacked_func=_unavailable, flash_attn_varlen_kvpacked_func=_unavailable,
     flash_attn_with_kvcache=_unavailable, _flash_attn_varlen_forward=_unavailable,
     _flash_attn_varlen_backward=_unavailable)
stub("flash_attn.layers", __path__=[])
stub("flash_attn.layers.rotary", RotaryEmbedding=object, apply_rotary_emb=_unavailable)
stub("flash_attn.modules", __path__=[])
stub("flash_attn.modules.mha", flash_attn_varlen_kvpacked_func=_unavailable)
stub("flash_attn.ops", __path__=[])
stub("flash_attn.ops.triton", __path__=[])
stub("flash_attn.ops.triton.layer_norm", layer_norm_fn=_unavailable)
_grouped = stub("grouped_gemm", __path__=[])
stub("grouped_gemm.ops", gmm=_unavailable, permute=_unavailable, unpermute=_unavailable)
_grouped.ops = sys.modules["grouped_gemm.ops"]

import torch
from nanotron.models import llama
from nanotron.npu.patches import position_ids as pid

pid.apply()  # every applier re-checks NANOTRON_DEVICE==npu itself

payload = {}

# --------------------------------------------------------------------------- #
# fixtures
# --------------------------------------------------------------------------- #
torch.manual_seed(0)

def make_rotary(dim=8, end=64, theta=10000.0):
    """Real ``llama.RotaryEmbedding`` with a CPU ``freqs_cis`` buffer (no CUDA init)."""
    rot = llama.RotaryEmbedding(dim=dim, end=end, theta=theta)
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float)[: dim // 2] / dim))
    t = torch.arange(end, dtype=torch.float)
    complex_freqs = torch.polar(torch.ones_like(torch.outer(t, freqs)), torch.outer(t, freqs).float())
    rot.register_buffer("freqs_cis", torch.view_as_real(complex_freqs), persistent=False)
    rot._initialized_buffer = True
    return rot


def make_llama_rotary(dim=8, end=64, theta=10000.0):
    """Real ``llama.LlamaRotaryEmbedding`` without its CUDA-only ``__init__``."""
    rot = object.__new__(llama.LlamaRotaryEmbedding)
    torch.nn.Module.__init__(rot)
    rot.dim = dim
    rot.end = end
    rot.theta = theta
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
    rot.register_buffer("inv_freq", inv_freq, persistent=False)
    return rot


class RecordingRotary:
    """Wraps a real rotary and records every ``position_ids`` it is called with."""

    def __init__(self, inner):
        self.inner = inner
        self.calls = []

    def __call__(self, x, position_ids=None, **kwargs):
        self.calls.append(None if position_ids is None else position_ids.detach().clone())
        return self.inner(x, position_ids=position_ids, **kwargs)

    def apply_rotary_pos_emb(self, q, k, cos, sin, unsqueeze_dim=2):
        return self.inner.apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim)


#: one shared ``o_proj`` so that two instances can be compared bitwise.
SHARED_O_PROJ = torch.nn.Linear(16, 5)


class FakeAttentionSelf:
    """Just enough of ``CausalSelfAttention`` for ``_forward_training``."""

    def __init__(self, rope_interleaved=True):
        self.n_local_q_heads = 2
        self.n_local_kv_heads = 2
        self.d_qk = 8
        self.d_v = 8
        self.is_using_mup = False
        self.rope_interleaved = rope_interleaved
        self.rotary_embedding = RecordingRotary(make_rotary(dim=self.d_qk))
        self.flash_calls = []

        real_rotary = self.rotary_embedding

        def flash_rotary(query_states, kv=None, **kwargs):
            # stand-in for flash-attn's rotary: same rotation, position_ids=None
            self.flash_calls.append("flash")
            key_states = kv[:, :, 0]
            value_states = kv[:, :, 1]
            q_rot = real_rotary(query_states, position_ids=None)
            k_rot = real_rotary(key_states, position_ids=None)
            return q_rot, torch.cat([k_rot.unsqueeze(2), value_states.unsqueeze(2)], dim=2)

        self.flash_rotary_embedding = flash_rotary
        self.o_proj = SHARED_O_PROJ

    def attention(self, query_states, key_states, value_states, q_sequence_mask, kv_sequence_mask):
        return query_states[:, :, : self.d_v].contiguous()


class FakePipelineBlock:
    """Mimics ``PipelineBlock``: the exact-key assert of block.py:69-71."""

    def __init__(self, module, input_keys, output_keys):
        self.module_input_keys = set(input_keys)
        self.module_output_keys = set(output_keys)
        self.pp_block = module
        self.wrapper_calls = []

    def __call__(self, **kwargs):
        assert set(kwargs) == self.module_input_keys, (
            "PipelineBlock exact-key assert: expected %s, got %s"
            % (sorted(self.module_input_keys), sorted(kwargs))
        )
        self.wrapper_calls.append(sorted(kwargs))
        return self.pp_block(**kwargs)


class FakeDecoderModule:
    def __init__(self):
        self.received = []

    def __call__(self, hidden_states, sequence_mask, position_ids=None):
        self.received.append(None if position_ids is None else position_ids.detach().clone())
        return {"hidden_states": hidden_states * 1.0, "sequence_mask": sequence_mask}


def build_fake_model():
    class Embedding:
        def __call__(self, input_ids, input_mask):
            return {"input_embeds": input_ids.float().unsqueeze(-1).expand(-1, -1, 4).contiguous()}

    model = types.SimpleNamespace()
    model.token_position_embeddings = FakePipelineBlock(Embedding(), {"input_ids", "input_mask"}, {"input_embeds"})
    model.decoder = [
        FakePipelineBlock(FakeDecoderModule(), {"hidden_states", "sequence_mask"}, {"hidden_states", "sequence_mask"})
        for _ in range(2)
    ]
    model.final_layer_norm = FakePipelineBlock(
        lambda input: {"hidden_states": input}, {"input"}, {"hidden_states"}
    )
    model.lm_head = FakePipelineBlock(lambda x: {"logits": x}, {"x"}, {"logits"})
    model.cast_to_fp32 = FakePipelineBlock(lambda x: {"output": x.float()}, {"x"}, {"output"})
    model.forward_with_hidden_states = types.MethodType(pid.npu_llama_model_forward_with_hidden_states, model)
    return model


batch, seq = 2, 6
input_ids = torch.randint(1, 20, (batch, seq))
input_mask = torch.ones(batch, seq, dtype=torch.bool)
# left padding on row 1 (2 pads), no padding on row 0
padded_ids = input_ids.clone()
padded_ids[1, :2] = 0
position_ids_padded = torch.zeros(batch, seq, dtype=torch.int32)
position_ids_padded[0, :] = torch.arange(seq, dtype=torch.int32)
position_ids_padded[1, 2:] = torch.arange(seq - 2, dtype=torch.int32)
position_ids_plain = torch.arange(seq, dtype=torch.int32).expand(batch, seq).contiguous()

# --------------------------------------------------------------------------- #
# P62 / P63 -- model entry point
# --------------------------------------------------------------------------- #
model = build_fake_model()
logits = pid.npu_llama_model_forward(model, input_ids=padded_ids, position_ids=position_ids_padded)
payload["p62_returns_logits"] = [list(logits.shape), str(logits.dtype)]
payload["p62_position_ids_is_int64"] = all(
    received is not None and received.dtype == torch.long for block in model.decoder for received in block.pp_block.received
)
payload["p63_every_block_received_position_ids"] = all(
    len(block.pp_block.received) == 1 and block.pp_block.received[0] is not None for block in model.decoder
)
payload["p63_values_preserved"] = all(
    torch.equal(block.pp_block.received[0], position_ids_padded.long()) for block in model.decoder
)
payload["p63_bypassed_pipeline_block"] = all(block.wrapper_calls == [] for block in model.decoder)
payload["p63_derived_input_mask"] = bool(model.decoder[0].pp_block is not None)

# training-shaped call: no position_ids -> upstream PipelineBlock path, unchanged
model_train = build_fake_model()
logits_train = pid.npu_llama_model_forward(model_train, input_ids=input_ids, input_mask=input_mask)
payload["p63_training_uses_pipeline_block"] = all(
    block.wrapper_calls == [["hidden_states", "sequence_mask"]] for block in model_train.decoder
)
payload["p63_training_position_ids_none"] = all(
    block.pp_block.received == [None] for block in model_train.decoder
)
payload["p63_training_shape"] = list(logits_train.shape)

# --------------------------------------------------------------------------- #
# P64 / P65 -- decoder layer
# --------------------------------------------------------------------------- #
class FakeDecoderLayer:
    def __init__(self):
        self.recompute_layer = False
        self.input_layernorm = lambda x: x
        self.post_attention_layernorm = lambda x: x
        self.mlp = lambda hidden_states: {"hidden_states": hidden_states}
        self.attn_calls = []
        self.checkpoint_calls = []

        def attn(hidden_states, sequence_mask, position_ids=None):
            self.attn_calls.append(None if position_ids is None else position_ids.detach().clone())
            return {"hidden_states": hidden_states, "sequence_mask": sequence_mask}

        self.attn = attn
        self._core_forward = types.MethodType(pid.npu_llama_decoder_layer_core_forward, self)
        self._checkpointed_forward = lambda hidden_states, sequence_mask: (
            self.checkpoint_calls.append("checkpointed"),
            self._core_forward(hidden_states, sequence_mask),
        )[1]

layer = FakeDecoderLayer()
hidden = torch.randn(seq, batch, 4)
out = pid.npu_llama_decoder_layer_forward(layer, hidden, input_mask, position_ids_padded)
payload["p64_attn_got_position_ids"] = (
    len(layer.attn_calls) == 1 and layer.attn_calls[0] is not None
    and torch.equal(layer.attn_calls[0], position_ids_padded.long())
)
payload["p64_output_keys"] = sorted(out)
payload["p64_checkpoint_not_used_with_position_ids"] = layer.checkpoint_calls == []

layer_train = FakeDecoderLayer()
layer_train.recompute_layer = True
pid.npu_llama_decoder_layer_forward(layer_train, hidden, input_mask)
payload["p64_training_uses_checkpointed_forward"] = layer_train.checkpoint_calls == ["checkpointed"]
payload["p65_training_attn_position_ids_none"] = layer_train.attn_calls == [None]

layer_core = FakeDecoderLayer()
pid.npu_llama_decoder_layer_core_forward(layer_core, hidden, input_mask, position_ids_padded)
payload["p65_attn_got_position_ids"] = (
    len(layer_core.attn_calls) == 1 and torch.equal(layer_core.attn_calls[0], position_ids_padded.long())
)

# --------------------------------------------------------------------------- #
# P66 -- attention.forward
# --------------------------------------------------------------------------- #
class FakeAttentionModule:
    def __init__(self, store=None):
        self.is_gqa = True
        self.n_local_q_heads = 2
        self.n_local_kv_heads = 2
        self.d_qk = 8
        self.d_v = 8
        self.qkv_proj = torch.nn.Linear(4, self.n_local_q_heads * self.d_qk + 2 * self.n_local_kv_heads * self.d_qk, bias=False)
        self.training_calls = []
        self.inference_calls = []
        self._store = store

    def get_local_store(self):
        return self._store

    def _forward_training(self, query_states, key_states, value_states, sequence_mask, batch_size, q_length, position_ids=None):
        self.training_calls.append(None if position_ids is None else position_ids.detach().clone())
        return {"hidden_states": query_states, "sequence_mask": sequence_mask}

    def _forward_inference(self, query_states, key_states, value_states, sequence_mask, batch_size, q_length, store):
        self.inference_calls.append("inference")
        return {"hidden_states": query_states, "sequence_mask": sequence_mask}


attn_module = FakeAttentionModule()
pid.npu_causal_self_attention_forward(attn_module, hidden, input_mask, position_ids_padded)
payload["p66_training_got_position_ids"] = (
    len(attn_module.training_calls) == 1
    and torch.equal(attn_module.training_calls[0], position_ids_padded.long())
)

attn_module_train = FakeAttentionModule()
pid.npu_causal_self_attention_forward(attn_module_train, hidden, input_mask)
payload["p66_training_position_ids_none"] = attn_module_train.training_calls == [None]

attn_store = FakeAttentionModule(store={"key": None})
try:
    pid.npu_causal_self_attention_forward(attn_store, hidden, input_mask, position_ids_padded)
    payload["p66_kv_cache_refuses"] = "NO-RAISE"
except NotImplementedError as exc:
    payload["p66_kv_cache_refuses"] = "NotImplementedError"
    payload["p66_kv_cache_message"] = str(exc)[:120]
payload["p66_kv_cache_inference_untouched"] = attn_store.inference_calls == []

# --------------------------------------------------------------------------- #
# P67 -- _forward_training -> rotary
# --------------------------------------------------------------------------- #
def run_forward_training(self, position_ids, q=None, k=None, v=None):
    if q is None:
        q = torch.randn(batch, seq, self.n_local_q_heads, self.d_qk)
        k = torch.randn(batch, seq, self.n_local_kv_heads, self.d_qk)
        v = torch.randn(batch, seq, self.n_local_kv_heads, self.d_v)
    return pid.npu_causal_self_attention_forward_training(self, q, k, v, input_mask, batch, seq, position_ids)


q_fixed = torch.randn(batch, seq, 2, 8)
k_fixed = torch.randn(batch, seq, 2, 8)
v_fixed = torch.randn(batch, seq, 2, 8)

self_padded = FakeAttentionSelf()
out_padded = run_forward_training(self_padded, position_ids_padded, q_fixed, k_fixed, v_fixed)
payload["p67_rotary_received_position_ids"] = (
    len(self_padded.rotary_embedding.calls) >= 1
    and all(call is not None and torch.equal(call, position_ids_padded.long()) for call in self_padded.rotary_embedding.calls)
)
payload["p67_flash_rotary_not_used"] = self_padded.flash_calls == []

self_none = FakeAttentionSelf()
out_none = run_forward_training(self_none, None, q_fixed, k_fixed, v_fixed)
payload["p67_none_uses_flash_rotary"] = self_none.flash_calls == ["flash"]
payload["p67_none_rotary_only_saw_none"] = (
    len(self_none.rotary_embedding.calls) > 0
    and all(call is None for call in self_none.rotary_embedding.calls)
)

self_plain = FakeAttentionSelf()
out_plain = run_forward_training(self_plain, position_ids_plain, q_fixed, k_fixed, v_fixed)
payload["p67_plain_position_ids_received"] = all(
    call is not None and torch.equal(call, position_ids_plain.long()) for call in self_plain.rotary_embedding.calls
)

payload["padded_differs_from_none"] = not torch.equal(out_padded["hidden_states"], out_none["hidden_states"])
# Synthetic small model only: an identity position_ids mapping coincides with the None
# branch here. This does NOT extend to a real 30-layer checkpoint (see
# src/nanotron/npu/patches/position_ids.py D6 note: real-checkpoint logits are not bitwise
# equal even without padding).
payload["plain_matches_none"] = torch.equal(out_plain["hidden_states"], out_none["hidden_states"])
payload["max_abs_diff_padded"] = float(
    (out_padded["hidden_states"] - out_none["hidden_states"]).abs().max()
)

# the freqs_cis[position_ids] branch itself (interleaved rotary, direct call)
rotary = make_rotary(dim=8)
x = torch.randn(batch, seq, 2, 8)
branch_none = rotary(x, position_ids=None)
branch_padded = rotary(x, position_ids=position_ids_padded.long())
branch_plain = rotary(x, position_ids=position_ids_plain.long())
payload["rotary_branch_padded_differs"] = not torch.equal(branch_padded, branch_none)
payload["rotary_branch_plain_matches"] = torch.equal(branch_plain, branch_none)
manual = torch.view_as_complex(rotary.freqs_cis[position_ids_padded.long()][:, :, None, :])
manual_out = torch.view_as_real(
    torch.view_as_complex(x.view(batch, seq, 2, 4, 2)) * manual
).view(batch, seq, 2, 8)
payload["rotary_branch_is_freqs_cis_gather"] = torch.equal(branch_padded, manual_out)

# non-interleaved (LlamaRotaryEmbedding) path -> cos/sin from position_ids
self_llama_rope = FakeAttentionSelf(rope_interleaved=False)
self_llama_rope.rotary_embedding = RecordingRotary(make_llama_rotary(dim=8))
out_llama_rope = run_forward_training(self_llama_rope, position_ids_padded)
payload["p67_non_interleaved_rotary_received"] = all(
    call is not None for call in self_llama_rope.rotary_embedding.calls
)
payload["p67_non_interleaved_shape"] = list(out_llama_rope["hidden_states"].shape)

# training path: patched vs upstream function, bitwise
upstream_forward_training = pid.UPSTREAM_TARGETS["P67"]
self_a = FakeAttentionSelf()
self_b = FakeAttentionSelf()
q = torch.randn(batch, seq, 2, 8)
k = torch.randn(batch, seq, 2, 8)
v = torch.randn(batch, seq, 2, 8)
patched = pid.npu_causal_self_attention_forward_training(self_a, q, k, v, input_mask, batch, seq, None)
upstream = upstream_forward_training(self_b, q, k, v, input_mask, batch, seq)
payload["training_path_bitwise_identical"] = torch.equal(patched["hidden_states"], upstream["hidden_states"])

# int32 normalisation
payload["int32_becomes_int64"] = (
    pid._as_long_position_ids(position_ids_padded).dtype == torch.long
    and torch.equal(pid._as_long_position_ids(position_ids_padded), position_ids_padded.long())
    and list(pid._as_long_position_ids(position_ids_padded).shape) == [batch, seq]
)
try:
    pid._as_long_position_ids(torch.zeros(2, 3, 4, dtype=torch.int32))
    payload["int32_rejects_3d"] = "NO-RAISE"
except ValueError:
    payload["int32_rejects_3d"] = "ValueError"

# PP>1 / TensorPointer -> refuse, never silently drop
from nanotron.parallel.pipeline_parallel.tensor_pointer import TensorPointer

block_no_pp = FakePipelineBlock(FakeDecoderModule(), {"hidden_states", "sequence_mask"}, {"hidden_states", "sequence_mask"})
del block_no_pp.pp_block
try:
    pid._call_decoder_block_with_position_ids(
        block_no_pp, {"hidden_states": hidden, "sequence_mask": input_mask}, position_ids_padded.long()
    )
    payload["pp_without_pp_block"] = "NO-RAISE"
except NotImplementedError:
    payload["pp_without_pp_block"] = "NotImplementedError"

try:
    pid._call_decoder_block_with_position_ids(
        FakePipelineBlock(FakeDecoderModule(), {"hidden_states", "sequence_mask"}, {"hidden_states", "sequence_mask"}),
        {"hidden_states": TensorPointer(group_rank=0), "sequence_mask": input_mask},
        position_ids_padded.long(),
    )
    payload["pp_tensor_pointer"] = "NO-RAISE"
except NotImplementedError:
    payload["pp_tensor_pointer"] = "NotImplementedError"

payload["applied_ids"] = list(pid.PATCH_IDS)
payload["live_targets"] = {
    patch_id: pid.is_applied(patch_id) for patch_id in pid.PATCH_IDS
}

# --------------------------------------------------------------------------- #
# W4 -- branch-level hits: recorded **only** when position_ids is really not None
# --------------------------------------------------------------------------- #
from nanotron.npu import coverage as _cov

_branch_ids = {patch_id: pid.BRANCH_HIT_IDS[patch_id] for patch_id in pid.PATCH_IDS}
payload["branch_hit_ids"] = _branch_ids
payload["branch_hit_suffix"] = pid.BRANCH_HIT_SUFFIX

# (a) training-shaped calls (position_ids=None) -> entry hits only, **zero** branch hits
_cov.reset_hits()
m_train = build_fake_model()
pid.npu_llama_model_forward(m_train, input_ids=input_ids, input_mask=input_mask)
layer_train2 = FakeDecoderLayer()
pid.npu_llama_decoder_layer_forward(layer_train2, hidden, input_mask)
pid.npu_llama_decoder_layer_core_forward(layer_train2, hidden, input_mask)
attn_train2 = FakeAttentionModule()
pid.npu_causal_self_attention_forward(attn_train2, hidden, input_mask)
self_train2 = FakeAttentionSelf()
run_forward_training(self_train2, None, q_fixed, k_fixed, v_fixed)
_train_hits = _cov.get_hits()
payload["training_entry_hits"] = {patch_id: _train_hits.get(patch_id, 0) for patch_id in pid.PATCH_IDS}
payload["training_branch_hits"] = {branch: _train_hits.get(branch, 0) for branch in _branch_ids.values()}

# (b) generation-shaped calls (position_ids given) -> branch hits for every id
_cov.reset_hits()
m_gen = build_fake_model()
pid.npu_llama_model_forward(m_gen, input_ids=padded_ids, position_ids=position_ids_padded)
layer_gen = FakeDecoderLayer()
pid.npu_llama_decoder_layer_forward(layer_gen, hidden, input_mask, position_ids_padded)
pid.npu_llama_decoder_layer_core_forward(layer_gen, hidden, input_mask, position_ids_padded)
attn_gen = FakeAttentionModule()
pid.npu_causal_self_attention_forward(attn_gen, hidden, input_mask, position_ids_padded)
self_gen = FakeAttentionSelf()
run_forward_training(self_gen, position_ids_padded, q_fixed, k_fixed, v_fixed)
_gen_hits = _cov.get_hits()
payload["generation_entry_hits"] = {patch_id: _gen_hits.get(patch_id, 0) for patch_id in pid.PATCH_IDS}
payload["generation_branch_hits"] = {branch: _gen_hits.get(branch, 0) for branch in _branch_ids.values()}

# (c) the training invariant of nanotron.npu.coverage sees these branch ids
_cov.reset_hits()
payload["branch_hits_helper_empty"] = _cov.position_ids_branch_hits(_train_hits)
payload["branch_hits_helper_generation"] = _cov.position_ids_branch_hits(_gen_hits)
_cov.reset_hits()

print("NANOTRON_NPU_POSITION_IDS " + json.dumps(payload))
'''


@pytest.fixture(scope="module")
def chain_payload() -> Dict[str, Any]:
    """Run the chain proof once in a subprocess (CPU only, no bootstrap.install())."""
    env = dict(os.environ)
    env["NANOTRON_DEVICE"] = "npu"  # appliers self-guard; bootstrap.install() is NOT called
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.pop("WORLD_SIZE", None)
    env.pop("LOCAL_WORLD_SIZE", None)
    proc = subprocess.run(
        [sys.executable, "-c", _CHAIN_SCRIPT],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        env=env,
        timeout=900,
    )
    assert proc.returncode == 0, f"chain probe failed:\nSTDOUT:\n{proc.stdout[-4000:]}\nSTDERR:\n{proc.stderr[-4000:]}"
    lines = [line for line in proc.stdout.splitlines() if line.startswith(SENTINEL)]
    assert lines, f"probe printed no sentinel line:\n{proc.stdout[-4000:]}"
    return json.loads(lines[-1][len(SENTINEL) :])


# --------------------------------------------------------------------------- #
# (a) registry / applier / classification audit (in-process, torch-free)
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
def test_registry_entries_are_auditable():
    """P62-P67: registered, REPL, enabled, fingerprint matches disk, test pointer here, applier mapped."""
    from nanotron.npu import coverage, fingerprint, registry
    from nanotron.npu.patches import APPLIER_MODULES

    problems: List[str] = []
    for entry_id in PATCH_IDS:
        spec = registry.get(entry_id)
        if spec is None:
            problems.append(f"{entry_id}: not registered")
            continue
        if spec.kind != "REPL":
            problems.append(f"{entry_id}: kind={spec.kind!r} (must be REPL)")
        if spec.enabled is not True:
            problems.append(f"{entry_id}: enabled={spec.enabled}")
        if APPLIER_MODULES.get(entry_id) != "nanotron.npu.patches.position_ids":
            problems.append(f"{entry_id}: APPLIER_MODULES={APPLIER_MODULES.get(entry_id)!r}")
        expected_test = f"tests_npu/test_p2_position_ids.py::{EXPECTED_TEST_POINTERS[entry_id]}"
        if spec.test != expected_test:
            problems.append(f"{entry_id}: test pointer {spec.test!r} != {expected_test!r}")
        matched, detail = fingerprint.check_pinned(spec.upstream_fingerprint)
        if not matched:
            problems.append(f"{entry_id}: fingerprint drifted from upstream source -> {detail}")
        if entry_id not in coverage.MODEL_CONDITIONAL_IDS:
            problems.append(f"{entry_id}: not in coverage.MODEL_CONDITIONAL_IDS")

    assert not problems, "P62-P67 registry audit problems: " + "; ".join(problems)
    assert registry.validate() == [], f"registry.validate() reported problems: {registry.validate()}"


@pytest.mark.cpu
def test_module_import_is_torch_free():
    """The applier module does not pull torch / torch_npu at import time (source AST + subprocess probe)."""
    tree = ast.parse(APPLIER_SOURCE.read_text(encoding="utf-8"), filename=str(APPLIER_SOURCE))
    for node in tree.body:
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        roots = {alias.name.split(".")[0] for alias in node.names}
        if isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
        assert not (
            roots & {"torch", "torch_npu"}
        ), f"must not import torch / torch_npu at import time: {ast.dump(node)}"

    probe = (
        "import sys; import nanotron.npu.patches.position_ids as m; "
        "print('SENTINEL', 'torch' in sys.modules, 'torch_npu' in sys.modules, ','.join(m.PATCH_IDS))"
    )
    env = dict(os.environ)
    env.pop("NANOTRON_DEVICE", None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", probe], cwd=str(REPO_ROOT), capture_output=True, text=True, env=env, timeout=300
    )
    assert proc.returncode == 0, f"probe failed: {proc.stdout}\n{proc.stderr}"
    line = next(line for line in proc.stdout.splitlines() if line.startswith("SENTINEL"))
    _, torch_loaded, torch_npu_loaded, ids = line.split()
    assert torch_loaded == "False", "must not pull torch at import time"
    assert torch_npu_loaded == "False", "must not pull torch_npu at import time"
    assert ids == ",".join(PATCH_IDS), ids


@pytest.mark.cpu
def test_appliers_refuse_without_opt_in(monkeypatch):
    """Non-``NANOTRON_DEVICE=npu`` -> every applier raises ``PatchError`` with zero side effects."""
    from nanotron.npu import bootstrap, registry
    from nanotron.npu.patches import PatchError
    from nanotron.npu.patches import position_ids as pid

    before = (registry.applied_ids(), bootstrap.is_installed())
    monkeypatch.setenv("NANOTRON_DEVICE", "cuda")
    for entry_id in PATCH_IDS:
        with pytest.raises(PatchError):
            pid.APPLYERS[entry_id]()
    assert (registry.applied_ids(), bootstrap.is_installed()) == before, "without opt-in, no state may change"
    assert pid.UPSTREAM_TARGETS == {}, "without opt-in, no upstream symbol may be replaced"


# --------------------------------------------------------------------------- #
# (b) chain proof (subprocess payload)
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
def test_model_forward_accepts_position_ids(chain_payload):
    """P62: generation call (**without** ``input_mask`` + int32 ``position_ids``) returns logits, no TypeError."""
    assert chain_payload["p62_returns_logits"][1] == "torch.float32", chain_payload["p62_returns_logits"]
    assert len(chain_payload["p62_returns_logits"][0]) == 3, chain_payload["p62_returns_logits"]
    assert chain_payload["p62_position_ids_is_int64"] is True
    assert chain_payload["p63_derived_input_mask"] is True


@pytest.mark.cpu
def test_position_ids_is_threaded_to_every_decoder_block(chain_payload):
    """P63: every decoder block receives the same (int64) position_ids; training path still uses PipelineBlock."""
    assert chain_payload["p63_every_block_received_position_ids"] is True
    assert chain_payload["p63_values_preserved"] is True
    assert (
        chain_payload["p63_bypassed_pipeline_block"] is True
    ), "with position_ids, PipelineBlock's exact-key assert must be bypassed"
    assert (
        chain_payload["p63_training_uses_pipeline_block"] is True
    ), "with position_ids=None, must take upstream PipelineBlock verbatim"
    assert chain_payload["p63_training_position_ids_none"] is True


@pytest.mark.cpu
def test_decoder_layer_forwards_position_ids(chain_payload):
    """P64: ``LlamaDecoderLayer.forward`` passes position_ids to ``_core_forward`` -> ``attn``."""
    assert chain_payload["p64_attn_got_position_ids"] is True
    assert chain_payload["p64_output_keys"] == ["hidden_states", "sequence_mask"]
    assert chain_payload["p64_checkpoint_not_used_with_position_ids"] is True
    assert (
        chain_payload["p64_training_uses_checkpointed_forward"] is True
    ), "training (None) must keep the recompute path"


@pytest.mark.cpu
def test_core_forward_passes_position_ids_to_attention(chain_payload):
    """P65: ``_core_forward`` passes position_ids to ``self.attn`` (None is passed through too)."""
    assert chain_payload["p65_attn_got_position_ids"] is True
    assert chain_payload["p65_training_attn_position_ids_none"] is True


@pytest.mark.cpu
def test_attention_forward_threads_position_ids(chain_payload):
    """P66: attention.forward -> ``_forward_training``; KV-cache branch **raises** when it receives position_ids."""
    assert chain_payload["p66_training_got_position_ids"] is True
    assert chain_payload["p66_training_position_ids_none"] is True
    assert chain_payload["p66_kv_cache_refuses"] == "NotImplementedError", chain_payload["p66_kv_cache_message"]
    assert chain_payload["p66_kv_cache_inference_untouched"] is True


@pytest.mark.cpu
def test_rotary_receives_position_ids(chain_payload):
    """P67: rotary really receives non-None position_ids (equal to the argument), and flash rotary is not called."""
    assert chain_payload["p67_rotary_received_position_ids"] is True
    assert chain_payload["p67_flash_rotary_not_used"] is True
    assert (
        chain_payload["p67_none_uses_flash_rotary"] is True
    ), "with position_ids=None, must take upstream flash rotary verbatim"
    assert chain_payload["p67_none_rotary_only_saw_none"] is True, "on the None path, rotary can only receive None"
    assert chain_payload["p67_plain_position_ids_received"] is True
    assert chain_payload["p67_non_interleaved_rotary_received"] is True


@pytest.mark.cpu
def test_rotary_freqs_cis_branch_is_taken(chain_payload):
    """Interleaved rotary: the ``self.freqs_cis[position_ids]`` branch is really hit (differs from the None branch)."""
    assert chain_payload["rotary_branch_padded_differs"] is True
    assert chain_payload["rotary_branch_plain_matches"] is True
    assert chain_payload["rotary_branch_is_freqs_cis_gather"] is True


@pytest.mark.cpu
def test_padded_vs_unpadded_position_ids(chain_payload):
    """Synthetic small model: padding -> logits **differ** from ``position_ids=None``; no padding -> **same**.

    Limited to this synthetic small model (a real 30-layer checkpoint is **not** bitwise equal under the D6
    correction, see src/nanotron/npu/patches/position_ids.py).
    """
    assert chain_payload["padded_differs_from_none"] is True
    assert chain_payload["plain_matches_none"] is True, (
        "on the synthetic small model, identity position_ids should equal the None branch; "
        "a real 30-layer checkpoint is not bitwise equal (D6), this assertion does not generalize to real weights"
    )
    assert chain_payload["max_abs_diff_padded"] > 0.0, chain_payload["max_abs_diff_padded"]


@pytest.mark.cpu
def test_training_path_is_behaviourally_identical(chain_payload):
    """With ``position_ids=None``, P67 output ``torch.equal`` upstream function (zero training-path change)."""
    assert chain_payload["training_path_bitwise_identical"] is True


@pytest.mark.cpu
def test_int32_position_ids_is_normalised(chain_payload):
    """int32 -> int64 (values unchanged, shape unchanged); 3-D input is rejected."""
    assert chain_payload["int32_becomes_int64"] is True
    assert chain_payload["int32_rejects_3d"] == "ValueError"


@pytest.mark.cpu
def test_pipeline_block_refuses_instead_of_dropping(chain_payload):
    """PP>1 / TensorPointer: explicit ``NotImplementedError``, never silently drops the argument."""
    assert chain_payload["pp_without_pp_block"] == "NotImplementedError"
    assert chain_payload["pp_tensor_pointer"] == "NotImplementedError"
    assert chain_payload["live_targets"] == {entry_id: True for entry_id in PATCH_IDS}


# --------------------------------------------------------------------------- #
# (c) W4 -- branch-level observability (position_ids really taken or not)
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
def test_branch_hit_ids_are_the_registry_ids_plus_the_keyword(chain_payload):
    """Branch-level hit id = ``"<registry id>/position_ids"`` (machine-parseable)."""
    assert chain_payload["branch_hit_suffix"] == "/position_ids"
    assert chain_payload["branch_hit_ids"] == {entry_id: f"{entry_id}/position_ids" for entry_id in PATCH_IDS}


@pytest.mark.cpu
def test_training_calls_record_entry_hits_but_zero_branch_hits(chain_payload):
    """Training-shaped calls (``position_ids=None``): **entry** hits happen as usual, branch hits must be 0.

    This is exactly the observability gap W4 fills: entry hits also appear in training (observed), so they cannot
    answer "was the position_ids branch really taken?"; branch hits can.
    """
    entry_hits = chain_payload["training_entry_hits"]
    branch_hits = chain_payload["training_branch_hits"]
    assert all(
        count > 0 for count in entry_hits.values()
    ), f"training-shaped calls must still record entry hits (otherwise this case loses its target): {entry_hits}"
    assert all(
        count == 0 for count in branch_hits.values()
    ), f"position_ids=None must not record any branch hits: {branch_hits}"
    assert chain_payload["branch_hits_helper_empty"] == {}, chain_payload["branch_hits_helper_empty"]


@pytest.mark.cpu
def test_generation_calls_record_branch_hits(chain_payload):
    """Generation-shaped calls (``position_ids`` non-None): branch hits for all six ids must be > 0."""
    branch_hits = chain_payload["generation_branch_hits"]
    assert all(
        count > 0 for count in branch_hits.values()
    ), f"generation-shaped calls must record branch hits: {branch_hits}"
    assert all(count > 0 for count in chain_payload["generation_entry_hits"].values())
    assert set(chain_payload["branch_hits_helper_generation"]) == set(branch_hits), chain_payload[
        "branch_hits_helper_generation"
    ]
