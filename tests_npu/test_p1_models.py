"""W14 unit cases (models half) -- P08 / P09 / P10 / P11 / P12 / P13.

This file is part of landing the W22 artifacts early (v4.1 §7 step 4: W14 lands first,
the P08-P13 assertions live here).
**Only additions: no changes to any `src/nanotron/**` shared file and no changes to upstream `tests/`.**

Covered registry entries (all `condition = NANOTRON_DEVICE==npu`)
--------------------------------------------------------------
======================================  ==========  ===============================================
case                                    registry id assertion points
======================================  ==========  ===============================================
``test_llama_rotary_init``              P08 (REPL)  upstream `.to("cuda")` / assert fails on this
                                                    machine; after the patch `freqs_cis` lives on
                                                    npu with values == CPU reference; forward works
``test_proxy_wrap_llama``               P09/P10     `LlamaRotaryEmbedding.__init__` and
                                                    `LlamaModel.__init__` go through the W11 proxy;
                                                    `inv_freq` is on npu; the proxy rewrites the
                                                    `torch.device("cuda")` value form to npu and
                                                    restores everything on exit
``test_proxy_wrap_starcoder``           P11/P13     `StarcoderRotaryEmbedding.__init__`'s `inv_freq`
                                                    is placed on npu by the wrapper (upstream keeps
                                                    it on CPU); `GPTModel.__init__` goes through the
                                                    proxy
``test_starcoder_rotary_init``          P12 (REPL)  upstream :120 assert fails on this machine;
                                                    after the patch `inv_freq` is on npu with values
                                                    == CPU reference; idempotent; also initializes
                                                    when the input buffer sits on CPU
``test_starcoder2_import_minimal``      P11/P12     `import nanotron.models.starcoder2` succeeds +
                                                    minimal construction + `forward` shape/finite
``test_models_registry_audit``          P08-P13     entries registered / condition / applier /
                                                    applied / REPL fingerprints match the live
                                                    source / `validate()` clean
``test_proxy_wrap_qwen``                P14         `Qwen2Model.__init__` goes through the W11
                                                    proxy; the `torch.device("cuda")` value form is
                                                    rewritten to npu inside the window and fully
                                                    restored on exit
``test_qwen_pp_cu_seqlens``             P15 (REPL)  upstream body raises AttributeError on
                                                    TensorPointer; after the patch `cu_seqlens` is a
                                                    TensorPointer; the real-tensor path is equivalent
                                                    to upstream
``test_qwen_dense_backend_npu``         P16 (REPL)  dense early-return installed; document masking
                                                    explicitly raises `NotImplementedError`; ring keys
                                                    still `NotImplementedError`
``test_build_model_device_coerce``      P17         the signature default `torch.device("cuda")` is
                                                    bound by `apply_defaults()` and rewritten to
                                                    npu (works even without passing device); cpu
                                                    passes through unchanged
``test_qwen_registry_audit``            P14-P17     entries registered / condition / applier /
                                                    applied / P15/P16 REPL fingerprints match the
                                                    live source
======================================  ==========  ===============================================


Prerequisites
-------------
* An available NPU with the active backend set to NPU (`NANOTRON_DEVICE=npu`) -- guarded by the
  `require_npu` fixture in `conftest.py` (the fixture also triggers `bootstrap.install()`, one of
  the five sanctioned activation points).
* **No torch / torch_npu / nanotron imports at module import time**: keeps `--collect-only` free
  of side effects and errors.

Scope notes
-----------
* The **real construction** for P10 / P13 (`P2P(device=torch.device("npu"))`) needs a
  `ParallelContext` (distributed); it is proven by out-of-repo scripts
  `/tmp/opencode/p1_step4b/{llama_forward,starcoder2}.py` (see the evidence directory). This file
  only asserts **structure + proxy capability** (`__nanotron_npu_patch__` marker + proxy value-form
  rewrite + restore).
* No assertion depends on real CUDA hardware behavior: torch on this machine is `2.14.0+cpu`, so
  the failure of `device="cuda"` is reported as a static/structural conclusion evidenced by the
  **exception type**, not a CUDA hardware verification.
"""

from __future__ import annotations

import pytest

#: Module implementing the W14 first-half appliers (single W14 target).
APPLIER_MODULE = "nanotron.npu.patches.models"
#: Targets of the W14 second half (qwen + models.base).
QWEN_APPLIER_MODULE = "nanotron.npu.patches.qwen"
BASE_APPLIER_MODULE = "nanotron.npu.patches.models_base"

#: **Explicit golden (intentional drift guard)** -- the set of patches with ``kind == "REPL"``
#: in the registry is **exactly** these 22. A REPL copies the upstream function body, so the
#: `upstream_fingerprint` drift check is the only guard that catches "upstream silently changed the
#: function body"; if the REPL set were **derived from `spec.kind`**, then turning one REPL into a
#: WRAP and dropping its `upstream_fingerprint` would let it **silently leave** the fingerprint
#: check. This table is **deliberately** hard-coded: adding / removing / changing the kind of a
#: REPL entry is a design change and must be edited here explicitly.
GOLDEN_REPL_IDS = frozenset(
    {
        "P01",
        "P04",
        "P06",
        "P07",
        "P08",
        "P12",
        "P15",
        "P16",
        "P21",
        "P22",
        "P23",
        "P29",
        "P31",
        "P32",
        "P33",
        "P34",
        "P41",
        "P45",
        "P54",
        "P56",
        "P57",
        "P59",
        # P2 generation: the six position_ids REPL entries (llama.py model / layer / attention)
        "P62",
        "P63",
        "P64",
        "P65",
        "P66",
        "P67",
        "P70",
    }
)

#: **Explicit golden (intentional drift guard)** -- the attention implementations covered by P16's
#: dense early-return are **exactly** these two. One extra / one missing implementation in the
#: dense set would silently change "which _attn_implementation values take the packed dense path",
#: so it must be confirmed explicitly instead of just asserting "non-empty + subset of all
#: registered implementations".
GOLDEN_DENSE_ATTENTION_IMPLS = frozenset({"sdpa", "flex_attention"})


def _assert_golden_repl_ids(registry, fingerprint) -> None:
    """Golden REPL set + per-entry fingerprint drift check (an **intentional** drift guard on top
    of the derived check).

    Asserts three things:

    1. the set of ``kind == "REPL"`` patches in the registry is **exactly** :data:`GOLDEN_REPL_IDS`
       (bidirectional: one extra / one missing / a kind change all fail);
    2. every golden id satisfies ``spec.kind == "REPL"`` (not just "in PATCH_KINDS");
    3. every golden id carries a parseable ``upstream_fingerprint`` matching the live upstream
       source -- i.e. the **fingerprint drift check really reaches every single REPL**.
    """
    derived = {spec.id for spec in registry.dump_patches() if spec.kind == "REPL"}
    assert derived == GOLDEN_REPL_IDS, (
        f"REPL set drifted: measured {sorted(derived)}, golden {sorted(GOLDEN_REPL_IDS)}. "
        "Adding / removing / changing the kind of a REPL entry is a design change; "
        "GOLDEN_REPL_IDS must be updated explicitly."
    )

    problems = []
    for entry_id in sorted(GOLDEN_REPL_IDS):
        spec = registry.get(entry_id)
        assert spec is not None, f"{entry_id}: golden REPL id is not registered"
        assert spec.kind == "REPL", f"{entry_id}: kind={spec.kind!r} (golden requires REPL)"
        pinned = spec.upstream_fingerprint
        if not pinned or not str(pinned).strip():
            problems.append(f"{entry_id}: REPL is missing upstream_fingerprint")
            continue
        matched, detail = fingerprint.check_pinned(pinned)
        if not matched:
            problems.append(f"{entry_id}: fingerprint drifted from upstream source -> {detail}")
    assert not problems, "golden REPL fingerprint problems: " + "; ".join(problems)


def _module_patch_ids(*module_names: str) -> tuple:
    """Registry ids audited by this file -- **derived** from ``patches.APPLIER_MODULES``.

    Root-cause fix: this used to be a hard-coded ``("P08", ..., "P13")`` / ``("P14", ..., "P17")``
    snapshot, so when an applier module gained a new id (e.g. P54 landing in
    ``patches.models``) the audit stopped covering it without failing. With derivation, "which ids
    the applier declares" and "which ids the audit checks" stay in sync forever.
    """
    from nanotron.npu import registry
    from nanotron.npu.patches import APPLIER_MODULES

    ids = tuple(
        entry_id
        for entry_id, module_name in APPLIER_MODULES.items()
        if module_name in module_names and registry.get(entry_id) is not None
    )
    assert ids, f"no registry id falls under {module_names} (applier table drifted?)"
    return ids


@pytest.mark.npu
def test_llama_rotary_init(require_npu):
    """P08: `llama.RotaryEmbedding.init_rotary_embeddings` must be the NPU version."""
    import torch
    from nanotron.models.llama import RotaryEmbedding
    from nanotron.npu.patches import models as npu_models

    assert npu_models.is_applied("P08"), "P08 not applied (bootstrap not activated?)"
    assert RotaryEmbedding.init_rotary_embeddings is npu_models.npu_llama_init_rotary_embeddings

    upstream = npu_models.UPSTREAM_TARGETS["P08"]
    assert upstream is not npu_models.npu_llama_init_rotary_embeddings

    dim, end, theta = 8, 16, 10000.0
    module = RotaryEmbedding(dim=dim, end=end, theta=theta)

    # The upstream version is unusable on this machine (torch 2.14.0+cpu): `torch.empty(device="cuda")` blows up.
    with pytest.raises(AssertionError) as excinfo:
        upstream(module)
    assert "CUDA" in str(excinfo.value), str(excinfo.value)

    # Patched version: the buffer lives on npu.
    module.init_rotary_embeddings()
    freqs_cis = module.freqs_cis
    assert module._initialized_buffer is True
    assert freqs_cis.device.type == "npu", f"freqs_cis.device={freqs_cis.device}"
    assert freqs_cis.dtype == torch.float32
    assert tuple(freqs_cis.shape) == (end, dim // 2, 2), f"shape={tuple(freqs_cis.shape)}"

    # Values == view_as_real(polar(1, outer(t, freqs))) (CPU reference, element-wise comparison).
    freqs_cpu = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float)[: dim // 2] / dim))
    t_cpu = torch.arange(end, dtype=torch.float)
    reference = torch.view_as_real(torch.polar(torch.ones_like(freqs_cpu), torch.outer(t_cpu, freqs_cpu).float()))
    max_abs = (freqs_cis.cpu() - reference).abs().max().item()
    assert max_abs < 1e-6, f"max_abs_diff={max_abs:.3e}"

    # Idempotent: the second call returns immediately.
    module.init_rotary_embeddings()
    assert torch.equal(module.freqs_cis, freqs_cis)

    # forward works (interleaved rotary: x is [b, s, h, d]).
    x = torch.randn(2, 5, 3, dim, device="npu", dtype=torch.float32)
    position_ids = torch.arange(5, device="npu", dtype=torch.long).unsqueeze(0).expand(2, 5)
    out = module(x, position_ids=position_ids)
    assert tuple(out.shape) == tuple(x.shape), f"shape={tuple(out.shape)}"
    assert out.device.type == "npu" and out.dtype == torch.float32
    assert bool(torch.isfinite(out).all())


@pytest.mark.npu
def test_proxy_wrap_llama(require_npu):
    """P09 / P10: both llama WRAP-PROXY patches must rewrite device literals via the W11 engine and fully restore."""
    import nanotron.models.llama as llama
    import torch
    from nanotron.models.llama import LlamaModel, LlamaRotaryEmbedding
    from nanotron.npu.patches import models as npu_models
    from nanotron.npu.patches._torch_proxy import assert_restored, get_engine, torch_identity_baseline

    baseline = torch_identity_baseline()

    # ---- P09 ------------------------------------------------------------------
    assert npu_models.is_applied("P09")
    wrapper = LlamaRotaryEmbedding.__init__
    assert getattr(wrapper, "__nanotron_npu_patch__", None) == "P09"
    upstream_init = npu_models.UPSTREAM_TARGETS["P09"]
    assert wrapper.__nanotron_npu_wrapped__ is upstream_init
    assert upstream_init.__module__ == "nanotron.models.llama"

    # The upstream __init__ is unusable on this machine (torch.empty(device="cuda")).
    instance = LlamaRotaryEmbedding.__new__(LlamaRotaryEmbedding)
    with pytest.raises(AssertionError) as excinfo:
        upstream_init(instance, dim=8, end=16)
    assert "CUDA" in str(excinfo.value), str(excinfo.value)

    module = LlamaRotaryEmbedding(dim=8, end=16)
    assert module.inv_freq.device.type == "npu", f"inv_freq.device={module.inv_freq.device}"
    assert module.inv_freq.dtype == torch.float32
    assert tuple(module.inv_freq.shape) == (4,)
    reference = 1.0 / (500000.0 ** (torch.arange(0, 8, 2, dtype=torch.float) / 8))
    assert torch.allclose(module.inv_freq.cpu(), reference, rtol=1e-6, atol=0)

    # ---- P10 ------------------------------------------------------------------
    assert npu_models.is_applied("P10")
    model_init = LlamaModel.__init__
    assert getattr(model_init, "__nanotron_npu_patch__", None) == "P10"
    upstream_model_init = npu_models.UPSTREAM_TARGETS["P10"]
    assert model_init.__nanotron_npu_wrapped__ is upstream_model_init
    assert upstream_model_init.__module__ == "nanotron.models.llama"

    # Proxy capability: the `torch.device("cuda")` value form at llama.py:827 is rewritten to npu inside the window.
    engine = get_engine()
    with engine.scope(llama) as proxy:
        assert proxy.device("cuda") == torch.device("npu")
        assert llama.torch is proxy, "module.torch must be the proxy inside the window"
    evidence = assert_restored(llama, baseline)
    assert evidence["module_torch_is_torch"] and evidence["engine_depth"] == 0


@pytest.mark.npu
def test_proxy_wrap_starcoder(require_npu):
    """P11 / P13: the two starcoder2 WRAP-PROXY patches (inv_freq device placement + P2P device)."""
    import nanotron.models.starcoder2 as starcoder2
    import torch
    from nanotron.models.starcoder2 import GPTModel, StarcoderRotaryEmbedding
    from nanotron.npu.patches import models as npu_models
    from nanotron.npu.patches._torch_proxy import assert_restored, get_engine, torch_identity_baseline

    baseline = torch_identity_baseline()

    # ---- P11 ------------------------------------------------------------------
    assert npu_models.is_applied("P11")
    wrapper = StarcoderRotaryEmbedding.__init__
    assert getattr(wrapper, "__nanotron_npu_patch__", None) == "P11"
    upstream_init = npu_models.UPSTREAM_TARGETS["P11"]
    assert wrapper.__nanotron_npu_wrapped__ is upstream_init
    assert upstream_init.__module__ == "nanotron.models.starcoder2"

    # The upstream __init__ registers inv_freq on **CPU** (no device literal).
    plain = StarcoderRotaryEmbedding.__new__(StarcoderRotaryEmbedding)
    upstream_init(plain, head_dim=8, base=10000)
    assert plain.inv_freq.device.type == "cpu", f"upstream inv_freq.device={plain.inv_freq.device}"

    # After the patch: the same constructor places the buffer on the active backend device.
    module = StarcoderRotaryEmbedding(head_dim=8, base=10000)
    assert module.inv_freq.device.type == "npu", f"inv_freq.device={module.inv_freq.device}"
    assert module.inv_freq.dtype == torch.float32
    assert tuple(module.inv_freq.shape) == (4,)
    assert module._initialized_buffer is False

    # ---- P13 ------------------------------------------------------------------
    assert npu_models.is_applied("P13")
    gpt_init = GPTModel.__init__
    assert getattr(gpt_init, "__nanotron_npu_patch__", None) == "P13"
    upstream_gpt_init = npu_models.UPSTREAM_TARGETS["P13"]
    assert gpt_init.__nanotron_npu_wrapped__ is upstream_gpt_init
    assert upstream_gpt_init.__module__ == "nanotron.models.starcoder2"

    engine = get_engine()
    with engine.scope(starcoder2) as proxy:
        assert proxy.device("cuda") == torch.device("npu")  # value form at starcoder2.py:1270
    evidence = assert_restored(starcoder2, baseline)
    assert evidence["module_torch_is_torch"] and evidence["engine_depth"] == 0


@pytest.mark.npu
def test_starcoder_rotary_init(require_npu):
    """P12: `StarcoderRotaryEmbedding.init_rotary_embeddings` must be the NPU version."""
    import torch
    from nanotron.models.starcoder2 import StarcoderRotaryEmbedding
    from nanotron.npu.patches import models as npu_models

    assert npu_models.is_applied("P12")
    assert StarcoderRotaryEmbedding.init_rotary_embeddings is npu_models.npu_starcoder_init_rotary_embeddings
    upstream = npu_models.UPSTREAM_TARGETS["P12"]
    assert upstream is not npu_models.npu_starcoder_init_rotary_embeddings

    head_dim, base = 8, 10000
    module = StarcoderRotaryEmbedding(head_dim=head_dim, base=base)

    # The upstream version is unusable on this machine: the `assert self.inv_freq.device.type == "cuda"` at :120 fails.
    with pytest.raises(AssertionError):
        upstream(module)

    module.init_rotary_embeddings()
    inv_freq = module.inv_freq
    assert module._initialized_buffer is True
    assert inv_freq.device.type == "npu", f"inv_freq.device={inv_freq.device}"
    assert inv_freq.dtype == torch.float32
    assert tuple(inv_freq.shape) == (head_dim // 2,)

    reference = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float) / head_dim))
    assert torch.allclose(
        inv_freq.cpu(), reference, rtol=1e-6, atol=0
    ), f"inv_freq={inv_freq.cpu().tolist()} reference={reference.tolist()}"

    # Idempotent: the second call returns immediately.
    module.init_rotary_embeddings()
    assert torch.equal(module.inv_freq, inv_freq)

    # When the input buffer is on CPU (not placed by P11), P12 can still initialize -- proving the assert
    # was really removed rather than rewritten.
    plain = StarcoderRotaryEmbedding.__new__(StarcoderRotaryEmbedding)
    npu_models.UPSTREAM_TARGETS["P11"](plain, head_dim=head_dim, base=base)
    assert plain.inv_freq.device.type == "cpu"
    plain.init_rotary_embeddings()
    assert plain.inv_freq.device.type == "npu" and plain._initialized_buffer is True


@pytest.mark.npu
def test_starcoder2_import_minimal(require_npu):
    """`import nanotron.models.starcoder2` succeeds + minimal construction + rotary forward is correct."""
    import nanotron.models.starcoder2 as starcoder2
    import torch
    from nanotron.config import Starcoder2Config

    config = Starcoder2Config(hidden_size=64, num_attention_heads=2, num_hidden_layers=1, vocab_size=128)
    assert config.is_starcoder2_config is True

    rotary = starcoder2.StarcoderRotaryEmbedding(head_dim=16, base=10000)
    assert rotary.inv_freq.device.type == "npu"

    batch, seq_len, heads, head_dim = 2, 4, 2, 16
    torch.manual_seed(3)
    query = torch.randn(batch, seq_len, heads, head_dim, device="npu", dtype=torch.float32)
    key = torch.randn(batch, seq_len, heads, head_dim, device="npu", dtype=torch.float32)
    q_out, k_out = rotary(query, key)

    assert tuple(q_out.shape) == tuple(query.shape) and tuple(k_out.shape) == tuple(key.shape)
    assert q_out.device.type == "npu"
    assert bool(torch.isfinite(q_out).all()) and bool(torch.isfinite(k_out).all())
    assert not torch.equal(q_out, query), "rotary must change the query"

    # Matches a hand-written reference: cos/sin come from cos_sin(), rotation uses the module-level rotate_half.
    cos, sin = rotary.cos_sin(seq_len, 0, query.device, query.dtype)
    ref_q = (query * cos) + (starcoder2.rotate_half(query) * sin)
    assert torch.allclose(q_out, ref_q, rtol=1e-5, atol=1e-6), f"max_abs_diff={(q_out - ref_q).abs().max().item():.3e}"


@pytest.mark.npu
def test_models_registry_audit(require_npu):
    """Every id declared by ``patches.models`` is registered / condition / applier / applied.

    The id set is derived from ``APPLIER_MODULES``; the **REPL set additionally has an explicit
    golden** (:data:`GOLDEN_REPL_IDS`) -- a REPL set derived from ``spec.kind`` cannot catch
    "turn a REPL into a WRAP and delete its fingerprint" silent escapes, so both are kept.
    """
    from nanotron.npu import fingerprint, registry
    from nanotron.npu.patches import APPLIER_MODULES, applier_module_name

    patch_ids = _module_patch_ids(APPLIER_MODULE)
    repl_ids = [patch_id for patch_id in patch_ids if registry.get(patch_id).kind == "REPL"]

    for patch_id in patch_ids:
        spec = registry.get(patch_id)
        assert spec is not None, f"{patch_id} is not registered"
        assert spec.condition == registry.CONDITION_NPU
        assert spec.kind in registry.PATCH_KINDS, f"{patch_id} kind={spec.kind!r}"
        assert spec.enabled is True
        assert applier_module_name(patch_id) == APPLIER_MODULE
        assert APPLIER_MODULES[patch_id] == APPLIER_MODULE
        assert registry.is_applied(patch_id), f"{patch_id} is not applied"

    # Explicit golden: all 22 REPL entries have kind == "REPL" and each goes through the fingerprint drift check.
    _assert_golden_repl_ids(registry, fingerprint)

    # The derived check is kept too (REPL entries declared by this module must pin their fingerprints as well).
    for patch_id in repl_ids:
        spec = registry.get(patch_id)
        assert spec.upstream_fingerprint, f"{patch_id} REPL is missing a fingerprint"
        matched, detail = fingerprint.check_pinned(spec.upstream_fingerprint)
        assert matched, f"{patch_id} fingerprint drifted: {detail}"

    assert registry.validate() == []


# ============================================================================= #
# W14 second half -- P14 / P15 / P16 / P17 (qwen + models.base)
# ============================================================================= #

#: The W14 second-half id set is likewise derived from ``APPLIER_MODULES`` (see ``_module_patch_ids``).
QWEN_AUDIT_MODULES = (QWEN_APPLIER_MODULE, BASE_APPLIER_MODULE)


@pytest.mark.npu
def test_proxy_wrap_qwen(require_npu):
    """P14: ``qwen.Qwen2Model.__init__`` must rewrite device literals via the W11 engine and fully restore."""
    import nanotron.models.qwen as qwen
    import torch
    from nanotron.models.qwen import Qwen2Model
    from nanotron.npu.patches import qwen as npu_qwen
    from nanotron.npu.patches._torch_proxy import assert_restored, get_engine, torch_identity_baseline

    baseline = torch_identity_baseline()

    assert npu_qwen.is_applied("P14"), "P14 not applied (bootstrap not activated?)"
    wrapper = Qwen2Model.__init__
    assert getattr(wrapper, "__nanotron_npu_patch__", None) == "P14"
    upstream_init = npu_qwen.UPSTREAM_TARGETS["P14"]
    assert wrapper.__nanotron_npu_wrapped__ is upstream_init
    assert upstream_init.__module__ == "nanotron.models.qwen"

    # Proxy capability: the `torch.device("cuda")` value form at qwen.py:692 is rewritten to npu inside the window.
    engine = get_engine()
    with engine.scope(qwen) as proxy:
        assert proxy.device("cuda") == torch.device("npu")
        assert qwen.torch is proxy, "module.torch must be the proxy inside the window"
    evidence = assert_restored(qwen, baseline)
    assert evidence["module_torch_is_torch"] and evidence["engine_depth"] == 0


@pytest.mark.npu
def test_qwen_pp_cu_seqlens(require_npu):
    """P15: ``Qwen2Model.forward`` must forward the cu_seqlens pointer when PP>1 (TensorPointer)."""
    import torch
    from nanotron.models.qwen import Qwen2Model
    from nanotron.npu.patches import qwen as npu_qwen
    from nanotron.parallel.pipeline_parallel.tensor_pointer import TensorPointer

    assert npu_qwen.is_applied("P15"), "P15 not applied (bootstrap not activated?)"
    assert Qwen2Model.forward is npu_qwen.npu_qwen2_model_forward
    upstream = npu_qwen.UPSTREAM_TARGETS["P15"]
    assert upstream is not npu_qwen.npu_qwen2_model_forward
    assert upstream.__module__ == "nanotron.models.qwen"

    seen = []

    class _Decoder:
        def __call__(self, **kwargs):
            seen.append(kwargs["cu_seqlens"])
            return kwargs

    class _Stub:
        class config:  # noqa: N801 - mimics Qwen2Config attribute access
            _attn_implementation = "sdpa"

        token_position_embeddings = staticmethod(
            lambda input_ids, position_ids: {"input_embeds": "embeds", "position_ids": position_ids}
        )
        decoder = [_Decoder()]
        final_layer_norm = staticmethod(lambda input: {"hidden_states": input})
        lm_head = staticmethod(lambda x: {"logits": "logits"})

    model = _Stub()

    # ---- PP>1: a non-first stage receives a TensorPointer --------------------------
    pointer = TensorPointer(group_rank=3)
    out = npu_qwen.npu_qwen2_model_forward(model, input_ids=None, position_ids=pointer)
    assert out == "logits"
    assert len(seen) == 1 and isinstance(seen[0], TensorPointer), f"seen={seen}"
    assert seen[0].group_rank == 3

    # The upstream body necessarily blows up on the same input (TensorPointer has no numel())
    # -- proving this branch is required.
    with pytest.raises(AttributeError):
        upstream(model, input_ids=None, position_ids=pointer)

    # ---- PP=1: the real-tensor path is equivalent to upstream verbatim -------------
    seen.clear()
    position_ids = torch.tensor([[0, 1, 2, 3]], device="npu", dtype=torch.long)
    npu_qwen.npu_qwen2_model_forward(model, input_ids=None, position_ids=position_ids)
    cu = seen[0]
    assert torch.is_tensor(cu) and cu.dtype == torch.int32 and cu.device.type == "npu"
    assert cu.tolist() == [0, 4], f"cu_seqlens={cu.tolist()}"

    # ---- empty position_ids (numel == 0) keeps upstream semantics: cu_seqlens stays None ----
    seen.clear()
    empty = torch.zeros((1, 0), device="npu", dtype=torch.long)
    npu_qwen.npu_qwen2_model_forward(model, input_ids=None, position_ids=empty)
    assert seen[0] is None


@pytest.mark.npu
def test_qwen_dense_backend_npu(require_npu):
    """P16: dense early-return installed; document masking raises explicitly; ring keys still raise.

    Ring keys raise NotImplementedError as before.
    """
    import torch
    from nanotron.models.qwen import Qwen2Attention
    from nanotron.nn.attention import ALL_ATTENTION_FUNCTIONS
    from nanotron.npu.patches import attention as npu_attention
    from nanotron.npu.patches import qwen as npu_qwen
    from nanotron.parallel.pipeline_parallel.tensor_pointer import TensorPointer

    assert npu_qwen.is_applied("P16"), "P16 not applied (bootstrap not activated?)"
    assert Qwen2Attention.forward is npu_qwen.npu_qwen2_attention_forward
    upstream = npu_qwen.UPSTREAM_TARGETS["P16"]
    assert upstream is not npu_qwen.npu_qwen2_attention_forward
    assert upstream.__module__ == "nanotron.models.qwen"

    # Explicit golden (drift guard): the attention implementations covered by the dense early-return
    # are **exactly** {"sdpa", "flex_attention"}. Hard-coding this table forces "one extra / one
    # missing implementation in the dense set" to be confirmed explicitly -- asserting only
    # "non-empty + subset of ALL_ATTENTION_FUNCTIONS" would let any real registered subset
    # (anything except the empty set) pass.
    dense_impls = set(npu_qwen.DENSE_ATTENTION_IMPLS)
    assert dense_impls == GOLDEN_DENSE_ATTENTION_IMPLS, (
        f"DENSE_ATTENTION_IMPLS drifted: measured {sorted(dense_impls)}, "
        f"golden {sorted(GOLDEN_DENSE_ATTENTION_IMPLS)}"
    )
    # Derived invariant (still kept): the dense set must be **really registered** attention
    # implementations, and must not include the ring family explicitly refused on the NPU side.
    registered_impls = set(ALL_ATTENTION_FUNCTIONS)
    assert dense_impls, "DENSE_ATTENTION_IMPLS is empty (P16's dense early-return would never hit)"
    assert dense_impls <= registered_impls, (
        f"the dense set must contain really registered attention implementations: "
        f"{sorted(dense_impls - registered_impls)}"
    )
    refused = set(npu_attention.RING_KEYS)
    assert not (dense_impls & refused), (
        f"the dense set must not include the ring family explicitly refused on the NPU side: "
        f"{sorted(dense_impls & refused)}"
    )

    class _Cfg:
        def __init__(self, **kw):
            self.flex_attention_mask = kw.get("flex_attention_mask")
            self._use_doc_masking = kw.get("_use_doc_masking", False)

    class _Mod:
        def __init__(self, **kw):
            self.config = _Cfg(**kw)
            self.attention = type("A", (), {"flex_attention_mask": kw.get("attention_flex_mask")})()

    single_doc = torch.tensor([0, 8], dtype=torch.int32, device="npu")
    two_docs = torch.tensor([0, 4, 8], dtype=torch.int32, device="npu")

    # ---- allowed: single document / no document marker / TensorPointer -------------
    npu_qwen._reject_document_masking(_Mod(), single_doc)
    npu_qwen._reject_document_masking(_Mod(), None)
    npu_qwen._reject_document_masking(_Mod(), TensorPointer(group_rank=1))

    # ---- refused: the three ways document masking can be passed -------------------
    with pytest.raises(NotImplementedError) as excinfo:
        npu_qwen._reject_document_masking(_Mod(flex_attention_mask="document"), single_doc)
    assert "document masking" in str(excinfo.value)

    with pytest.raises(NotImplementedError):
        npu_qwen._reject_document_masking(_Mod(flex_attention_mask="sliding_window_document"), single_doc)

    with pytest.raises(NotImplementedError):
        npu_qwen._reject_document_masking(_Mod(_use_doc_masking=True), single_doc)

    with pytest.raises(NotImplementedError):
        npu_qwen._reject_document_masking(_Mod(attention_flex_mask="document"), single_doc)

    with pytest.raises(NotImplementedError) as excinfo:
        npu_qwen._reject_document_masking(_Mod(), two_docs)
    assert "documents_in_cu_seqlens=2" in str(excinfo.value)

    # ---- unpacked qkv dense combination is explicitly unsupported (no silent fallback) ----
    unpacked = type("M", (), {"_use_qkv_packed": False})()
    with pytest.raises(NotImplementedError):
        npu_qwen._npu_dense_attention(unpacked, qkv=None, seq_length=8)

    # ---- ring branches still raise NotImplementedError (set by P19) ----------------
    for key in npu_attention.RING_KEYS:
        assert key in ALL_ATTENTION_FUNCTIONS, key
        with pytest.raises(NotImplementedError):
            ALL_ATTENTION_FUNCTIONS[key](None, None, None, None)
    assert npu_attention.is_applied() is True


@pytest.mark.npu
def test_build_model_device_coerce(require_npu):
    """P17: the ``build_model`` signature default must be bound by ``apply_defaults()`` and rewritten."""
    import inspect

    import nanotron.models as models_pkg
    import nanotron.models.base as models_base
    import torch
    from nanotron.npu.patches import models_base as npu_models_base

    assert npu_models_base.is_applied(), "P17 not applied (bootstrap not activated?)"
    wrapper = models_base.build_model
    assert getattr(wrapper, "__nanotron_npu_patch__", None) == "P17"
    upstream = npu_models_base.UPSTREAM_TARGETS["P17"]
    assert wrapper.__nanotron_npu_wrapped__ is upstream
    assert upstream.__module__ == "nanotron.models.base"
    # trainer.py does `from nanotron.models import build_model` -- the re-export must be in sync.
    assert models_pkg.build_model is wrapper

    # The upstream signature and defaults are **unchanged** (the default is still torch.device("cuda")).
    assert inspect.signature(upstream).parameters["device"].default == torch.device("cuda")
    assert upstream.__defaults__[-1] == torch.device("cuda")

    # Verify the binding semantics with a stub of the same signature (no distributed dependency).
    calls = []

    def stub(model_builder, parallel_context, dtype, target_pp_ranks=None, device=torch.device("cuda")):
        calls.append(device)
        return "built"

    wrapped = npu_models_base._make_build_model_wrapper(stub)

    # (1) no device passed -> the default is bound by apply_defaults and rewritten to npu
    assert wrapped(lambda: None, "pc", torch.float32) == "built"
    assert calls[-1] == torch.device("npu"), f"device={calls[-1]}"

    # (2) explicit cuda (string form / value form) is rewritten too
    wrapped(lambda: None, "pc", torch.float32, device="cuda")
    assert calls[-1] == "npu"
    wrapped(lambda: None, "pc", torch.float32, device=torch.device("cuda", 1))
    assert calls[-1] == torch.device("npu", 1)

    # (3) cpu / None pass through unchanged
    wrapped(lambda: None, "pc", torch.float32, device=torch.device("cpu"))
    assert calls[-1] == torch.device("cpu")
    wrapped(lambda: None, "pc", torch.float32, device=None)
    assert calls[-1] is None

    # (4) Without apply_defaults: device is not in bound.arguments at all (exactly the G-E trap)
    bound = inspect.signature(stub).bind(lambda: None, "pc", torch.float32)
    assert "device" not in bound.arguments
    bound.apply_defaults()
    assert bound.arguments["device"] == torch.device("cuda")

    # coerce_device: value form / string form / others
    assert npu_models_base.coerce_device(torch.device("cuda")) == torch.device("npu")
    assert npu_models_base.coerce_device(torch.device("cuda", 2)) == torch.device("npu", 2)
    assert npu_models_base.coerce_device("cuda:3") == "npu:3"
    assert npu_models_base.coerce_device("cpu") == "cpu"
    assert npu_models_base.coerce_device(7) == 7


@pytest.mark.npu
def test_qwen_registry_audit(require_npu):
    """Every id declared by qwen / models.base is registered / condition / applier / applied.

    kind and the applier module are derived from ``registry.get(id)`` / ``patches.APPLIER_MODULES``;
    the **REPL set additionally has an explicit golden** (:data:`GOLDEN_REPL_IDS`), and the derived
    check is kept as well.
    """
    from nanotron.npu import fingerprint, registry
    from nanotron.npu.patches import APPLIER_MODULES, applier_module_name

    patch_ids = _module_patch_ids(*QWEN_AUDIT_MODULES)

    for patch_id in patch_ids:
        spec = registry.get(patch_id)
        assert spec is not None, f"{patch_id} is not registered"
        assert spec.condition == registry.CONDITION_NPU
        assert spec.kind in registry.PATCH_KINDS, f"{patch_id} kind={spec.kind!r}"
        assert spec.enabled is True
        module_name = APPLIER_MODULES[patch_id]
        assert (
            module_name in QWEN_AUDIT_MODULES
        ), f"{patch_id} applier target {module_name!r} is outside this file's audit scope"
        assert applier_module_name(patch_id) == module_name
        assert registry.is_applied(patch_id), f"{patch_id} is not applied"
        if spec.kind == "REPL":
            assert spec.upstream_fingerprint, f"{patch_id} REPL is missing a fingerprint"
            matched, detail = fingerprint.check_pinned(spec.upstream_fingerprint)
            assert matched, f"{patch_id} fingerprint drifted: {detail}"

    # Explicit golden: all 22 REPL entries have kind == "REPL" and each goes through the fingerprint drift check.
    _assert_golden_repl_ids(registry, fingerprint)

    assert registry.validate() == []
