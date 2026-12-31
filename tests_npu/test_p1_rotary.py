"""W14 unit cases (rotary half) -- P07 + NPU rotary correctness.

This file is part of landing the W22 artifacts early (v4.1 §7 step 4: W14 lands first, the P07
assertions live here).
**Only additions: no changes to any `src/nanotron/**` shared file and no changes to upstream `tests/`.**

Covered content
---------------
======================================  ==========  ===============================================
case                                    registry id assertion points
======================================  ==========  ===============================================
``test_rotary_init_npu``                P07 (REPL)  upstream `torch.arange(device="cuda")` fails on
                                                    this machine; after the patch `freqs_cis` is on
                                                    npu with values == CPU reference
``test_nn_rotary_uses_npu_shim``        S3 + P07    `nanotron.nn.rotary`'s `flash_apply_rotary_emb`
                                                    is the NPU implementation; the base class of
                                                    `FlashRotaryEmbedding` is the shim
``test_apply_rotary_emb_matches_torch`` --          NPU `apply_rotary_emb` is `allclose` to the
                                                    torch reference
``test_rotary_positional_vs_keyword``   --          positional args (qwen.py:274 form) and keyword
                                                    args give the same result
``test_rotary_partial_passthrough``     --          partial rotary: channels outside rotary_dim
                                                    pass through unchanged
``test_rotary_registry_audit``          P07         entry registered / applier present / applied /
                                                    fingerprint matched
======================================  ==========  ===============================================

Prerequisites
-------------
* An available NPU with the active backend set to NPU (`NANOTRON_DEVICE=npu`) -- guarded by the
  `require_npu` fixture in `conftest.py` (the fixture also triggers `bootstrap.install()`, one of
  the five sanctioned activation points). When NPU is unavailable, `pytest.skip` (an environment
  issue, not a numeric conclusion).
* **No torch / torch_npu / nanotron imports at module import time**: keeps `--collect-only` free
  of side effects and errors.

Scope notes
-----------
* No assertion depends on real CUDA hardware behavior: torch on this machine is `2.14.0+cpu`, so
  the failure of `device="cuda"` is a static/structural conclusion evidenced by the **exception
  type**, not a CUDA hardware verification.
"""

from __future__ import annotations

import pytest

#: Registry ids covered by this file.
PATCH_IDS = ("P07",)
#: Module implementing the P07 applier.
APPLIER_MODULE = "nanotron.npu.patches.rotary"


@pytest.mark.npu
def test_rotary_init_npu(require_npu):
    """P07: `nanotron.nn.rotary.RotaryEmbedding.__init__` must be the NPU version and place the buffer on npu."""
    import torch
    from nanotron.nn.rotary import RotaryEmbedding
    from nanotron.npu.patches import rotary as npu_rotary

    assert npu_rotary.is_applied(), "P07 not applied (bootstrap not activated?)"
    assert RotaryEmbedding.__init__ is npu_rotary.npu_rotary_embedding_init

    upstream = npu_rotary.UPSTREAM_TARGETS["P07"]
    assert upstream is not npu_rotary.npu_rotary_embedding_init

    dim, max_seq_len, base = 8, 16, 10000.0

    # The upstream version is unusable on this machine (torch 2.14.0+cpu): `device="cuda"` blows up.
    instance = RotaryEmbedding.__new__(RotaryEmbedding)
    with pytest.raises(AssertionError) as excinfo:
        upstream(instance, dim=dim, max_seq_len=max_seq_len, base=base)
    assert "CUDA" in str(excinfo.value), str(excinfo.value)

    # Patched version: the buffer is on npu.
    module = RotaryEmbedding(dim=dim, max_seq_len=max_seq_len, base=base)
    freqs_cis = module.freqs_cis
    assert freqs_cis.device.type == "npu", f"freqs_cis.device={freqs_cis.device}"
    assert freqs_cis.dtype == torch.float32, f"dtype={freqs_cis.dtype}"
    assert tuple(freqs_cis.shape) == (dim // 2,), f"shape={tuple(freqs_cis.shape)}"

    # Values = 1 / base ** (arange(0, dim, 2) / dim) (CPU reference).
    # NPU pow differs from CPU in the last 1 ULP (measured relative error ~1.2e-7), so rtol=1e-6
    # is used rather than exact equality.
    reference = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
    max_rel = ((freqs_cis.cpu() - reference).abs() / reference.abs()).max().item()
    assert torch.allclose(
        freqs_cis.cpu(), reference, rtol=1e-6, atol=0
    ), f"freqs_cis={freqs_cis.cpu().tolist()} reference={reference.tolist()} max_rel={max_rel:.3e}"

    # The two inference cache buffers are still None (upstream semantics unchanged).
    assert module.cos_values is None and module.sin_values is None

    # forward works: shape unchanged + finite values.
    embeddings = module(seq_length=max_seq_len)
    assert embeddings.device.type == "npu"
    assert tuple(embeddings.shape) == (max_seq_len, dim), f"shape={tuple(embeddings.shape)}"
    assert bool(torch.isfinite(embeddings).all())


@pytest.mark.npu
def test_nn_rotary_uses_npu_shim(require_npu):
    """Shim S3 active: the flash symbols in `nanotron.nn.rotary` are the NPU implementations
    (upstream file untouched).
    """
    import nanotron.nn.rotary as nn_rotary
    from nanotron.npu.kernels import rotary as npu_rotary_kernel

    assert nn_rotary.flash_apply_rotary_emb is npu_rotary_kernel.apply_rotary_emb
    assert nn_rotary.OrigFlashRotaryEmbedding is npu_rotary_kernel.RotaryEmbedding
    assert issubclass(nn_rotary.FlashRotaryEmbedding, npu_rotary_kernel.RotaryEmbedding)


@pytest.mark.npu
def test_apply_rotary_emb_matches_torch(require_npu):
    """NPU `apply_rotary_emb` (fused npu_rotary_mul) is allclose to the pure torch reference."""
    import torch
    from nanotron.npu import fallback
    from nanotron.npu.kernels.rotary import (
        apply_rotary_emb,
        apply_rotary_emb_ref,
        fused_rotary_supported,
    )

    fallback.reset_fallback_events()

    batch, seqlen, heads, head_dim, rotary_dim = 2, 6, 3, 16, 16
    torch.manual_seed(0)
    x = torch.randn(batch, seqlen, heads, head_dim, device="npu", dtype=torch.float32)
    freqs = torch.outer(
        torch.arange(seqlen, device="npu", dtype=torch.float32),
        1.0 / (10000.0 ** (torch.arange(0, rotary_dim, 2, device="npu", dtype=torch.float32) / rotary_dim)),
    )
    cos, sin = torch.cos(freqs), torch.sin(freqs)

    assert fused_rotary_supported(
        x, rotary_dim, interleaved=False, cos=cos, sin=sin
    ), "this case's shape must take the fused path, otherwise npu_rotary_mul is not exercised"

    out = apply_rotary_emb(x, cos, sin, interleaved=False)
    ref = apply_rotary_emb_ref(x, cos, sin, interleaved=False)

    assert out.shape == x.shape and out.device.type == "npu"
    assert torch.allclose(out, ref, rtol=1e-5, atol=1e-6), f"max_abs_diff={(out - ref).abs().max().item():.3e}"
    assert fallback.get_fallback_events() == [], f"unexpected fallback: {fallback.get_fallback_events()}"

    # interleaved=True aligns too.
    out_i = apply_rotary_emb(x, cos, sin, interleaved=True)
    ref_i = apply_rotary_emb_ref(x, cos, sin, interleaved=True)
    assert torch.allclose(
        out_i, ref_i, rtol=1e-5, atol=1e-6
    ), f"interleaved max_abs_diff={(out_i - ref_i).abs().max().item():.3e}"


@pytest.mark.npu
def test_rotary_positional_vs_keyword(require_npu):
    """Positional-arg detection works: passing `kv` positionally (qwen.py:274 form) matches the keyword form."""
    import torch
    from nanotron.npu.kernels.rotary import RotaryEmbedding as NpuFlashRotaryEmbedding

    batch, seqlen, heads, head_dim = 2, 5, 3, 16
    rotary = NpuFlashRotaryEmbedding(dim=head_dim, base=10000.0, interleaved=False)

    torch.manual_seed(1)
    q = torch.randn(batch, seqlen, heads, head_dim, device="npu", dtype=torch.float32)
    kv = torch.randn(batch, seqlen, 2, heads, head_dim, device="npu", dtype=torch.float32)

    q_kw, kv_kw = rotary(q, kv=kv, seqlen_offset=0, max_seqlen=seqlen)
    assert rotary.last_forward_binding["kv"] == "kwarg", rotary.last_forward_binding

    # The qwen.py:274 call form: `self.rotary_emb(q, kv, seqlen_offset=..., max_seqlen=...)`
    q_pos, kv_pos = rotary(q, kv, seqlen_offset=0, max_seqlen=seqlen)
    assert rotary.last_forward_binding["kv"] == "positional", rotary.last_forward_binding

    assert torch.equal(q_kw, q_pos), "q differs between positional and keyword passing"
    assert torch.equal(kv_kw, kv_pos), "kv differs between positional and keyword passing"
    assert kv_pos.shape == kv.shape, f"kv shape={tuple(kv_pos.shape)}"
    assert bool(torch.isfinite(q_pos).all()) and bool(torch.isfinite(kv_pos).all())


@pytest.mark.npu
def test_rotary_partial_passthrough(require_npu):
    """partial rotary: only the first rotary_dim channels are rotated; the rest pass through unchanged."""
    import torch
    from nanotron.npu.kernels.rotary import apply_rotary_emb

    batch, seqlen, heads, head_dim, rotary_dim = 1, 4, 2, 16, 8
    torch.manual_seed(2)
    x = torch.randn(batch, seqlen, heads, head_dim, device="npu", dtype=torch.float32)
    freqs = torch.outer(
        torch.arange(seqlen, device="npu", dtype=torch.float32),
        1.0 / (10000.0 ** (torch.arange(0, rotary_dim, 2, device="npu", dtype=torch.float32) / rotary_dim)),
    )
    cos, sin = torch.cos(freqs), torch.sin(freqs)

    out = apply_rotary_emb(x, cos, sin, interleaved=False)

    assert out.shape == x.shape
    assert torch.equal(
        out[..., rotary_dim:], x[..., rotary_dim:]
    ), "channels outside rotary_dim must remain bit-for-bit unchanged"
    assert not torch.equal(out[..., :rotary_dim], x[..., :rotary_dim]), "channels inside rotary_dim must be rotated"


@pytest.mark.npu
def test_rotary_registry_audit(require_npu):
    """P07 registered / condition / applier / applied / REPL fingerprint matches the live source."""
    from nanotron.npu import fingerprint, registry
    from nanotron.npu.patches import applier_module_name

    for patch_id in PATCH_IDS:
        spec = registry.get(patch_id)
        assert spec is not None, f"{patch_id} is not registered"
        assert spec.condition == registry.CONDITION_NPU
        assert spec.kind == "REPL"
        assert applier_module_name(patch_id) == APPLIER_MODULE
        assert registry.is_applied(patch_id), f"{patch_id} is not applied"
        matched, detail = fingerprint.check_pinned(spec.upstream_fingerprint)
        assert matched, f"{patch_id} fingerprint drifted: {detail}"

    assert registry.validate() == []
