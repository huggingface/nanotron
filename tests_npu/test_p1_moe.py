"""W14 (second half) unit cases -- P18 (``nn/moe.py::Router``) + shims S9/S9b (grouped gmm / permute / unpermute).

This file covers the registry entries (all ``condition = NANOTRON_DEVICE==npu``)
--------------------------------------------------------------------
======================================  =============  =============================================
case                                    registry id    assertion points
======================================  =============  =============================================
``test_router_device``                  P18            upstream ``torch.randn(..., device="cuda")``
                                                       fails on this machine; after the patch the
                                                       Router weight is on npu / fp32 / correct
                                                       shape; the W11 proxy takes effect inside the
                                                       window and is fully restored on exit
``test_gmm_matches_per_expert_matmul``  S9b            ``grouped_gemm.ops.gmm`` (really goes through
                                                       the fused ``torch_npu.npu_grouped_matmul``)
                                                       is ``allclose`` to the per-expert
                                                       ``torch.matmul`` reference
``test_permute_unpermute_inverse``      S9b            ``permute`` / ``unpermute`` are inverses
                                                       (top_k=1 exact element-wise equality, top_k=2
                                                       equals k times); expert blocks are contiguous
                                                       and keep their order inside a block
``test_moe_registry_audit``             P18 / S9 / S9b entries registered / condition / applier /
                                                       applied
======================================  =============  =============================================

Prerequisites
-------------
* An available NPU with the active backend set to NPU (``NANOTRON_DEVICE=npu``) -- guarded by the
  ``require_npu`` fixture in ``conftest.py`` (the fixture also triggers
  ``bootstrap.install()``, one of the five sanctioned activation points).
* **No torch / torch_npu / nanotron imports at module import time**: keeps ``--collect-only`` free
  of side effects and errors.

Scope notes
-----------
* ``Router.__init__`` only stores ``tp_pg`` in ``self`` (never calls ``.size()``), so this file
  constructs it **single-process** with ``tp_pg=None``; the distributed ``Qwen2MoELayer`` path is
  out of scope here.
* No assertion depends on real CUDA hardware behavior: torch on this machine is ``2.14.0+cpu``, so
  the failure of ``device="cuda"`` is a static/structural conclusion evidenced by the **exception
  type**, not a CUDA hardware verification.
"""

from __future__ import annotations

import pytest

#: Registry ids covered by this file.
PATCH_IDS = ("P18",)
SHIM_IDS = ("S9", "S9b")
#: Module implementing the P18 applier.
APPLIER_MODULE = "nanotron.npu.patches.moe"


def _tiny_config():
    from nanotron.config import Qwen2Config
    from nanotron.config.models_config import MoEConfig

    return Qwen2Config(
        hidden_size=16,
        num_attention_heads=2,
        num_hidden_layers=1,
        intermediate_size=32,
        vocab_size=64,
        max_position_embeddings=32,
        moe_config=MoEConfig(num_experts=4, top_k=2, moe_intermediate_size=8),
    )


@pytest.mark.npu
def test_router_device(require_npu):
    """P18: ``nn/moe.py::Router.__init__`` must be the NPU version (weight on npu, fp32)."""
    import nanotron.nn.moe as moe
    import torch
    from nanotron.nn.moe import Router
    from nanotron.npu.patches import moe as npu_moe
    from nanotron.npu.patches._torch_proxy import assert_restored, torch_identity_baseline

    assert npu_moe.is_applied(), "P18 not applied (bootstrap not activated?)"
    wrapper = Router.__init__
    assert getattr(wrapper, "__nanotron_npu_patch__", None) == "P18"
    upstream = npu_moe.UPSTREAM_TARGETS["P18"]
    assert wrapper.__nanotron_npu_wrapped__ is upstream
    assert upstream.__module__ == "nanotron.nn.moe"

    config = _tiny_config()

    # The upstream version is unusable on this machine (torch 2.14.0+cpu): torch.randn(device="cuda") blows up.
    plain = Router.__new__(Router)
    with pytest.raises(Exception) as excinfo:
        upstream(plain, config=config, parallel_config=None, tp_pg=None, layer_idx=0)
    assert "CUDA" in str(excinfo.value) or "cuda" in str(excinfo.value), str(excinfo.value)

    router = Router(config=config, parallel_config=None, tp_pg=None, layer_idx=0)
    weight = router.weight
    assert weight.device.type == "npu", f"weight.device={weight.device}"
    assert weight.dtype == torch.float32, f"weight.dtype={weight.dtype}"
    assert tuple(weight.shape) == (config.moe_config.num_experts, config.hidden_size), tuple(weight.shape)

    # gating / routing work on npu and top-k normalization matches upstream semantics (fp32 logits).
    baseline = torch_identity_baseline()
    x = torch.randn(6, config.hidden_size, device="npu", dtype=torch.float32)
    routing_weights, routing_indices = router(x)
    assert tuple(routing_weights.shape) == (6, config.moe_config.top_k)
    assert tuple(routing_indices.shape) == (6, config.moe_config.top_k)
    assert routing_weights.device.type == "npu" and routing_indices.device.type == "npu"
    assert routing_indices.dtype == torch.int32, f"indices.dtype={routing_indices.dtype}"
    assert bool(torch.isfinite(routing_weights).all())

    # The proxy window must be fully restored (module.torch / sys.modules['torch'] / engine depth).
    evidence = assert_restored(moe, baseline)
    assert evidence["module_torch_is_torch"] and evidence["engine_depth"] == 0


@pytest.mark.npu
def test_gmm_matches_per_expert_matmul(require_npu):
    """S9b: ``grouped_gemm.ops.gmm`` is allclose to the per-expert ``torch.matmul`` reference."""
    import sys

    import grouped_gemm.ops as ops
    import torch
    from nanotron.npu.kernels import moe_grouped

    # The S9/S9b shims are installed and point at the npu implementation.
    assert sys.modules["grouped_gemm.ops"] is sys.modules.get("grouped_gemm.ops")
    assert ops.gmm is moe_grouped.gmm
    assert ops.permute is moe_grouped.permute
    assert ops.unpermute is moe_grouped.unpermute

    torch.manual_seed(0)
    num_experts, k, n = 4, 16, 8
    counts = [3, 0, 5, 2]
    total = sum(counts)
    a = torch.randn(total, k, device="npu", dtype=torch.float32)
    b = torch.randn(num_experts, k, n, device="npu", dtype=torch.float32)
    batch_sizes = torch.tensor(counts, dtype=torch.int64)

    out = ops.gmm(a, b, batch_sizes, trans_b=False)
    assert tuple(out.shape) == (total, n), tuple(out.shape)
    assert out.device.type == "npu" and out.dtype == torch.float32

    chunks = []
    start = 0
    for expert, count in enumerate(counts):
        if count:
            chunks.append(torch.matmul(a[start : start + count], b[expert]))
        start += count
    reference = torch.cat(chunks, dim=0)
    max_abs = (out - reference).abs().max().item()
    assert torch.allclose(out, reference, rtol=1e-4, atol=1e-4), f"max_abs_diff={max_abs:.3e}"
    assert bool(torch.isfinite(out).all())

    # The fused precondition holds (this machine should really use torch_npu.npu_grouped_matmul, not a torch fallback).
    assert moe_grouped.grouped_matmul_supported(a, b, num_experts) is True

    # Equivalent reference for trans_b=True.
    b_t = b.transpose(1, 2).contiguous()
    out_t = ops.gmm(a, b_t, batch_sizes, trans_b=True)
    assert torch.allclose(
        out_t, reference, rtol=1e-4, atol=1e-4
    ), f"trans_b max_abs_diff={(out_t - reference).abs().max().item():.3e}"


@pytest.mark.npu
def test_permute_unpermute_inverse(require_npu):
    """S9b: ``permute`` / ``unpermute`` are inverses of each other."""
    import grouped_gemm.ops as ops
    import torch

    torch.manual_seed(1)
    num_tokens, hidden, num_experts = 7, 12, 4

    # ---- top_k = 1: unpermute(permute(x)) equals x element-wise --------------------
    x1 = torch.randn(num_tokens, hidden, device="npu", dtype=torch.float32)
    indices1 = torch.randint(0, num_experts, (num_tokens, 1), device="npu", dtype=torch.int32)
    dispatched1, mapping1 = ops.permute(x1, indices1)
    assert tuple(dispatched1.shape) == (num_tokens * 1, hidden)
    # ``mapping[j]`` = the source flat slot of dispatched row j; rows are **stably** sorted by expert.
    flat1 = indices1.flatten().tolist()
    expected_order1 = sorted(range(len(flat1)), key=lambda s: (flat1[s], s))
    assert mapping1.tolist() == expected_order1, f"mapping={mapping1.tolist()}"
    assert bool(torch.equal(dispatched1, x1[[s // 1 for s in expected_order1]]))

    weights1 = torch.ones(num_tokens, 1, device="npu", dtype=torch.float32)
    restored1 = ops.unpermute(dispatched1, mapping1, weights1)
    assert tuple(restored1.shape) == tuple(x1.shape)
    assert bool(torch.equal(restored1, x1)), f"max_abs={(restored1 - x1).abs().max().item():.3e}"

    # ---- top_k = 2: each token's row is copied to 2 slots, the unpermute weight sum = top_k ----
    top_k = 2
    x2 = torch.randn(num_tokens, hidden, device="npu", dtype=torch.float32)
    indices2 = torch.randint(0, num_experts, (num_tokens, top_k), device="npu", dtype=torch.int32)
    dispatched2, mapping2 = ops.permute(x2, indices2)
    assert tuple(dispatched2.shape) == (num_tokens * top_k, hidden)
    assert tuple(mapping2.shape) == (num_tokens * top_k,)

    # Expert blocks are contiguous + the original token order is kept inside a block
    # (stable argsort, independent hand-written reference).
    flat2 = indices2.flatten()
    expected_order2 = sorted(range(num_tokens * top_k), key=lambda s: (int(flat2[s]), s))
    assert mapping2.tolist() == expected_order2, f"mapping={mapping2.tolist()}"
    sorted_experts = flat2[mapping2.to(torch.int64)]
    assert bool(
        torch.equal(sorted_experts, sorted_experts.sort(stable=True).values)
    ), "expert blocks must be contiguous and ordered"
    assert bool(torch.equal(dispatched2, x2[[s // top_k for s in expected_order2]]))

    weights2 = torch.ones(num_tokens, top_k, device="npu", dtype=torch.float32)
    restored2 = ops.unpermute(dispatched2, mapping2, weights2)
    assert torch.allclose(
        restored2, x2 * top_k, rtol=1e-5, atol=1e-6
    ), f"max_abs={(restored2 - x2 * top_k).abs().max().item():.3e}"

    # one-hot weights: unpermute recovers exactly the row of the corresponding slot (a true inverse).
    weights_oh = torch.zeros(num_tokens, top_k, device="npu", dtype=torch.float32)
    weights_oh[:, 0] = 1.0
    restored_oh = ops.unpermute(dispatched2, mapping2, weights_oh)
    slot_to_row = {int(mapping2[row]): row for row in range(num_tokens * top_k)}
    for token in range(num_tokens):
        source_row = slot_to_row[token * top_k + 0]
        assert bool(torch.equal(restored_oh[token], dispatched2[source_row]))
        assert bool(torch.equal(restored_oh[token], x2[token]))


@pytest.mark.npu
def test_moe_registry_audit(require_npu):
    """P18 / S9 / S9b registered / condition / applier / applied."""
    from nanotron.npu import registry
    from nanotron.npu.patches import APPLIER_MODULES, applier_module_name

    for patch_id in PATCH_IDS:
        spec = registry.get(patch_id)
        assert spec is not None, f"{patch_id} is not registered"
        assert spec.condition == registry.CONDITION_NPU
        assert spec.kind == "WRAP-PROXY", f"{patch_id} kind={spec.kind}"
        assert spec.enabled is True
        assert applier_module_name(patch_id) == APPLIER_MODULE
        assert APPLIER_MODULES[patch_id] == APPLIER_MODULE
        assert registry.is_applied(patch_id), f"{patch_id} is not applied"

    for shim_id in SHIM_IDS:
        spec = registry.get(shim_id)
        assert spec is not None, f"{shim_id} is not registered"
        assert spec.condition == registry.CONDITION_NPU
        assert spec.enabled is True
        assert registry.is_applied(shim_id), f"{shim_id} is not applied"

    assert registry.validate() == []
