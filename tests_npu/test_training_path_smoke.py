"""Training-path continuity assertions: guardrails for the later removal of KV-cache / probes / counters.

Positioning of the three cases
------------------------------
* Case 1 (NPU): training path **forward smoke** — construct `CoreAttention` (llama) with a minimal config,
  directly take the `store=None` training branch, and assert the returned shape and finiteness.
  **Does not run the training loop, create a distributed group, or write a checkpoint.**
* Case 2 (CPU): record the **current existence state** of KV-cache-related symbols
  (`importlib.util.find_spec` + `hasattr`), for comparison before/after the P0③ decision.
* Case 3 (CPU): record the current existence state of `examples/mamba` counter symbols.

Semantics of cases 2 / 3 (important)
------------------------------------
Both **explicitly assert "the symbol currently exists"** and uniformly mark `xfail(strict=False)`:

* Before removal → assertion holds → pytest reports **xpassed** (not a hard fail);
* After removal → assertion fails → pytest reports **xfailed** (not a silent pass).

So they neither manufacture a false failure before removal nor quietly let things pass after removal; the
status difference is always visible in the report. **Explicit skip conditions** are used only for environment
issues (nanotron cannot be imported / a missing optional third-party dependency prevents module import), to avoid
recording environment failures as "symbol removed".
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

# Missing optional third-party dependencies (grouped_gemm / triton / flash_attn / mamba_ssm / causal_conv1d)
# are environment issues, not a "symbol deleted" decision signal.
_OPTIONAL_DEP_MARKERS = (
    "grouped_gemm",
    "Grouped GEMM",
    "triton",
    "flash_attn",
    "mamba_ssm",
    "causal_conv1d",
)

# KV-cache-related symbol baseline (module -> attributes that must exist).
KV_CACHE_BASELINE = {
    "nanotron.generation.generate_store": ("Store", "AttachableStore", "attach_store"),
    "nanotron.nn._fa_compat": ("flash_attn_with_kvcache",),
}

# examples/mamba counter symbol baseline.
MAMBA_COUNTER_MODULE = "examples.mamba.mamba"
MAMBA_COUNTER_SYMBOLS = (
    "npu_opt_call_counts",
    "npu_opt_fallback_reasons",
    "_record_npu_opt_fallback",
)


def _is_optional_dep_error(error: str) -> bool:
    text = error or ""
    return any(marker in text for marker in _OPTIONAL_DEP_MARKERS)


def _import_or_skip(module_name: str, extra_path: Path | None = None):
    """Import a module; explicitly skip only on "missing optional third-party dependency", re-raise other failures.

    Returns (module, spec_exists). `spec_exists=False` means the module file no longer exists
    (this is a **decision signal**, must not be masked by skip; leave it to the upper-level assertion → xfailed).
    """
    if extra_path is not None:
        extra = str(extra_path)
        if extra not in sys.path:
            # append rather than insert(0): reduces the risk of flat modules under examples/mamba (config.py etc.)
            # shadowing other same-named modules.
            sys.path.append(extra)

    try:
        spec = importlib.util.find_spec(module_name)
    except BaseException as exc:  # noqa: BLE001 - find_spec raises when the parent package cannot be imported
        message = f"{type(exc).__name__}: {exc}"
        if _is_optional_dep_error(message):
            pytest.skip(
                f"parent package cannot be imported due to missing optional third-party dependency "
                f"(environment issue, not a deletion signal): {message}"
            )
        raise

    if spec is None:
        return None, False

    try:
        return importlib.import_module(module_name), True
    except BaseException as exc:  # noqa: BLE001 - record the real failure
        message = f"{type(exc).__name__}: {exc}"
        if _is_optional_dep_error(message):
            pytest.skip(
                f"{module_name} cannot be imported due to missing optional third-party dependency "
                f"(environment issue, not a deletion signal): {message}"
            )
        raise


# --------------------------------------------------------------------------- #
# Case 1: training path forward smoke (requires NPU)
# --------------------------------------------------------------------------- #


@pytest.mark.npu
def test_core_attention_training_forward_smoke(require_npu):
    """Training-path forward **+ backward** smoke (`store=None` training branch); **no training loop, no checkpoint**.

    Construct llama `CoreAttention` with a minimal config (no parameters, no distributed group), run one
    varlen attention forward + backward on NPU, and assert output shape, finiteness, and that gradients for
    all three input tensors exist and `torch.isfinite` is all true (C11' criterion requires forward **+ backward**).
    """
    import torch
    from nanotron.npu.device import get_device_str, is_npu_available

    assert (
        is_npu_available()
    ), "active backend is not NPU: run this case with NANOTRON_DEVICE=npu (or unset with NPU auto-detected)"

    module, spec_exists = _import_or_skip("nanotron.models.llama")
    assert spec_exists, "nanotron.models.llama does not exist (find_spec returned None)"
    from nanotron.config import LlamaConfig

    batch_size, seq_length, n_heads, d_head = 2, 8, 4, 16
    hidden_size = n_heads * d_head

    config = LlamaConfig(
        hidden_size=hidden_size,
        num_attention_heads=n_heads,
        num_key_value_heads=n_heads,
        num_hidden_layers=1,
        intermediate_size=hidden_size,
        max_position_embeddings=64,
        vocab_size=64,
    )

    # parallel_config=None → default TP mode; CoreAttention itself has no trainable parameters,
    # so no ParallelContext / process group is needed.
    core_attention = module.CoreAttention(config, parallel_config=None, layer_idx=0)

    device = get_device_str()
    assert device == "npu", f"get_device_str() should be 'npu', got {device!r}"

    generator = torch.Generator(device="cpu").manual_seed(0)
    query_states = torch.randn(batch_size * seq_length, n_heads, d_head, generator=generator, dtype=torch.float32).to(
        device
    )
    key_states = torch.randn(batch_size * seq_length, n_heads, d_head, generator=generator, dtype=torch.float32).to(
        device
    )
    value_states = torch.randn(batch_size * seq_length, n_heads, d_head, generator=generator, dtype=torch.float32).to(
        device
    )
    # C11' backward: require gradients on the three inputs as leaf tensors (CoreAttention has no trainable params).
    for tensor in (query_states, key_states, value_states):
        tensor.requires_grad_(True)
    # all-True mask: q_length > 1 → causal training branch (not KV-cache single-step decoding).
    sequence_mask = torch.ones(batch_size, seq_length, dtype=torch.bool, device=device)

    attn_output = core_attention(
        query_states=query_states,
        key_states=key_states,
        value_states=value_states,
        q_sequence_mask=sequence_mask,
        kv_sequence_mask=sequence_mask,
    )

    assert isinstance(attn_output, torch.Tensor), f"forward should return a Tensor, got {type(attn_output)}"
    assert attn_output.shape == (
        batch_size * seq_length,
        n_heads,
        d_head,
    ), f"output shape should be {(batch_size * seq_length, n_heads, d_head)}, got {tuple(attn_output.shape)}"
    assert attn_output.device.type == "npu", f"output should be on NPU, got {attn_output.device}"
    assert torch.isfinite(attn_output).all(), "output contains NaN/Inf"
    assert attn_output.dtype.is_floating_point, f"output dtype should be floating point, got {attn_output.dtype}"
    assert attn_output.requires_grad, "output is not connected to the autograd graph (backward unreachable)"

    # ---- backward (the second half of the C11' criterion) -------------------------
    attn_output.sum().backward()
    for name, tensor in (
        ("query_states", query_states),
        ("key_states", key_states),
        ("value_states", value_states),
    ):
        grad = tensor.grad
        assert grad is not None, f"{name}.grad is None (backward did not reach this input)"
        assert grad.shape == tensor.shape, f"{name}.grad shape {tuple(grad.shape)} != {tuple(tensor.shape)}"
        assert grad.device.type == "npu", f"{name}.grad should be on NPU, got {grad.device}"
        assert torch.isfinite(grad).all(), f"{name}.grad contains NaN/Inf"


# --------------------------------------------------------------------------- #
# Case 2: KV-cache symbol current state (pure CPU, pending P0③ decision)
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
@pytest.mark.xfail(strict=False, reason="Pending P0③: KV-cache symbol deletion not decided (records current state)")
def test_kv_cache_symbols_current_state():
    """Record the current existence state of KV-cache-related symbols (`find_spec` + `hasattr`).

    Explicit skip conditions (environment issues only, to avoid mis-recording as "deleted"):
      * `nanotron` itself cannot be imported (missing editable install) → skip;
      * target module cannot be imported due to missing optional third-party dependency → skip.
    Otherwise always **explicitly assert the symbol exists**:
      * before removal → xpassed (no false failure);
      * after removal → xfailed (no silent pass; differences before/after the decision are visible in the report).
    """
    if importlib.util.find_spec("nanotron") is None:
        pytest.skip("nanotron cannot be imported (missing editable install) — environment issue")

    missing = []
    for module_name, symbols in KV_CACHE_BASELINE.items():
        module, spec_exists = _import_or_skip(module_name)
        if not spec_exists:
            missing.append(f"{module_name}: module does not exist (find_spec returned None)")
            continue
        for symbol in symbols:
            if not hasattr(module, symbol):
                missing.append(f"{module_name}.{symbol}: attribute missing")

    assert not missing, "KV-cache symbol state does not match the baseline: " + "; ".join(missing)


# --------------------------------------------------------------------------- #
# Case 3: examples/mamba counter symbol current state (pure CPU, pending P0③ decision)
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
@pytest.mark.xfail(strict=False, reason="Pending P0③: mamba counter deletion not decided (records state)")
def test_mamba_counter_symbols_current_state():
    """Record the current existence state of `examples/mamba` counter symbols.

    Semantics are the same as case 2: explicitly assert the symbol exists + `xfail(strict=False)`;
    explicit skip is only for environment issues (missing mamba_ssm / causal_conv1d etc. optional dependencies).
    """
    if importlib.util.find_spec("nanotron") is None:
        pytest.skip("nanotron cannot be imported (missing editable install) — environment issue")

    # examples/mamba/mamba.py uses flat imports (`from config import MambaModelConfig`).
    module, spec_exists = _import_or_skip(MAMBA_COUNTER_MODULE, extra_path=REPO_ROOT / "examples" / "mamba")
    assert spec_exists, f"{MAMBA_COUNTER_MODULE}: module does not exist (find_spec returned None)"

    missing = [symbol for symbol in MAMBA_COUNTER_SYMBOLS if not hasattr(module, symbol)]
    assert not missing, f"{MAMBA_COUNTER_MODULE} counter symbol state does not match the baseline: missing {missing}"
