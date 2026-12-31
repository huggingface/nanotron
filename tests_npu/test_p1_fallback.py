"""Tests for fused-kernel fallback observability (``nanotron.npu.fallback``) and conditional escalation.

Covered criteria
----------------
==================================================  ======  =============================================
Test                                                marker  What is asserted
==================================================  ======  =============================================
``test_default_mode_is_strict``                     cpu     default ``strict``: `DEFAULT_FALLBACK_MODE` /
                                                            `get_fallback_mode()` with no env set / recording
                                                            raises
``test_record_mode_restores_silent_fallback``       cpu     ``NANOTRON_NPU_FUSED_FALLBACK=record`` restores the
                                                            silent fallback (record but do not raise)
``test_invalid_mode_is_rejected``                   cpu     an invalid env value must raise `ValueError` (no
                                                            silently treating it as record)
``test_escalate_for_unsupported_decision``          cpu     pure decision function: any unsupported kwarg -> no
                                                            escalation; all False -> escalate
``test_unsupported_kwarg_raises_precise_error``     cpu     under strict, a call with an unsupported kwarg raises
                                                            the **precise** ``NotImplementedError`` and **must
                                                            not** be masked by ``FusedKernelFallbackError``
``test_precondition_only_miss_escalates``           cpu     under strict a true "only the precondition fails" must
                                                            escalate
``test_layer_norm_non_rms_branch_is_not_recorded``  cpu     the ``is_rms_norm=False`` branch does **not** enter the
                                                            ledger (control: the ``True`` branch does, proving the
                                                            probe is alive)
``test_layer_norm_non_rms_branch_on_npu``           npu     a real NPU tensor through the public entry
                                                            ``layer_norm_fn`` keeps the ledger empty when
                                                            ``is_rms_norm=False``
==================================================  ======  =============================================

Preconditions
-------------
* `cpu` tests only use **CPU tensors**: ``fused_attention_supported`` / ``fused_rms_norm_supported`` are
  always False for CPU tensors, so the "precondition fails" branch can really be triggered in a session
  without NPU (not a mock).
* **module import time touches neither torch / torch_npu / nanotron** (zero side effects at collection
  time).
* `reset_fallback_events()` is called before and after every test: the ledger is module-level state, so
  tests must not pollute each other.
"""

from __future__ import annotations

from typing import Any, List, Tuple

import pytest

# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def _cpu_qkv() -> Tuple[Any, Any, Any, List[int]]:
    import torch

    q = torch.randn(4, 2, 8)
    k = torch.randn(4, 2, 8)
    v = torch.randn(4, 2, 8)
    cu_seqlens = [0, 4]
    return q, k, v, cu_seqlens


# --------------------------------------------------------------------------- #
# mode
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
def test_default_mode_is_strict(monkeypatch):
    """The default must be ``strict``: a silently skipped fused kernel is exactly the failure this module exposes."""
    from nanotron.npu import fallback

    monkeypatch.delenv(fallback.FALLBACK_ENV_VAR, raising=False)
    assert fallback.DEFAULT_FALLBACK_MODE == "strict"
    assert fallback.DEFAULT_FALLBACK_MODE in fallback.FALLBACK_MODES
    assert fallback.get_fallback_mode() == "strict"

    fallback.reset_fallback_events()
    try:
        with pytest.raises(fallback.FusedKernelFallbackError):
            fallback.record_fallback("op", "reason", escalate=True)
    finally:
        fallback.reset_fallback_events()


@pytest.mark.cpu
def test_record_mode_restores_silent_fallback(monkeypatch):
    """``=record`` is the documented escape hatch: record the event and continue on the torch path."""
    from nanotron.npu import fallback

    monkeypatch.setenv(fallback.FALLBACK_ENV_VAR, "record")
    assert fallback.get_fallback_mode() == "record"

    fallback.reset_fallback_events()
    try:
        event = fallback.record_fallback("op", "reason", escalate=True, dtype="torch.float32")
        assert event["op"] == "op" and event["reason"] == "reason"
        assert event["count"] == 1
        assert fallback.get_fallback_events() == [event]
        assert fallback.get_fallback_counts() == {("op", "reason"): 1}
    finally:
        fallback.reset_fallback_events()


@pytest.mark.cpu
def test_invalid_mode_is_rejected(monkeypatch):
    """An invalid env value must raise an error (otherwise a typo would silently become "fallback = allowed")."""
    from nanotron.npu import fallback

    monkeypatch.setenv(fallback.FALLBACK_ENV_VAR, "silent")
    with pytest.raises(ValueError) as excinfo:
        fallback.get_fallback_mode()
    assert fallback.FALLBACK_ENV_VAR in str(excinfo.value)

    fallback.reset_fallback_events()
    try:
        with pytest.raises(ValueError):
            fallback.record_fallback("op", "reason")
    finally:
        fallback.reset_fallback_events()


# --------------------------------------------------------------------------- #
# conditional escalation
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
def test_escalate_for_unsupported_decision():
    """Pure decision function: escalate only when there is no unsupported kwarg at all."""
    from nanotron.npu import fallback

    assert fallback.escalate_for_unsupported({}) is True
    assert fallback.escalate_for_unsupported({"softcap": False, "alibi_slopes": False}) is True
    assert fallback.escalate_for_unsupported({"softcap": True}) is False
    assert fallback.escalate_for_unsupported({"softcap": False, "alibi_slopes": True}) is False


@pytest.mark.cpu
def test_unsupported_kwarg_raises_precise_error(monkeypatch):
    """Under strict, a call with an unsupported kwarg raises the **precise** NotImplementedError, not masked by the
    fallback error."""
    from nanotron.npu import fallback
    from nanotron.npu.kernels import attention as npu_attention

    monkeypatch.setenv(fallback.FALLBACK_ENV_VAR, "strict")
    q, k, v, cu_seqlens = _cpu_qkv()

    fallback.reset_fallback_events()
    try:
        with pytest.raises(NotImplementedError) as excinfo:
            npu_attention.npu_fusion_attention_varlen(q, k, v, cu_seqlens, cu_seqlens, softcap=1.0)
        message = str(excinfo.value)
        assert "softcap" in message, f"the error must name the kwarg that triggered it: {message}"

        # The event is recorded (observable) but did not escalate into FusedKernelFallbackError.
        events = fallback.get_fallback_events()
        assert len(events) == 1, events
        assert events[0]["op"] == "npu_fusion_attention_varlen"
        assert events[0]["softcap"] is True
    finally:
        fallback.reset_fallback_events()

    # Proof by contradiction: FusedKernelFallbackError subclasses RuntimeError, while NotImplementedError
    # does not -- the pytest.raises(NotImplementedError) above already rules out "masked by the fallback error".
    assert not issubclass(fallback.FusedKernelFallbackError, NotImplementedError)


@pytest.mark.cpu
def test_precondition_only_miss_escalates(monkeypatch):
    """Under strict, a true "only the precondition fails" (no unsupported kwarg) must escalate."""
    from nanotron.npu import fallback
    from nanotron.npu.kernels import attention as npu_attention

    monkeypatch.setenv(fallback.FALLBACK_ENV_VAR, "strict")
    q, k, v, cu_seqlens = _cpu_qkv()

    fallback.reset_fallback_events()
    try:
        with pytest.raises(fallback.FusedKernelFallbackError) as excinfo:
            npu_attention.npu_fusion_attention_varlen(q, k, v, cu_seqlens, cu_seqlens)
        assert "npu_fusion_attention_varlen" in str(excinfo.value)

        events = fallback.get_fallback_events()
        assert len(events) == 1, events
        assert events[0]["fused_supported"] is False
        assert not any(events[0][name] for name in ("softcap", "alibi_slopes", "block_table", "return_attn_probs"))
    finally:
        fallback.reset_fallback_events()

    # The same call continues on the torch path in record mode (proving the above really is "only strict escalates").
    monkeypatch.setenv(fallback.FALLBACK_ENV_VAR, "record")
    fallback.reset_fallback_events()
    try:
        out = npu_attention.npu_fusion_attention_varlen(q, k, v, cu_seqlens, cu_seqlens)
        assert tuple(out.shape) == tuple(q.shape), out.shape
        assert len(fallback.get_fallback_events()) == 1
    finally:
        fallback.reset_fallback_events()


# --------------------------------------------------------------------------- #
# layer_norm: the is_rms_norm=False branch is a native op, NOT a fallback
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
def test_layer_norm_non_rms_branch_is_not_recorded(monkeypatch):
    """The ``is_rms_norm=False`` branch **must not** enter the ledger (control: the ``True`` branch does)."""
    import torch
    from nanotron.npu import fallback
    from nanotron.npu.kernels import layer_norm as npu_layer_norm

    monkeypatch.setenv(fallback.FALLBACK_ENV_VAR, "strict")
    x = torch.randn(2, 4, 8)
    weight = torch.randn(8)
    bias = torch.randn(8)

    # (1) is_rms_norm=False -- native NPU op branch, the ledger must stay empty.
    fallback.reset_fallback_events()
    try:
        out = npu_layer_norm._npu_layer_norm_fn(x, weight, bias, is_rms_norm=False)
        assert tuple(out.shape) == tuple(x.shape)
        assert fallback.get_fallback_events() == [], fallback.get_fallback_events()
        assert fallback.get_fallback_counts() == {}, fallback.get_fallback_counts()
    finally:
        fallback.reset_fallback_events()

    # (2) the public entry point also leaves the ledger untouched on CPU tensors (dispatches to the torch impl).
    fallback.reset_fallback_events()
    try:
        out = npu_layer_norm.layer_norm_fn(x, weight, bias, is_rms_norm=False)
        assert tuple(out.shape) == tuple(x.shape)
        assert fallback.get_fallback_events() == []
    finally:
        fallback.reset_fallback_events()

    # (3) proof by contradiction (anti-vacuous): is_rms_norm=True really records and escalates on CPU tensors.
    fallback.reset_fallback_events()
    try:
        with pytest.raises(fallback.FusedKernelFallbackError):
            npu_layer_norm._npu_layer_norm_fn(x, weight, None, is_rms_norm=True)
        assert fallback.get_fallback_events(), "a missed precondition with is_rms_norm=True must be recorded"
        assert fallback.get_fallback_counts(), fallback.get_fallback_counts()
    finally:
        fallback.reset_fallback_events()


@pytest.mark.npu
def test_layer_norm_non_rms_branch_on_npu(require_npu):
    """A real NPU tensor through the public entry ``layer_norm_fn`` keeps the ledger empty when
    ``is_rms_norm=False``."""
    import torch
    from nanotron.npu import fallback
    from nanotron.npu.kernels import layer_norm as npu_layer_norm

    x = torch.randn(2, 4, 8, device="npu")
    weight = torch.randn(8, device="npu")
    bias = torch.randn(8, device="npu")

    fallback.reset_fallback_events()
    try:
        out = npu_layer_norm.layer_norm_fn(x, weight, bias, is_rms_norm=False)
        assert out.device.type == "npu", out.device
        assert tuple(out.shape) == tuple(x.shape)
        assert fallback.get_fallback_events() == [], fallback.get_fallback_events()
        assert fallback.get_fallback_counts() == {}, fallback.get_fallback_counts()
    finally:
        fallback.reset_fallback_events()
