"""W11 proxy: a device-factory wrapper must follow the **live** ``torch`` attribute.

Background (7b3 attribution)
----------------------------
``nanotron.models.base.init_on_device_and_dtype`` (``base.py:314-320``) **process-globally replaces**
``torch.empty`` / ``zeros`` / ``ones`` / ``full`` within a context-manager window (forcing ``dtype`` /
``device``). W11's :class:`~nanotron.npu.patches._torch_proxy.TorchDeviceProxy` is a
**process-level singleton** that caches wrapped factories by name; before the fix, the wrapper bound
the ``torch.<name>`` function object in a closure at **wrap time**, so:

* Any scope inside the ``build_model`` window (observed: ``llama.py:140``'s
  ``torch.empty(self.dim // 2, dtype=torch.float, device="cuda")``) wrote base's wrapper into
  the process-level cache;
* After the window exits, the P26 scope of ``FP32GradientAccumulator.__init__``
  (``gradient_accumulator.py:95``) still got that stale wrapper → fp32 weight buffers were forced to
  ``bfloat16`` → ``gradient_accumulator.py:239`` ``fp32_param.grad = grad`` raised
  ``RuntimeError: attempting to assign a gradient with dtype 'float' to a tensor with
  grad_dtype 'BFloat16'``.

Fix = **re-resolve at call time** ``torch.<name>`` (:func:`_resolve_live`). This file pins that semantics:
inside the window upstream's replacement is still honored (**not** relaxed to "ignore dtype"); after the
window exits it must return to real torch.

Cases
-----
===============================================  ========  ====================================
Case                                             marker    Assertion
===============================================  ========  ====================================
``test_call_proxy_resolves_attribute_live``      cpu       pure torch-free fake ctx: after replacing
                                                           ``ctx.torch.empty``, the same wrapper
                                                           must call the new object, and device is still rewritten
``test_proxy_honours_live_attr_in_and_out``      npu       inside base window → bf16 (upstream semantics preserved);
                                                           outside window → float32 (stale binding eliminated)
``test_fp32_grad_buffer_keeps_fp32``             npu       real ``FP32GradientAccumulator``
                                                           constructed after the poisoned window: fp32 buffer
                                                           still float32 and ``fp32_param.grad = grad``
                                                           does not raise
``test_legacy_bind_reproduces_grad_dtype_error`` npu       negative: restore old "wrap-time binding" semantics →
                                                           reproduce the original RuntimeError text
===============================================  ========  ====================================

Runtime prerequisites
---------------------
* npu cases require an available NPU and ``NANOTRON_DEVICE=npu`` (``require_npu`` fixture activates lazily).
* cpu cases **do not import torch** and do not activate bootstrap.
"""

from __future__ import annotations

import pytest


def _legacy_getattr(self, name):
    """W11 ``TorchDeviceProxy.__getattr__`` **pre-fix** implementation (wrap-time binding)."""
    import functools

    from nanotron.npu.patches import _torch_proxy as tp

    if name == tp.DEVICE_MODULE_ATTR:
        return self._npu_proxy_device_module
    torch_module = self._npu_proxy_ctx.torch
    real = getattr(torch_module, name)
    cached = self._npu_proxy_cache.get(name)
    if cached is not None:
        return cached
    if name in tp.DEVICE_FACTORIES:
        if isinstance(real, type):

            def _call(*args, **kwargs):
                new_args, new_kwargs = tp.rewrite_call_args(
                    self._npu_proxy_ctx, real, args, kwargs, apply_defaults=False
                )
                return real(*new_args, **new_kwargs)

            namespace = {
                "__npu_proxy_real__": real,
                "__npu_proxy_call__": staticmethod(_call),
                "__doc__": getattr(real, "__doc__", None),
            }
            wrapped = tp._RewritingTypeMeta(getattr(real, "__name__", "torch_proxy"), (), namespace)
        else:

            @functools.wraps(real)
            def wrapper(*args, **kwargs):
                new_args, new_kwargs = tp.rewrite_call_args(
                    self._npu_proxy_ctx, real, args, kwargs, apply_defaults=False
                )
                return real(*new_args, **new_kwargs)

            wrapper.__nanotron_npu_proxy__ = True
            wrapped = wrapper
    elif name == "optim" and self._npu_proxy_adamw is not None:
        wrapped = tp._OptimProxy(real, self._npu_proxy_adamw)
    else:
        return real
    self._npu_proxy_cache[name] = wrapped
    return wrapped


# --------------------------------------------------------------------------- #
# cpu: torch-free semantic proof
# --------------------------------------------------------------------------- #
@pytest.mark.cpu
def test_call_proxy_resolves_attribute_live():
    """The wrapper must follow the **current** object of ``ctx.torch.<name>``, and device rewriting is unaffected."""
    import inspect
    import types

    from nanotron.npu.patches import _torch_proxy as tp

    assert "name" in inspect.signature(tp._make_call_proxy).parameters
    assert "name" in inspect.signature(tp._make_type_proxy).parameters

    class _FakeDeviceType:  # only for isinstance checks, torch-free
        pass

    namespace = types.SimpleNamespace()

    def first(*args, **kwargs):
        return ("first", args, kwargs)

    def second(*args, **kwargs):
        return ("second", args, kwargs)

    namespace.empty = first
    ctx = tp._TorchCtx(torch=namespace, device_type=_FakeDeviceType)
    wrapper = tp._make_call_proxy(ctx, first, "empty")

    assert wrapper.__nanotron_npu_proxy_attr__ == "empty"

    tag, args, kwargs = wrapper(4, dtype="float", device="cuda")
    assert tag == "first", f"wrap-time object should be called, got {tag!r}"
    assert kwargs["device"] == "npu", f"device literal must be rewritten, got {kwargs['device']!r}"
    assert kwargs["dtype"] == "float", "dtype must never be rewritten/swallowed by the proxy"

    namespace.empty = second
    tag, args, kwargs = wrapper(4, dtype="float", device="cuda")
    assert tag == "second", f"after replacing torch.empty the same wrapper must call the new object, got {tag!r}"
    assert kwargs["device"] == "npu"


# --------------------------------------------------------------------------- #
# npu
# --------------------------------------------------------------------------- #
def _poison_window(torch, engine, module):
    """Reproduce the build_model window: let a scope resolve ``torch.empty`` once while the base ctx is open."""
    import nanotron.models.base as mb
    from nanotron.npu.device import get_device

    with mb.init_on_device_and_dtype(device=get_device(), dtype=torch.bfloat16):
        with engine.scope(module):
            inside = module.torch.empty(4, dtype=torch.float, device="cuda")
    return inside


@pytest.mark.npu
def test_proxy_honours_live_attr_in_and_out(require_npu):
    """Inside window honor upstream replacement (bf16); outside real torch (float32); device always npu."""
    import nanotron.models.llama as llama
    import nanotron.optim.gradient_accumulator as ga
    import torch
    from nanotron.npu.patches._torch_proxy import assert_restored, get_engine, torch_identity_baseline

    engine = get_engine()
    baseline = torch_identity_baseline()

    inside = _poison_window(torch, engine, llama)
    assert inside.dtype == torch.bfloat16, (
        f"inside the base window upstream dtype forcing must still be honored "
        f"(the proxy must not relax dtype), got {inside.dtype}"
    )
    assert inside.device.type == "npu", f"device must still be rewritten to npu, got {inside.device}"

    with engine.scope(ga):
        outside = ga.torch.empty(4, dtype=torch.float, device="cuda")
    assert (
        outside.dtype == torch.float32
    ), f"after the base window exits, dtype must not be forced by a stale wrapper anymore, got {outside.dtype}"
    assert outside.device.type == "npu", f"device must still be rewritten to npu, got {outside.device}"

    evidence = assert_restored(ga, baseline)
    assert evidence["module_torch_is_torch"] and evidence["engine_depth"] == 0


@pytest.mark.npu
def test_fp32_grad_buffer_keeps_fp32(require_npu):
    """Construct a real ``FP32GradientAccumulator`` after the poisoned window: fp32 buffers remain float32."""
    import nanotron.models.llama as llama
    import torch
    from nanotron.npu.patches import optim as npu_optim
    from nanotron.npu.patches._torch_proxy import get_engine
    from nanotron.optim.gradient_accumulator import FP32GradientAccumulator
    from nanotron.parallel.parameters import NanotronParameter

    assert npu_optim.is_applied("P26"), "P26 is not applied"

    _poison_window(torch, get_engine(), llama)

    named = [
        ("w0", NanotronParameter(torch.randn(4, 4, dtype=torch.bfloat16, device="npu"), requires_grad=True)),
        ("w1", NanotronParameter(torch.randn(8, dtype=torch.bfloat16, device="npu"), requires_grad=True)),
    ]
    accumulator = FP32GradientAccumulator(named_parameters=list(named))

    dtypes = {str(elt["fp32"].dtype) for elt in accumulator.parameters.values()}
    assert dtypes == {"torch.float32"}, f"fp32 weight buffers must remain float32, got {sorted(dtypes)}"
    assert accumulator._contiguous_fp32_grad_buffer.dtype == torch.float32

    # Equivalent action at gradient_accumulator.py:239: fp32_param.grad = grad (float32)
    for name, elt in accumulator.parameters.items():
        grad = accumulator.fp32_grad_buffers[name]["fp32_grad"]
        elt["fp32"].grad = grad
        assert elt["fp32"].grad.dtype == torch.float32, f"{name}: grad dtype got {elt['fp32'].grad.dtype}"


@pytest.mark.npu
def test_legacy_bind_reproduces_grad_dtype_error(require_npu):
    """Negative case: restore the old "wrap-time binding" semantics → reproduce the original RuntimeError text."""
    import nanotron.models.llama as llama
    import torch
    from nanotron.npu.patches import _torch_proxy as tp
    from nanotron.npu.patches._torch_proxy import get_engine
    from nanotron.optim.gradient_accumulator import FP32GradientAccumulator
    from nanotron.parallel.parameters import NanotronParameter

    engine = get_engine()
    original = tp.TorchDeviceProxy.__getattr__
    tp.TorchDeviceProxy.__getattr__ = _legacy_getattr
    try:
        engine._proxy = None  # let the old semantics start from a clean cache
        _poison_window(torch, engine, llama)

        named = [
            ("w0", NanotronParameter(torch.randn(4, 4, dtype=torch.bfloat16, device="npu"), requires_grad=True)),
        ]
        accumulator = FP32GradientAccumulator(named_parameters=list(named))

        dtypes = {str(elt["fp32"].dtype) for elt in accumulator.parameters.values()}
        assert dtypes == {"torch.bfloat16"}, (
            f"negative-case precondition: under the old semantics the fp32 buffer must be poisoned to "
            f"bfloat16, got {sorted(dtypes)}"
        )

        name, elt = next(iter(accumulator.parameters.items()))
        grad = accumulator.fp32_grad_buffers[name]["fp32_grad"]
        with pytest.raises(RuntimeError) as excinfo:
            elt["fp32"].grad = grad
        message = str(excinfo.value)
        assert "grad_dtype 'BFloat16'" in message, f"negative case must reproduce the original error, got {message!r}"
    finally:
        tp.TorchDeviceProxy.__getattr__ = original
        engine._proxy = None


@pytest.mark.cpu
def test_adamw_bind_failure_falls_back_instead_of_default_hyperparams(monkeypatch):
    """When argument binding fails, fused AdamW falls back instead of using default hyper-parameters."""
    from nanotron.npu import fallback
    from nanotron.npu.patches import _torch_proxy as tp

    seen = {}

    def _real_adamw(*args, **kwargs):
        seen["args"] = args
        seen["kwargs"] = kwargs
        return "real-adamw"

    def _resolve_npu_fused_adamw():
        raise AssertionError("NpuFusedAdamW must not be called when argument binding failed")

    monkeypatch.setenv("NANOTRON_NPU_FUSED_FALLBACK", "record")
    monkeypatch.setattr(tp, "_safe_signature", lambda obj: None)
    monkeypatch.setattr(tp, "resolve_npu_fused_adamw", _resolve_npu_fused_adamw)
    fallback.reset_fallback_events()
    try:
        wrapper = tp._make_adamw_interceptor(None, _real_adamw)
        params = [object()]
        result = wrapper(params, lr=1e-3, fused=True)
        events = fallback.get_fallback_events()
    finally:
        fallback.reset_fallback_events()

    assert result == "real-adamw"
    assert seen["kwargs"] == {"lr": 1e-3, "fused": False}, seen
    assert any(
        event["op"] == "torch.optim.AdamW" and event["reason"] == "could not bind arguments to inspect fused kwargs"
        for event in events
    ), events
