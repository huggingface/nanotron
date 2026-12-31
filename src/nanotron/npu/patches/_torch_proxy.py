"""Call-scoped device-literal rewriter -- the single ``WRAP-PROXY`` engine (W11).

What this module is
-------------------
v3 §1.4 defines the ``WRAP-PROXY`` patch shape: wrap an upstream function and, **for the
duration of that one call**, swap the target module's ``torch`` global for a
device-literal rewriting proxy.  The upstream body is not copied, not edited and cannot
drift.  This module is the *only* implementation of that mechanism; every WRAP-PROXY
patch (W12 / W14 / W16-W21) goes through it.

Scope of effect (v3 §1.4, unchanged)
------------------------------------
* one call x one module's ``torch`` global -- ``sys.modules["torch"]`` is **never**
  touched, no other module sees the proxy, no Tensor method is rewritten;
* entering / leaving is **fully restoring**: on exit ``module.torch is torch`` again and
  no wrapper object survives (see :func:`assert_restored` / :func:`snapshot_torch_identity`);
* the engine is **re-entrant**: a depth counter plus a per-module refcount makes nested
  ``with`` blocks safe (inner exit keeps the outer scope active, the outermost exit
  restores exactly what was there before).

Capabilities
------------
1. **string form** -- ``torch.<factory>(..., device="cuda")`` -> ``device="npu"``;
2. **value form** (v4.1 G-F) -- a ``torch.device("cuda")`` **object** passed as an
   argument or bound from a signature default is rewritten to ``torch.device("npu")``
   (index preserved).  v4 wrote "positional argument"; the real call sites pass it by
   keyword, so the rewriter is signature- and name-driven, never position-driven;
3. **``torch.cuda`` -> ``torch.npu``** (v3 §1.4 mapping, implemented exactly once here:
   the proxy resolves the device module through
   :func:`nanotron.npu.device.get_device_module`, it does not re-implement backend
   selection);
4. **signature default binding** (v4.1 G-E) -- :func:`wrap_call` binds
   ``inspect.signature(orig).bind(*a, **k)`` + ``apply_defaults()`` **before** rewriting,
   otherwise a default such as ``device=torch.device("cuda")`` / ``pin_memory=True``
   would silently stay CUDA.  ``param_rewriters`` is the generic hook for non-device
   parameters (P37 / P38 pin-memory coercion lands there later);
5. **windowed ``torch.optim.AdamW`` interception** (v4.1 V4-05, G02 substitute) -- inside
   a scope on ``nanotron.helpers`` (the only call site is ``helpers.py:360``, inside
   ``init_optimizer_and_grad_accumulator``) ``torch.optim.AdamW(fused=True)`` is routed
   to ``torch_npu.optim.NpuFusedAdamW``; when that class is unavailable the call is
   recorded through :mod:`nanotron.npu.fallback` and downgraded to ``fused=False``.

Deliberately **not** implemented
-------------------------------
* **G01** -- a global / windowed ``torch.Tensor.to`` wrapper.  ``.to()`` resolves through
  ``type(tensor)``, so a module-level ``torch`` proxy cannot reach it; W11 does not patch
  it (registry keeps ``G01`` / ``G01-windowed`` disabled, v4.1 V4-05).
* **G02** -- a global ``torch.optim.AdamW`` wrapper.  Only the *windowed* interception
  above exists, and it is never installed globally.

Live attribute resolution
-------------------------
The engine is a process-wide singleton and its proxy object is long lived, but ``torch``
attributes are **mutable**: upstream ``nanotron.models.base.init_on_device_and_dtype``
(``base.py:314-320``) replaces ``torch.empty`` / ``zeros`` / ``ones`` / ``full`` for the
duration of a context manager.  A factory wrapper therefore must not close over the
function object it saw when it was built -- it re-resolves ``torch.<name>`` on **every**
call (:func:`_resolve_live`).  Binding at wrap time made one scope that happened to run
inside such a window poison every later scope of the process (the fp32 weight buffer of
``FP32GradientAccumulator`` at ``gradient_accumulator.py:95`` silently became
``bfloat16`` although the context manager had already exited).  Nothing is relaxed by
this: the call still goes to whatever ``torch.<name>`` is right now.

Activation guard
----------------
Every entry point (:meth:`TorchProxyEngine.scope`, :func:`adamw_window`, and therefore
every :func:`wrap_call` wrapper) calls
:func:`nanotron.npu.patches.require_npu_opt_in` first: in a ``NANOTRON_DEVICE != "npu"``
process nothing is loaded and entering raises :class:`~nanotron.npu.patches.PatchError`.

This module is **torch-free at import time** (D1 ① / C2'): ``torch`` is imported lazily
when an engine is actually used.
"""

from __future__ import annotations

import contextlib
import functools
import importlib
import inspect
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Tuple

from nanotron.npu import coverage as _coverage
from nanotron.npu.patches import PatchError, require_npu_opt_in

__all__ = [
    "PATCH_ID",
    "SOURCE_DEVICE_TYPE",
    "TARGET_DEVICE_TYPE",
    "DEVICE_MODULE_ATTR",
    "DEVICE_PARAM_NAMES",
    "DEVICE_FACTORIES",
    "NPU_ADAMW_SUPPORTED_KWARGS",
    "NPU_ADAMW_UNSUPPORTED_KWARGS",
    "TorchDeviceProxy",
    "TorchProxyEngine",
    "get_engine",
    "reset_engine",
    "wrap_call",
    "adamw_window",
    "resolve_npu_fused_adamw",
    "torch_identity_baseline",
    "snapshot_torch_identity",
    "assert_restored",
]


#: id used in guard / error messages (this module is infrastructure, not a registry entry).
PATCH_ID = "W11-torch-proxy"

SOURCE_DEVICE_TYPE = "cuda"
TARGET_DEVICE_TYPE = "npu"

#: v3 §1.4 mapping: ``torch.cuda`` -> ``torch.npu``.  Implemented exactly once, here.
DEVICE_MODULE_ATTR = "cuda"

#: Parameter names whose value is a device spec and therefore gets the full rewrite
#: (string **and** ``torch.device`` object).
DEVICE_PARAM_NAMES = frozenset({"device"})

#: torch attributes wrapped as "device factories" (v3 §1.4 list).  Everything else is
#: delegated untouched -- wrapping e.g. ``torch.no_grad`` / ``torch.float32`` / ``torch.nn``
#: would break context managers, dtypes and submodules.
DEVICE_FACTORIES = frozenset(
    {
        "arange",
        "as_tensor",
        "empty",
        "eye",
        "full",
        "linspace",
        "ones",
        "rand",
        "randint",
        "randn",
        "randperm",
        "tensor",
        "zeros",
        "Generator",
        "device",
    }
)

#: ``torch_npu.optim.NpuFusedAdamW`` accepts exactly these keywords.
NPU_ADAMW_SUPPORTED_KWARGS = ("lr", "betas", "eps", "weight_decay", "amsgrad")
#: options ``torch.optim.AdamW`` has but ``NpuFusedAdamW`` does not; an explicitly
#: requested truthy value must not be silently dropped.
NPU_ADAMW_UNSUPPORTED_KWARGS = ("maximize", "foreach", "capturable", "differentiable")


# --------------------------------------------------------------------------- #
# value / argument rewriting
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class _TorchCtx:
    """The few torch objects the rewriters need (torch stays a lazy import)."""

    torch: Any
    device_type: Any  # ``torch.device`` (a type; not subclassable)

    def make_device(self, index: Optional[int]) -> Any:
        if index is None:
            return self.device_type(TARGET_DEVICE_TYPE)
        return self.device_type(TARGET_DEVICE_TYPE, index)


def _make_ctx(torch_module: Any) -> _TorchCtx:
    return _TorchCtx(torch=torch_module, device_type=torch_module.device)


def _is_device_object(ctx: _TorchCtx, value: Any) -> bool:
    return isinstance(value, ctx.device_type)


def rewrite_device_value(ctx: _TorchCtx, value: Any) -> Any:
    """Rewrite a **device spec** (string or ``torch.device`` object) from cuda to npu.

    Anything else -- including ``"cpu"``, ``None``, an int index, a tensor -- is returned
    unchanged (v3 §1.4: only CUDA device literals are rewritten).
    """
    if isinstance(value, str):
        if value == SOURCE_DEVICE_TYPE:
            return TARGET_DEVICE_TYPE
        prefix = SOURCE_DEVICE_TYPE + ":"
        if value.startswith(prefix):
            return TARGET_DEVICE_TYPE + value[len(SOURCE_DEVICE_TYPE) :]
        return value
    if _is_device_object(ctx, value):
        if getattr(value, "type", None) == SOURCE_DEVICE_TYPE:
            return ctx.make_device(value.index)
        return value
    return value


def _rewrite_device_objects(ctx: _TorchCtx, value: Any) -> Any:
    """Rewrite only ``torch.device('cuda')`` **objects** (never bare strings).

    Used for parameters that are not device-named: a ``torch.device`` instance is
    unambiguous, a bare string is not (``"cuda"`` could be a device index, a name, ...).
    Containers are walked one level deep (tuples / lists / dicts).
    """
    if _is_device_object(ctx, value):
        return rewrite_device_value(ctx, value)
    if isinstance(value, tuple):
        return tuple(_rewrite_device_objects(ctx, item) for item in value)
    if isinstance(value, list):
        return [_rewrite_device_objects(ctx, item) for item in value]
    if isinstance(value, dict):
        return {
            key: (rewrite_device_value(ctx, item) if key in DEVICE_PARAM_NAMES else _rewrite_device_objects(ctx, item))
            for key, item in value.items()
        }
    return value


def _safe_signature(obj: Any) -> Optional[inspect.Signature]:
    """``inspect.signature`` that returns ``None`` instead of raising.

    torch's factory builtins (``torch.arange`` / ``torch.zeros`` / ``torch.device`` ...)
    have no introspectable signature, so the caller must have a non-signature fallback.
    """
    try:
        return inspect.signature(obj)
    except (TypeError, ValueError):
        return None


def _rewrite_bound(
    ctx: _TorchCtx,
    bound: inspect.BoundArguments,
    param_rewriters: Optional[Mapping[str, Callable[[Any], Any]]] = None,
) -> None:
    """Rewrite the (already bound, defaults applied) arguments of one call in place."""
    parameters = bound.signature.parameters
    for name in list(bound.arguments):
        value = bound.arguments[name]
        kind = parameters[name].kind if name in parameters else None
        if kind is inspect.Parameter.VAR_KEYWORD and isinstance(value, dict):
            value = {
                key: (
                    rewrite_device_value(ctx, item)
                    if key in DEVICE_PARAM_NAMES
                    else _rewrite_device_objects(ctx, item)
                )
                for key, item in value.items()
            }
        elif kind is inspect.Parameter.VAR_POSITIONAL and isinstance(value, tuple):
            value = tuple(_rewrite_device_objects(ctx, item) for item in value)
        elif name in DEVICE_PARAM_NAMES:
            value = rewrite_device_value(ctx, value)
        else:
            value = _rewrite_device_objects(ctx, value)
        if param_rewriters and name in param_rewriters:
            value = param_rewriters[name](value)
        bound.arguments[name] = value


def rewrite_call_args(
    ctx: _TorchCtx,
    real: Any,
    args: Tuple[Any, ...],
    kwargs: Dict[str, Any],
    *,
    apply_defaults: bool,
    param_rewriters: Optional[Mapping[str, Callable[[Any], Any]]] = None,
) -> Tuple[Tuple[Any, ...], Dict[str, Any]]:
    """Rewrite the arguments of a call to ``real``.

    Signature path (Python callables): ``bind`` (+ ``apply_defaults`` when requested) then
    rewrite by **parameter name**, so a default such as ``device=torch.device("cuda")``
    is coerced even when the caller does not pass it (v4.1 G-E).

    Fallback path (torch builtins without a signature): rewrite ``device`` keywords and
    any positional ``torch.device`` object.  A special case is ``torch.device`` itself,
    whose first positional argument *is* the device spec.
    """
    signature = _safe_signature(real)
    if signature is not None:
        try:
            bound = signature.bind(*args, **kwargs)
        except TypeError:
            bound = None
        if bound is not None:
            if apply_defaults:
                bound.apply_defaults()
            _rewrite_bound(ctx, bound, param_rewriters)
            return bound.args, bound.kwargs

    if getattr(real, "__name__", "") == "device":
        new_args = list(args)
        if new_args:
            new_args[0] = rewrite_device_value(ctx, new_args[0])
        return (
            tuple(new_args),
            {
                key: (rewrite_device_value(ctx, value) if key in DEVICE_PARAM_NAMES or key == "type" else value)
                for key, value in kwargs.items()
            },
        )

    new_args = tuple(_rewrite_device_objects(ctx, value) for value in args)
    new_kwargs = {
        key: (rewrite_device_value(ctx, value) if key in DEVICE_PARAM_NAMES else value)
        for key, value in kwargs.items()
    }
    return new_args, new_kwargs


# --------------------------------------------------------------------------- #
# wrapped attributes
# --------------------------------------------------------------------------- #


def _resolve_live(ctx: _TorchCtx, name: str) -> Any:
    """The **current** ``torch.<name>`` -- never the object seen when the proxy was built.

    ``torch`` attributes are mutable and the proxy object is process-wide and long lived:
    upstream ``nanotron.models.base.init_on_device_and_dtype`` (``base.py:314-320``)
    temporarily replaces ``torch.empty`` / ``zeros`` / ``ones`` / ``full`` for the duration
    of a context manager.  A wrapper that closed over the function object it saw at
    wrap time would keep calling that stale object for the rest of the process, so a scope
    that merely *happened* to run inside such a window would silently force the window's
    ``dtype`` / ``device`` on every later scope (observed: the fp32 weight buffer of
    ``FP32GradientAccumulator`` -- ``gradient_accumulator.py:95`` -- became ``bfloat16``
    although ``init_on_device_and_dtype`` had already exited).

    Resolving at call time makes the proxy behave exactly like the module-level ``torch``
    global it stands in for: attribute lookup happens on every use.  Nothing is relaxed --
    the call still goes to whatever ``torch.<name>`` *is* right now, including upstream's
    own context-managed replacement.
    """
    return getattr(ctx.torch, name)


def _make_call_proxy(ctx: _TorchCtx, real: Callable[..., Any], name: str) -> Callable[..., Any]:
    """Wrap a torch factory **function** so its device literals become NPU.

    ``name`` is the ``torch`` attribute this proxy stands for; the callable actually
    invoked is re-resolved from ``ctx.torch`` on **every** call (see :func:`_resolve_live`),
    so a temporarily replaced ``torch.<name>`` is honoured while it is live and forgotten
    the moment it is restored.
    """

    @functools.wraps(real)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        live = _resolve_live(ctx, name)
        new_args, new_kwargs = rewrite_call_args(ctx, live, args, kwargs, apply_defaults=False)
        return live(*new_args, **new_kwargs)

    wrapper.__nanotron_npu_proxy__ = True  # type: ignore[attr-defined]
    wrapper.__nanotron_npu_proxy_attr__ = name  # type: ignore[attr-defined]
    return wrapper


class _RewritingTypeMeta(type):
    """Metaclass making a *type* proxy callable, ``isinstance``- and ``issubclass``-safe.

    ``torch.device`` / ``torch.Generator`` cannot be subclassed
    (``TypeError: type 'torch.device' is not an acceptable base type``), so the proxy is a
    stand-alone class whose metaclass forwards ``__call__`` (with device rewriting) and
    delegates ``isinstance`` / ``issubclass`` / attribute access to the real type.
    """

    def __call__(cls, *args: Any, **kwargs: Any) -> Any:  # noqa: D102 - see class docstring
        return cls.__npu_proxy_call__(*args, **kwargs)

    def __instancecheck__(cls, instance: Any) -> bool:  # noqa: D105
        return isinstance(instance, cls.__npu_proxy_real__)

    def __subclasscheck__(cls, subclass: Any) -> bool:  # noqa: D105
        return issubclass(subclass, cls.__npu_proxy_real__)

    def __getattr__(cls, name: str) -> Any:  # noqa: D105
        if name.startswith("__npu_proxy"):
            raise AttributeError(name)
        return getattr(cls.__npu_proxy_real__, name)

    def __repr__(cls) -> str:  # noqa: D105
        return f"<nanotron.npu torch proxy for {cls.__npu_proxy_real__!r}>"


def _make_type_proxy(ctx: _TorchCtx, real: type, name: str) -> type:
    """Wrap a torch factory **type** (``torch.device`` / ``torch.Generator``).

    As in :func:`_make_call_proxy`, the object actually called is re-resolved from
    ``ctx.torch`` on every call, so a temporarily replaced ``torch.<name>`` is honoured
    only while it is live.
    """

    def _call(*args: Any, **kwargs: Any) -> Any:
        live = _resolve_live(ctx, name)
        new_args, new_kwargs = rewrite_call_args(ctx, live, args, kwargs, apply_defaults=False)
        return live(*new_args, **new_kwargs)

    namespace = {
        "__npu_proxy_real__": real,
        "__npu_proxy_call__": staticmethod(_call),
        "__npu_proxy_attr__": name,
        "__doc__": getattr(real, "__doc__", None),
    }
    return _RewritingTypeMeta(getattr(real, "__name__", "torch_proxy"), (), namespace)


class _OptimProxy:
    """``torch.optim`` sub-proxy: everything delegates except ``AdamW`` (windowed G02)."""

    __slots__ = ("_npu_proxy_optim", "_npu_proxy_adamw")

    def __init__(self, real_optim: Any, adamw: Callable[..., Any]) -> None:
        self._npu_proxy_optim = real_optim
        self._npu_proxy_adamw = adamw

    def __getattr__(self, name: str) -> Any:
        if name == "AdamW":
            return self._npu_proxy_adamw
        return getattr(self._npu_proxy_optim, name)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<nanotron.npu torch.optim proxy for {self._npu_proxy_optim!r}>"


class TorchDeviceProxy:
    """Stand-in for a module's ``torch`` global that rewrites CUDA device literals.

    Attribute resolution (v3 §1.4, nothing else is intercepted):

    ==================  ==========================================================
    attribute           behaviour
    ==================  ==========================================================
    ``cuda``            the NPU device module (``torch.npu``) -- v3 §1.4 mapping
    device factories    wrapped: ``device=`` literals / ``torch.device`` objects -> npu
    ``optim``           :class:`_OptimProxy` (windowed ``AdamW`` interception)
    everything else     the real torch attribute, **untouched**
    ==================  ==========================================================

    The per-name cache only keeps a **stable wrapper object**; the callable a wrapper
    actually invokes is re-resolved from ``torch`` on every call (see
    :func:`_resolve_live`), so a ``torch`` attribute that upstream temporarily replaces
    (e.g. ``models.base.init_on_device_and_dtype``) is honoured only while it is live and
    can never leak into a later scope.
    """

    __slots__ = ("_npu_proxy_ctx", "_npu_proxy_device_module", "_npu_proxy_adamw", "_npu_proxy_cache")

    def __init__(self, ctx: _TorchCtx, device_module: Any, adamw: Optional[Callable[..., Any]] = None) -> None:
        self._npu_proxy_ctx = ctx
        self._npu_proxy_device_module = device_module
        self._npu_proxy_adamw = adamw
        self._npu_proxy_cache: Dict[str, Any] = {}

    # -- attribute interception ------------------------------------------------
    def __getattr__(self, name: str) -> Any:
        if name == DEVICE_MODULE_ATTR:
            return self._npu_proxy_device_module
        torch_module = self._npu_proxy_ctx.torch
        real = getattr(torch_module, name)  # AttributeError propagates, as on torch itself
        cached = self._npu_proxy_cache.get(name)
        if cached is not None:
            return cached
        wrapped: Any
        if name in DEVICE_FACTORIES:
            wrapped = (
                _make_type_proxy(self._npu_proxy_ctx, real, name)
                if isinstance(real, type)
                else _make_call_proxy(self._npu_proxy_ctx, real, name)
            )
        elif name == "optim" and self._npu_proxy_adamw is not None:
            wrapped = _OptimProxy(real, self._npu_proxy_adamw)
        else:
            return real
        self._npu_proxy_cache[name] = wrapped
        return wrapped

    def __dir__(self) -> List[str]:  # pragma: no cover - debugging aid
        return sorted(set(dir(self._npu_proxy_ctx.torch)) | set(self._npu_proxy_cache))

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<nanotron.npu TorchDeviceProxy over {self._npu_proxy_ctx.torch!r}>"


# --------------------------------------------------------------------------- #
# windowed torch.optim.AdamW (G02 substitute)
# --------------------------------------------------------------------------- #


def resolve_npu_fused_adamw() -> Optional[type]:
    """``torch_npu.optim.NpuFusedAdamW`` or ``None``.

    Module-level on purpose: a test can replace it to exercise the unavailable branch.
    """
    from nanotron.npu.device import import_torch_npu_submodule

    optim = import_torch_npu_submodule("optim")
    if optim is None:
        return None
    return getattr(optim, "NpuFusedAdamW", None)


def _make_adamw_interceptor(ctx: _TorchCtx, real_adamw: Any) -> Callable[..., Any]:
    """Build the windowed ``torch.optim.AdamW`` replacement.

    * ``fused`` not requested / falsy -> delegate to the real ``AdamW`` untouched;
    * ``fused`` requested and ``NpuFusedAdamW`` available -> route to it (dropping the
      options it does not implement, which is why unsupported options are checked first);
    * ``fused`` requested but unavailable (or an explicitly requested option that
      ``NpuFusedAdamW`` cannot honour) -> :func:`nanotron.npu.fallback.record_fallback`
      and delegate with ``fused=False`` (torch's fused kernel is CUDA-only);
    * ``fused`` requested but argument binding failed (no introspectable signature or
      ``bind`` raised ``TypeError``) -> record the fallback and delegate with
      ``fused=False`` instead of routing an empty ``explicit`` dict to ``NpuFusedAdamW``
      (which would silently apply default hyper-parameters).
    """

    def adamw(*args: Any, **kwargs: Any) -> Any:
        from nanotron.npu import fallback as _fallback

        signature = _safe_signature(real_adamw)
        bind_failed = signature is None
        explicit: Dict[str, Any] = {}
        if signature is not None:
            try:
                explicit = dict(signature.bind(*args, **kwargs).arguments)
            except TypeError:
                bind_failed = True
                explicit = {}
        fused = explicit.get("fused", kwargs.get("fused"))
        if not fused:
            return real_adamw(*args, **kwargs)
        if bind_failed:
            _fallback.record_fallback(
                "torch.optim.AdamW",
                "could not bind arguments to inspect fused kwargs",
                fused=True,
                requested=sorted(kwargs),
            )
            return real_adamw(*args, **{**kwargs, "fused": False})

        npu_adamw = resolve_npu_fused_adamw()
        unsupported = [name for name in NPU_ADAMW_UNSUPPORTED_KWARGS if explicit.get(name)]
        if npu_adamw is None:
            _fallback.record_fallback(
                "torch.optim.AdamW",
                "torch_npu.optim.NpuFusedAdamW is unavailable on this host",
                fused=True,
                requested=list(explicit),
            )
            kwargs = dict(kwargs, fused=False)
            return real_adamw(*args, **kwargs)
        if unsupported:
            _fallback.record_fallback(
                "torch.optim.AdamW",
                f"NpuFusedAdamW does not implement {unsupported}",
                fused=True,
                requested=list(explicit),
            )
            kwargs = dict(kwargs, fused=False)
            return real_adamw(*args, **kwargs)

        params = explicit.get("params", args[0] if args else None)
        npu_kwargs = {name: explicit[name] for name in NPU_ADAMW_SUPPORTED_KWARGS if name in explicit}
        return npu_adamw(params, **npu_kwargs)

    adamw.__name__ = "AdamW"
    adamw.__qualname__ = "AdamW"
    adamw.__doc__ = "nanotron.npu windowed torch.optim.AdamW (fused -> NpuFusedAdamW)."
    adamw.__nanotron_npu_proxy__ = True  # type: ignore[attr-defined]
    return adamw


# --------------------------------------------------------------------------- #
# the re-entrant engine
# --------------------------------------------------------------------------- #


@dataclass
class _ActiveScope:
    """Bookkeeping for one module whose ``torch`` global is currently proxied."""

    module: Any
    original: Any
    proxy: Any
    refcount: int = 1


class TorchProxyEngine:
    """The single, re-entrant call-scoped engine (depth counter + per-module refcount).

    ``with engine.scope(module): ...`` swaps ``module.torch`` for a
    :class:`TorchDeviceProxy` and restores the **exact** previous object on exit.  Nested
    scopes on the same module share one proxy and one save point, so an inner exit never
    tears down an outer scope.
    """

    def __init__(self, torch_module: Optional[Any] = None, intercept_adamw: bool = True) -> None:
        self._torch_module = torch_module
        self._intercept_adamw = intercept_adamw
        self._depth = 0
        self._active: "Dict[int, _ActiveScope]" = {}
        self._proxy: Optional[TorchDeviceProxy] = None

    # -- introspection ---------------------------------------------------------
    @property
    def depth(self) -> int:
        """Number of currently open scopes (0 == nothing is proxied)."""
        return self._depth

    def is_active(self) -> bool:
        return self._depth > 0

    def active_modules(self) -> Tuple[Any, ...]:
        """Modules whose ``torch`` global is currently replaced."""
        return tuple(scope.module for scope in self._active.values())

    # -- lazily built proxy ---------------------------------------------------
    def torch_module(self) -> Any:
        if self._torch_module is None:
            import torch  # lazy: this module stays torch-free at import time

            self._torch_module = torch
        return self._torch_module

    def proxy(self) -> TorchDeviceProxy:
        if self._proxy is None:
            from nanotron.npu.device import get_device_module

            ctx = _make_ctx(self.torch_module())
            adamw = _make_adamw_interceptor(ctx, self.torch_module().optim.AdamW) if self._intercept_adamw else None
            self._proxy = TorchDeviceProxy(ctx, get_device_module(), adamw)
        return self._proxy

    # -- the scope ------------------------------------------------------------
    @contextlib.contextmanager
    def scope(self, *modules: Any) -> Iterator[TorchDeviceProxy]:
        """Replace ``module.torch`` with the proxy for the duration of the block.

        Raises:
            PatchError: the process did not opt in (``NANOTRON_DEVICE != "npu"``), no
                module was given, or a module has no ``torch`` global to rewrite.  Nothing
                is mutated before every module has been validated.
        """
        require_npu_opt_in(PATCH_ID)
        if not modules:
            raise PatchError(f"{PATCH_ID}: scope() needs at least one module whose `torch` global is rewritten")
        for module in modules:
            module_vars = getattr(module, "__dict__", None)
            if not isinstance(module_vars, dict) or "torch" not in module_vars:
                raise PatchError(
                    f"{PATCH_ID}: module {getattr(module, '__name__', module)!r} has no `torch` global; "
                    "the proxy only rewrites an existing torch reference (nothing is added)."
                )

        proxy = self.proxy()
        entered: List[int] = []
        self._depth += 1
        try:
            for module in modules:
                key = id(module)
                active = self._active.get(key)
                if active is None:
                    self._active[key] = _ActiveScope(module=module, original=vars(module)["torch"], proxy=proxy)
                else:
                    active.refcount += 1
                vars(module)["torch"] = proxy
                entered.append(key)
            yield proxy
        finally:
            for key in reversed(entered):
                active = self._active[key]
                active.refcount -= 1
                if active.refcount <= 0:
                    vars(active.module)["torch"] = active.original
                    del self._active[key]
            self._depth -= 1


_ENGINE: Optional[TorchProxyEngine] = None


def get_engine() -> TorchProxyEngine:
    """Process-wide default engine (created on first use)."""
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = TorchProxyEngine()
    return _ENGINE


def reset_engine() -> None:
    """Drop the cached default engine (test helper; must not be called inside a scope)."""
    global _ENGINE
    if _ENGINE is not None and _ENGINE.is_active():
        raise PatchError(f"{PATCH_ID}: refusing to reset the engine while a scope is active")
    _ENGINE = None


# --------------------------------------------------------------------------- #
# public helpers
# --------------------------------------------------------------------------- #


def _record_wrapper_hit(wrapper_obj: Any) -> None:
    """Bump the L3 hit counter of the patch that owns ``wrapper_obj`` (additive).

    Every ``WRAP-PROXY`` applier stamps ``__nanotron_npu_patch__`` on the wrapper this
    factory returns, so the hit is attributed to the registry id without changing the
    factory signature.  A wrapper without a mark is simply not counted.
    """
    mark = getattr(wrapper_obj, "__nanotron_npu_patch__", None)
    if mark:
        _coverage.record_hit(str(mark))


def wrap_call(
    func: Callable[..., Any],
    *,
    module: Any,
    engine: Optional[TorchProxyEngine] = None,
    param_rewriters: Optional[Mapping[str, Callable[[Any], Any]]] = None,
) -> Callable[..., Any]:
    """Build the ``WRAP-PROXY`` wrapper for one upstream callable (v4.1 G-E + G-F).

    The wrapper, on **every** call:

    1. binds ``inspect.signature(func).bind(*args, **kwargs)`` and calls
       ``apply_defaults()`` -- so a default ``device=torch.device("cuda")`` /
       ``pin_memory=True`` becomes an explicit, rewritable argument;
    2. rewrites device literals (string + ``torch.device`` object) and applies
       ``param_rewriters`` for any non-device parameter;
    3. opens :meth:`TorchProxyEngine.scope` on ``module`` and calls the upstream function
       with the rewritten arguments -- the body itself is never copied or edited.

    The guard lives in :meth:`TorchProxyEngine.scope`, so a CUDA/CPU process refuses the
    call with :class:`~nanotron.npu.patches.PatchError`.
    """
    engine = engine or get_engine()

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        # refuse before touching torch: a CUDA/CPU process must not even import it here
        require_npu_opt_in(PATCH_ID)
        # L3 observability (additive): count the runtime call for the patch id the caller
        # stamped on this wrapper (``__nanotron_npu_patch__``).  Never changes behaviour.
        _record_wrapper_hit(wrapper)
        ctx = _make_ctx(engine.torch_module())
        new_args, new_kwargs = rewrite_call_args(
            ctx, func, args, kwargs, apply_defaults=True, param_rewriters=param_rewriters
        )
        with engine.scope(module):
            return func(*new_args, **new_kwargs)

    wrapper.__nanotron_npu_proxy__ = True  # type: ignore[attr-defined]
    return wrapper


@contextlib.contextmanager
def adamw_window(module: Optional[Any] = None) -> Iterator[TorchDeviceProxy]:
    """Open the ``torch.optim.AdamW`` interception window on ``nanotron.helpers``.

    v4.1 V4-05 (G02 substitute): ``helpers.py:360`` is the only ``torch.optim.AdamW``
    call site and it runs inside ``init_optimizer_and_grad_accumulator``, so scoping the
    proxy to that module covers it without a global torch patch.

    The opt-in guard runs **before** ``nanotron.helpers`` is imported, so a CUDA/CPU
    process is refused with :class:`~nanotron.npu.patches.PatchError` and never pulls the
    training stack in.
    """
    require_npu_opt_in(PATCH_ID)
    if module is None:
        module = importlib.import_module("nanotron.helpers")
    with get_engine().scope(module) as proxy:
        yield proxy


def torch_identity_baseline() -> Dict[str, Any]:
    """Capture the process-wide torch identities that must never change (evidence helper)."""
    import torch

    return {
        "torch": torch,
        "tensor_to": torch.Tensor.to,
        "optim_adamw": torch.optim.AdamW,
        "optim_adam": torch.optim.Adam,
    }


def snapshot_torch_identity(module: Any, baseline: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Evidence helper: is the process really back to plain torch? (restore proof)."""
    import sys

    import torch

    snapshot: Dict[str, Any] = {
        "module_torch_is_torch": vars(module).get("torch") is torch,
        "sys_modules_torch_is_torch": sys.modules.get("torch") is torch,
        "engine_depth": get_engine().depth,
        "engine_active_modules": [getattr(m, "__name__", repr(m)) for m in get_engine().active_modules()],
    }
    if baseline is not None:
        snapshot["tensor_to_identity_unchanged"] = torch.Tensor.to is baseline["tensor_to"]
        snapshot["optim_adamw_identity_unchanged"] = torch.optim.AdamW is baseline["optim_adamw"]
        snapshot["optim_adam_identity_unchanged"] = torch.optim.Adam is baseline["optim_adam"]
    return snapshot


def assert_restored(module: Any, baseline: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Raise unless the scope left **no** residue; returns the evidence dict."""
    evidence = snapshot_torch_identity(module, baseline)
    if not evidence["module_torch_is_torch"]:
        raise AssertionError(f"{PATCH_ID}: module.torch was not restored: {evidence}")
    if not evidence["sys_modules_torch_is_torch"]:
        raise AssertionError(f"{PATCH_ID}: sys.modules['torch'] was modified: {evidence}")
    if evidence["engine_depth"] != 0 or evidence["engine_active_modules"]:
        raise AssertionError(f"{PATCH_ID}: engine still holds scopes: {evidence}")
    for key in ("tensor_to_identity_unchanged", "optim_adamw_identity_unchanged", "optim_adam_identity_unchanged"):
        if evidence.get(key) is False:
            raise AssertionError(f"{PATCH_ID}: global torch identity changed ({key}): {evidence}")
    return evidence
