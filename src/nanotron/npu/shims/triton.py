"""``triton`` shadow-module family (plan §1.3 S10–S12 + S12b, W10).

Only the **import surface** is needed: ``nn/ring_attention.py:293-297`` and
``nn/llama3_ring_attention.py:511-515`` do ``import triton`` / ``import triton.language as
tl`` at module level and then decorate a kernel with ``@triton.jit`` using
``BLOCK_M: tl.constexpr`` annotations.  Because those files have no
``from __future__ import annotations``, the annotations are **evaluated at definition
time**, so ``tl.constexpr`` must be a real object and ``@triton.jit`` /
``@triton.heuristics`` / ``@triton.autotune`` must be usable as decorators.

The kernel bodies never run on NPU: ring / context-parallel attention is explicitly not
restored (plan §3), and ``nn/attention.py::ALL_ATTENTION_FUNCTIONS`` is turned into
``NotImplementedError`` raisers by P19.  Every callable of this stub therefore raises
:class:`NotImplementedError` instead of silently returning a wrong result.

The whole family is skipped when the real ``triton`` package is importable.
"""

from __future__ import annotations

import functools
import sys
import types
from typing import Any, Dict, Mapping, Optional, Tuple

from nanotron.npu.registry import ShimSpec
from nanotron.npu.shims import _module

__all__ = [
    "FAMILY",
    "constexpr",
    "JITFunction",
    "Config",
    "jit",
    "heuristics",
    "autotune",
    "cdiv",
    "next_power_of_2",
    "install",
    "stub_selftest",
]

FAMILY = "triton"

_NOT_RESTORED = (
    "triton kernels are not available on Ascend NPU: ring / context-parallel attention is "
    "out of the training-only scope (plan §3). Only the import surface is provided by "
    "nanotron.npu.shims.triton."
)


class _Unavailable:
    """Stand-in for any triton API this stub does not implement.

    Usable as an annotation, as an attribute holder and as a subscriptable object so that
    module-level evaluation never fails, but **calling** it always raises
    :class:`NotImplementedError` -- a triton kernel must never silently produce a wrong
    result on NPU.
    """

    _qualname = "triton"

    def __init__(self, qualname: str) -> None:
        self._qualname = qualname

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<nanotron NPU triton stub {self._qualname}>"

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError(f"{self._qualname}(): {_NOT_RESTORED}")

    def __getitem__(self, item: Any) -> "_Unavailable":
        return self

    def __getattr__(self, name: str) -> "_Unavailable":
        if name.startswith("__"):
            raise AttributeError(name)
        return _Unavailable(f"{self._qualname}.{name}")


class _StubModule(types.ModuleType):
    """Namespace whose unknown attributes resolve to :class:`_Unavailable`."""

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        return _Unavailable(f"{self.__name__}.{name}")


# --------------------------------------------------------------------------- #
# triton.*
# --------------------------------------------------------------------------- #
class constexpr:
    """``triton.language.constexpr`` -- evaluated as an annotation at ``def`` time."""

    def __init__(self, value: Any = None) -> None:
        self.value = value

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"constexpr({self.value!r})"


class tensor:
    """``triton.language.tensor`` -- never instantiated on NPU."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError(f"triton.language.tensor(): {_NOT_RESTORED}")


class dtype:
    """``triton.language.dtype`` marker (dtypes below are instances of it)."""

    def __init__(self, name: str) -> None:
        self.name = name

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"tl.{self.name}"


class JITFunction:
    """Result of ``@triton.jit`` -- holds the kernel, never compiles or runs it."""

    def __init__(self, fn: Any, **options: Any) -> None:
        functools.update_wrapper(self, fn, updated=())
        self.fn = fn
        self.options = dict(options)
        self.heuristics_values: Dict[str, Any] = {}
        self.autotune_configs: Tuple[Any, ...] = ()
        self.autotune_key: Tuple[Any, ...] = ()

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<nanotron NPU triton.jit stub for {getattr(self.fn, '__name__', '?')}>"

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError(f"@triton.jit {getattr(self.fn, '__name__', '?')}(): {_NOT_RESTORED}")

    def __getitem__(self, grid: Any) -> Any:
        raise NotImplementedError(f"@triton.jit[grid]: {_NOT_RESTORED}")

    def run(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError(f"@triton.jit.run(): {_NOT_RESTORED}")


def jit(fn: Any = None, **options: Any) -> Any:
    """``@triton.jit`` / ``@triton.jit(...)`` decorator stub."""
    if fn is None:
        return functools.partial(jit, **options)
    if not callable(fn):
        raise TypeError(f"triton.jit expects a callable, got {type(fn).__name__}")
    return JITFunction(fn, **options)


def heuristics(values: Mapping[str, Any], **kwargs: Any) -> Any:
    """``@triton.heuristics({...})`` decorator stub (ring_attention_lucidrain.py:744)."""

    def decorator(fn: Any) -> JITFunction:
        target = fn if isinstance(fn, JITFunction) else JITFunction(fn)
        target.heuristics_values = dict(values)
        return target

    return decorator


def autotune(configs: Any = None, key: Any = None, **kwargs: Any) -> Any:
    """``@triton.autotune(configs=[...], key=[...])`` decorator stub."""

    def decorator(fn: Any) -> JITFunction:
        target = fn if isinstance(fn, JITFunction) else JITFunction(fn)
        target.autotune_configs = tuple(configs or ())
        target.autotune_key = tuple(key or ())
        return target

    return decorator


class Config:
    """``triton.Config(kwargs, num_warps=..., num_stages=..., pre_hook=...)``."""

    def __init__(
        self,
        kwargs: Optional[Mapping[str, Any]] = None,
        num_warps: int = 4,
        num_stages: int = 2,
        pre_hook: Any = None,
        **extra: Any,
    ) -> None:
        self.kwargs = dict(kwargs or {})
        self.num_warps = num_warps
        self.num_stages = num_stages
        self.pre_hook = pre_hook
        self.extra = dict(extra)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Config({self.kwargs!r}, num_warps={self.num_warps}, num_stages={self.num_stages})"


def cdiv(x: int, y: int) -> int:
    """``triton.cdiv`` -- ceiling division (used inside kernel bodies only)."""
    return (int(x) + int(y) - 1) // int(y)


def next_power_of_2(n: int) -> int:
    """``triton.next_power_of_2`` (used inside kernel bodies only)."""
    value = int(n)
    if value <= 1:
        return 1
    return 1 << (value - 1).bit_length()


# --------------------------------------------------------------------------- #
# triton.language.*
# --------------------------------------------------------------------------- #
_TL_MATH = _StubModule("triton.language.math")

_TL_SYMBOLS: Dict[str, object] = {
    "constexpr": constexpr,
    "tensor": tensor,
    "dtype": dtype,
    "float16": dtype("float16"),
    "bfloat16": dtype("bfloat16"),
    "float32": dtype("float32"),
    "float64": dtype("float64"),
    "int1": dtype("int1"),
    "int8": dtype("int8"),
    "int16": dtype("int16"),
    "int32": dtype("int32"),
    "int64": dtype("int64"),
    "uint8": dtype("uint8"),
    "uint16": dtype("uint16"),
    "uint32": dtype("uint32"),
    "uint64": dtype("uint64"),
    "program_id": _Unavailable("triton.language.program_id"),
    "num_programs": _Unavailable("triton.language.num_programs"),
    "load": _Unavailable("triton.language.load"),
    "store": _Unavailable("triton.language.store"),
    "arange": _Unavailable("triton.language.arange"),
    "zeros": _Unavailable("triton.language.zeros"),
    "full": _Unavailable("triton.language.full"),
    "dot": _Unavailable("triton.language.dot"),
    "exp": _Unavailable("triton.language.exp"),
    "log": _Unavailable("triton.language.log"),
    "sqrt": _Unavailable("triton.language.sqrt"),
    "sum": _Unavailable("triton.language.sum"),
    "max": _Unavailable("triton.language.max"),
    "min": _Unavailable("triton.language.min"),
    "where": _Unavailable("triton.language.where"),
    "cdiv": cdiv,
    "atomic_add": _Unavailable("triton.language.atomic_add"),
    "atomic_max": _Unavailable("triton.language.atomic_max"),
    "debug_barrier": _Unavailable("triton.language.debug_barrier"),
    "multiple_of": _Unavailable("triton.language.multiple_of"),
    "maximum": _Unavailable("triton.language.maximum"),
    "minimum": _Unavailable("triton.language.minimum"),
    "sigmoid": _Unavailable("triton.language.sigmoid"),
    "static_range": _Unavailable("triton.language.static_range"),
    "math": _TL_MATH,
}

_LIBDEVICE_SYMBOLS: Dict[str, object] = {
    name: _Unavailable(f"triton.language.extra.libdevice.{name}")
    for name in ("exp", "log", "sqrt", "cos", "sin", "fma", "pow", "abs", "floor", "ceil")
}

#: ``key -> child module names`` attached as attributes of the parent shadow module.
_CHILDREN: Dict[str, Tuple[str, ...]] = {
    "triton": ("language",),
    "triton.language": ("extra",),
    "triton.language.extra": ("libdevice",),
}

#: ``key -> symbol -> value`` tables of this stub (see ``_resolve``).
_SYMBOL_TABLES: Dict[str, Dict[str, object]] = {
    "triton": {
        "jit": jit,
        "heuristics": heuristics,
        "autotune": autotune,
        "Config": Config,
        "cdiv": cdiv,
        "next_power_of_2": next_power_of_2,
    },
    "triton.language": _TL_SYMBOLS,
    "triton.language.extra.libdevice": _LIBDEVICE_SYMBOLS,
}

#: Modules that get a permissive PEP 562 ``__getattr__`` after installation, so an
#: attribute this stub does not implement still resolves at import time (and raises only
#: when it is actually called).
_PERMISSIVE = ("triton", "triton.language", "triton.language.extra.libdevice")


def _permissive_getattr(module_name: str):
    def __getattr__(name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        return _Unavailable(f"{module_name}.{name}")

    return __getattr__


def _resolve(key: str, symbol: str) -> object:
    if symbol in _CHILDREN.get(key, ()):
        child_key = f"{key}.{symbol}"
        try:
            return sys.modules[child_key]
        except KeyError as exc:
            raise _module.ShimError(f"child shadow module {child_key!r} is not installed") from exc
    table = _SYMBOL_TABLES.get(key, {})
    if symbol in table:
        return table[symbol]
    raise _module.ShimError(f"no source declared for {key}.{symbol}")


def install(specs: Mapping[str, ShimSpec]) -> Tuple[str, ...]:
    """Install the ``triton`` family; returns the installed ``sys.modules`` keys."""
    keys = _module.install_family(specs, _resolve)
    for key in keys:
        if key in _PERMISSIVE:
            sys.modules[key].__dict__["__getattr__"] = _permissive_getattr(key)
    return keys


def stub_selftest() -> None:
    """Prove ``@jit`` / ``@heuristics`` / ``tl.constexpr`` annotation evaluation works.

    Runs against this module's own stub objects, so it is meaningful even when the real
    triton package is installed (and the shadow family therefore skipped).
    """
    tl = types.SimpleNamespace(**_TL_SYMBOLS)

    def flatten_kernel(OUT, LSE, CU_SEQLENS, BLOCK_M: tl.constexpr):  # noqa: N803 - triton style
        raise AssertionError("a triton kernel body must never execute on NPU")

    wrapped = jit(flatten_kernel)
    assert isinstance(wrapped, JITFunction), "@triton.jit must return a JITFunction"
    assert wrapped.fn is flatten_kernel

    # The stacked form used by nn/ring_attention_lucidrain.py:744-751 and 1478-1501.
    stacked = autotune(
        configs=[Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=2, pre_hook=None)],
        key=["seqlen_q", "seqlen_k"],
    )(heuristics({"BLOCK_M": lambda args: 64})(jit(flatten_kernel)))
    assert isinstance(stacked, JITFunction), "@triton.autotune/@triton.heuristics must stack on @triton.jit"
    assert stacked.autotune_configs and stacked.autotune_key and stacked.heuristics_values

    for obj in (wrapped, stacked):
        try:
            obj()
        except NotImplementedError:
            continue
        raise AssertionError("calling a @triton.jit stub must raise NotImplementedError, never run the body")

    assert cdiv(7, 2) == 4 and next_power_of_2(17) == 32
    assert isinstance(_TL_SYMBOLS["constexpr"], type), "tl.constexpr must be a class usable as an annotation"
