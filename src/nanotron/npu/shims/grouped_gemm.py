"""``grouped_gemm`` shadow-module family (plan §1.3 S9 / S9b, W10).

``nn/moe.py:19-22`` does::

    try:
        import grouped_gemm.ops as ops
    except ImportError:
        raise RuntimeError("Grouped GEMM is not available. Please run `pip install ...`")

The upstream ``except ImportError: raise RuntimeError(...)`` is kept **byte for byte** and
simply never entered: with this family installed the ``import`` succeeds and
``ops.gmm`` / ``ops.permute`` / ``ops.unpermute`` resolve to
:mod:`nanotron.npu.kernels.moe_grouped` (W09).  No shared file is touched.

The whole family is skipped when the real ``grouped_gemm`` package is importable.
"""

from __future__ import annotations

import importlib
import sys
from typing import Dict, Mapping, Tuple

from nanotron.npu.registry import ShimSpec
from nanotron.npu.shims import _module

__all__ = ["FAMILY", "install", "stub_selftest"]

FAMILY = "grouped_gemm"

_BOUND: Dict[str, Dict[str, str]] = {
    "grouped_gemm.ops": {
        "gmm": "nanotron.npu.kernels.moe_grouped",
        "permute": "nanotron.npu.kernels.moe_grouped",
        "unpermute": "nanotron.npu.kernels.moe_grouped",
    },
}

_CHILDREN: Dict[str, Tuple[str, ...]] = {
    "grouped_gemm": ("ops",),
}

_DOCS: Dict[str, str] = {
    "grouped_gemm": "Shadow package shell for grouped_gemm (nn/moe.py:19 `import grouped_gemm.ops as ops`).",
    "grouped_gemm.ops": "Shadow of grouped_gemm.ops -> nanotron.npu.kernels.moe_grouped.",
}


def _resolve(key: str, symbol: str) -> object:
    if symbol in _CHILDREN.get(key, ()):
        child_key = f"{key}.{symbol}"
        try:
            return sys.modules[child_key]
        except KeyError as exc:
            raise _module.ShimError(f"child shadow module {child_key!r} is not installed") from exc
    provider = _BOUND.get(key, {}).get(symbol)
    if provider is None:
        raise _module.ShimError(f"no source declared for {key}.{symbol}")
    return getattr(importlib.import_module(provider), symbol)


def install(specs: Mapping[str, ShimSpec]) -> Tuple[str, ...]:
    """Install the ``grouped_gemm`` family; returns the installed ``sys.modules`` keys."""
    return _module.install_family(specs, _resolve, _DOCS)


def stub_selftest() -> None:
    """Assert that ``nn/moe.py:19``'s ``import grouped_gemm.ops as ops`` shape works."""
    root = sys.modules.get("grouped_gemm")
    ops = sys.modules.get("grouped_gemm.ops")
    assert _module.is_shadow_module(root), "grouped_gemm is not the nanotron NPU shadow module"
    assert _module.is_shadow_module(ops), "grouped_gemm.ops is not the nanotron NPU shadow module"
    # `import grouped_gemm.ops as ops` resolves the attribute on the *top-level* package.
    assert root.ops is ops, "grouped_gemm.ops must be reachable as an attribute of grouped_gemm"
    for name in ("gmm", "permute", "unpermute"):
        assert callable(getattr(ops, name)), f"grouped_gemm.ops.{name} must be callable"
