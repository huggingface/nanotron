"""Ascend NPU support package (P1 rebuild, W01 skeleton).

Design rules
------------
* **torch-free at import time** -- ``import nanotron`` must not pull ``torch`` /
  ``torch_npu`` / any accelerator runtime (D1 ①, C2').  The package ``nanotron/__init__``
  is byte-identical to base and never calls into this package, so **activation is
  explicit only** (v4.1 V4-03): the five sanctioned activation points are the
  ``run_train.py`` top-level hook (:func:`nanotron.npu.entry.activate_for_training`), the
  ``run_generate.py`` top-level hook (:func:`nanotron.npu.generate_entry.activate_for_generation`),
  ``python -m nanotron.npu.entry`` / ``-m nanotron.npu.generate_entry``,
  ``tests_npu/conftest.py`` (``-m npu`` / ``require_npu``), the out-of-repo driver
  (``--require-npu``) and an ad-hoc ``from nanotron.npu import bootstrap; bootstrap.install()``.
  :mod:`nanotron.npu.device` / :mod:`nanotron.npu.determinism` are imported lazily by
  :func:`nanotron.npu.bootstrap.install` and only in an explicitly opted-in NPU process.
* **Nothing takes effect without ``NANOTRON_DEVICE=npu``** (D1 ①, D3).  A process that
  does not opt in keeps the exact base behaviour (no silent downgrade).
* **No import hooks** -- ``sitecustomize`` / ``sys.meta_path`` / ``builtins.__import__``
  are never touched (D1 ①).
* Every shim / monkeypatch is registered in :mod:`nanotron.npu.registry` so the full
  set is auditable (D1 ②).
"""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "bootstrap",
    "registry",
    "install",
    "require_explicit_opt_in",
    "selfcheck",
    "is_installed",
    "get_install_report",
    "NpuBootstrapError",
    "NpuExplicitOptInRequired",
]

#: Submodules that may be imported lazily through the package attribute access
#: (``from nanotron.npu import bootstrap`` etc.).  Importing ``nanotron.npu`` itself does
#: **not** import any of them -- in particular ``import nanotron.npu.opt_in`` never pulls
#: ``bootstrap`` / ``registry`` / ``torch`` in.
_SUBMODULES = frozenset(
    {
        "bootstrap",
        "registry",
        "device",
        "determinism",
        "entry",
        "generate_entry",
        "patches",
        "shims",
        "platform",
        "opt_in",
        "coverage",
        "fallback",
        "fingerprint",
        "kernels",
    }
)

#: Bootstrap symbols re-exported lazily (importing them pulls only ``bootstrap``).
_BOOTSTRAP_ATTRIBUTES = frozenset(
    {
        "install",
        "require_explicit_opt_in",
        "selfcheck",
        "is_installed",
        "get_install_report",
        "NpuBootstrapError",
        "NpuExplicitOptInRequired",
    }
)


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        module = importlib.import_module(f"nanotron.npu.{name}")
        globals()[name] = module
        return module
    if name in _BOOTSTRAP_ATTRIBUTES:
        bootstrap = importlib.import_module("nanotron.npu.bootstrap")
        value = getattr(bootstrap, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list:
    return sorted(set(globals()) | _SUBMODULES | _BOOTSTRAP_ATTRIBUTES)
