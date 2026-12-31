"""W14 -- **P17**: ``nanotron.models.base.build_model`` device coercion on NPU.

Target
------
``src/nanotron/models/base.py::build_model`` -- **WRAP** (v3 §1.4 row P17 / v4.1 G-E).

Why it is needed
----------------
``build_model`` declares::

    def build_model(model_builder, parallel_context, dtype, target_pp_ranks=None,
                    device: Optional[torch.device] = torch.device("cuda")) -> NanotronModel:

and then wraps the whole block-ranking loop in
``with init_on_device_and_dtype(device=device, dtype=dtype):`` (``base.py:212``).  That
context manager monkey-patches ``nn.Module.register_parameter`` / ``register_buffer`` and the
``torch.empty`` / ``zeros`` / ``ones`` / ``full`` factories so **every** parameter and buffer
is moved onto ``device`` -- i.e. onto CUDA, which does not exist in an NPU process.

The default is evaluated **once, at function definition time** (``base.py:192``), so a
wrapper that only rewrites *explicitly passed* arguments would be a silent no-op for the
real training call site (``trainer.py:1098`` never passes ``device``).  v4.1 G-E therefore
requires the wrapper to bind the signature **and apply the defaults**::

    bound = inspect.signature(orig).bind(*args, **kwargs)
    bound.apply_defaults()          # <- device=torch.device("cuda") becomes explicit
    bound.arguments["device"] = <npu device>

Only then is the CUDA default actually reachable.  This module is the single place that does
that for ``build_model``.

Alias rebinding
---------------
``nanotron/models/__init__.py`` re-exports ``build_model`` (``from .base import ... build_model``)
and ``nanotron/trainer.py`` does ``from nanotron.models import NanotronModel, build_model`` --
both capture the **function object** at import time, so patching only
``nanotron.models.base.build_model`` would leave the training path unpatched.  :func:`apply`
therefore also rebinds the ``nanotron.models`` re-export **when it is still the very same
object** (it never touches a symbol that something else already replaced).

What is *not* changed
---------------------
* the upstream signature and its default value -- ``build_model.__defaults__`` still holds
  ``torch.device("cuda")``; only the *effective* argument of a call is coerced;
* an explicit ``device=torch.device("cpu")`` / ``"cpu"`` / ``None`` is passed through
  untouched (only CUDA device specs are rewritten, exactly like the W11 proxy);
* the upstream body is **never copied** -- this is a wrapper, not a REPL, so there is no
  drift risk and no ``upstream_fingerprint`` is needed.

Activation guard
----------------
:func:`apply` and the installed wrapper both call
:func:`nanotron.npu.patches.require_npu_opt_in` **before** anything else (in particular
before ``torch`` / ``nanotron.models.base`` are imported), so a CUDA/CPU process is refused
with :class:`~nanotron.npu.patches.PatchError` and nothing is patched.  This module is
**torch-free at import time** (D1 ①, C2' / C4').
"""

from __future__ import annotations

import functools
import importlib
import inspect
from typing import Any, Callable, Dict, Optional

from nanotron.npu import coverage as _coverage
from nanotron.npu.patches import PatchError, require_npu_opt_in

__all__ = [
    "PATCH_ID",
    "TARGET_MODULE",
    "TARGET_SYMBOL",
    "REEXPORT_MODULE",
    "UPSTREAM_TARGETS",
    "coerce_device",
    "apply",
    "is_applied",
]


PATCH_ID = "P17"
TARGET_MODULE = "nanotron.models.base"
TARGET_SYMBOL = "build_model"
#: package that re-exports the very same function object (``from .base import build_model``).
REEXPORT_MODULE = "nanotron.models"

#: Marker attribute stamped on the installed wrapper.
_PATCH_MARK = "__nanotron_npu_patch__"

#: ``patch id -> the upstream object that was wrapped`` (audit + test evidence).
UPSTREAM_TARGETS: "Dict[str, Any]" = {}


def coerce_device(value: Any) -> Any:
    """Rewrite a CUDA device spec to the active NPU backend device; anything else untouched.

    Mirrors the W11 rule (v3 §1.4): only CUDA device literals are rewritten, in both the
    string and the ``torch.device`` object form.  ``"cpu"`` / ``torch.device("cpu")`` /
    ``None`` / an int index are returned unchanged.
    """
    if value is None:
        return value

    import torch

    from nanotron.npu.device import get_device, get_device_str

    if isinstance(value, torch.device):
        if value.type != "cuda":
            return value
        if value.index is None:
            return get_device()
        return torch.device(get_device_str(), value.index)
    if isinstance(value, str):
        if value == "cuda":
            return get_device_str()
        if value.startswith("cuda:"):
            return get_device_str() + value[len("cuda") :]
        return value
    return value


def _make_build_model_wrapper(orig: Callable[..., Any]) -> Callable[..., Any]:
    """Build the ``WRAP`` around upstream ``build_model`` (binds + applies the defaults)."""
    signature = inspect.signature(orig)

    @functools.wraps(orig)
    def npu_build_model(*args: Any, **kwargs: Any) -> Any:
        require_npu_opt_in(PATCH_ID)
        _coverage.record_hit(PATCH_ID)  # L3 observability (additive)
        bound = signature.bind(*args, **kwargs)
        # v4.1 G-E: without apply_defaults() the CUDA default of base.py:192 stays implicit
        # and the wrapper would be a silent no-op for the real call site.
        bound.apply_defaults()
        if "device" in bound.arguments:
            bound.arguments["device"] = coerce_device(bound.arguments["device"])
        return orig(*bound.args, **bound.kwargs)

    setattr(npu_build_model, _PATCH_MARK, PATCH_ID)
    npu_build_model.__nanotron_npu_wrapped__ = orig  # type: ignore[attr-defined]
    return npu_build_model


def apply() -> None:
    """Install the wrapper on ``nanotron.models.base.build_model`` (idempotent)."""
    require_npu_opt_in(PATCH_ID)
    try:
        module = importlib.import_module(TARGET_MODULE)
    except ImportError as exc:  # pragma: no cover - defensive
        raise PatchError(f"{PATCH_ID}: target module {TARGET_MODULE} is not importable: {exc}") from exc

    current = getattr(module, TARGET_SYMBOL, None)
    if current is None:
        raise PatchError(f"{PATCH_ID}: {TARGET_MODULE} does not provide {TARGET_SYMBOL}()")
    if getattr(current, _PATCH_MARK, None) == PATCH_ID:
        return  # already applied

    UPSTREAM_TARGETS[PATCH_ID] = current
    wrapper = _make_build_model_wrapper(current)
    setattr(module, TARGET_SYMBOL, wrapper)

    # Rebind the package re-export **only** when it is still the same function object, so a
    # symbol somebody else already replaced is never clobbered.
    try:
        reexport = importlib.import_module(REEXPORT_MODULE)
    except ImportError:  # pragma: no cover - defensive
        return
    if getattr(reexport, TARGET_SYMBOL, None) is current:
        setattr(reexport, TARGET_SYMBOL, wrapper)


def is_applied() -> bool:
    """True when the NPU wrapper is the live ``nanotron.models.base.build_model``.

    Safe on any process: a target module that cannot be imported simply means "not applied".
    """
    try:
        module = importlib.import_module(TARGET_MODULE)
    except ImportError:
        return False
    current: Optional[Any] = getattr(module, TARGET_SYMBOL, None)
    return getattr(current, _PATCH_MARK, None) == PATCH_ID
