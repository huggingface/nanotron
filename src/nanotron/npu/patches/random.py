"""W16 -- NPU patches for ``nanotron.random`` (P21 / P22 / P23 / P24).

Targets (plan §1.4 rows P21-P24)
--------------------------------
=========  ==================  ====================================================
id         kind                target
=========  ==================  ====================================================
``P21``    **REPL**            ``random.py::set_random_seed``
``P22``    **REPL**            ``random.py::set_random_state``
``P23``    **REPL**            ``random.py::get_current_random_state``
``P24``    WRAP-PROXY          ``random.py::get_synced_random_state``
=========  ==================  ====================================================

Why each one is needed on NPU
-----------------------------
``nanotron.random`` hard-codes ``torch.cuda`` in **three** functions and a
``torch.device("cuda")`` **value form** in a fourth:

* ``set_random_seed`` (:76-77) -- ``torch.cuda.is_available()`` / ``torch.cuda.manual_seed``.
  ``torch.manual_seed`` only seeds the CPU (and CUDA) generators, so the Ascend NPU
  generator would stay unseeded -> no reproducibility on NPU.  The NPU replacement goes
  through :func:`nanotron.npu.device.get_device_module` (``torch.npu``) instead of a
  hard-coded backend.
* ``set_random_state`` (:86-89) -- ``torch.cuda.set_rng_state(random_state.torch_cuda, "cuda")``.
  The second argument is a **positional string**; the W11 proxy only rewrites device
  *parameters* and ``torch.device`` objects, and it resolves ``torch.cuda`` to the raw
  ``torch.npu`` module without argument rewriting -- so a WRAP-PROXY cannot fix this call.
  REPL is therefore the only shape (plan §1.4 row P22).
* ``get_current_random_state`` (:98) -- ``torch.cuda.get_rng_state("cuda")``.  Same reason;
  plan §1.4 row P23 explicitly says "do not rewrite the upstream argument expression; replace the whole function".
* ``get_synced_random_state`` (:143) -- ``dist.broadcast_object_list(..., device=torch.device("cuda"))``.
  Here the literal is a ``torch.device`` **object** built from the module's ``torch``
  global, which the W11 call-scoped proxy rewrites with zero copy of the upstream body
  (v4.1 G-F value form).

REPL drift protection (v4.1 V4-08 / W11b)
-----------------------------------------
``P21`` / ``P22`` / ``P23`` copy upstream bodies, so all three registry entries pin an
``upstream_fingerprint``; ``bootstrap.selfcheck`` (``repl-fingerprint-match``) fails fast
when the upstream file / target function drifts.

Import-time captures (G-E class of bug)
---------------------------------------
``set_random_seed`` / ``get_current_random_state`` / ``get_synced_random_state`` are
imported **by name** at module import time by

* ``nanotron.trainer`` (``set_random_seed``), ``nanotron.data.dataloader`` (``set_random_seed``),
* ``nanotron.helpers`` (``get_current_random_state``, ``get_synced_random_state``),

so patching ``nanotron.random`` alone would be a **silent no-op** on the training path.
Every applier therefore re-binds those re-exports -- but only while they still are the
*same* upstream object (never overwrites a third-party replacement).  The rebinds are
recorded in :data:`REBOUND_EXPORTS` for audit / test evidence.

Activation guard
----------------
Every entry point calls :func:`nanotron.npu.patches.require_npu_opt_in` **before**
anything else (in particular before ``torch`` / ``nanotron.random`` are imported), so a
CUDA/CPU process is refused with :class:`~nanotron.npu.patches.PatchError` and nothing is
patched.  This module is **torch-free at import time** (D1 ①, C2' / C4').

Multi-patch module
------------------
This module implements four registry ids, so it exposes the :data:`APPLYERS` mapping
consumed by :func:`nanotron.npu.patches.apply_patch`.
"""

from __future__ import annotations

import importlib
from typing import Any, Callable, Dict, Optional, Tuple

from nanotron.npu import coverage as _coverage
from nanotron.npu.patches import PatchError, require_npu_opt_in

__all__ = [
    "PATCH_IDS",
    "APPLYERS",
    "P21",
    "P22",
    "P23",
    "P24",
    "TARGET_MODULE",
    "UPSTREAM_TARGETS",
    "REBOUND_EXPORTS",
    "npu_set_random_seed",
    "npu_set_random_state",
    "npu_get_current_random_state",
    "apply_p21",
    "apply_p22",
    "apply_p23",
    "apply_p24",
    "apply",
    "is_applied",
]


P21 = "P21"
P22 = "P22"
P23 = "P23"
P24 = "P24"

#: registry ids implemented by this module, in apply order.
PATCH_IDS = (P21, P22, P23, P24)

TARGET_MODULE = "nanotron.random"

#: Marker attribute stamped on every wrapper installed by this module.
_PATCH_MARK = "__nanotron_npu_patch__"

#: ``patch id -> the upstream object that was replaced / wrapped`` (audit + test evidence).
UPSTREAM_TARGETS: "Dict[str, Any]" = {}

#: ``patch id -> tuple of "module.attribute" re-exports that were re-bound``.
REBOUND_EXPORTS: "Dict[str, Tuple[str, ...]]" = {}


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def _target_module(patch_id: str) -> Any:
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError as exc:  # pragma: no cover - defensive
        raise PatchError(f"{patch_id}: target module {TARGET_MODULE} is not importable: {exc}") from exc


def _rebind_exports(
    patch_id: str,
    upstream: Any,
    replacement: Any,
    targets: Tuple[Tuple[str, str], ...],
) -> Tuple[str, ...]:
    """Re-bind ``module.attribute`` re-exports that still point at ``upstream``.

    A name imported with ``from nanotron.random import set_random_seed`` is captured at
    import time, so replacing the attribute on ``nanotron.random`` alone leaves the
    training path on the upstream function (a *silent* no-op).  The re-bind only happens
    while the re-export **is** the upstream object -- a third-party replacement is never
    overwritten.

    Raises:
        PatchError: a re-export module cannot be imported (the patch would otherwise be
            applied without ever covering the training path).
    """
    rebound = []
    for module_name, attribute in targets:
        try:
            module = importlib.import_module(module_name)
        except ImportError as exc:
            raise PatchError(
                f"{patch_id}: cannot import {module_name} to re-bind its `{attribute}` re-export "
                f"({exc}); refusing to apply a patch that would be a silent no-op on the training path"
            ) from exc
        if getattr(module, attribute, None) is upstream:
            setattr(module, attribute, replacement)
            rebound.append(f"{module_name}.{attribute}")
    REBOUND_EXPORTS[patch_id] = tuple(rebound)
    return REBOUND_EXPORTS[patch_id]


# --------------------------------------------------------------------------- #
# P21 -- set_random_seed (REPL)
# --------------------------------------------------------------------------- #


def npu_set_random_seed(seed: int) -> None:
    """NPU replacement of ``nanotron.random.set_random_seed``.

    Mirrors the upstream body one-to-one; the only difference is that the accelerator
    generator comes from :func:`nanotron.npu.device.get_device_module` (``torch.npu`` on an
    opted-in NPU process) instead of the hard-coded ``torch.cuda``.  ``torch.manual_seed``
    only seeds CPU / CUDA generators, so the Ascend generator must be seeded explicitly.
    """
    # Imported inside the function on purpose: this module stays torch-free at import.
    import random as _random

    import numpy as np
    import torch

    from nanotron.npu.device import get_device_module

    _coverage.record_hit(P21)  # L3 observability (additive)
    torch.manual_seed(seed)
    device_module = get_device_module()
    if device_module.is_available():
        device_module.manual_seed(seed)
    np.random.seed(seed)
    _random.seed(seed)


def apply_p21() -> None:
    """Replace ``set_random_seed`` with the NPU implementation (idempotent)."""
    require_npu_opt_in(P21)
    module = _target_module(P21)
    current = getattr(module, "set_random_seed", None)
    if current is None:
        raise PatchError(f"{P21}: {TARGET_MODULE} does not provide set_random_seed()")
    if current is npu_set_random_seed:
        return
    UPSTREAM_TARGETS[P21] = current
    module.set_random_seed = npu_set_random_seed  # type: ignore[assignment]
    _rebind_exports(
        P21,
        current,
        npu_set_random_seed,
        (("nanotron.trainer", "set_random_seed"), ("nanotron.data.dataloader", "set_random_seed")),
    )


# --------------------------------------------------------------------------- #
# P22 -- set_random_state (REPL)
# --------------------------------------------------------------------------- #


def npu_set_random_state(random_state: Any) -> None:
    """NPU replacement of ``nanotron.random.set_random_state``.

    Upstream calls ``torch.cuda.set_rng_state(random_state.torch_cuda, "cuda")``.  On NPU
    the accelerator state is restored through the active device module; ``torch.npu`` only
    accepts a host ``ByteTensor``, so the (possibly device-resident) state is moved back to
    host first.  The ``assert random_state.torch_cuda is None`` branch is kept verbatim for
    the "no accelerator" case.
    """
    import random as _random

    import numpy as np
    import torch

    from nanotron.npu.device import get_device_module

    _coverage.record_hit(P22)  # L3 observability (additive)
    _random.setstate(random_state.random)
    np.random.set_state(random_state.numpy)
    torch.set_rng_state(random_state.torch_cpu)

    device_module = get_device_module()
    if device_module.is_available():
        if random_state.torch_cuda is not None:
            device_module.set_rng_state(random_state.torch_cuda.cpu())
    else:
        assert random_state.torch_cuda is None


def apply_p22() -> None:
    """Replace ``set_random_state`` with the NPU implementation (idempotent)."""
    require_npu_opt_in(P22)
    module = _target_module(P22)
    current = getattr(module, "set_random_state", None)
    if current is None:
        raise PatchError(f"{P22}: {TARGET_MODULE} does not provide set_random_state()")
    if current is npu_set_random_state:
        return
    UPSTREAM_TARGETS[P22] = current
    module.set_random_state = npu_set_random_state  # type: ignore[assignment]
    _rebind_exports(P22, current, npu_set_random_state, ())


# --------------------------------------------------------------------------- #
# P23 -- get_current_random_state (REPL)
# --------------------------------------------------------------------------- #


def npu_get_current_random_state() -> Any:
    """NPU replacement of ``nanotron.random.get_current_random_state``.

    The accelerator snapshot comes from the active device module.  ``torch.npu.get_rng_state()``
    returns a host ``uint8`` buffer, which keeps ``RandomState.torch_cuda`` (field name kept
    for checkpoint compatibility) a plain CPU tensor -- ``set_random_state`` (P22) therefore
    only has to call ``.cpu()`` defensively.
    """
    import random as _random

    import numpy as np
    import torch

    from nanotron.npu.device import get_device_module
    from nanotron.random import RandomState

    _coverage.record_hit(P23)  # L3 observability (additive)
    device_module = get_device_module()
    return RandomState(
        random=_random.getstate(),
        numpy=np.random.get_state(),
        torch_cpu=torch.random.get_rng_state(),
        torch_cuda=device_module.get_rng_state() if device_module.is_available() else None,
    )


def apply_p23() -> None:
    """Replace ``get_current_random_state`` with the NPU implementation (idempotent)."""
    require_npu_opt_in(P23)
    module = _target_module(P23)
    current = getattr(module, "get_current_random_state", None)
    if current is None:
        raise PatchError(f"{P23}: {TARGET_MODULE} does not provide get_current_random_state()")
    if current is npu_get_current_random_state:
        return
    UPSTREAM_TARGETS[P23] = current
    module.get_current_random_state = npu_get_current_random_state  # type: ignore[assignment]
    _rebind_exports(P23, current, npu_get_current_random_state, (("nanotron.helpers", "get_current_random_state"),))


# --------------------------------------------------------------------------- #
# P24 -- get_synced_random_state (WRAP-PROXY)
# --------------------------------------------------------------------------- #


def apply_p24() -> None:
    """Route ``get_synced_random_state`` through the W11 proxy (idempotent, zero copy).

    Inside the call window the module's ``torch`` global is the proxy, so the
    ``device=torch.device("cuda")`` **value form** of ``dist.broadcast_object_list``
    (``random.py:143``) becomes ``torch.device("npu")``.  The upstream body is never
    copied or edited.
    """
    require_npu_opt_in(P24)
    from nanotron.npu.patches._torch_proxy import wrap_call

    module = _target_module(P24)
    current = getattr(module, "get_synced_random_state", None)
    if current is None:
        raise PatchError(f"{P24}: {TARGET_MODULE} does not provide get_synced_random_state()")
    if getattr(current, _PATCH_MARK, None) == P24:
        return
    UPSTREAM_TARGETS[P24] = current
    wrapper = wrap_call(current, module=module)
    setattr(wrapper, _PATCH_MARK, P24)
    wrapper.__nanotron_npu_wrapped__ = current  # type: ignore[attr-defined]
    module.get_synced_random_state = wrapper  # type: ignore[assignment]
    _rebind_exports(P24, current, wrapper, (("nanotron.helpers", "get_synced_random_state"),))


# --------------------------------------------------------------------------- #
# applier wiring
# --------------------------------------------------------------------------- #

#: registry id -> applier, consumed by :func:`nanotron.npu.patches.apply_patch`.
APPLYERS: "Dict[str, Callable[[], None]]" = {
    P21: apply_p21,
    P22: apply_p22,
    P23: apply_p23,
    P24: apply_p24,
}


def apply(patch_id: Optional[str] = None) -> None:
    """Apply one (or every) patch of this module -- convenience entry point."""
    ids = PATCH_IDS if patch_id is None else (patch_id,)
    for entry_id in ids:
        applier = APPLYERS.get(entry_id)
        if applier is None:
            raise PatchError(f"unknown patch id {entry_id!r} (known: {list(PATCH_IDS)})")
        applier()


def is_applied(patch_id: str) -> bool:
    """True when the NPU version is the live target of ``patch_id``.

    Safe on any process: a target module that cannot be imported simply means "not applied".
    """
    try:
        module = _target_module(patch_id)
    except PatchError:
        return False
    if patch_id == P21:
        return getattr(module, "set_random_seed", None) is npu_set_random_seed
    if patch_id == P22:
        return getattr(module, "set_random_state", None) is npu_set_random_state
    if patch_id == P23:
        return getattr(module, "get_current_random_state", None) is npu_get_current_random_state
    if patch_id == P24:
        current = getattr(module, "get_synced_random_state", None)
        return getattr(current, _PATCH_MARK, None) == P24
    raise PatchError(f"unknown patch id {patch_id!r} (known: {list(PATCH_IDS)})")
