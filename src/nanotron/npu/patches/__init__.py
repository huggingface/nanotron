"""NPU monkeypatch appliers (plan §1.4; W12 = P01-P04 + P49, W13 = P06, W14 = P07-P18,
W15 = P19 + P20, W16 = P21-P24, W17 = P25/P26/P26b/P28, W18 = P29/P31-P34 + P57,
W19 = P36/P37/P38/P53/P56 + P59/P60, W20 = P43-P46, W21 = P47/P48/P51/P52/P55/P58 + P61,
W1-generation = P68, PR-A2 = P69).

Wiring
------
``nanotron.npu.bootstrap._apply_patches`` resolves ``nanotron.npu.patches.apply_all``
and hands it every **registered + enabled** :class:`~nanotron.npu.registry.PatchSpec`.
This package owns the appliers; :mod:`nanotron.npu.registry` stays the audit source
(D1 hard limit ②).

Why eager import + immediate patch
----------------------------------
D1 hard limit ① forbids ``sitecustomize`` / ``sys.meta_path`` / ``builtins.__import__``
hooks, so a patch cannot be installed lazily on first use.  ``bootstrap.install()``
therefore eagerly imports the target module inside the applier and patches it right
away (plan §1.4 "patch load timing").

Guarantees
----------
* nothing here runs unless ``NANOTRON_DEVICE == "npu"`` -- :func:`apply_patch` /
  :func:`apply_all` enforce the unified opt-in predicate (:func:`require_npu_opt_in`) and
  the measured-platform gate before importing any applier (belt and braces on top of the
  ``bootstrap.install()`` guard);
* only entries that the registry marks ``enabled=True`` are ever applied, and a
  disabled entry (G01 / G02 / P20) can never be applied through :func:`apply_all`;
* appliers are idempotent and fail fast when their target symbol is missing.
"""

from __future__ import annotations

import importlib
import os
from typing import Callable, Iterable, List, Mapping, Optional, Tuple

from nanotron.npu.opt_in import is_npu_opt_in
from nanotron.npu.registry import PatchSpec

__all__ = [
    "BACKEND_ENV_VAR",
    "APPLIER_MODULES",
    "PatchError",
    "require_npu_opt_in",
    "applier_module_name",
    "apply_patch",
    "apply_all",
]

BACKEND_ENV_VAR = "NANOTRON_DEVICE"
_NPU = "npu"

#: registry patch id -> module that implements its applier.
#: Only ids listed here can be applied; an enabled entry without an applier fails fast.
#: A module may implement **several** ids (W12 ``parallel.py`` implements P01-P04, W14
#: ``models.py`` implements P08-P13): such a module exposes an ``APPLYERS`` mapping
#: (``id -> callable``) instead of the single ``PATCH_ID`` / ``apply()`` pair.
APPLIER_MODULES = {
    "P01": "nanotron.npu.patches.parallel",
    "P02": "nanotron.npu.patches.parallel",
    "P03": "nanotron.npu.patches.parallel",
    "P04": "nanotron.npu.patches.parallel",
    "P06": "nanotron.npu.patches.distributed_",
    "P07": "nanotron.npu.patches.rotary",
    "P08": "nanotron.npu.patches.models",
    "P09": "nanotron.npu.patches.models",
    "P10": "nanotron.npu.patches.models",
    "P11": "nanotron.npu.patches.models",
    "P12": "nanotron.npu.patches.models",
    "P13": "nanotron.npu.patches.models",
    "P54": "nanotron.npu.patches.models",
    "P14": "nanotron.npu.patches.qwen",
    "P15": "nanotron.npu.patches.qwen",
    "P16": "nanotron.npu.patches.qwen",
    "P17": "nanotron.npu.patches.models_base",
    "P18": "nanotron.npu.patches.moe",
    "P19": "nanotron.npu.patches.attention",
    "P20": "nanotron.npu.patches.layer_norm_",
    "P49": "nanotron.npu.patches.s3",
    "P21": "nanotron.npu.patches.random",
    "P22": "nanotron.npu.patches.random",
    "P23": "nanotron.npu.patches.random",
    "P24": "nanotron.npu.patches.random",
    "P25": "nanotron.npu.patches.optim",
    "P26": "nanotron.npu.patches.optim",
    "P26b": "nanotron.npu.patches.optim",
    "P28": "nanotron.npu.patches.optim",
    "P29": "nanotron.npu.patches.serialize",
    "P31": "nanotron.npu.patches.serialize",
    "P32": "nanotron.npu.patches.serialize",
    "P33": "nanotron.npu.patches.serialize",
    "P34": "nanotron.npu.patches.serialize",
    "P57": "nanotron.npu.patches.serialize",
    "P36": "nanotron.npu.patches.data",
    "P37": "nanotron.npu.patches.data",
    "P38": "nanotron.npu.patches.data",
    "P53": "nanotron.npu.patches.data",
    "P56": "nanotron.npu.patches.data",
    "P59": "nanotron.npu.patches.data",
    "P60": "nanotron.npu.patches.data",
    "P39": "nanotron.npu.patches.helpers",
    "P40": "nanotron.npu.patches.helpers",
    "P41": "nanotron.npu.patches.helpers",
    "P43": "nanotron.npu.patches.logging_",
    "P44": "nanotron.npu.patches.logging_",
    "P45": "nanotron.npu.patches.logging_",
    "P46": "nanotron.npu.patches.logging_",
    "P47": "nanotron.npu.patches.trainer",
    "P48": "nanotron.npu.patches.trainer",
    "P51": "nanotron.npu.patches.trainer",
    "P52": "nanotron.npu.patches.trainer",
    "P55": "nanotron.npu.patches.trainer",
    "P58": "nanotron.npu.patches.trainer",
    "P61": "nanotron.npu.patches.trainer",
    "P62": "nanotron.npu.patches.position_ids",
    "P63": "nanotron.npu.patches.position_ids",
    "P64": "nanotron.npu.patches.position_ids",
    "P65": "nanotron.npu.patches.position_ids",
    "P66": "nanotron.npu.patches.position_ids",
    "P67": "nanotron.npu.patches.position_ids",
    "P68": "nanotron.npu.patches.generation",
    "P69": "nanotron.npu.patches.starcoder2_config",
    "P70": "nanotron.npu.patches.starcoder2_init",
}


class PatchError(RuntimeError):
    """A monkeypatch could not be applied (guard failed, target missing, ...)."""


def require_npu_opt_in(patch_id: str) -> None:
    """D1 ①: a patch may only ever be applied in a process that opted in explicitly."""
    if not is_npu_opt_in():
        value = os.environ.get(BACKEND_ENV_VAR)
        raise PatchError(
            f"patch {patch_id} may only be applied when {BACKEND_ENV_VAR}=={_NPU!r} (D1 ①); "
            f"got {value!r}. Nothing was patched."
        )


def applier_module_name(entry_id: str) -> str:
    module_name = APPLIER_MODULES.get(entry_id)
    if module_name is None:
        raise PatchError(
            f"registry entry {entry_id!r} is enabled but has no applier "
            f"(known appliers: {sorted(APPLIER_MODULES)})"
        )
    return module_name


def _ensure_enabled(spec: PatchSpec) -> None:
    if not spec.enabled:
        # Mirrors registry.mark_applied: a disabled entry must never be applied.
        raise PatchError(f"registry entry {spec.id!r} is disabled ({spec.disabled_reason!r}) and must not be applied")


def _apply_patch_impl(spec: PatchSpec) -> str:
    module = importlib.import_module(applier_module_name(spec.id))

    appliers = getattr(module, "APPLYERS", None)
    if isinstance(appliers, Mapping):
        applier = appliers.get(spec.id)
        if not callable(applier):
            raise PatchError(
                f"applier {module.__name__} does not provide a callable applier for {spec.id!r} "
                f"(APPLYERS keys: {sorted(appliers)})"
            )
        applier()
        return spec.id

    declared_id = getattr(module, "PATCH_ID", None)
    if declared_id != spec.id:
        raise PatchError(
            f"applier {module.__name__} declares PATCH_ID={declared_id!r} but was asked to apply {spec.id!r}"
        )
    applier = getattr(module, "apply", None)
    if not callable(applier):
        raise PatchError(f"applier {module.__name__} does not provide a callable apply()")
    applier()
    return spec.id


def apply_patch(spec: PatchSpec) -> str:
    """Apply one registry entry; returns the id that was applied.

    Two applier shapes are supported:

    * **single-patch module** -- declares ``PATCH_ID`` (must equal ``spec.id``) and a
      callable ``apply()`` (``P06`` / ``P19`` / ``P20``);
    * **multi-patch module** -- declares an ``APPLYERS`` mapping ``id -> callable``
      (W12 ``parallel.py`` implements P01-P04); only the requested id is applied.

    Guard order is fixed: disabled check -> opt-in check -> measured-platform gate ->
    import applier.  A disabled entry, a CUDA/CPU process or an unsupported platform is
    therefore refused with :class:`PatchError` / :class:`NpuBootstrapError` before the
    applier (and its target imports) are touched.
    """
    _ensure_enabled(spec)
    require_npu_opt_in(spec.id)
    from nanotron.npu import platform

    platform.assert_supported()
    return _apply_patch_impl(spec)


def apply_all(
    specs: Iterable[PatchSpec],
    on_applied: Optional[Callable[[str], None]] = None,
    platform_triple=None,
) -> Tuple[str, ...]:
    """Apply every enabled spec **in the order given** (registry order == dependency order).

    The opt-in guard and the measured-platform gate run **once** for the whole non-empty
    batch, before any applier is imported, so a multi-patch install probes the platform
    only once.  An empty batch returns ``()`` without touching the platform gate.

    Args:
        specs: enabled registry entries to apply, in dependency order.
        on_applied: optional callback invoked with ``spec.id`` immediately after each
            spec has been applied successfully.  This lets the caller record progress
            patch by patch, so a failure halfway through the batch does not lose the
            bookkeeping for the patches that are already in effect (a retry in the same
            process then skips them instead of wrapping them twice).
        platform_triple: already-measured ``(device, cann, torch_npu)`` triple; passed
            straight to :func:`nanotron.npu.platform.assert_supported` so shims and
            patches reuse the platform measurement from bootstrap instead of probing
            again.  ``None`` keeps the previous behaviour (probe this host).
    """
    batch = list(specs)
    if not batch:
        return ()
    for spec in batch:
        _ensure_enabled(spec)
    require_npu_opt_in(batch[0].id)
    from nanotron.npu import platform

    platform.assert_supported(platform_triple)
    applied: List[str] = []
    for spec in batch:
        applied.append(_apply_patch_impl(spec))
        if on_applied is not None:
            on_applied(spec.id)
    return tuple(applied)
