"""``sys.modules`` shadow shims (plan §1.3, W10).

D1 hard limit ① allows shadow shims **only** in a process that explicitly opted in with
``NANOTRON_DEVICE=npu``, and forbids ``sitecustomize`` / ``sys.meta_path`` /
``builtins.__import__`` hooks.  This package therefore:

* refuses to do anything unless ``NANOTRON_DEVICE==npu`` (:func:`_require_npu_opt_in`);
* writes the shadow modules into ``sys.modules`` **explicitly** -- no import hook is
  installed, so an import that was not explicitly shimmed still fails exactly as it does
  on a CUDA/CPU process;
* never overrides a real package by default: when a whole module family is blocked
  because its real top-level package is importable (plan §1.3), :func:`install_all`
  fails fast with :class:`ShimError` for ``flash_attn`` / ``grouped_gemm`` unless the
  operator explicitly sets ``NANOTRON_NPU_FORCE_SHIM=1`` (then it logs a WARNING and
  force-installs the shadow shim).  The ``triton`` family is the documented exception:
  the real ``triton`` package provided by ``triton_ascend`` is the normal NPU
  environment, so it keeps the legacy behaviour (WARNING + skip the whole family);
* registers every entry in :mod:`nanotron.npu.registry` (D1 ②) and self-checks right
  after installation, failing fast when an invariant breaks (plan §7 risk 3).

Module families (3) / ``sys.modules`` keys (16)::

    flash_attn, flash_attn.bert_padding, flash_attn.layers, flash_attn.layers.rotary,
    flash_attn.flash_attn_interface, flash_attn.modules, flash_attn.modules.mha,
    flash_attn.ops, flash_attn.ops.triton, flash_attn.ops.triton.layer_norm,
    grouped_gemm, grouped_gemm.ops,
    triton, triton.language, triton.language.extra, triton.language.extra.libdevice
"""

from __future__ import annotations

import importlib
import importlib.util
import logging as _stdlib_logging
import os
import sys
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

from nanotron.npu import registry
from nanotron.npu.opt_in import is_npu_opt_in
from nanotron.npu.registry import ShimSpec
from nanotron.npu.shims import _module
from nanotron.npu.shims._module import ShimError

__all__ = [
    "BACKEND_ENV_VAR",
    "FORCE_SHIM_ENV_VAR",
    "FAMILY_BUILDERS",
    "ShimError",
    "ShimInstallResult",
    "ShimSelfcheckReport",
    "install_all",
    "selfcheck",
]

BACKEND_ENV_VAR = "NANOTRON_DEVICE"
_NPU = "npu"

#: Escape hatch for a blocked shim family: force-install the shadow shim over the real
#: package (1/true/yes/on).  Default is fail-fast (:class:`ShimError`).
FORCE_SHIM_ENV_VAR = "NANOTRON_NPU_FORCE_SHIM"

_LOGGER = _stdlib_logging.getLogger("nanotron.npu.shims")

#: ``sys.modules`` family root -> builder module implementing it.
FAMILY_BUILDERS = ("flash_attn", "grouped_gemm", "triton")


@dataclass(frozen=True)
class ShimInstallResult:
    """What :func:`install_all` did (audit trail for :mod:`nanotron.npu.bootstrap`)."""

    installed_keys: Tuple[str, ...] = ()
    installed_ids: Tuple[str, ...] = ()
    skipped: Dict[str, str] = field(default_factory=dict)
    family_status: Dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ShimSelfcheckReport:
    """Result of :func:`selfcheck` -- ``ok`` is true when every invariant holds."""

    ok: bool
    checks: Tuple[Tuple[str, bool, str], ...] = ()
    errors: Tuple[str, ...] = ()


def _require_npu_opt_in() -> None:
    """D1 ①: the shim layer only ever mutates ``sys.modules`` in an opted-in NPU process."""
    if not is_npu_opt_in():
        value = os.environ.get(BACKEND_ENV_VAR)
        raise ShimError(
            f"nanotron NPU shims may only be installed when {BACKEND_ENV_VAR}=={_NPU!r} (D1 ①); "
            f"got {value!r}. No module was added to sys.modules."
        )


def _force_shim() -> bool:
    value = os.environ.get(FORCE_SHIM_ENV_VAR, "")
    return value.strip().lower() in ("1", "true", "yes", "on")


def _family_of(key: str) -> str:
    return key.partition(".")[0]


def install_all(
    specs: Iterable[ShimSpec], platform_triple: Optional[Tuple[str, str, str]] = None
) -> ShimInstallResult:
    """Install every registered + enabled shadow module; returns what happened.

    Guards run in a fixed order: opt-in check -> measured-platform gate -> per-family
    install.  ``platform_triple`` is the triple already measured by bootstrap; when given
    it is handed to :func:`nanotron.npu.platform.assert_supported` so the platform is not
    probed again (``None`` keeps the probe-this-host behaviour).

    A blocked family whose real top-level package is importable is handled as:

    * ``triton`` -- WARNING + skip the whole family (legacy behaviour; ``triton_ascend``
      provides the real ``triton`` package in the normal NPU environment);
    * ``flash_attn`` / ``grouped_gemm`` -- **refused** by default (:class:`ShimError`, no
      ``sys.modules`` writes, no skipped marks);
    * with ``NANOTRON_NPU_FORCE_SHIM=1`` set, **every** blocked family logs a WARNING and
      force-installs the shadow shim (the builder still refuses to overwrite an already
      loaded non-shadow module).

    A failure midway through the families rolls ``sys.modules`` back: every key that was
    written by this call (a shadow module differing from the pre-call value) is removed,
    and any pre-existing entry is restored, before the original exception is re-raised.
    """
    _require_npu_opt_in()
    from nanotron.npu import platform

    platform.assert_supported(platform_triple)

    spec_list = list(specs)
    by_family: Dict[str, List[ShimSpec]] = {}
    for spec in spec_list:
        by_family.setdefault(_family_of(spec.sys_modules_key), []).append(spec)

    # Snapshot every key before the first write so a mid-install failure can roll back the
    # shadow modules written by earlier families.
    prior = {spec.sys_modules_key: sys.modules.get(spec.sys_modules_key) for spec in spec_list}

    installed_keys: List[str] = []
    installed_ids: List[str] = []
    skipped: Dict[str, str] = {}
    family_status: Dict[str, str] = {}

    try:
        for root, family_specs in by_family.items():
            if root not in FAMILY_BUILDERS:
                raise ShimError(f"no shim builder registered for module family {root!r} (known: {FAMILY_BUILDERS})")
            keys = tuple(spec.sys_modules_key for spec in family_specs)
            reason = _module.family_blocked(root, keys)
            if reason is not None:
                skipped_ids = [spec.id for spec in family_specs]
                force = _force_shim()
                if root == "triton" and not force:
                    _LOGGER.warning(
                        "NPU shim family %r skipped: %s; skipped registry ids: %s. "
                        "The real triton package (normally provided by triton_ascend) is importable; "
                        "if the real package is a CUDA-only build it may be incompatible with NPU "
                        "(remove/block it to use the NPU stub).",
                        root,
                        reason,
                        skipped_ids,
                    )
                    family_status[root] = f"skipped: {reason}"
                    for spec in family_specs:
                        skipped[spec.id] = f"family {root!r} not installed: {reason}"
                    continue
                if not force:
                    raise ShimError(
                        f"NPU shim family {root!r} is blocked: {reason}; skipped registry ids: "
                        f"{skipped_ids}. If the real package is a CUDA-only build it may be "
                        "incompatible with NPU. Fix: remove/block the real package so the NPU "
                        f"stub can be used, or set {FORCE_SHIM_ENV_VAR}=1 to force-install the "
                        "shadow shim at your own risk. No module was added to sys.modules."
                    )
                _LOGGER.warning(
                    "NPU shim family %r is blocked (%s) but %s is set: force-installing the shadow "
                    "shim over the real package for registry ids %s; this is unverified and at your "
                    "own risk.",
                    root,
                    reason,
                    FORCE_SHIM_ENV_VAR,
                    skipped_ids,
                )

            builder = importlib.import_module(f"nanotron.npu.shims.{root}")
            built = tuple(builder.install({spec.sys_modules_key: spec for spec in family_specs}))
            family_status[root] = f"installed {len(built)} sys.modules entries"
            installed_keys.extend(built)
            installed_ids.extend(spec.id for spec in family_specs if spec.sys_modules_key in built)
    except BaseException:
        for key, previous in prior.items():
            current = sys.modules.get(key)
            if current is not previous and _module.is_shadow_module(current):
                sys.modules.pop(key, None)
            if previous is not None and sys.modules.get(key) is not previous:
                sys.modules[key] = previous
        raise

    return ShimInstallResult(
        installed_keys=tuple(installed_keys),
        installed_ids=tuple(installed_ids),
        skipped=skipped,
        family_status=family_status,
    )


def selfcheck(specs: Iterable[ShimSpec]) -> ShimSelfcheckReport:
    """Verify the shim invariants of *this* process (never installs anything).

    Checks:
      * ``entries-accounted``       -- every registered shim is either applied or explicitly skipped
      * ``shadow-modules-present``  -- every applied key holds a shadow module owned by its registry id
      * ``declared-symbols-exposed``-- every applied shadow module exposes the symbols the registry declares
      * ``child-links``             -- every registered child key is reachable as an attribute of its parent
      * ``providers-importable``    -- every registry ``provider`` is an importable module
      * ``no-real-package-overridden`` -- a skipped family left no shadow module behind
      * ``flash-attn-constraints``  -- ``__version__ >= 2.1.0`` + ``window_size`` parameter + not-restored symbols
      * ``grouped-gemm-shape``      -- ``import grouped_gemm.ops as ops`` resolves (``nn/moe.py:19``)
      * ``triton-stub-decorators``  -- ``@jit`` / ``@heuristics`` / ``tl.constexpr`` annotation evaluation
    """
    specs = list(specs)
    checks: List[Tuple[str, bool, str]] = []

    def record(name: str, ok: bool, detail: str) -> None:
        checks.append((name, bool(ok), detail))

    applied = set(registry.applied_ids())
    skipped = registry.skipped_reasons()

    unaccounted = [spec.id for spec in specs if spec.id not in applied and spec.id not in skipped]
    record(
        "entries-accounted",
        not unaccounted,
        f"neither applied nor skipped: {unaccounted}"
        if unaccounted
        else f"applied={len(applied)} skipped={len(skipped)}",
    )

    missing_modules: List[str] = []
    missing_symbols: List[str] = []
    broken_links: List[str] = []
    bad_providers: List[str] = []
    for spec in specs:
        try:
            importlib.util.find_spec(spec.provider)
            provider_ok = True
        except (ImportError, ValueError, ModuleNotFoundError):
            provider_ok = False
        if not provider_ok:
            bad_providers.append(f"{spec.id}->{spec.provider}")
        if spec.id not in applied:
            continue
        module = sys.modules.get(spec.sys_modules_key)
        if module is None or _module.shim_id_of(module) != spec.id:
            missing_modules.append(f"{spec.id}->{spec.sys_modules_key}")
            continue
        module_dict = getattr(module, "__dict__", {})
        for symbol in spec.symbols:
            if symbol not in module_dict:
                missing_symbols.append(f"{spec.sys_modules_key}.{symbol}")
        parent_name, _, child_name = spec.sys_modules_key.rpartition(".")
        if parent_name:
            parent = sys.modules.get(parent_name)
            if parent is None or getattr(parent, "__dict__", {}).get(child_name) is not module:
                broken_links.append(f"{parent_name}.{child_name}")

    record(
        "shadow-modules-present",
        not missing_modules,
        f"missing/mis-owned: {missing_modules}" if missing_modules else "all applied keys hold their shadow module",
    )
    record(
        "declared-symbols-exposed",
        not missing_symbols,
        f"missing: {missing_symbols}" if missing_symbols else "all declared symbols exposed",
    )
    record(
        "child-links",
        not broken_links,
        f"broken: {broken_links}" if broken_links else "all children linked on their parent",
    )
    record(
        "providers-importable",
        not bad_providers,
        f"not importable: {bad_providers}" if bad_providers else "all providers importable",
    )

    leaked: List[str] = []
    for spec in specs:
        if spec.id in skipped and _module.is_shadow_module(sys.modules.get(spec.sys_modules_key)):
            leaked.append(f"{spec.id}->{spec.sys_modules_key}")
    record(
        "no-real-package-overridden",
        not leaked,
        f"shadow modules left behind by a skipped family: {leaked}" if leaked else "none",
    )

    for family, check_name in (
        ("flash_attn", "flash-attn-constraints"),
        ("grouped_gemm", "grouped-gemm-shape"),
    ):
        builder = importlib.import_module(f"nanotron.npu.shims.{family}")
        installed = _module.is_shadow_module(sys.modules.get(family))
        if not installed:
            record(check_name, True, f"skipped (real {family} package present) -- stub not in effect")
            continue
        try:
            builder.stub_selftest()
        except Exception as exc:  # noqa: BLE001 - reported, never swallowed
            record(check_name, False, f"{type(exc).__name__}: {exc}")
        else:
            record(check_name, True, "ok")

    triton_builder = importlib.import_module("nanotron.npu.shims.triton")
    try:
        triton_builder.stub_selftest()
    except Exception as exc:  # noqa: BLE001 - reported, never swallowed
        record("triton-stub-decorators", False, f"{type(exc).__name__}: {exc}")
    else:
        record("triton-stub-decorators", True, "ok")

    errors = tuple(f"{name}: {detail}" for name, passed, detail in checks if not passed)
    return ShimSelfcheckReport(ok=not errors, checks=tuple(checks), errors=errors)
