"""NPU bootstrap: the single, guarded activation entry point (W01 / v4.1 V4-03 + V4-10).

Activation is **explicit only** (v4.1 V4-03).  ``import nanotron`` never activates
anything -- the package ``__init__`` is byte-identical to base, so a process that does not
walk one of the five sanctioned activation points keeps the exact base behaviour (a
missing ``flash_attn`` stays a ``ModuleNotFoundError``; nothing is downgraded silently):

1. ``run_train.py`` top-level hook            -- calls ``nanotron.npu.entry.activate_for_training()``
2. ``run_generate.py`` top-level hook         -- calls ``nanotron.npu.generate_entry.activate_for_generation()``
3. ``python -m nanotron.npu.entry`` / ``-m nanotron.npu.generate_entry``
                                              -- training / generation entry points (v4.1 V4-02)
4. ``tests_npu/conftest.py``                  -- lazily, only for ``-m npu`` / ``require_npu``
5. the out-of-repo driver ``run_bundle.py`` -- ``--require-npu`` / ad-hoc
   ``python -c "from nanotron.npu import bootstrap; bootstrap.install(); ..."``

Order of operations (v4.1 V4-10 -- **the** single step table)::

    install()
      1. env guard    -- explicit value check; the auto branch is a pure no-op
      2. E01          -- os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "1")
                         (single landing point = this module)
      3. determinism  -- configure_npu_determinism() (before any NPU tensor exists)
      3.5 platform    -- nanotron.npu.platform.assert_supported(): exact verified triple
                         passes silently; same device with CANN / torch_npu versions >=
                         the verified ones passes with a WARNING; incompatible / other
                         chip / older / unparsable triples abort **before** the first
                         shim / patch (no shim and no patch is installed; escape hatch
                         NANOTRON_NPU_ALLOW_UNKNOWN_CHIP=1)
      4. shims        -- install registered shadow modules + shims.selfcheck() right away
      5. patches      -- eager import of the target modules + apply (P68 is
                         generation-only: skipped unless
                         NANOTRON_NPU_GEN_MAX_MICRO_BATCH_SIZE is set)
      6. selfcheck()  -- fail fast when an invariant breaks

Guard semantics
---------------
============================  ================================================
``NANOTRON_DEVICE``           behaviour of :func:`install`
============================  ================================================
``npu``                       full activation (steps 2-6)
unset / empty (auto)          **pure no-op** -- no :mod:`nanotron.npu.device` import,
                              no hardware probe, no raise; ``mode="auto"``,
                              ``active_backend=None``
``cuda`` / anything else      pure no-op -- nothing is imported, nothing is patched
============================  ================================================

An invalid value is *not* rejected here: :mod:`nanotron.npu.device` raises
``InvalidBackendError`` when it is imported, so a process that never opts in keeps the
exact upstream behaviour for that case.

:class:`NpuExplicitOptInRequired` is raised **only** by :func:`require_explicit_opt_in`,
i.e. by the NPU entry point (:mod:`nanotron.npu.entry`) or by an explicit
``install(strict=True)``.  A plain ``install()`` never raises it.

Two-card support guard (``require_single_card``)
------------------------------------------------
This release **verifies** single-card and two-card runs on **one machine**.  The function
name :func:`require_single_card` is kept for import compatibility; its semantics are
"refuse a multi-node launch; allow a single-machine world size <=
:data:`MAX_SUPPORTED_WORLD_SIZE` (2) silently and a larger single-machine world size with
a WARNING".  A **multi-node** launch (``WORLD_SIZE > 1`` with ``LOCAL_WORLD_SIZE``
undeclared or ``LOCAL_WORLD_SIZE < WORLD_SIZE``) is refused by raising
:class:`NpuMultiCardUnsupported` -- it is declared **not supported**, not merely
unverified.  A declared single-machine world size > 2 is **UNTESTED** in this release:
it is **not** refused -- :func:`require_single_card` logs a WARNING (only single-card and
two-card were verified; continue at your own risk) and returns the size, whether or not
``NANOTRON_NPU_ALLOW_MULTI_CARD=1`` is set.  Like the opt-in guard it is called by the NPU
entry point **before** :func:`install`, so a refused multi-node launch installs nothing
and starts nothing; ``NANOTRON_NPU_ALLOW_MULTI_CARD=1`` is the explicit, at-your-own-risk
override for multi-node (allows it with a warning).  Single-card (world size == 1,
including a plain ``python -m nanotron.npu.entry``) and two-card (world size == 2:
dp=2 / tp=2 / pp=2, or MoE DP=2 with EP=1) single-machine launches are supported and
unaffected by the guard.  ``ep=2`` passes the guard but EP>1 is not implemented upstream
(Qwen2MoELayer has no expert-parallel communication), so it fails at runtime.

D1 ① forbids ``sitecustomize``, ``sys.meta_path`` finders and ``builtins.__import__``
hooks.  This module therefore never installs an import hook: shims are written into
``sys.modules`` by the shim installer and patches are applied to eagerly imported
modules, both only inside an explicitly opted-in NPU process.

This module is **torch-free at import time**; ``torch`` / ``torch_npu`` are only pulled
in by step 3 of an explicitly opted-in NPU activation, i.e. never on a CUDA/CPU process.
"""

from __future__ import annotations

import builtins
import importlib
import logging as _stdlib_logging
import os
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from nanotron.npu import fingerprint, registry
from nanotron.npu.opt_in import normalized_backend

__all__ = [
    "BACKEND_ENV_VAR",
    "SHIM_MARKER",
    "E01_ENV_VAR",
    "E01_DEFAULT_VALUE",
    "MULTI_CARD_OVERRIDE_ENV_VAR",
    "MAX_SUPPORTED_WORLD_SIZE",
    "NpuBootstrapError",
    "NpuExplicitOptInRequired",
    "NpuMultiCardUnsupported",
    "InstallReport",
    "SelfcheckReport",
    "install",
    "require_explicit_opt_in",
    "require_single_card",
    "world_size",
    "selfcheck",
    "is_installed",
    "get_install_report",
]


BACKEND_ENV_VAR = "NANOTRON_DEVICE"
_NPU = "npu"

#: Explicit override for the multi-node guard (:func:`require_single_card`).
MULTI_CARD_OVERRIDE_ENV_VAR = "NANOTRON_NPU_ALLOW_MULTI_CARD"

#: Maximum distributed world size **verified** by this release:
#: ``1`` = single-card and ``2`` = two-card (dp=2 / tp=2 / pp=2, or MoE DP=2 with EP=1)
#: are supported; any declared single-machine world size > 2 is **UNTESTED** --
#: :func:`require_single_card` logs a WARNING and continues (it does not refuse it).
MAX_SUPPORTED_WORLD_SIZE = 2

#: E01 (v4.1 V4-10 step 2): the single landing point for this environment variable is
#: :func:`_install_npu` -- no other module in ``nanotron.npu`` sets it.
E01_ENV_VAR = "CUDA_DEVICE_MAX_CONNECTIONS"
E01_DEFAULT_VALUE = "1"

#: Attribute every shadow module must carry (its registry shim id), so that
#: :func:`selfcheck` can prove no unregistered shadow module is present.
SHIM_MARKER = "__nanotron_npu_shim__"

_LOGGER = _stdlib_logging.getLogger("nanotron.npu.bootstrap")


def _opt_in_message(env_value: Optional[str]) -> str:
    """Actionable fail-fast text for a process that did not opt in explicitly."""
    got = "unset" if env_value is None else f"{env_value!r}"
    return (
        f"nanotron's Ascend NPU support (sys.modules shadow shims + monkeypatches) is only activated on an "
        f"explicit opt-in (D1 ① / D3): {BACKEND_ENV_VAR} must be exactly {_NPU!r}, got {got}.\n"
        "Activation is never implicit (v4.1 V4-03): only the run_train.py / run_generate.py top-level hooks, "
        "'python -m nanotron.npu.entry' / '-m nanotron.npu.generate_entry', tests_npu/conftest.py "
        "('-m npu' / require_npu), the out-of-repo driver (--require-npu) and an ad-hoc "
        "'from nanotron.npu import bootstrap; bootstrap.install()' activate it.\n"
        f"Fix: {BACKEND_ENV_VAR}=npu python -m nanotron.npu.entry --config-file <yaml> "
        f"(torchrun: {BACKEND_ENV_VAR}=npu torchrun ... -m nanotron.npu.entry ...), "
        f"or export {BACKEND_ENV_VAR}=cuda to keep the plain CUDA/CPU code path.\n"
        "No shim and no patch has been installed in this process."
    )


class NpuBootstrapError(RuntimeError):
    """Bootstrap could not complete (registry invariant broken, applier missing, ...)."""


class NpuExplicitOptInRequired(NpuBootstrapError):
    """``NANOTRON_DEVICE=npu`` was not set explicitly (v4.1 V4-03).

    Raised **only** by :func:`require_explicit_opt_in` -- i.e. by the NPU entry point
    (:mod:`nanotron.npu.entry`) or by an explicit ``install(strict=True)`` call.  A plain
    :func:`install` never raises it: the auto branch is a pure no-op.
    """


class NpuMultiCardUnsupported(NpuBootstrapError):
    """An unsupported **multi-node** NPU launch was requested.

    This release verifies single-machine single-card and two-card (dp=2 / tp=2 / pp=2, or
    MoE DP=2 with EP=1) runs.  A multi-node / unknown layout launch (``WORLD_SIZE > 1`` with
    ``LOCAL_WORLD_SIZE`` undeclared or ``LOCAL_WORLD_SIZE < WORLD_SIZE``) is declared
    **not supported** (not merely unverified).  Raised **only** by
    :func:`require_single_card` (kept name), i.e. by the NPU entry point before anything
    is installed.  A single-machine world size > 2 is **untested**, not refused: the guard
    logs a WARNING and lets the launch continue.
    """


@dataclass
class InstallReport:
    """What :func:`install` did in this process (audit trail).

    ``active_backend`` / ``npu_hardware_available`` stay ``None`` for the no-op modes
    (``auto`` / ``explicit-other``): nothing was imported and nothing was probed.
    """

    installed: bool
    mode: str
    env_value: Optional[str]
    active_backend: Optional[str] = None
    npu_hardware_available: Optional[bool] = None
    determinism: Optional[Dict[str, Any]] = None
    #: measured ``(device_name, cann_version, torch_npu_version)`` -- ``None`` for the no-op
    #: modes (nothing is probed) and for a run that failed before step 3.5.
    platform: Optional[Tuple[str, str, str]] = None
    shims_installed: Tuple[str, ...] = ()
    patches_applied: Tuple[str, ...] = ()
    selfcheck: Optional["SelfcheckReport"] = None


@dataclass
class SelfcheckReport:
    """Result of :func:`selfcheck` -- ``ok`` is true when every invariant holds."""

    ok: bool
    mode: str
    env_value: Optional[str]
    installed: bool
    registry_entries: int
    enabled_entries: int
    applied_entries: Tuple[str, ...]
    checks: Tuple[Tuple[str, bool, str], ...] = ()
    errors: Tuple[str, ...] = ()


_INSTALL_REPORT: Optional[InstallReport] = None
_INSTALLED: bool = False


def _normalized_env() -> str:
    return normalized_backend()


def _mode_of(normalized: str) -> str:
    if normalized == _NPU:
        return "explicit-npu"
    if normalized == "":
        return "auto"
    return "explicit-other"


def is_installed() -> bool:
    """True when the NPU bootstrap actually ran to completion in this process."""
    return _INSTALLED


def get_install_report() -> Optional[InstallReport]:
    """Report of the :func:`install` call that ran in this process (``None`` if never ran)."""
    return _INSTALL_REPORT


def require_explicit_opt_in() -> str:
    """Raise :class:`NpuExplicitOptInRequired` unless ``NANOTRON_DEVICE == "npu"``.

    v4.1 V4-03: this is the **only** place (together with ``install(strict=True)``, which
    calls it) that raises the opt-in error.  It imports nothing, probes nothing and
    installs nothing -- the NPU entry point calls it as its very first action so a
    mis-configured launch fails before a single shim / patch exists.

    Returns the normalised env value (``"npu"``).
    """
    normalized = _normalized_env()
    if normalized != _NPU:
        raise NpuExplicitOptInRequired(_opt_in_message(os.environ.get(BACKEND_ENV_VAR)))
    return normalized


def _declared_world_size(name: str) -> Optional[int]:
    """``name``'s value as a **positive** int, or ``None`` when unset / not a positive int.

    A missing or unparsable ``WORLD_SIZE`` is treated as single-card; a missing
    ``LOCAL_WORLD_SIZE`` with ``WORLD_SIZE > 1`` is treated as an unknown (likely multi-node)
    layout and refused by :func:`require_single_card`.  A garbage ``WORLD_SIZE`` keeps
    failing loudly where it always did (upstream ``nanotron.parallel.context`` does
    ``int(os.environ["WORLD_SIZE"])``).
    """
    raw = os.environ.get(name)
    if raw is None:
        return None
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def world_size() -> int:
    """The distributed world size this process declares (``1`` when nothing is declared).

    Reads ``WORLD_SIZE`` / ``LOCAL_WORLD_SIZE`` -- the same two variables upstream reads
    (``src/nanotron/parallel/context.py`` and ``src/nanotron/distributed.py``) and that
    ``torchrun`` injects into every rank -- and returns the **larger** of the declared
    values.  Unset / non-positive / unparsable values are ignored, so a plain
    ``python -m nanotron.npu.entry`` (no torchrun) is single-card by definition.
    """
    declared = [
        value
        for value in (_declared_world_size("WORLD_SIZE"), _declared_world_size("LOCAL_WORLD_SIZE"))
        if value is not None
    ]
    return max(declared) if declared else 1


def _allow_multi_card() -> bool:
    value = os.environ.get(MULTI_CARD_OVERRIDE_ENV_VAR, "")
    return value.strip().lower() in ("1", "true", "yes", "on")


def _multi_card_warning_message(size: int, override: bool) -> str:
    """Warning text for a single-machine launch beyond the verified two-card limit."""
    override_note = (
        f"{MULTI_CARD_OVERRIDE_ENV_VAR}=1 is set" if override else f"{MULTI_CARD_OVERRIDE_ENV_VAR} is not set"
    )
    return (
        f"nanotron's Ascend NPU support was only verified on single-card (world size 1) and "
        f"two-card (dp=2 / tp=2 / pp=2, or MoE DP=2 with EP=1) single-machine launches, but this launch declares "
        f"a distributed world size of {size} (WORLD_SIZE / LOCAL_WORLD_SIZE).\n"
        f"world size {size} > {MAX_SUPPORTED_WORLD_SIZE} is UNTESTED in this release: the run "
        f"continues at your own risk ({override_note}; no error is raised).\n"
        f"Fix: launch a single-card or two-card run (world size <= {MAX_SUPPORTED_WORLD_SIZE}: "
        "e.g. dp = tp = pp = cp = ep = 1, or dp=2 / tp=2 / pp=2, or MoE DP=2 with EP=1), e.g. "
        f"{BACKEND_ENV_VAR}=npu python -m nanotron.npu.entry --config-file <yaml> "
        "(or torchrun --nproc_per_node=1|2 -m nanotron.npu.entry ...)."
    )


def _multi_node_message(size: int, local_size: Optional[int]) -> str:
    """Actionable fail-fast text for a multi-node or unknown-layout launch."""
    if local_size is None:
        layout = f"WORLD_SIZE={size} and LOCAL_WORLD_SIZE is unset"
        detail = "multi-node or unknown layout: LOCAL_WORLD_SIZE < WORLD_SIZE or LOCAL_WORLD_SIZE was not declared"
    else:
        layout = f"WORLD_SIZE={size} and LOCAL_WORLD_SIZE={local_size}"
        detail = "LOCAL_WORLD_SIZE < WORLD_SIZE"
    return (
        "nanotron's Ascend NPU support does NOT support multi-node launches: this launch declares "
        f"{layout} ({detail}).\n"
        "multi-node is NOT supported in this release: only single-machine runs are supported "
        "(single-card or two-card: dp=2 / tp=2 / pp=2, or MoE DP=2 with EP=1, on ONE node).\n"
        "No shim and no patch was installed and no training was started.\n"
        "Fix: launch on a single machine (world size <= 2 with LOCAL_WORLD_SIZE == WORLD_SIZE), e.g. "
        f"{BACKEND_ENV_VAR}=npu python -m nanotron.npu.entry --config-file <yaml> "
        "(or torchrun --nproc_per_node=1|2 -m nanotron.npu.entry ...).\n"
        f"Override (unverified, at your own risk): {MULTI_CARD_OVERRIDE_ENV_VAR}=1."
    )


def require_single_card() -> int:
    """Check this launch against the verified layout (single-machine, <= 2 cards).

    The NPU entry point calls this **before** :func:`install`.

    * **Multi-node / unknown layout** (``WORLD_SIZE > 1`` with ``LOCAL_WORLD_SIZE``
      undeclared or ``LOCAL_WORLD_SIZE < WORLD_SIZE``) is **not supported**: it raises
      :class:`NpuMultiCardUnsupported` with no shim, no patch and no training step, unless
      ``NANOTRON_NPU_ALLOW_MULTI_CARD=1`` is set (override logs a WARNING and continues).
    * A single-machine world size > :data:`MAX_SUPPORTED_WORLD_SIZE` (2) is **UNTESTED** in
      this release: it is **not** refused -- a WARNING is logged (only single-card and
      two-card were verified; continue at your own risk) and the launch continues, whether
      or not ``NANOTRON_NPU_ALLOW_MULTI_CARD`` is set.
    * Single-card (``world_size() == 1``) and two-card (``world_size() == 2``: dp=2 /
      tp=2 / pp=2, or MoE DP=2 with EP=1) single-machine launches are supported and
      completely unaffected -- the function returns and changes nothing.  ``ep=2`` passes
      the guard but EP>1 is not implemented upstream, so it fails at runtime.

    The function keeps its historical name ``require_single_card`` for import
    compatibility.

    Returns:
        The declared world size (``1`` for a plain single-process launch, ``2`` for a
        two-card launch, or the declared > 2 value after logging a WARNING).

    Raises:
        NpuMultiCardUnsupported: the launch is multi-node and
            ``NANOTRON_NPU_ALLOW_MULTI_CARD=1`` was not set.
    """
    size = world_size()
    declared_world = _declared_world_size("WORLD_SIZE")
    declared_local = _declared_world_size("LOCAL_WORLD_SIZE")
    is_multi_node = (
        declared_world is not None
        and declared_world > 1
        and (declared_local is None or declared_local < declared_world)
    )
    if is_multi_node:
        local_text = "unset" if declared_local is None else str(declared_local)
        if _allow_multi_card():
            _LOGGER.warning(
                "nanotron.npu: running a MULTI-NODE launch (WORLD_SIZE=%d, LOCAL_WORLD_SIZE=%s) that "
                "this release does not support or verify (only single-machine single-card or two-card "
                "runs are supported); %s=1 was set explicitly, so the run continues at the "
                "operator's own risk.",
                declared_world,
                local_text,
                MULTI_CARD_OVERRIDE_ENV_VAR,
            )
            return size
        raise NpuMultiCardUnsupported(_multi_node_message(declared_world, declared_local))
    if size <= MAX_SUPPORTED_WORLD_SIZE:
        return size
    _LOGGER.warning("%s", _multi_card_warning_message(size, _allow_multi_card()))
    return size


def install(strict: bool = False) -> InstallReport:
    """Activate NPU support when -- and only when -- ``NANOTRON_DEVICE=npu``.

    v4.1 V4-10 step table (the only one):

    1. env guard -- explicit value check; the **auto branch is a pure no-op**
       (no :mod:`nanotron.npu.device` import, no hardware probe, no raise);
    2. E01 -- ``os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "1")``
       (single landing point = this module);
    3. determinism -- ``configure_npu_determinism()`` before any NPU tensor exists;
    3.5 platform -- :func:`nanotron.npu.platform.assert_supported`: exact verified
       ``(device, CANN, torch_npu)`` triple passes silently; same device with CANN /
       ``torch_npu`` versions >= the verified ones passes with a WARNING; incompatible /
       other chip / older / unparsable triples abort **before** the first shim / patch
       (escape hatch: ``NANOTRON_NPU_ALLOW_UNKNOWN_CHIP=1``);
    4. shims -- install the registered + enabled shadow modules, then
       ``nanotron.npu.shims.selfcheck()`` immediately;
    5. patches -- eager import of the target modules + apply (P68 is generation-only:
       skipped unless ``NANOTRON_NPU_GEN_MAX_MICRO_BATCH_SIZE`` is set);
    6. ``selfcheck()`` -- fail fast when an invariant breaks.

    Args:
        strict: when ``True``, a non-``npu`` env value raises
            :class:`NpuExplicitOptInRequired` instead of returning a no-op report.  The
            check runs before the cached-report early return, so a cached activation
            never hides a process whose current environment is no longer opted in.  Only
            the NPU entry point / an explicit strict call uses it; the default keeps
            ``install()`` a side-effect-free no-op outside an opted-in process.

    Idempotent: once an activation actually happened the cached report is returned
    (after the ``strict`` env re-check, when requested).  A no-op report is recorded for
    auditing but never short-circuits a later, legitimate ``install()`` call (e.g. after
    ``NANOTRON_DEVICE`` was set afterwards).
    """
    global _INSTALL_REPORT, _INSTALLED

    if strict:
        require_explicit_opt_in()

    if _INSTALLED and _INSTALL_REPORT is not None:
        return _INSTALL_REPORT

    env_value = os.environ.get(BACKEND_ENV_VAR)
    normalized = _normalized_env()

    if normalized == _NPU:
        return _install_npu(env_value=env_value)

    # v4.1 V4-03: auto / explicit-other are **pure no-ops** -- nothing is imported
    # (so this stays torch-free), nothing is probed, nothing is raised.
    _INSTALL_REPORT = InstallReport(
        installed=False,
        mode=_mode_of(normalized),
        env_value=env_value,
        active_backend=None,
        npu_hardware_available=None,
    )
    return _INSTALL_REPORT


def _install_npu(env_value: Optional[str]) -> InstallReport:
    global _INSTALL_REPORT, _INSTALLED

    # step 2 (v4.1 V4-10): E01 -- single landing point for this variable.
    os.environ.setdefault(E01_ENV_VAR, E01_DEFAULT_VALUE)

    # step 3: determinism must be configured before any NPU tensor exists; this is also
    # the first step that pulls ``torch`` / ``torch_npu`` into the process.
    from nanotron.npu import determinism as _determinism
    from nanotron.npu import device as _device

    report = InstallReport(
        installed=False,
        mode="explicit-npu",
        env_value=env_value,
        active_backend=_device.get_active_backend(),
        npu_hardware_available=_device.npu_hardware_available(),
    )
    report.determinism = _determinism.configure_npu_determinism()
    # step 3.5: measured-platform gate -- **before** the first shim / patch.  Exact verified
    # triple passes silently; same device with CANN / torch_npu versions >= the verified
    # ones passes with a WARNING; incompatible / other chip / older / unparsable combinations
    # raise here (no shim and no patch is installed -- no half-applied patch set that was
    # never validated there).  ``NANOTRON_NPU_ALLOW_UNKNOWN_CHIP=1`` is the explicit escape
    # hatch; the probed triple is recorded on the report either way.
    from nanotron.npu import platform as _platform

    report.platform = _platform.assert_supported()
    # step 4: shadow shims, immediately followed by shims.selfcheck() (inside).  The
    # measured triple is forwarded so shims and patches reuse it instead of probing twice.
    report.shims_installed = _install_shims(report.platform)
    # step 5: eager import of the target modules + patch apply.
    report.patches_applied = _apply_patches(report.platform)
    report.installed = True
    _INSTALLED = True
    _INSTALL_REPORT = report

    # step 6: bootstrap selfcheck.
    check = selfcheck()
    report.selfcheck = check
    if not check.ok:
        _INSTALLED = False
        _INSTALL_REPORT = None
        raise NpuBootstrapError("NPU bootstrap selfcheck failed: " + "; ".join(check.errors))
    return report


def _resolve(module_name: str, attribute: str):
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise NpuBootstrapError(f"registry has enabled entries but {module_name} is not importable: {exc}") from exc
    try:
        return getattr(module, attribute)
    except AttributeError as exc:
        raise NpuBootstrapError(f"{module_name} does not provide {attribute}()") from exc


def _install_shims(platform_triple=None) -> Tuple[str, ...]:
    """Install the registered + enabled ``sys.modules`` shadow shims, then self-check.

    A family whose real package is importable is refused by the installer (``ShimError``)
    unless ``NANOTRON_NPU_FORCE_SHIM=1`` is set; when a family is skipped the result is
    recorded in the registry as skipped (never overridden).  ``nanotron.npu.shims.selfcheck``
    runs immediately afterwards and a failure fails the whole bootstrap fast (plan §7 risk 3).

    ``platform_triple`` is the triple already measured in step 3.5; it is forwarded to the
    installer's platform gate so the platform is not probed again.
    """
    specs = registry.enabled_shims()
    if not specs:
        return ()
    installer = _resolve("nanotron.npu.shims", "install_all")
    result = installer(specs, platform_triple=platform_triple)
    for spec_id, reason in result.skipped.items():
        registry.mark_skipped(spec_id, reason)
    applied = registry.mark_applied(*result.installed_ids)

    checker = _resolve("nanotron.npu.shims", "selfcheck")
    check = checker(specs)
    if not check.ok:
        raise NpuBootstrapError("NPU shim selfcheck failed: " + "; ".join(check.errors))
    return applied


#: Generation-only patch ids: only applied when their run-time channel is set, so a
#: training process never eager-imports the generation module (P68).
_GENERATION_ONLY_PATCH_IDS = frozenset({"P68"})

#: Run-time channel that tells the generation entry / P68 the requested micro-batch size.
_GENERATION_OVERRIDE_ENV_VAR = "NANOTRON_NPU_GEN_MAX_MICRO_BATCH_SIZE"


def _apply_patches(platform_triple=None) -> Tuple[str, ...]:
    """Apply the registered + enabled patches; returns only applied **patch** ids.

    ``registry.mark_applied`` is passed as ``on_applied`` so each patch is recorded the
    moment its applier succeeds: a failure halfway through the batch keeps the bookkeeping
    for the patches that are already in effect, and a retry in the same process skips them
    instead of wrapping stacked appliers (P47/P58, P48/P52, P36/P53) twice.

    ``platform_triple`` is the triple already measured in step 3.5; it is forwarded to the
    platform gate of :func:`nanotron.npu.patches.apply_all` so the platform is not probed
    again.

    The return value is filtered to the ids in ``specs`` (patch ids only -- shim ids that
    may also be present in ``registry.applied_ids()`` are excluded), for the first install,
    a retry and the P68-skipped branch alike.  An empty ``specs`` returns ``()``.
    """
    specs = registry.enabled_patches()
    if not specs:
        return ()
    patch_ids = {spec.id for spec in specs}
    # A retry of install() after a selfcheck failure resets ``_INSTALLED`` but the appliers
    # stay applied; skip ids already recorded as applied so stacked appliers (P47/P58,
    # P48/P52, P36/P53) are never wrapped twice.
    already_applied = set(registry.applied_ids())
    applicable = []
    for spec in specs:
        if spec.id in already_applied:
            continue
        if spec.id in _GENERATION_ONLY_PATCH_IDS and not os.environ.get(_GENERATION_OVERRIDE_ENV_VAR, "").strip():
            registry.mark_skipped(
                spec.id,
                f"generation-only: applied only when {_GENERATION_OVERRIDE_ENV_VAR} is set",
            )
            continue
        applicable.append(spec)
    if applicable:
        applier = _resolve("nanotron.npu.patches", "apply_all")
        applier(applicable, on_applied=registry.mark_applied, platform_triple=platform_triple)
    return tuple(pid for pid in registry.applied_ids() if pid in patch_ids)


def _nanotron_import_hooks() -> List[str]:
    """D1 ① guard: nanotron must not own any import hook in this process."""
    offenders: List[str] = []
    for finder in list(sys.meta_path):
        owner = getattr(finder, "__module__", None) or type(finder).__module__
        if str(owner).startswith("nanotron"):
            offenders.append(f"sys.meta_path:{owner}")
    importer = builtins.__import__
    if str(getattr(importer, "__module__", "")).startswith("nanotron"):
        offenders.append("builtins.__import__")
    for name in ("sitecustomize", "usercustomize"):
        module = sys.modules.get(name)
        if module is None:
            continue
        origin = getattr(module, "__dict__", {}).get("__file__") or ""
        if "nanotron" in str(origin):
            offenders.append(name)
    return offenders


def selfcheck() -> SelfcheckReport:
    """Verify the bootstrap invariants of *this* process (never installs anything).

    Checks:
      * ``registry-integrity``          -- :func:`nanotron.npu.registry.validate` is clean
      * ``applied-subset-of-enabled``   -- no disabled entry (G01 / G02) is in effect
      * ``enabled-entries-applied``     -- after a successful install every enabled entry is applied
      * ``shadow-modules-registered``   -- every shadow module in ``sys.modules`` is a registered + applied shim
      * ``no-import-hooks``             -- D1 ①: nanotron owns no import hook
      * ``guard-env-consistency``       -- installation only ever happened with ``NANOTRON_DEVICE=npu``
      * ``repl-fingerprint-match``      -- v4.1 V4-08 / W11b: every ``REPL`` entry's pinned
        ``upstream_fingerprint`` still matches the upstream source file / target function
        on disk.  An AST mismatch is **fail-fast** (C17'): a REPL copies the upstream body,
        so silent semantic drift is the one failure an applier cannot detect.  A blob-only
        drift (file changed, target AST still matches) logs a WARNING and counts as
        verified.  The comparison reads source files only -- it never imports the patched
        modules, so it is equally valid in a CUDA/CPU process.
    """
    global _INSTALLED

    env_value = os.environ.get(BACKEND_ENV_VAR)
    mode = _mode_of(_normalized_env())
    entries = registry.dump()
    by_id = {entry.id: entry for entry in entries}
    enabled_ids = [entry.id for entry in entries if entry.enabled]
    applied = registry.applied_ids()
    skipped = list(registry.skipped_ids())

    checks: List[Tuple[str, bool, str]] = []

    problems = registry.validate()
    checks.append(("registry-integrity", not problems, "; ".join(problems) or "ok"))

    stray = [entry_id for entry_id in applied if entry_id not in by_id or not by_id[entry_id].enabled]
    checks.append(
        (
            "applied-subset-of-enabled",
            not stray,
            f"stray applied ids: {stray}" if stray else f"applied={list(applied)}",
        )
    )

    missing = (
        [entry_id for entry_id in enabled_ids if entry_id not in applied and entry_id not in skipped]
        if _INSTALLED
        else []
    )
    checks.append(
        (
            "enabled-entries-applied",
            not missing,
            f"enabled but neither applied nor skipped: {missing}"
            if missing
            else f"enabled={enabled_ids} skipped={skipped}",
        )
    )

    unregistered: List[str] = []
    for key, module in list(sys.modules.items()):
        # ``module.__dict__`` instead of ``getattr``: some modules (e.g. ``torch._classes``)
        # implement a ``__getattr__`` that raises a non-AttributeError for unknown names.
        marker = getattr(module, "__dict__", {}).get(SHIM_MARKER)
        if marker is None:
            continue
        if not registry.is_applied(str(marker)):
            unregistered.append(f"{key}->{marker}")
    checks.append(
        (
            "shadow-modules-registered",
            not unregistered,
            f"unregistered shadow modules: {unregistered}" if unregistered else "none",
        )
    )

    hooks = _nanotron_import_hooks()
    checks.append(("no-import-hooks", not hooks, f"offenders: {hooks}" if hooks else "none"))

    guard_ok = (not _INSTALLED) or _normalized_env() == _NPU
    checks.append(
        (
            "guard-env-consistency",
            guard_ok,
            f"installed={_INSTALLED} env={env_value!r}",
        )
    )

    # v4.1 V4-08 / W11b (C7' / C17'): every REPL entry pins the upstream source it copied.
    # Reading files only -- no import of the patched module -- keeps this valid (and
    # side-effect free) on a CUDA/CPU process too.
    drifts: List[str] = []
    verified: List[str] = []
    for spec in registry.dump_patches():
        if spec.kind != "REPL":
            continue
        matched, detail = fingerprint.check_pinned(spec.upstream_fingerprint)
        if matched:
            if detail.startswith("WARNING"):
                # Blob-only drift (AST still matches): the patch is allowed but the warning
                # is surfaced, and the entry still counts as verified.
                _LOGGER.warning("nanotron.npu: %s", detail)
            verified.append(f"{spec.id}({detail})")
        else:
            drifts.append(f"{spec.id}: {detail}")
    checks.append(
        (
            "repl-fingerprint-match",
            not drifts,
            "REPL drift: " + "; ".join(drifts) if drifts else f"verified={verified}",
        )
    )

    errors = tuple(f"{name}: {detail}" for name, passed, detail in checks if not passed)
    return SelfcheckReport(
        ok=not errors,
        mode=mode,
        env_value=env_value,
        installed=_INSTALLED,
        registry_entries=len(entries),
        enabled_entries=len(enabled_ids),
        applied_entries=applied,
        checks=tuple(checks),
        errors=errors,
    )
