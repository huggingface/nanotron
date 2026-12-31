"""Measured-platform gate for the Ascend NPU bootstrap (W-platform).

Why this module exists
----------------------
Every shim and every monkeypatch in :mod:`nanotron.npu` was validated on **one** concrete
platform (device model + CANN + ``torch_npu``).  On a different chip / CANN / ``torch_npu``
combination the same code may fail in ways that are *not* covered by the registry audit:
a fused kernel may silently reject a call shape, a CANN API may return a different
layout, ... Activating the whole patch set on an unmeasured platform therefore turns a
*known-good* configuration into an *unverified* one without anybody noticing.

This module makes that explicit: :func:`probe` measures the triple
``(device_name, cann_version, torch_npu_version)`` and :func:`assert_supported` enforces
the gate policy:

* an exact triple listed in :data:`SUPPORTED_PLATFORMS` passes silently;
* the same device name with CANN / ``torch_npu`` versions in the **same major version**,
  both **stable releases** (not rc / alpha / beta / dev / pre), and numerically ``>=`` the
  verified ones passes with a WARNING (the exact version combination is unverified but
  compatible); ``post`` / local suffixes (``2.14.0.post1``, ``2.14.0+xxx``) still count as
  stable releases;
* anything else (other device, cross-major version, pre-release, older or unparsable
  versions, ``UNKNOWN``) is refused -- fail-closed -- unless the operator explicitly opted
  out through ``NANOTRON_NPU_ALLOW_UNKNOWN_CHIP=1``.

Version comparison uses the leading dotted-numeric prefix of each version string, so
``"9.2.0" -> (9, 2, 0)``, ``"2.14.0.post1" -> (2, 14, 0)`` and ``"2.14.0+xxx" -> (2, 14, 0)``;
shorter tuples are zero-padded before comparison.  The compatibility path additionally
requires the major component to match and both version strings to be stable releases
(``rc`` / ``a`` / ``b`` / ``alpha`` / ``beta`` / ``dev`` / ``pre`` suffixes are refused).

The gate is wired into :func:`nanotron.npu.bootstrap._install_npu` **between step 3
(determinism / device) and step 4 (shims)**, so an unknown platform installs **no shim and
no patch at all** -- the process does not half-way activate a patch set that was never
validated there.  It is *not* true that nothing happened before the gate: step 2 already set
``CUDA_DEVICE_MAX_CONNECTIONS`` and step 3 already configured determinism / device state.
Those two are process-local environment / runtime configuration, not part of the patch set,
so the accurate guarantee is exactly "no shim and no patch is installed".

Probe policy
------------
Only three values are read, and each one degrades to ``"UNKNOWN"`` instead of raising
(the same "a probe must never crash the process" policy as
:data:`nanotron.npu.device._PROBE_EXCEPTIONS`):

* ``torch.npu.get_device_name(0)``
* ``torch_npu.npu.utils.get_cann_version()``
* ``torch_npu.__version__``

This module is **torch-free at import time**: ``torch`` / ``torch_npu`` are imported inside
:func:`probe` only, and it is only ever called from an explicitly opted-in NPU process
(``bootstrap._install_npu`` step 3 has already pulled the runtime in).
"""

from __future__ import annotations

import logging as _stdlib_logging
import os
import re
from typing import Optional, Tuple

__all__ = [
    "ALLOW_UNKNOWN_CHIP_ENV_VAR",
    "UNKNOWN",
    "SUPPORTED_PLATFORMS",
    "PlatformTriple",
    "probe",
    "is_supported",
    "assert_supported",
]


_LOGGER = _stdlib_logging.getLogger("nanotron.npu.platform")

#: Explicit opt-out: run on a platform that is not in :data:`SUPPORTED_PLATFORMS`.
ALLOW_UNKNOWN_CHIP_ENV_VAR = "NANOTRON_NPU_ALLOW_UNKNOWN_CHIP"

#: Value used when a probe cannot be read (never raises).
UNKNOWN = "UNKNOWN"

#: ``(device_name, cann_version, torch_npu_version)``.
PlatformTriple = Tuple[str, str, str]

#: The **verified** platforms this patch set was measured on.  An exact match passes
#: silently; the same device with same-major stable CANN / ``torch_npu`` versions
#: >= the verified ones passes with a WARNING; anything else is refused unless
#: ``NANOTRON_NPU_ALLOW_UNKNOWN_CHIP=1`` is set.
SUPPORTED_PLATFORMS: Tuple[PlatformTriple, ...] = (("Ascend910B3", "9.2.0", "2.14.0"),)

#: Leading dotted-numeric version prefix (``"2.14.0.post1"`` -> ``"2.14.0"``).
_VERSION_PREFIX = re.compile(r"^(\d+(?:\.\d+)*)")

#: Suffix allowed on a **stable** release after the dotted-numeric prefix: nothing, a
#: ``.postN`` / ``-postN`` marker, a ``+local`` marker, or a post marker followed by local.
#: Pre-release markers (``rc1`` / ``a1`` / ``b1`` / ``.dev1`` / ``pre`` ...) do not match.
_STABLE_SUFFIX = re.compile(r"^(?:[-.]?post\d+)?(?:\+[A-Za-z0-9._+-]+)?$", re.IGNORECASE)

#: Mirrors :data:`nanotron.npu.device._PROBE_EXCEPTIONS` (kept local so this module stays
#: importable without pulling ``torch`` in through ``nanotron.npu.device``).
_PROBE_EXCEPTIONS = (ImportError, RuntimeError, OSError, AttributeError)


def _probe_exceptions() -> Tuple[type, ...]:
    """Exception tuple of the shared probe policy (falls back to the local mirror)."""
    try:
        from nanotron.npu.device import _PROBE_EXCEPTIONS as shared

        return tuple(shared)
    except Exception:  # pragma: no cover - defensive: never let a policy lookup raise
        return _PROBE_EXCEPTIONS


def _device_name() -> str:
    try:
        import torch

        return str(torch.npu.get_device_name(0))
    except _probe_exceptions():
        return UNKNOWN


def _cann_version() -> str:
    try:
        from torch_npu.npu.utils import get_cann_version

        return str(get_cann_version())
    except _probe_exceptions():
        return UNKNOWN


def _torch_npu_version() -> str:
    try:
        import torch_npu

        return str(torch_npu.__version__)
    except _probe_exceptions():
        return UNKNOWN


def probe() -> PlatformTriple:
    """Measure ``(device_name, cann_version, torch_npu_version)``.

    Each component is probed independently and the known probe exceptions
    (``ImportError`` / ``RuntimeError`` / ``OSError`` / ``AttributeError``) degrade to
    :data:`UNKNOWN` without hiding the other two; an unexpected vendor exception is not
    swallowed.
    """
    triple: PlatformTriple = (_device_name(), _cann_version(), _torch_npu_version())
    _LOGGER.info("nanotron.npu: probed platform device=%s cann=%s torch_npu=%s", *triple)
    return triple


def _parse_version(value: str) -> Optional[Tuple[int, ...]]:
    """Parse the leading dotted-numeric prefix of ``value`` (``None`` if unparsable).

    ``"9.2.0" -> (9, 2, 0)``, ``"2.14.0.post1" -> (2, 14, 0)``,
    ``"2.14.0+xxx" -> (2, 14, 0)``, ``"UNKNOWN" -> None``.
    """
    match = _VERSION_PREFIX.match(str(value).strip())
    if match is None:
        return None
    return tuple(int(part) for part in match.group(1).split("."))


def _is_stable_release(value: str) -> bool:
    """True when ``value`` is a stable release (no rc / alpha / beta / dev / pre suffix).

    ``"9.2.0"``, ``"2.14.0.post1"`` and ``"2.14.0+xxx"`` are stable; ``"9.2.0-rc1"``,
    ``"2.14.0rc1"``, ``"2.14.0.dev1"`` and ``"9.2.0a1"`` are not.  Unparsable values are
    not stable (fail-closed).
    """
    text = str(value).strip()
    match = _VERSION_PREFIX.match(text)
    if match is None:
        return False
    return _STABLE_SUFFIX.fullmatch(text[match.end() :]) is not None


def _version_ge(measured: Tuple[int, ...], verified: Tuple[int, ...]) -> bool:
    """Compare numeric version tuples, zero-padding the shorter one."""
    width = max(len(measured), len(verified))
    left = measured + (0,) * (width - len(measured))
    right = verified + (0,) * (width - len(verified))
    return left >= right


def _is_compatible(measured: PlatformTriple, verified: PlatformTriple) -> bool:
    """Same device name, same major version, both stable releases, versions >= ``verified``.

    A triple that does not have exactly three components (short / 4-tuple) is refused;
    cross-major versions, pre-releases (rc / alpha / beta / dev / pre) and unparsable
    versions fail closed (return ``False``).
    """
    if len(measured) != 3 or len(verified) != 3:
        return False
    if measured[0] != verified[0]:
        return False
    for index in (1, 2):
        if not _is_stable_release(measured[index]) or not _is_stable_release(verified[index]):
            return False
        measured_version = _parse_version(measured[index])
        verified_version = _parse_version(verified[index])
        if measured_version is None or verified_version is None:
            return False
        if measured_version[0] != verified_version[0]:
            return False
        if not _version_ge(measured_version, verified_version):
            return False
    return True


def is_supported(triple: Optional[PlatformTriple] = None) -> bool:
    """Is ``triple`` (default: :func:`probe`) accepted by the platform gate?

    True for an exact triple in :data:`SUPPORTED_PLATFORMS` or for the same device with
    same-major stable CANN / ``torch_npu`` versions >= the verified ones (compatible,
    exact combination unverified).  Cross-major / pre-release / older / unparsable
    versions, other devices and malformed triples (anything other than 3 components)
    return ``False``.
    """
    measured = probe() if triple is None else tuple(triple)
    if measured in SUPPORTED_PLATFORMS:
        return True
    return any(_is_compatible(measured, verified) for verified in SUPPORTED_PLATFORMS)


def _allow_unknown_chip() -> bool:
    value = os.environ.get(ALLOW_UNKNOWN_CHIP_ENV_VAR, "")
    return value.strip().lower() in ("1", "true", "yes", "on")


def assert_supported(triple: Optional[PlatformTriple] = None) -> PlatformTriple:
    """Enforce the platform gate.

    * exact triple in :data:`SUPPORTED_PLATFORMS` -> silent return;
    * same device, same major, both stable releases, versions >= verified (not exact)
      -> WARNING + return;
    * anything else -> escape hatch warning (``NANOTRON_NPU_ALLOW_UNKNOWN_CHIP=1``) or raise.

    Args:
        triple: already-probed triple; ``None`` probes this host.

    Returns:
        The measured triple (so the caller can record it on its install report).

    Raises:
        nanotron.npu.bootstrap.NpuBootstrapError: the platform is neither verified nor
            version-compatible with a verified one, and ``NANOTRON_NPU_ALLOW_UNKNOWN_CHIP=1``
            was not set.  Raised **before** any shim / patch is installed.
    """
    measured = probe() if triple is None else tuple(triple)
    if measured in SUPPORTED_PLATFORMS:
        return measured  # type: ignore[return-value]

    compatible = [verified for verified in SUPPORTED_PLATFORMS if _is_compatible(measured, verified)]
    if compatible:
        _LOGGER.warning(
            "nanotron.npu: platform %s is not an exact verified triple (verified: %s); "
            "same device, same major version and stable releases with CANN/torch_npu versions "
            ">= the verified versions, so the exact combination is unverified but "
            "version-compatible -- continuing.",
            measured,
            list(compatible),
        )
        return measured  # type: ignore[return-value]

    if _allow_unknown_chip():
        _LOGGER.warning(
            "nanotron.npu: running on an UNMEASURED platform %s (supported: %s); "
            "%s=1 was set explicitly, so activation continues at the operator's own risk.",
            measured,
            list(SUPPORTED_PLATFORMS),
            ALLOW_UNKNOWN_CHIP_ENV_VAR,
        )
        return measured  # type: ignore[return-value]

    from nanotron.npu.bootstrap import NpuBootstrapError

    verified_devices = ", ".join(sorted({verified[0] for verified in SUPPORTED_PLATFORMS}))
    raise NpuBootstrapError(
        "nanotron's Ascend NPU support was only validated on "
        f"{list(SUPPORTED_PLATFORMS)}, but this host reports {tuple(measured)} "
        f"(device_name, cann_version, torch_npu_version).\n"
        f"Only {verified_devices} has been validated: the same device with same-major stable "
        "CANN / torch_npu versions >= the verified ones is allowed with a WARNING; cross-major, "
        "pre-release and older versions are refused.\n"
        "No shim and no patch was installed: activating a patch set on an unmeasured "
        "platform would silently run unverified code.\n"
        f"Fix: use a verified platform (same device with equal or newer versions), or set "
        f"{ALLOW_UNKNOWN_CHIP_ENV_VAR}=1 to accept the risk explicitly (the whole patch set "
        "then runs unverified)."
    )
