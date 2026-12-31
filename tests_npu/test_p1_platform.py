"""Four-layer cases for the live platform gate (``nanotron.npu.platform``) -- **no torch_npu mock**.

Why four layers
---------------
=================================================  ======  ==============================================
case                                              marker  assertion points
=================================================  ======  ==============================================
``test_decision_function_over_triples``          cpu     pure decision function: a verified triple is
                                                           supported; another chip / all-UNKNOWN is
                                                           always not supported and
                                                           `assert_supported` raises
                                                           `NpuBootstrapError` (older versions: see
                                                           `test_older_versions_are_refused`)
``test_compatible_versions_pass_with_warning``   cpu     same device + same major stable release +
                                                           version >= verified version (patch / post /
                                                           minor upgrade): `is_supported` is True,
                                                           `assert_supported` returns the measured
                                                           triple and logs a WARNING; an exact match
                                                           logs no WARNING
``test_cross_major_and_prerelease_are_refused``  cpu     cross-major / prerelease (rc / a / dev):
                                                           not supported and raises
                                                           `NpuBootstrapError`; allowed with a
                                                           WARNING when the escape hatch is on
``test_older_versions_are_refused``              cpu     same device but older CANN / torch_npu:
                                                           not supported and raises
                                                           `NpuBootstrapError`
``test_unknown_version_is_refused``              cpu     same device but any version is UNKNOWN:
                                                           unsupported and raises `NpuBootstrapError`
                                                           (fail-closed)
``test_malformed_triple_is_refused``             cpu     tuple length != 3 (a 2-element short tuple
                                                           / a 4-tuple): `is_supported` is False and
                                                           `assert_supported` raises
                                                           `NpuBootstrapError` (must not raise
                                                           IndexError)
``test_bootstrap_refuses_unknown_platform``      cpu     **wiring**: replaces only **our own**
                                                           ``nanotron.npu.platform.probe`` (never
                                                           touches torch_npu); ``bootstrap._install_npu``
                                                           must raise `NpuBootstrapError` before the
                                                           first shim / patch
``test_escape_hatch_allows_both_ways``            cpu     ``NANOTRON_NPU_ALLOW_UNKNOWN_CHIP=1``:
                                                           both supported and unsupported triples are
                                                           allowed; the measured value itself is not
                                                           rewritten
``test_supported_platforms_are_not_vacuous``      cpu     anti-vacuity: `SUPPORTED_PLATFORMS` is
                                                           non-empty, every entry is a three-part
                                                           non-empty string, and every entry is
                                                           really judged supported
``test_cpu_platform_tests_are_torch_free``        cpu     after a subprocess blocks torch / torch_npu /
                                                           device / determinism, this file's `-m cpu`
                                                           still passes completely
``test_probed_platform_is_supported_on_npu_host`` npu     anti-vacuity: on real hardware the `probe()`
                                                           triple must be accepted by the platform gate
                                                           (exact or version-compatible)
=================================================  ======  ==============================================

Prerequisites
-------------
* `cpu` cases import **only** `nanotron.npu.platform` / `bootstrap` / `registry` (all torch-free at
  import time) and activate no entry;
* **No torch / torch_npu / nanotron imports at module import time** (zero side effects at collection);
* Wiring cases really reach step 3 (determinism / device) of `bootstrap._install_npu`, so they
  inject **fake** ``nanotron.npu.determinism`` / ``nanotron.npu.device`` via ``sys.modules`` + the
  package attributes (stubs for ``configure_npu_determinism`` / ``get_active_backend`` /
  ``npu_hardware_available``) without importing torch / torch_npu / device / determinism for real;
  and they replace `_install_shims` / `_apply_patches` with sentinels -- so a `-m cpu` session has
  **zero shims, zero patches, zero applied** and runs on a pure CPU host without torch_npu.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List, Tuple

import pytest


class _ReachedStep4(RuntimeError):
    """Sentinel raised by the stubbed step-4 entry point (proves the platform gate passed)."""


#: Subprocess ``-m cpu`` isolation probe directory (writes only under /tmp/opencode/**,
#: pid-tagged to avoid concurrency clashes).
_TORCH_FREE_PROBE = Path(f"/tmp/opencode/w_platform_torch_free_probe_{os.getpid()}")


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def _supported_triple() -> Tuple[str, str, str]:
    from nanotron.npu import platform

    assert platform.SUPPORTED_PLATFORMS, "SUPPORTED_PLATFORMS is empty"
    return tuple(platform.SUPPORTED_PLATFORMS[0])  # type: ignore[return-value]


def _unsupported_triples() -> List[Tuple[str, str, str]]:
    """Unsupported triples: the measured chip replaced by another one / by UNKNOWN.

    The CANN / torch_npu parts come from the supported triple (derived), so this case will not
    spuriously fail on a version upgrade; only the chip name and the "all UNKNOWN" variant change,
    which are the two real failure modes.
    """
    from nanotron.npu import platform

    _device, can, torch_npu_version = _supported_triple()
    unknown = platform.UNKNOWN
    return [
        ("Ascend950", can, torch_npu_version),
        ("Ascend310B1", can, torch_npu_version),
        (unknown, unknown, unknown),
    ]


def _compatible_triples() -> List[Tuple[str, str, str]]:
    """Compatible but non-exact triples: same verified device + version >= verified version
    (patch / post / upgrade).
    """
    device, can, torch_npu_version = _supported_triple()
    return [
        (device, "9.2.1", torch_npu_version),
        (device, can, "2.14.0.post1"),
        (device, can, "2.14.1"),
        (device, "9.3.0", "2.15.0"),
    ]


def _install_fake_npu_runtime(monkeypatch):
    """Inject torch-free fakes for the two submodules ``bootstrap._install_npu`` imports.

    ``_install_npu`` does ``from nanotron.npu import determinism as _determinism`` and
    ``from nanotron.npu import device as _device``.  The real modules import ``torch``
    (and probe ``torch_npu``), so a ``-m cpu`` wiring test must not import them.  Patching
    both ``sys.modules`` and the package attributes makes ``from nanotron.npu import ...``
    resolve to these fakes and never touch the real modules.
    """
    import nanotron.npu as npu_pkg

    fake_determinism = SimpleNamespace(configure_npu_determinism=lambda: {})
    fake_device = SimpleNamespace(
        get_active_backend=lambda: "npu",
        npu_hardware_available=lambda: True,
    )
    monkeypatch.setitem(sys.modules, "nanotron.npu.determinism", fake_determinism)
    monkeypatch.setitem(sys.modules, "nanotron.npu.device", fake_device)
    monkeypatch.setattr(npu_pkg, "determinism", fake_determinism, raising=False)
    monkeypatch.setattr(npu_pkg, "device", fake_device, raising=False)
    return fake_determinism, fake_device


# --------------------------------------------------------------------------- #
# (a) pure decision function
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
def test_decision_function_over_triples(monkeypatch):
    """Pure decision function: the verified triple passes; another chip / all-UNKNOWN is always
    refused (NpuBootstrapError).
    """
    from nanotron.npu import bootstrap, platform

    monkeypatch.delenv(platform.ALLOW_UNKNOWN_CHIP_ENV_VAR, raising=False)

    supported = _supported_triple()
    assert platform.is_supported(supported) is True
    assert tuple(platform.assert_supported(supported)) == supported

    for triple in _unsupported_triples():
        assert platform.is_supported(triple) is False, f"{triple} must not be judged supported"
        with pytest.raises(bootstrap.NpuBootstrapError) as excinfo:
            platform.assert_supported(triple)
        message = str(excinfo.value)
        assert repr(triple) in message or all(part in message for part in triple), message
        # Actionable message: must name the escape hatch and the "nothing was installed" fact.
        assert platform.ALLOW_UNKNOWN_CHIP_ENV_VAR in message, message
        assert "No shim and no patch was installed" in message, message


@pytest.mark.cpu
def test_compatible_versions_pass_with_warning(monkeypatch):
    """Same device + version >= verified version: allowed with a WARNING; an exact match returns silently."""
    from nanotron.npu import platform

    monkeypatch.delenv(platform.ALLOW_UNKNOWN_CHIP_ENV_VAR, raising=False)
    verified = _supported_triple()

    records = []

    class _Recorder(logging.Handler):
        def emit(self, record):
            records.append(record)

    handler = _Recorder(level=logging.WARNING)
    platform._LOGGER.addHandler(handler)
    try:
        # Exact match: returns silently, no WARNING.
        records.clear()
        assert tuple(platform.assert_supported(verified)) == verified
        exact_warnings = [record for record in records if record.levelno >= logging.WARNING]
        assert (
            exact_warnings == []
        ), f"an exact match must not log a WARNING: {[r.getMessage() for r in exact_warnings]}"

        for triple in _compatible_triples():
            assert platform.is_supported(triple) is True, f"{triple} should be compatible with the verified version"
            records.clear()
            returned = platform.assert_supported(triple)
            assert (
                tuple(returned) == triple
            ), "the compatible path must return the measured triple (without rewriting it)"
            warnings = [record for record in records if record.levelno == logging.WARNING]
            assert warnings, f"{triple} is compatible but not exact, must log a WARNING"
            message = warnings[-1].getMessage()
            assert all(part in message for part in triple), message
            assert str(verified) in message, f"the WARNING must mention the verified triple: {message}"
            assert "not an exact verified triple" in message, message
            assert "version-compatible" in message, message
    finally:
        platform._LOGGER.removeHandler(handler)


@pytest.mark.cpu
def test_cross_major_and_prerelease_are_refused(monkeypatch):
    """Cross-major and prerelease versions are always refused; with the escape hatch on they
    pass and still log a WARNING.
    """
    from nanotron.npu import bootstrap, platform

    monkeypatch.delenv(platform.ALLOW_UNKNOWN_CHIP_ENV_VAR, raising=False)
    device, can, torch_npu_version = _supported_triple()
    refused = [
        (device, "10.0.0", torch_npu_version),
        (device, can, "3.0.0"),
        (device, "9.2.0-rc1", torch_npu_version),
        (device, can, "2.14.0rc1"),
        (device, can, "2.14.0.dev1"),
        (device, "9.2.0a1", torch_npu_version),
    ]
    for triple in refused:
        assert (
            platform.is_supported(triple) is False
        ), f"{triple} is cross-major / prerelease and must not be judged supported"
        with pytest.raises(bootstrap.NpuBootstrapError) as excinfo:
            platform.assert_supported(triple)
        message = str(excinfo.value)
        assert platform.ALLOW_UNKNOWN_CHIP_ENV_VAR in message, message
        assert "No shim and no patch was installed" in message, message

    monkeypatch.setenv(platform.ALLOW_UNKNOWN_CHIP_ENV_VAR, "1")
    records = []

    class _Recorder(logging.Handler):
        def emit(self, record):
            records.append(record)

    handler = _Recorder(level=logging.WARNING)
    platform._LOGGER.addHandler(handler)
    try:
        for triple in refused:
            records.clear()
            assert tuple(platform.assert_supported(triple)) == triple, "must be allowed once the escape hatch is on"
            assert platform.is_supported(triple) is False, "is_supported must still honestly report False"
            warnings = [record for record in records if record.levelno == logging.WARNING]
            assert warnings, f"{triple} allowed by the escape hatch must log a WARNING"
    finally:
        platform._LOGGER.removeHandler(handler)


@pytest.mark.cpu
def test_older_versions_are_refused(monkeypatch):
    """Same device but older CANN / torch_npu version: not supported and raises NpuBootstrapError."""
    from nanotron.npu import bootstrap, platform

    monkeypatch.delenv(platform.ALLOW_UNKNOWN_CHIP_ENV_VAR, raising=False)
    device, can, torch_npu_version = _supported_triple()
    older = [
        (device, "9.1.0", torch_npu_version),
        (device, can, "2.13.9"),
    ]
    for triple in older:
        assert (
            platform.is_supported(triple) is False
        ), f"{triple} is older than the verified version and must not be judged supported"
        with pytest.raises(bootstrap.NpuBootstrapError):
            platform.assert_supported(triple)


@pytest.mark.cpu
def test_unknown_version_is_refused(monkeypatch):
    """Same device but a version is UNKNOWN: unparsable -> fail-closed, unsupported and raises NpuBootstrapError."""
    from nanotron.npu import bootstrap, platform

    monkeypatch.delenv(platform.ALLOW_UNKNOWN_CHIP_ENV_VAR, raising=False)
    device, can, torch_npu_version = _supported_triple()
    unknown = platform.UNKNOWN
    triples = [
        (device, unknown, torch_npu_version),
        (device, can, unknown),
    ]
    for triple in triples:
        assert (
            platform.is_supported(triple) is False
        ), f"{triple} contains an UNKNOWN version and must not be judged supported"
        with pytest.raises(bootstrap.NpuBootstrapError):
            platform.assert_supported(triple)


@pytest.mark.cpu
def test_malformed_triple_is_refused(monkeypatch):
    """Tuple length is not 3 (2-part short tuple / 4-tuple): not supported and raises
    NpuBootstrapError (no IndexError).
    """
    from nanotron.npu import bootstrap, platform

    monkeypatch.delenv(platform.ALLOW_UNKNOWN_CHIP_ENV_VAR, raising=False)
    device, can, torch_npu_version = _supported_triple()
    malformed: List[Any] = [
        (device, can),
        (device, can, torch_npu_version, "extra"),
    ]
    for triple in malformed:
        assert (
            platform.is_supported(triple) is False
        ), f"{triple!r} does not have length 3 and must not be judged supported"
        with pytest.raises(bootstrap.NpuBootstrapError):
            platform.assert_supported(triple)


# --------------------------------------------------------------------------- #
# (b) fail-fast wiring (our own probe is replaced -- torch_npu is never mocked)
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
def test_bootstrap_refuses_unknown_platform(monkeypatch):
    """An unknown platform must fail fast before the **first shim / patch** (only our own probe is replaced)."""
    from nanotron.npu import bootstrap, platform, registry

    applied_before = registry.applied_ids()
    installed_before = bootstrap.is_installed()
    shadow_before = {
        key for key, module in list(sys.modules.items()) if bootstrap.SHIM_MARKER in getattr(module, "__dict__", {})
    }
    e01_before = os.environ.get(bootstrap.E01_ENV_VAR)

    monkeypatch.delenv(platform.ALLOW_UNKNOWN_CHIP_ENV_VAR, raising=False)
    unsupported = _unsupported_triples()[-1]
    monkeypatch.setattr(platform, "probe", lambda: unsupported, raising=True)

    # Inject fake determinism / device submodules + step-4 entry sentinels: torch /
    # torch_npu / device / determinism are never really imported, keeping a `-m cpu` session pure CPU.
    _install_fake_npu_runtime(monkeypatch)

    reached: List[str] = []

    def _sentinel(name: str):
        def _stub(*args: Any, **kwargs: Any):
            reached.append(name)
            raise _ReachedStep4(name)

        return _stub

    monkeypatch.setattr(bootstrap, "_install_shims", _sentinel("shims"), raising=True)
    monkeypatch.setattr(bootstrap, "_apply_patches", _sentinel("patches"), raising=True)

    try:
        with pytest.raises(bootstrap.NpuBootstrapError) as excinfo:
            bootstrap._install_npu(env_value="npu")
    finally:
        if e01_before is None:
            os.environ.pop(bootstrap.E01_ENV_VAR, None)
        else:
            os.environ[bootstrap.E01_ENV_VAR] = e01_before

    message = str(excinfo.value)
    assert platform.ALLOW_UNKNOWN_CHIP_ENV_VAR in message, message

    assert reached == [], f"an unknown platform must not reach the shim / patch stage, measured reached={reached}"
    assert registry.applied_ids() == applied_before, "an unknown platform must not apply any entry"
    assert bootstrap.is_installed() == installed_before, "an unknown platform must not mark bootstrap as installed"
    shadow_after = {
        key for key, module in list(sys.modules.items()) if bootstrap.SHIM_MARKER in getattr(module, "__dict__", {})
    }
    assert (
        shadow_after == shadow_before
    ), f"an unknown platform must not load shim shadow modules: {sorted(shadow_after - shadow_before)}"


# --------------------------------------------------------------------------- #
# (c) escape hatch
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
def test_escape_hatch_allows_both_ways(monkeypatch):
    """``NANOTRON_NPU_ALLOW_UNKNOWN_CHIP=1``: both supported and unsupported triples are allowed."""
    from nanotron.npu import bootstrap, platform

    monkeypatch.setenv(platform.ALLOW_UNKNOWN_CHIP_ENV_VAR, "1")

    supported = _supported_triple()
    assert tuple(platform.assert_supported(supported)) == supported

    for triple in _unsupported_triples():
        assert (
            tuple(platform.assert_supported(triple)) == triple
        ), "must not raise once the escape hatch is on (otherwise unknown platforms could never run)"
        # The measured value itself is not rewritten: `is_supported` still honestly reports False.
        assert platform.is_supported(triple) is False

    # The wiring level allows it too: only a passed gate reaches step 4 (the sentinel).
    # Fake modules avoid importing torch/device.
    from nanotron.npu import registry

    _install_fake_npu_runtime(monkeypatch)
    monkeypatch.setattr(platform, "probe", lambda: _unsupported_triples()[-1], raising=True)

    reached: List[str] = []

    def _sentinel(name: str):
        def _stub(*args: Any, **kwargs: Any):
            reached.append(name)
            raise _ReachedStep4(name)

        return _stub

    monkeypatch.setattr(bootstrap, "_install_shims", _sentinel("shims"), raising=True)
    monkeypatch.setattr(bootstrap, "_apply_patches", _sentinel("patches"), raising=True)

    e01_before = os.environ.get(bootstrap.E01_ENV_VAR)
    applied_before = registry.applied_ids()
    try:
        with pytest.raises(_ReachedStep4):
            bootstrap._install_npu(env_value="npu")
    finally:
        if e01_before is None:
            os.environ.pop(bootstrap.E01_ENV_VAR, None)
        else:
            os.environ[bootstrap.E01_ENV_VAR] = e01_before

    assert reached == ["shims"], f"with the escape hatch on the gate must pass and enter step 4, measured {reached}"
    assert registry.applied_ids() == applied_before, "this case must not really apply any entry (step 4 is a sentinel)"


# --------------------------------------------------------------------------- #
# (d) anti-vacuous
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
def test_strict_install_rechecks_env_even_when_cached(monkeypatch):
    """A cached install must not bypass the ``strict`` opt-in re-check of the current env."""
    from nanotron.npu import bootstrap

    monkeypatch.setenv("NANOTRON_DEVICE", "cuda")
    monkeypatch.setattr(bootstrap, "_INSTALLED", True)
    monkeypatch.setattr(bootstrap, "_INSTALL_REPORT", object())

    with pytest.raises(bootstrap.NpuExplicitOptInRequired):
        bootstrap.install(strict=True)


@pytest.mark.cpu
def test_supported_platforms_are_not_vacuous():
    """Anti-vacuity: the supported platform table is non-empty, well-shaped, and every entry
    is really judged supported.
    """
    from nanotron.npu import platform

    assert platform.SUPPORTED_PLATFORMS, "SUPPORTED_PLATFORMS is empty (the gate would reject every platform)"
    for triple in platform.SUPPORTED_PLATFORMS:
        assert isinstance(triple, tuple) and len(triple) == 3, f"malformed triple shape: {triple!r}"
        for part in triple:
            assert isinstance(part, str) and part.strip(), f"{triple!r} contains an empty part"
            assert part != platform.UNKNOWN, f"{triple!r} contains UNKNOWN (equivalent to no measurement)"
        assert platform.is_supported(triple) is True, f"{triple!r} is in the table yet is not judged supported"

    # The table must not contain duplicate entries (duplicates turn the "only one entry" intent into noise).
    assert len(set(platform.SUPPORTED_PLATFORMS)) == len(platform.SUPPORTED_PLATFORMS)

    # The all-UNKNOWN combination is never in the table (otherwise the gate would be undefended).
    all_unknown = (platform.UNKNOWN, platform.UNKNOWN, platform.UNKNOWN)
    assert all_unknown not in platform.SUPPORTED_PLATFORMS


#: Subprocess isolation probe: really importing ``torch`` / ``torch_npu`` / ``nanotron.npu.device`` /
#: ``nanotron.npu.determinism`` always blows up, proving this file's ``-m cpu`` cases are fully torch-free.
_TORCH_FREE_SITECUSTOMIZE = """
import importlib.abc
import sys

_BLOCKED = ("torch", "torch_npu", "nanotron.npu.device", "nanotron.npu.determinism")


class _BlockTorchFree(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        for name in _BLOCKED:
            if fullname == name or fullname.startswith(name + "."):
                raise AssertionError("blocked import in platform cpu tests: " + fullname)
        return None


sys.meta_path.insert(0, _BlockTorchFree())
"""


@pytest.mark.cpu
def test_cpu_platform_tests_are_torch_free():
    """All ``-m cpu`` cases in this file must still pass with torch/torch_npu/device/determinism blocked."""
    if _TORCH_FREE_PROBE.exists():
        shutil.rmtree(_TORCH_FREE_PROBE)
    _TORCH_FREE_PROBE.mkdir(parents=True)
    (_TORCH_FREE_PROBE / "sitecustomize.py").write_text(_TORCH_FREE_SITECUSTOMIZE, encoding="utf-8")

    env = dict(os.environ)
    env.pop("NANOTRON_DEVICE", None)
    env.pop("PYTEST_ADDOPTS", None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(_TORCH_FREE_PROBE) + (os.pathsep + existing_pythonpath if existing_pythonpath else "")

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "tests_npu/test_p1_platform.py",
            "-m",
            "cpu",
            "-q",
            "-o",
            "addopts=",
            "-p",
            "no:cacheprovider",
            "-k",
            "not test_cpu_platform_tests_are_torch_free",
        ],
        cwd=str(Path(__file__).resolve().parents[1]),
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, (
        f"platform cpu cases must pass with torch/torch_npu/device/determinism blocked:\n"
        f"{proc.stdout}\n{proc.stderr}"
    )
    assert (
        "passed" in proc.stdout and "failed" not in proc.stdout
    ), f"platform cpu cases should report a pass count and no failures:\n{proc.stdout}\n{proc.stderr}"


@pytest.mark.npu
def test_probed_platform_is_supported_on_npu_host(require_npu):
    """Anti-vacuity: on real hardware the `probe()` triple must be accepted by the platform
    gate (exact or version-compatible).

    `require_npu` triggers ``bootstrap.install()`` -- which itself calls
    :func:`platform.assert_supported` -- so this case also proves "the install path really passed the platform gate".
    """
    from nanotron.npu import bootstrap, platform

    probed = platform.probe()
    assert platform.is_supported(probed) is True, (
        f"this machine {probed} is neither a verified triple nor version-compatible with SUPPORTED_PLATFORMS="
        f"{list(platform.SUPPORTED_PLATFORMS)}"
    )
    assert platform.is_supported() is True

    report = bootstrap.get_install_report()
    assert report is not None and report.installed is True, "require_npu should have completed bootstrap.install()"
    assert report.platform == tuple(
        probed
    ), f"InstallReport.platform must record the measured triple: {report.platform} vs {probed}"
