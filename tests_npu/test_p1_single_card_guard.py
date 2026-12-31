"""Single-machine / multi-node guard cases (``bootstrap.require_single_card``) — **no NPU / torch touched**.

Why this file exists
--------------------
This release **verifies** at most two cards (single-card + two-card: dp=2 / tp=2 / pp=2, MoE is DP=2 with EP=1),
and only on **a single machine** (EP>1 is not implemented upstream: ``ep=2`` passes the guard but fails at
runtime). world size > 2 (three cards or more) is **UNTESTED**: it is no longer rejected; a WARNING notes that it
is untested and then proceeds (at your own risk). **Multi-node** (``LOCAL_WORLD_SIZE < WORLD_SIZE``) is
**explicitly rejected** (declared unsupported). Guard placement (the function name keeps ``require_single_card``
for compatibility with existing imports):

* Decision function: :func:`nanotron.npu.bootstrap.require_single_card` (reads ``WORLD_SIZE`` /
  ``LOCAL_WORLD_SIZE``, the two variables injected by torchrun and read by upstream ``parallel/context.py``):
  world size <= ``MAX_SUPPORTED_WORLD_SIZE`` (2) silently passes; single-machine world size > 2 logs a WARNING and
  passes (untested, regardless of whether ``NANOTRON_NPU_ALLOW_MULTI_CARD`` is set); ``WORLD_SIZE > 1`` with
  ``LOCAL_WORLD_SIZE`` undeclared or ``LOCAL_WORLD_SIZE < WORLD_SIZE`` (multi-node / unknown layout) is rejected
  (``NpuMultiCardUnsupported``);
* Wiring: step ①a of :func:`nanotron.npu.entry.main` / ``activate_for_training`` — **before**
  ``bootstrap.install()``, so a rejected multi-node launch **installs no shim / patch and starts no training**;
  single-machine >2 cards logs a WARNING then continues to ``install()``;
* Escape hatch: ``NANOTRON_NPU_ALLOW_MULTI_CARD=1`` (only affects the multi-node rejection: allow + warning,
  unverified, at your own risk).

=================================================  ======  ==============================================
Case                                               marker  Assertion points
=================================================  ======  ==============================================
``test_world_size_defaults_to_single_card``        cpu    undeclared / declared as 1 / invalid ⇒ ``world_size() == 1``
``test_single_card_is_unaffected``                 cpu    world size == 1 ⇒ guard **passes** and does nothing
``test_two_card_is_supported``                     cpu    world size == 2 (LOCAL_WORLD_SIZE / both)
                                                          ⇒ guard **passes** (no escape hatch needed)
``test_missing_local_world_size_is_refused``       cpu    ``WORLD_SIZE`` > 1 but missing ``LOCAL_WORLD_SIZE``
                                                          ⇒ treated as multi-node/unknown layout and rejected;
                                                          escape hatch allows + WARNING
``test_multi_card_is_warned_and_allowed``          cpu    single-machine world size > 2 (WORLD_SIZE ==
                                                           LOCAL_WORLD_SIZE, parametrized 3 / 4 / 8) ⇒ returns the
                                                           corresponding size and logs WARNING (UNTESTED / only
                                                           single-card and two-card verified)
``test_override_allows_multi_card``                cpu    override on/off both return 4 and log WARNING
                                                          (>2 no longer raises)
``test_multi_node_is_refused``                     cpu    multi-node (both WORLD_SIZE and LOCAL_WORLD_SIZE declared and
                                                          LOCAL_WORLD_SIZE < WORLD_SIZE) ⇒
                                                          ``NpuMultiCardUnsupported``, message names
                                                          multi-node / not supported / escape hatch
``test_override_allows_multi_node``                cpu    multi-node + ``NANOTRON_NPU_ALLOW_MULTI_CARD=1`` ⇒
                                                          allowed with WARNING
``test_entry_warns_multi_card_then_installs``      cpu    **wiring**: single-machine >2-card entry logs WARNING then
                                                          continues to ``install()`` as usual
``test_entry_refuses_multi_node_before_install``   cpu    **wiring**: multi-node entry must abort before ``install()``,
                                                          zero change to registry / shim state
``test_entry_single_card_passes_the_guard``        cpu    **wiring**: single-card must reach ``install()`` as usual
``test_entry_two_cards_pass_the_guard``            cpu    **wiring**: two cards (WORLD_SIZE=2/LOCAL_WORLD_SIZE=2)
                                                          must continue to ``install()`` as usual
=================================================  ======  ==============================================

Runtime prerequisites
---------------------
* All cases carry the registered ``cpu`` marker; **do not touch torch / torch_npu / nanotron at module import time**;
* Wiring cases replace ``bootstrap.install`` with a sentinel (raising ``_ReachedInstall``), so they **never**
  actually activate any entry and never occupy an NPU.
"""

from __future__ import annotations

import logging
import sys
from contextlib import contextmanager
from typing import List

import pytest


class _ReachedInstall(RuntimeError):
    """Sentinel raised by the stubbed ``bootstrap.install`` (proves the guard let us through)."""


#: Two world-size variables (injected by torchrun; upstream ``parallel/context.py`` / ``distributed.py`` read them).
WORLD_SIZE_ENV_VARS = ("WORLD_SIZE", "LOCAL_WORLD_SIZE")


def _clear_world_size(monkeypatch) -> None:
    for name in WORLD_SIZE_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def _stub_install(monkeypatch) -> List[str]:
    """Replace ``bootstrap.install`` with a sentinel; return a list recording whether it was called."""
    from nanotron.npu import bootstrap

    reached: List[str] = []

    def _sentinel(*args, **kwargs):
        reached.append("install")
        raise _ReachedInstall("install")

    monkeypatch.setattr(bootstrap, "install", _sentinel, raising=True)
    return reached


@contextmanager
def _capture_warnings():
    """Capture WARNING records from ``bootstrap._LOGGER`` (returns a list of records)."""
    from nanotron.npu import bootstrap

    records = []

    class _Recorder(logging.Handler):
        def emit(self, record):
            records.append(record)

    handler = _Recorder(level=logging.WARNING)
    bootstrap._LOGGER.addHandler(handler)
    try:
        yield records
    finally:
        bootstrap._LOGGER.removeHandler(handler)


def _warning_messages(records) -> List[str]:
    return [record.getMessage() for record in records if record.levelno >= logging.WARNING]


# --------------------------------------------------------------------------- #
# (a) world-size reading
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
def test_world_size_defaults_to_single_card(monkeypatch):
    """Undeclared / declared as 1 / non-positive integer / unparsable ⇒ always treated as single-card (1)."""
    from nanotron.npu import bootstrap

    _clear_world_size(monkeypatch)
    assert bootstrap.world_size() == 1, "must be single-card when nothing is declared"

    for value in ("1", " 1 "):
        monkeypatch.setenv("WORLD_SIZE", value)
        assert bootstrap.world_size() == 1, f"WORLD_SIZE={value!r} must be single-card"
    _clear_world_size(monkeypatch)

    # Non-positive integers / garbage values are not treated as multi-card:
    # they still blow up upstream at ``int(os.environ["WORLD_SIZE"])``.
    for name in WORLD_SIZE_ENV_VARS:
        for value in ("0", "-2", "not-a-number", ""):
            _clear_world_size(monkeypatch)
            monkeypatch.setenv(name, value)
            assert bootstrap.world_size() == 1, f"{name}={value!r} must not be judged multi-card"


@pytest.mark.cpu
def test_single_card_is_unaffected(monkeypatch):
    """world size == 1 ⇒ guard passes, returns 1, and writes no environment variables."""
    import os

    from nanotron.npu import bootstrap

    for env in ({}, {"WORLD_SIZE": "1"}, {"LOCAL_WORLD_SIZE": "1"}, {"WORLD_SIZE": "1", "LOCAL_WORLD_SIZE": "1"}):
        _clear_world_size(monkeypatch)
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        monkeypatch.delenv(bootstrap.MULTI_CARD_OVERRIDE_ENV_VAR, raising=False)
        assert bootstrap.require_single_card() == 1, f"{env} must pass"

    # The single-card path must not modify the environment as a side effect
    # (E01 etc. is install's job, not the guard's).
    _clear_world_size(monkeypatch)
    snapshot = {name: os.environ.get(name) for name in WORLD_SIZE_ENV_VARS}
    assert bootstrap.require_single_card() == 1
    assert {name: os.environ.get(name) for name in WORLD_SIZE_ENV_VARS} == snapshot
    assert bootstrap.E01_ENV_VAR not in os.environ or os.environ[bootstrap.E01_ENV_VAR] == "1"


# --------------------------------------------------------------------------- #
# (b) two-card allowed; single-machine >2 warned/allowed; multi-node refused
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
@pytest.mark.parametrize(
    "env",
    [
        {"LOCAL_WORLD_SIZE": "2"},
        {"WORLD_SIZE": "2", "LOCAL_WORLD_SIZE": "2"},
    ],
)
def test_two_card_is_supported(monkeypatch, env):
    """world size == 2 (two cards: dp=2 / tp=2 / pp=2, MoE is DP=2 with EP=1) ⇒ guard passes, returns 2.

    Two cards are an explicitly supported configuration in this release, **no**
    ``NANOTRON_NPU_ALLOW_MULTI_CARD`` is needed.
    """
    import os

    from nanotron.npu import bootstrap

    _clear_world_size(monkeypatch)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    # Even if the escape hatch is explicitly off ("0"), two cards must pass.
    monkeypatch.setenv(bootstrap.MULTI_CARD_OVERRIDE_ENV_VAR, "0")

    assert bootstrap.MAX_SUPPORTED_WORLD_SIZE == 2
    assert bootstrap.world_size() == 2

    snapshot = {name: os.environ.get(name) for name in WORLD_SIZE_ENV_VARS}
    assert bootstrap.require_single_card() == 2, f"{env} two cards must pass"
    assert {
        name: os.environ.get(name) for name in WORLD_SIZE_ENV_VARS
    } == snapshot, "guard must not rewrite the environment"


@pytest.mark.cpu
@pytest.mark.parametrize("env", [{"WORLD_SIZE": "2"}, {"WORLD_SIZE": "4"}])
def test_missing_local_world_size_is_refused(monkeypatch, env):
    """``WORLD_SIZE > 1`` but missing ``LOCAL_WORLD_SIZE``: treated as multi-node / unknown layout and rejected;
    escape hatch allows + WARNING."""
    from nanotron.npu import bootstrap

    _clear_world_size(monkeypatch)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv(bootstrap.MULTI_CARD_OVERRIDE_ENV_VAR, raising=False)

    with pytest.raises(bootstrap.NpuMultiCardUnsupported) as excinfo:
        bootstrap.require_single_card()
    message = str(excinfo.value)
    assert "multi-node" in message, message
    assert "NOT supported" in message, message
    assert "single-card" in message and "two-card" in message, message
    assert "ONE node" in message, message
    assert bootstrap.MULTI_CARD_OVERRIDE_ENV_VAR in message, message
    assert "No shim and no patch was installed" in message, message

    monkeypatch.setenv(bootstrap.MULTI_CARD_OVERRIDE_ENV_VAR, "1")
    with _capture_warnings() as records:
        assert bootstrap.require_single_card() == int(env["WORLD_SIZE"])
    warnings = _warning_messages(records)
    assert any("MULTI-NODE" in warning and "WORLD_SIZE" in warning for warning in warnings), warnings


@pytest.mark.cpu
@pytest.mark.parametrize(
    "env",
    [
        {"WORLD_SIZE": "3", "LOCAL_WORLD_SIZE": "3"},
        {"WORLD_SIZE": "4", "LOCAL_WORLD_SIZE": "4"},
        {"LOCAL_WORLD_SIZE": "3"},
        {"WORLD_SIZE": "8", "LOCAL_WORLD_SIZE": "8"},
    ],
)
def test_multi_card_is_warned_and_allowed(monkeypatch, env):
    """Declared single-machine world size > 2 ⇒ not rejected: logs WARNING (untested), passes, returns that size."""
    from nanotron.npu import bootstrap

    _clear_world_size(monkeypatch)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv(bootstrap.MULTI_CARD_OVERRIDE_ENV_VAR, raising=False)

    expected = max(int(value) for value in env.values())
    assert bootstrap.world_size() == expected

    with _capture_warnings() as records:
        assert bootstrap.require_single_card() == expected

    warnings = _warning_messages(records)
    assert warnings, "world size > 2 must log a WARNING"
    joined = "\n".join(warnings)
    assert "UNTESTED" in joined or "untested" in joined, joined
    assert f"world size of {expected}" in joined or f"world size {expected}" in joined, joined
    assert "single-card" in joined and "two-card" in joined, joined


@pytest.mark.cpu
def test_override_allows_multi_card(monkeypatch):
    """override on/off both allow world size > 2 (logging WARNING); override only affects the multi-node rejection."""
    from nanotron.npu import bootstrap

    _clear_world_size(monkeypatch)
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")

    for value in ("1", "true", "YES", "on", "0", "", "maybe"):
        monkeypatch.setenv(bootstrap.MULTI_CARD_OVERRIDE_ENV_VAR, value)
        with _capture_warnings() as records:
            assert bootstrap.require_single_card() == 4, f"{value!r} should pass (>2 only warns, never rejects)"
        warnings = _warning_messages(records)
        assert warnings, f"{value!r} must log a WARNING when passing"


@pytest.mark.cpu
@pytest.mark.parametrize(
    "env",
    [
        {"WORLD_SIZE": "2", "LOCAL_WORLD_SIZE": "1"},
        {"WORLD_SIZE": "4", "LOCAL_WORLD_SIZE": "2"},
    ],
)
def test_multi_node_is_refused(monkeypatch, env):
    """Both declared and ``LOCAL_WORLD_SIZE < WORLD_SIZE`` (multi-node) ⇒ rejected (single-machine only)."""
    from nanotron.npu import bootstrap

    _clear_world_size(monkeypatch)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv(bootstrap.MULTI_CARD_OVERRIDE_ENV_VAR, raising=False)

    assert bootstrap.world_size() == int(env["WORLD_SIZE"])

    with pytest.raises(bootstrap.NpuMultiCardUnsupported) as excinfo:
        bootstrap.require_single_card()

    message = str(excinfo.value)
    assert isinstance(excinfo.value, bootstrap.NpuBootstrapError), "must reuse the existing NpuBootstrapError family"
    assert "multi-node" in message, message
    assert "NOT supported" in message, message
    assert "single-card" in message and "two-card" in message, message
    assert "ONE node" in message, message
    assert bootstrap.MULTI_CARD_OVERRIDE_ENV_VAR in message, message
    assert "No shim and no patch was installed" in message, message


@pytest.mark.cpu
@pytest.mark.parametrize(
    "env",
    [
        {"WORLD_SIZE": "2", "LOCAL_WORLD_SIZE": "1"},
        {"WORLD_SIZE": "4", "LOCAL_WORLD_SIZE": "2"},
    ],
)
def test_override_allows_multi_node(monkeypatch, env):
    """Multi-node + ``NANOTRON_NPU_ALLOW_MULTI_CARD=1`` ⇒ allowed with WARNING (unverified, at your own risk)."""
    import logging

    from nanotron.npu import bootstrap

    _clear_world_size(monkeypatch)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv(bootstrap.MULTI_CARD_OVERRIDE_ENV_VAR, "1")

    records = []

    class _Recorder(logging.Handler):
        def emit(self, record):
            records.append(record)

    handler = _Recorder(level=logging.WARNING)
    bootstrap._LOGGER.addHandler(handler)
    try:
        assert bootstrap.require_single_card() == int(env["WORLD_SIZE"])
    finally:
        bootstrap._LOGGER.removeHandler(handler)

    warnings = [record.getMessage() for record in records if record.levelno >= logging.WARNING]
    assert any("MULTI-NODE" in message and "WORLD_SIZE" in message for message in warnings), warnings


# --------------------------------------------------------------------------- #
# (c) wiring: the entry point refuses BEFORE anything is installed
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
@pytest.mark.parametrize("world_size_value", ["3", "4", "8"])
def test_entry_warns_multi_card_then_installs(monkeypatch, world_size_value):
    """Single-machine world size > 2 launch: logs WARNING then continues to ``install()`` (no longer rejected)."""
    from nanotron.npu import bootstrap, entry

    monkeypatch.setenv("NANOTRON_DEVICE", "npu")
    _clear_world_size(monkeypatch)
    monkeypatch.setenv("WORLD_SIZE", world_size_value)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", world_size_value)
    monkeypatch.delenv(bootstrap.MULTI_CARD_OVERRIDE_ENV_VAR, raising=False)
    monkeypatch.delenv(entry.COVERAGE_OUT_ENV_VAR, raising=False)
    reached = _stub_install(monkeypatch)

    with _capture_warnings() as records:
        with pytest.raises(_ReachedInstall):
            entry.main(["--config-file", "unused.yaml"])

    assert reached == ["install"], f">2-card launch must continue to install() as usual, actually reached {reached}"
    warnings = _warning_messages(records)
    assert any("UNTESTED" in message or "untested" in message for message in warnings), warnings


@pytest.mark.cpu
def test_entry_refuses_multi_node_before_install(monkeypatch):
    """Multi-node launch (WORLD_SIZE=4 / LOCAL_WORLD_SIZE=2) must be rejected before ``install()``."""
    from nanotron.npu import bootstrap, entry, registry

    applied_before = registry.applied_ids()
    installed_before = bootstrap.is_installed()
    shadow_before = {
        key for key, module in list(sys.modules.items()) if bootstrap.SHIM_MARKER in getattr(module, "__dict__", {})
    }

    monkeypatch.setenv("NANOTRON_DEVICE", "npu")
    _clear_world_size(monkeypatch)
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    monkeypatch.delenv(bootstrap.MULTI_CARD_OVERRIDE_ENV_VAR, raising=False)
    monkeypatch.delenv(entry.COVERAGE_OUT_ENV_VAR, raising=False)
    reached = _stub_install(monkeypatch)

    with pytest.raises(bootstrap.NpuMultiCardUnsupported) as excinfo:
        entry.main(["--config-file", "unused.yaml"])

    assert bootstrap.MULTI_CARD_OVERRIDE_ENV_VAR in str(excinfo.value)
    assert reached == [], f"multi-node launch must not reach install(), actually reached {reached}"
    assert registry.applied_ids() == applied_before, "multi-node launch must not apply any entry"
    assert bootstrap.is_installed() == installed_before, "multi-node launch must not mark bootstrap as installed"
    shadow_after = {
        key for key, module in list(sys.modules.items()) if bootstrap.SHIM_MARKER in getattr(module, "__dict__", {})
    }
    assert (
        shadow_after == shadow_before
    ), f"multi-node launch must not load shim shadow modules: {sorted(shadow_after - shadow_before)}"


@pytest.mark.cpu
def test_entry_single_card_passes_the_guard(monkeypatch):
    """Single-card launch must continue to ``install()`` as usual (guard has zero effect on single-card)."""
    from nanotron.npu import bootstrap, entry

    monkeypatch.setenv("NANOTRON_DEVICE", "npu")
    _clear_world_size(monkeypatch)
    monkeypatch.delenv(bootstrap.MULTI_CARD_OVERRIDE_ENV_VAR, raising=False)
    monkeypatch.delenv(entry.COVERAGE_OUT_ENV_VAR, raising=False)
    reached = _stub_install(monkeypatch)

    with pytest.raises(_ReachedInstall):
        entry.main(["--config-file", "unused.yaml"])

    assert reached == ["install"], "single-card launch must enter install() as usual"


@pytest.mark.cpu
def test_entry_two_cards_pass_the_guard(monkeypatch):
    """Two-card launch (WORLD_SIZE=2 / LOCAL_WORLD_SIZE=2) must continue to ``install()`` as usual."""
    from nanotron.npu import bootstrap, entry

    monkeypatch.setenv("NANOTRON_DEVICE", "npu")
    _clear_world_size(monkeypatch)
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    monkeypatch.delenv(bootstrap.MULTI_CARD_OVERRIDE_ENV_VAR, raising=False)
    monkeypatch.delenv(entry.COVERAGE_OUT_ENV_VAR, raising=False)
    reached = _stub_install(monkeypatch)

    with pytest.raises(_ReachedInstall):
        entry.main(["--config-file", "unused.yaml"])

    assert reached == ["install"], "two-card launch must enter install() as usual"
