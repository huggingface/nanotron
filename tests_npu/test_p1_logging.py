"""W20 unit cases -- P43 / P44 / **P45** / P46 in ``nanotron.logging``.

Covered registry entries (``condition = NANOTRON_DEVICE==npu``)
----------------------------------------------------------
===========================================  ==========  ==========================================
case                                         registry id assertion points
===========================================  ==========  ==========================================
``test_log_memory_npu``                      P43         **real call** to ``log_memory``: all 4
                                                         ``torch.cuda.*`` uses (including :292
                                                         ``reset_peak_memory_stats``) work on NPU
                                                         without raising; the upstream function
                                                         raises with the same inputs
``test_log_libraries_versions_appends_torch_npu`` P44    appends a ``torch_npu version`` line after
                                                         the upstream function runs unchanged; zero
                                                         changes to the upstream import surface
``test_npu_timer``                           P45 (REPL)  ``Timers('x')`` +
                                                         ``t('a','cuda').start()/.end()/.elapsed``
                                                         go through ``torch.npu.Event``;
                                                         ``elapsed`` is still a property; REPL
                                                         fingerprint matches
``test_timers_call_coerce``                  P46         the ``"npu"`` alias maps to
                                                         ``TimerType.CUDA``; unknown strings still
                                                         raise from upstream ``TimerType()``
``test_logging_registry_audit``              P43..P46    entries registered / condition / applier /
                                                         applied
===========================================  ==========  ==========================================

Prerequisites
-------------
* An available NPU with the active backend set to NPU (``NANOTRON_DEVICE=npu``).
* ``log_memory`` / ``log_libraries_versions`` need a default process group internally
  (``log_rank(group=None)`` / ``dist.get_rank()``), so this file uses a **single-rank HCCL process
  group** (module-scoped fixture).
* **No torch / torch_npu / nanotron imports at module import time**.
"""

from __future__ import annotations

import logging as stdlib_logging
import os
import socket

import pytest

PATCH_IDS = ("P43", "P44", "P45", "P46")
APPLIER_MODULE = "nanotron.npu.patches.logging_"
REPL_IDS = ("P45",)


def _npu_available() -> bool:
    try:
        import torch_npu  # noqa: F401
    except Exception:
        return False
    try:
        import torch

        return bool(getattr(torch, "npu", None) is not None and torch.npu.is_available())
    except Exception:
        return False


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture(scope="module")
def npu_pg():
    """Single-rank HCCL process group (required by ``log_rank(group=None)`` / ``dist.get_rank()``)."""
    if not _npu_available():
        pytest.skip("NPU unavailable (torch_npu cannot be imported or torch.npu.is_available() is False)")

    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(_free_port()))

    from nanotron.npu import bootstrap

    bootstrap.install()

    import nanotron.distributed as dist
    import torch.distributed as torch_dist

    initialized_here = not torch_dist.is_initialized()
    if initialized_here:
        dist.initialize_torch_distributed()
    pg = dist.new_group(ranks=[0], backend=dist.get_backend())
    try:
        yield pg
    finally:
        if initialized_here:
            torch_dist.destroy_process_group()


@pytest.mark.npu
def test_log_memory_npu(npu_pg):
    """P43: all 4 ``torch.cuda.*`` uses in ``log_memory`` (including ``reset_peak_memory_stats``) go through NPU."""
    import nanotron.logging as nanotron_logging
    import torch
    from nanotron.logging.base import log_memory
    from nanotron.npu.patches import logging_ as npu_logging

    assert npu_logging.is_applied("P43"), "P43 not applied"
    assert getattr(log_memory, "__nanotron_npu_patch__", None) == "P43"
    assert nanotron_logging.log_memory is log_memory, "the nanotron.logging re-export must be rebound"
    import nanotron.trainer as trainer_mod

    assert trainer_mod.log_memory is log_memory, "the nanotron.trainer import-time capture must be rebound"

    # First allocate a little NPU memory so memory_allocated() is meaningful.
    probe = torch.zeros(1024, device="npu")
    assert probe.device.type == "npu"

    logger = stdlib_logging.getLogger("tests_npu.p1_logging")
    logger.setLevel(stdlib_logging.INFO)
    records = []

    class _Capture(stdlib_logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    handler = _Capture()
    logger.addHandler(handler)
    try:
        log_memory(logger=logger, msg="[P43] before")  # must not raise
    finally:
        logger.removeHandler(handler)

    assert records, "log_memory produced no log records"
    text = "\n".join(records)
    assert "[P43] before" in text
    assert "Memory usage:" in text and "Peak allocated" in text and "Peak reserved" in text, text

    # Negative: the upstream log_memory calls torch.cuda.reset_peak_memory_stats() at :292,
    # which raises on this CPU torch.
    upstream = npu_logging.UPSTREAM_TARGETS["P43"]
    with pytest.raises(Exception) as excinfo:
        upstream(logger=logger, msg="[P43] upstream")
    assert "reset_peak_memory_stats" in str(excinfo.value) or "cuda" in str(excinfo.value).lower(), str(excinfo.value)


@pytest.mark.npu
def test_log_libraries_versions_appends_torch_npu(npu_pg):
    """P44: appends a ``torch_npu version`` line after upstream runs unchanged.

    Zero changes are made to the upstream import surface.
    """
    import logging as _stdlib_logging

    import nanotron.logging as nanotron_logging
    import torch_npu
    from nanotron.logging.base import log_libraries_versions
    from nanotron.npu.patches import logging_ as npu_logging

    assert npu_logging.is_applied("P44"), "P44 not applied"
    assert getattr(log_libraries_versions, "__nanotron_npu_patch__", None) == "P44"
    assert nanotron_logging.log_libraries_versions is log_libraries_versions
    import nanotron.trainer as trainer_mod

    assert trainer_mod.log_libraries_versions is log_libraries_versions

    # Zero changes to the upstream import surface: the wrapper wraps the same function object.
    upstream = npu_logging.UPSTREAM_TARGETS["P44"]
    assert upstream.__module__ == "nanotron.logging.base"

    logger = _stdlib_logging.getLogger("tests_npu.p1_logging_versions")
    logger.setLevel(_stdlib_logging.INFO)
    records = []

    class _Capture(_stdlib_logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    handler = _Capture()
    logger.addHandler(handler)
    try:
        log_libraries_versions(logger=logger)  # must not raise
    finally:
        logger.removeHandler(handler)

    text = "\n".join(records)
    assert "Libraries versions:" in text, text[:400]
    assert (
        f"torch_npu version: {torch_npu.__version__}" in text
    ), f"must append the torch_npu version line, measured tail of text: {text[-400:]}"
    # None of the original upstream lines may be missing.
    for expected in ("nanotron version:", "torch version:", "flash-attn version:", "numpy version:"):
        assert expected in text, f"upstream log line missing: {expected}"


@pytest.mark.npu
def test_npu_timer(npu_pg):
    """P45 (REPL): ``Timers('x')`` + ``t('a','cuda').start()/.end()/.elapsed`` go through NPU events."""
    import torch
    from nanotron.logging.timers import TimerRecord, Timers, TimerType
    from nanotron.npu import fingerprint, registry
    from nanotron.npu.patches import logging_ as npu_logging

    assert npu_logging.is_applied("P45"), "P45 not applied"
    assert getattr(TimerRecord.start, "__nanotron_npu_patch__", None) == "P45"
    assert getattr(TimerRecord.end, "__nanotron_npu_patch__", None) == "P45"
    elapsed_prop = TimerRecord.__dict__["elapsed"]
    assert isinstance(elapsed_prop, property), "elapsed must still be a property"
    assert getattr(elapsed_prop.fget, "__nanotron_npu_patch__", None) == "P45"

    timers = Timers("x")
    record = timers("p1_npu_timer", "cuda", cuda_sync=False, enabled=True)
    assert record.timer_type == TimerType.CUDA
    assert Timers() is timers, "singleton semantics must be preserved"
    record.start()
    assert record.running is True
    assert record._current_start_event is not None
    assert isinstance(record._current_start_event, torch.npu.Event), type(record._current_start_event)
    record.end()
    assert record.running is False
    assert record.call_count == 1
    assert len(record._cuda_events) == 1
    start_event, end_event = record._cuda_events[0]
    assert isinstance(start_event, torch.npu.Event) and isinstance(end_event, torch.npu.Event)
    elapsed = record.elapsed
    assert isinstance(elapsed, float) and elapsed >= 0.0, elapsed
    assert record.total_time >= 0.0

    # The REPL fingerprint must match the live source (v4.1 W11b).
    spec = registry.get("P45")
    assert spec.kind == "REPL"
    matched, detail = fingerprint.check_pinned(spec.upstream_fingerprint)
    assert matched, detail
    assert spec.upstream_fingerprint == fingerprint.compute("nanotron/logging/timers.py", "TimerRecord.start")
    # blob= covers the whole file: the live fingerprints of end / elapsed share the same blob.
    for symbol in ("TimerRecord.end", "TimerRecord.elapsed"):
        assert fingerprint.compute("nanotron/logging/timers.py", symbol).split("::blob=")[1].split("::")[0] == (
            spec.upstream_fingerprint.split("::blob=")[1].split("::")[0]
        )


@pytest.mark.npu
def test_timers_call_coerce(npu_pg):
    """P46: the ``"npu"`` alias maps to ``TimerType.CUDA``; unknown strings still raise from upstream."""
    from nanotron.logging.timers import Timers, TimerType
    from nanotron.npu.patches import logging_ as npu_logging

    assert npu_logging.is_applied("P46"), "P46 not applied"
    assert getattr(Timers.__dict__["__call__"], "__nanotron_npu_patch__", None) == "P46"

    # The frozen acceptance command shape from v3 §2 W20: ``Timers('x')``
    # (upstream __new__(cls) would raise TypeError).
    timers = Timers("x")
    assert Timers() is timers, "singleton semantics must be preserved"
    installed_new = Timers.__dict__["__new__"]
    installed_new = getattr(installed_new, "__func__", installed_new)
    assert getattr(installed_new, "__nanotron_npu_patch__", None) == "P46"

    record = timers("p1_npu_alias", "npu", cuda_sync=False, enabled=False)
    assert record.timer_type == TimerType.CUDA, f'"npu" must map to TimerType.CUDA, measured {record.timer_type}'

    # Unknown strings that upstream raises ValueError for must not be swallowed.
    with pytest.raises(ValueError):
        timers("p1_bogus_timer_type", "definitely-not-a-timer", cuda_sync=False, enabled=False)

    # Run the v3 §2 W20 frozen acceptance commands verbatim (default enabled=False -> start/end are no-ops).
    t = Timers("x")
    t("p1_frozen_cmd", "cuda").start()
    t("p1_frozen_cmd", "cuda").end()
    assert isinstance(t("p1_frozen_cmd", "cuda").elapsed, float)

    # The 8 nanotron_timer(..., "cuda") call sites in trainer.py are untouched.
    import inspect

    import nanotron.trainer as trainer_mod

    source = inspect.getsource(trainer_mod)
    assert source.count("nanotron_timer(") >= 8, "unexpected nanotron_timer call site count in trainer.py"
    assert '"cuda"' in source


@pytest.mark.npu
def test_logging_registry_audit(require_npu):
    """P43 / P44 / P45 / P46 registered / condition / applier / applied."""
    from nanotron.npu import registry
    from nanotron.npu.patches import APPLIER_MODULES, applier_module_name

    for patch_id in PATCH_IDS:
        spec = registry.get(patch_id)
        assert spec is not None, f"{patch_id} is not registered"
        assert spec.condition == registry.CONDITION_NPU
        assert spec.enabled is True
        assert applier_module_name(patch_id) == APPLIER_MODULE
        assert APPLIER_MODULES[patch_id] == APPLIER_MODULE
        assert registry.is_applied(patch_id), f"{patch_id} is not applied"

    assert registry.get("P43").kind == "WRAP-PROXY"
    assert registry.get("P44").kind == "WRAP-COERCE"
    assert registry.get("P45").kind == "REPL"
    assert registry.get("P46").kind == "WRAP-COERCE"
    for patch_id in REPL_IDS:
        assert registry.get(patch_id).upstream_fingerprint

    assert registry.validate() == []
