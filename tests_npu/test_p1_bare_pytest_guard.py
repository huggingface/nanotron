"""W4 -- invariant tests for the bare ``pytest`` guard in ``tests_npu/conftest.py``.

Why this file exists
--------------------
The ``[pytest]`` section in ``pyproject.toml`` is a **dead section** (pytest only honours
``[tool.pytest.ini_options]``), and ``pyproject.toml`` is an **upstream file that must not
be modified**. So a **bare ``pytest`` run at the repository root** (no arguments) has no
inifile (rootdir = repo root) and would also collect ``tests_npu/`` -- with two
consequences:

1. collect-time ``tests_npu/conftest.py`` would insert ``<repo>`` / ``<repo>/tests`` into
   ``sys.path`` (process-level state that cannot be rolled back), **polluting** the
   collection and execution of upstream ``tests/`` in the same process;
2. collecting ``tests_npu/`` may also raise a collection error because ``flash_attn`` is
   missing.

This file proves: under a bare ``pytest`` invocation **not a single test** in ``tests_npu``
is collected and ``sys.path`` **is not touched**; supported invocations collect as usual and
**neither collection time nor ``-m cpu`` execution sets ``NANOTRON_DEVICE``** (only
``setdefault`` right before activation in ``-m npu`` / ``require_npu``).

=========================================================  ======  ============================================
Test                                                      marker  What is asserted
=========================================================  ======  ============================================
``test_decision_matrix``                                  cpu     pure decision matrix: which invocations count as
                                                                  "targeting tests_npu"
``test_conftest_has_no_unguarded_module_level_mutation``   cpu     source level: no bare ``os.environ.setdefault``
                                                                  / ``sys.path.insert`` at module level (only in
                                                                  guarded helpers)
``test_guarded_load_has_zero_side_effects``               cpu     load the real conftest as a "non-tests_npu
                                                                  invocation" => ``sys.path`` / ``NANOTRON_DEVICE``
                                                                  byte-identical + ``collect_ignore_glob == ["*"]``
                                                                  (with positive control: supported invocations
                                                                  do not set ``NANOTRON_DEVICE`` either)
``test_apply_tests_npu_env_never_sets_nanotron_device``   cpu     call the helper directly: still unset when unset,
                                                                  an explicit value is never overridden
``test_npu_fixtures_set_env_before_activation``           cpu     ``-m npu`` session / ``require_npu`` call
                                                                  ``setdefault("NANOTRON_DEVICE","npu")`` only
                                                                  before activation (never overriding an explicit
                                                                  value)
``test_bare_pytest_does_not_collect_tests_npu``           cpu     stand-in mini repo: bare ``pytest`` collects no
                                                                  ``tests_npu`` and sets no ``NANOTRON_DEVICE``
``test_supported_invocation_is_unchanged``                cpu     positive control in the same mini repo:
                                                                  ``pytest tests_npu/`` collects as usual and
                                                                  injects ``sys.path``, yet never sets
                                                                  ``NANOTRON_DEVICE`` at collection time
``test_cpu_invocation_does_not_touch_nanotron_device``    cpu     stand-in mini repo: ``-m cpu`` collection and
                                                                  execution both leave ``NANOTRON_DEVICE`` alone
                                                                  (unset stays unset, an explicit value stays)
``test_cpu_collection_does_not_import_torch_npu``         cpu     real-repo subprocess: with ``torch_npu`` blocked,
                                                                  ``pytest tests_npu/ -m cpu --collect-only``
                                                                  succeeds, zero ``torch_npu`` import attempts and
                                                                  no env var set
=========================================================  ======  ============================================

Preconditions
-------------
* every test carries the **registered** ``cpu`` marker (C21': no new markers);
* **never** run a bare ``pytest`` at the real repository root (that would collect upstream
  ``tests/``, which needs a GPU / ``flash_attn``) -- the proof runs in a **stand-in mini
  repo** under ``/tmp/opencode``, laid out like the real repo (a root ``pyproject.toml``
  with a dead ``[pytest]`` section + ``tests/`` + ``tests_npu/``) where
  ``tests_npu/conftest.py`` is a **byte-for-byte copy of the real conftest**;
* the decision function is additionally loaded straight from the real conftest path via
  ``importlib`` for pure function-level assertions.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, List

import pytest

#: tests_npu/ -> <repo>
REPO_ROOT = Path(__file__).resolve().parents[1]
CONFTEST_SOURCE = REPO_ROOT / "tests_npu" / "conftest.py"

#: Directory of the stand-in mini repo (hard rule: only allowed to write under /tmp/opencode/**).
#: Suffixed with the pid so that concurrent runs of this file (e.g. two pytest processes)
#: never delete each other's stand-in repo.
PROBE_ROOT = Path(f"/tmp/opencode/w4_bare_pytest_probe_{os.getpid()}")

UPSTREAM_RECORD_NAME = "upstream_record.json"
NPU_RECORD_NAME = "npu_record.json"
NPU_EXEC_RECORD_NAME = "npu_exec_record.json"

#: Directory of the isolated real-repo ``-m cpu --collect-only`` probe (also only /tmp/opencode/**).
CPU_ISOLATION_PROBE = Path(f"/tmp/opencode/w4_cpu_isolation_probe_{os.getpid()}")

#: Stand-in for upstream ``tests/conftest.py``: records the process state it **observes**
#: (at import time + at the end of collection).
_UPSTREAM_CONFTEST = """
import json
import os
import sys
from pathlib import Path

_OUT = Path(os.environ["W4_UPSTREAM_RECORD"])


def _snapshot(stage):
    return {
        "stage": stage,
        "nanotron_device": os.environ.get("NANOTRON_DEVICE"),
        "sys_path": list(sys.path),
    }


def _write(records):
    _OUT.write_text(json.dumps(records), encoding="utf-8")


_records = [_snapshot("conftest-import")]


def pytest_collection_finish(session):
    _records.append(_snapshot("collection-finish"))
    _write(_records)


def pytest_sessionfinish(session, exitstatus):
    _write(_records)
"""

#: Stand-in test for ``tests_npu/``: records the process state it sees at module import
#: (collection time) and at execution time.
_NPU_PROBE_TEST = """
import json
import os
import sys
from pathlib import Path

import pytest


def _record():
    Path(os.environ["W4_NPU_RECORD"]).write_text(
        json.dumps(
            {
                "nanotron_device": os.environ.get("NANOTRON_DEVICE"),
                "sys_path": list(sys.path),
            }
        ),
        encoding="utf-8",
    )


_record()


@pytest.mark.cpu
def test_npu_probe():
    Path(os.environ["W4_NPU_EXEC_RECORD"]).write_text(
        json.dumps({"nanotron_device": os.environ.get("NANOTRON_DEVICE")}),
        encoding="utf-8",
    )
    assert True
"""

#: Root ``pyproject.toml`` -- same shape as the real repo, with a **dead** ``[pytest]``
#: section (pytest only honours ``[tool.pytest.ini_options]``), so a bare run has **no
#: inifile** and rootdir = repo root.
_ROOT_PYPROJECT = """[build-system]
requires = ["setuptools"]

[pytest]
norecursedirs="tests/helpers"
"""

_TESTS_NPU_INI = """# Stand-in: the real repo's tests_npu/pytest.ini carries addopts = -n 0 (no xdist here).
[pytest]
addopts =
markers =
    npu: needs NPU
    cpu: pure CPU
"""


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def _load_real_conftest():
    """Load the real ``tests_npu/conftest.py`` as a plain module (not registered as a pytest plugin)."""
    spec = importlib.util.spec_from_file_location("w4_real_tests_npu_conftest", CONFTEST_SOURCE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _build_mini_repo() -> Path:
    """Build a stand-in mini repo shaped like the real one (``tests/`` + ``tests_npu/`` + dead ``[pytest]``)."""
    if PROBE_ROOT.exists():
        shutil.rmtree(PROBE_ROOT)
    (PROBE_ROOT / "tests").mkdir(parents=True)
    (PROBE_ROOT / "tests_npu" / "sub").mkdir(parents=True)

    (PROBE_ROOT / "pyproject.toml").write_text(_ROOT_PYPROJECT, encoding="utf-8")
    (PROBE_ROOT / "tests" / "conftest.py").write_text(_UPSTREAM_CONFTEST, encoding="utf-8")
    (PROBE_ROOT / "tests" / "test_upstream.py").write_text("def test_upstream():\n    assert True\n", encoding="utf-8")
    # A **byte-for-byte copy** of the real conftest -- the real logic is what gets tested.
    shutil.copyfile(CONFTEST_SOURCE, PROBE_ROOT / "tests_npu" / "conftest.py")
    (PROBE_ROOT / "tests_npu" / "pytest.ini").write_text(_TESTS_NPU_INI, encoding="utf-8")
    (PROBE_ROOT / "tests_npu" / "test_probe.py").write_text(_NPU_PROBE_TEST, encoding="utf-8")
    (PROBE_ROOT / "tests_npu" / "sub" / "test_sub_probe.py").write_text(_NPU_PROBE_TEST, encoding="utf-8")
    return PROBE_ROOT


def _run_pytest(args: List[str], device: str | None = None) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env.pop("NANOTRON_DEVICE", None)
    if device is not None:
        env["NANOTRON_DEVICE"] = device
    env.pop("PYTEST_ADDOPTS", None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONSAFEPATH"] = "1"  # `-m` no longer puts CWD on sys.path, so only conftest can inject it
    # Lets conftest's `_assert_cpu_session_not_activated` import nanotron during `-m cpu`
    # execution, even in an uninstalled source checkout (no editable install needed).
    src_path = str(REPO_ROOT / "src")
    env["PYTHONPATH"] = src_path + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["W4_UPSTREAM_RECORD"] = str(PROBE_ROOT / UPSTREAM_RECORD_NAME)
    env["W4_NPU_RECORD"] = str(PROBE_ROOT / NPU_RECORD_NAME)
    env["W4_NPU_EXEC_RECORD"] = str(PROBE_ROOT / NPU_EXEC_RECORD_NAME)
    return subprocess.run(
        [sys.executable, "-m", "pytest", *args, "-p", "no:cacheprovider"],
        cwd=str(PROBE_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )


def _read_json(path: Path) -> Any:
    assert path.is_file(), f"the probe did not write {path}"
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# (a) pure decision matrix
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
def test_decision_matrix():
    """Decision matrix of ``invocation_targets_tests_npu`` (the decision must **lean towards "yes"**).

    "yes" => keep the historic behaviour (collect + env side effects); "no" => refuse to
    collect + zero side effects.
    """
    conftest = _load_real_conftest()
    decide = conftest.invocation_targets_tests_npu
    tests_npu = conftest.TESTS_NPU_DIR
    repo = conftest.REPO_ROOT

    targeting = [
        (["tests_npu/", "-m", "cpu"], repo),
        (["tests_npu"], repo),
        (["tests_npu/test_p1_coverage.py"], repo),
        (["tests_npu/test_p1_coverage.py::test_x[param]"], repo),
        (["--rootdir=tests_npu"], repo),
        (["-c", "tests_npu/pytest.ini"], repo),
        ([str(tests_npu)], repo),
        (["tests_npu/", "tests/"], repo),
        (["-k", "tests_npu"], repo),  # a false positive is the **safe** direction (falls back to historic behaviour)
        ([], tests_npu),
        (["-q", "-m", "cpu"], tests_npu),
    ]
    not_targeting = [
        ([str(repo)], repo),  # bare pytest: pytest passes the invocation directory as the only argument
        (["."], repo),
        (["./"], repo),
        (["tests/"], repo),
        (["tests/test_x.py::test_y"], repo),
        (["-q", "-m", "cpu"], repo),
        ([], repo),
    ]

    problems: List[str] = []
    for args, invocation_dir in targeting:
        if decide(args, invocation_dir) is not True:
            problems.append(f"must be judged 'targets tests_npu': args={args} dir={invocation_dir}")
    for args, invocation_dir in not_targeting:
        if decide(args, invocation_dir) is not False:
            problems.append(f"must be judged 'does not target tests_npu': args={args} dir={invocation_dir}")
    assert not problems, "decision matrix violations: " + "; ".join(problems)


# --------------------------------------------------------------------------- #
# (b) static proof: no unguarded module-level mutation left
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
def test_conftest_has_no_unguarded_module_level_mutation():
    """Source level: no direct ``os.environ.setdefault`` / ``sys.path.insert`` at module level.

    Side effects are only allowed inside the guarded helper (``_apply_tests_npu_env``) and
    are authoritatively re-checked by ``pytest_configure`` against ``config.args``.
    """
    tree = ast.parse(CONFTEST_SOURCE.read_text(encoding="utf-8"), filename=str(CONFTEST_SOURCE))

    offenders: List[str] = []
    for node in tree.body:  # only **module-level** statements (side effects live in helpers)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        for inner in ast.walk(node):
            if not isinstance(inner, ast.Call):
                continue
            func = inner.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
            if name == "setdefault" and isinstance(func, ast.Attribute):
                offenders.append(f"module-level os.environ.setdefault: {ast.dump(inner)}")
            elif (
                name == "insert"
                and isinstance(func, ast.Attribute)
                and isinstance(func.value, ast.Attribute)
                and getattr(func.value, "attr", None) == "path"
            ):
                offenders.append(f"module-level sys.path.insert: {ast.dump(inner)}")
    assert not offenders, "conftest must have no unguarded module-level env side effects: " + "; ".join(offenders)

    # The guard itself must be present: collect_ignore_glob + pytest_configure + decision function.
    names = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    assert {"pytest_configure", "invocation_targets_tests_npu", "_apply_tests_npu_env"} <= names, sorted(names)
    assigned = {
        target.id
        for node in tree.body
        if isinstance(node, (ast.Assign, ast.AnnAssign))
        for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
        if isinstance(target, ast.Name)
    }
    assert "collect_ignore_glob" in assigned, sorted(assigned)


@pytest.mark.cpu
def test_guarded_load_has_zero_side_effects(monkeypatch):
    """Loading the real conftest with a "non-tests_npu invocation" argv => **zero** process-level side effects.

    This is the primary evidence on the ``sys.path`` axis (in the stand-in mini repo pytest
    itself inserts rootdir and the test directories into ``sys.path``, so there we cannot use
    "does some path appear" to tell who inserted it).
    """
    import sys as _sys

    # ---- negative control: the invocation does not point at tests_npu ----
    before_path = list(_sys.path)
    before_device = os.environ.get("NANOTRON_DEVICE")
    monkeypatch.setattr(_sys, "argv", ["pytest", str(REPO_ROOT)], raising=True)
    guarded = _load_real_conftest()

    assert guarded._ARGV_DECISION is False
    assert guarded._GUARDED is True
    assert guarded.collect_ignore_glob == ["*"], "an unsupported invocation must keep this directory uncollected"
    assert list(_sys.path) == before_path, "a guarded load must not touch sys.path"
    assert os.environ.get("NANOTRON_DEVICE") == before_device, "a guarded load must not set NANOTRON_DEVICE"
    assert guarded._APPLIED_SYS_PATH == []

    # ---- positive control: the same conftest collects as usual for a "targets tests_npu"
    # invocation, and still does not set env ----
    monkeypatch.setattr(_sys, "argv", ["pytest", "tests_npu/", "-m", "cpu"], raising=True)
    enabled = _load_real_conftest()
    assert enabled._ARGV_DECISION is True
    assert enabled._GUARDED is False
    assert enabled.collect_ignore_glob == [], "a supported invocation must collect as usual"
    assert os.environ.get("NANOTRON_DEVICE") == before_device, (
        "collection for a supported invocation must not set/override NANOTRON_DEVICE either "
        "(setdefault only before activation in `-m npu` / `require_npu`)"
    )


@pytest.mark.cpu
def test_apply_tests_npu_env_never_sets_nanotron_device(monkeypatch):
    """Call the helper directly: still does not set env when unset; an explicit user value is not overridden."""
    conftest = _load_real_conftest()

    monkeypatch.delenv("NANOTRON_DEVICE", raising=False)
    conftest._apply_tests_npu_env()
    assert (
        "NANOTRON_DEVICE" not in os.environ
    ), "_apply_tests_npu_env must not set NANOTRON_DEVICE (a pure CPU host must not be forced onto the NPU backend)"

    monkeypatch.setenv("NANOTRON_DEVICE", "cuda")
    conftest._apply_tests_npu_env()
    assert os.environ["NANOTRON_DEVICE"] == "cuda", "the helper must not override an explicit NANOTRON_DEVICE"

    monkeypatch.setenv("NANOTRON_DEVICE", "npu")
    conftest._apply_tests_npu_env()
    assert os.environ["NANOTRON_DEVICE"] == "npu"


class _FakeConfig:
    def __init__(self, markexpr: str) -> None:
        self._markexpr = markexpr

    def getoption(self, name: str, default=None):
        return self._markexpr if name == "markexpr" else default


class _FakeRequest:
    def __init__(self, markexpr: str) -> None:
        self.config = _FakeConfig(markexpr)


@pytest.mark.cpu
def test_npu_fixtures_set_env_before_activation(monkeypatch):
    """E02 semantics preserved: the `-m npu` session fixture / `require_npu` setdefault npu before activation,
    without overriding an explicit value."""
    conftest = _load_real_conftest()

    # ---- `-m npu` session fixture: env is filled in before ensure_hccl -> activate ----
    for initial, expected in ((None, "npu"), ("cuda", "cuda")):
        monkeypatch.delenv("NANOTRON_DEVICE", raising=False)
        if initial is not None:
            monkeypatch.setenv("NANOTRON_DEVICE", initial)
        order: List[Any] = []
        monkeypatch.setattr(conftest, "npu_available", lambda: True)
        monkeypatch.setattr(
            conftest,
            "ensure_hccl_npu_socket_port_range",
            lambda: order.append("hccl") or "20000-20127",
        )
        monkeypatch.setattr(
            conftest,
            "activate_npu_bootstrap",
            lambda: order.append(("activate", os.environ.get("NANOTRON_DEVICE"))),
        )
        gen = conftest._npu_bootstrap_session.__wrapped__(_FakeRequest("npu"))
        try:
            next(gen)
            assert os.environ.get("NANOTRON_DEVICE") == expected, (
                f"the session fixture should have env {expected!r} before activation, "
                f"observed {os.environ.get('NANOTRON_DEVICE')!r}"
            )
            assert order == ["hccl", ("activate", expected)], order
            with pytest.raises(StopIteration):
                next(gen)
        finally:
            # setdefault inside the fixture mutates os.environ directly, which monkeypatch does
            # not track; restore it by hand so the NPU default backend does not leak into later
            # `-m cpu` tests.
            if initial is None:
                os.environ.pop("NANOTRON_DEVICE", None)
            else:
                os.environ["NANOTRON_DEVICE"] = initial

    # ---- require_npu fixture: setdefault first, then activate ----
    for initial, expected in ((None, "npu"), ("cuda", "cuda")):
        monkeypatch.delenv("NANOTRON_DEVICE", raising=False)
        if initial is not None:
            monkeypatch.setenv("NANOTRON_DEVICE", initial)
        calls: List[Any] = []
        monkeypatch.setattr(conftest, "npu_available", lambda: True)
        monkeypatch.setattr(
            conftest,
            "activate_npu_bootstrap",
            lambda: calls.append(os.environ.get("NANOTRON_DEVICE")),
        )
        try:
            assert conftest.require_npu.__wrapped__() is True
            assert calls == [expected], f"require_npu should have env {expected!r} when activating, observed {calls}"
        finally:
            if initial is None:
                os.environ.pop("NANOTRON_DEVICE", None)
            else:
                os.environ["NANOTRON_DEVICE"] = initial


# --------------------------------------------------------------------------- #
# (c) stand-in end-to-end: bare pytest vs. supported invocation
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
def test_bare_pytest_does_not_collect_tests_npu():
    """A bare ``pytest`` run (no arguments) in the stand-in mini repo => ``tests_npu`` collects
    nothing and no env-var side effects.

    It asserts the world **upstream ``tests/conftest.py`` sees**: that file records
    ``NANOTRON_DEVICE`` at import time and at the end of collection (for the ``sys.path`` axis
    see ``test_guarded_load_has_zero_side_effects`` -- pytest itself inserts rootdir / the
    test directories into ``sys.path``, so here "does some path appear" cannot tell who
    inserted it).
    """
    _build_mini_repo()

    proc = _run_pytest(["--collect-only", "-q"])
    assert proc.returncode == 0, f"bare pytest must exit successfully:\n{proc.stdout}\n{proc.stderr}"

    collected = [line.strip() for line in proc.stdout.splitlines() if "::" in line]
    assert collected, f"bare pytest must still collect upstream tests/:\n{proc.stdout}"
    assert all("tests_npu" not in line for line in collected), f"tests_npu must not be collected: {collected}"
    assert any("test_upstream.py::test_upstream" in line for line in collected), collected

    records = _read_json(PROBE_ROOT / UPSTREAM_RECORD_NAME)
    stages = {record["stage"]: record for record in records}
    assert {"conftest-import", "collection-finish"} <= set(stages), records
    for stage, record in stages.items():
        assert record["nanotron_device"] is None, f"{stage}: bare pytest must not set NANOTRON_DEVICE: {record}"

    # The tests_npu probe test was never imported => no record file.
    assert not (PROBE_ROOT / NPU_RECORD_NAME).exists(), "tests_npu tests must not be imported"


@pytest.mark.cpu
def test_supported_invocation_is_unchanged():
    """Positive control: ``python -m pytest tests_npu/`` collects as usual and injects ``sys.path``
    as usual, but does not set env at collection time.

    Without this positive control the "zero side effects" test above could just be **doing
    nothing** instead of "doing nothing only for unsupported invocations".
    """
    _build_mini_repo()

    proc = _run_pytest(["tests_npu/", "--collect-only", "-q"])
    assert proc.returncode == 0, f"a supported invocation must exit successfully:\n{proc.stdout}\n{proc.stderr}"

    collected = [line.strip() for line in proc.stdout.splitlines() if "::" in line]
    assert any("test_probe.py::test_npu_probe" in line for line in collected), collected
    assert any(
        "sub/test_sub_probe.py::test_npu_probe" in line for line in collected
    ), f"sub-directories of tests_npu must be collected as usual: {collected}"

    record = _read_json(PROBE_ROOT / NPU_RECORD_NAME)
    assert (
        record["nanotron_device"] is None
    ), f"collection must not set NANOTRON_DEVICE (-m cpu pure-CPU host gate): {record}"
    assert str(PROBE_ROOT) in record["sys_path"], f"a supported invocation must inject <repo>: {record['sys_path']}"
    assert (
        str(PROBE_ROOT / "tests") in record["sys_path"]
    ), f"a supported invocation must inject <repo>/tests: {record['sys_path']}"
    assert not (PROBE_ROOT / NPU_EXEC_RECORD_NAME).exists(), "collect-only must not execute test bodies"


@pytest.mark.cpu
def test_cpu_invocation_does_not_touch_nanotron_device():
    """Neither collection nor execution of ``-m cpu`` may set or override ``NANOTRON_DEVICE``."""
    # ---- env unset: stays unset during collection and execution ----
    _build_mini_repo()
    proc = _run_pytest(["tests_npu/", "-m", "cpu", "-q"])
    assert proc.returncode == 0, f"`-m cpu` must exit successfully:\n{proc.stdout}\n{proc.stderr}"

    collection_record = _read_json(PROBE_ROOT / NPU_RECORD_NAME)
    execution_record = _read_json(PROBE_ROOT / NPU_EXEC_RECORD_NAME)
    assert (
        collection_record["nanotron_device"] is None
    ), f"`-m cpu` collection must not set NANOTRON_DEVICE: {collection_record}"
    assert (
        execution_record["nanotron_device"] is None
    ), f"`-m cpu` execution must not set NANOTRON_DEVICE: {execution_record}"

    # ---- explicit user value: must not be overridden during collection or execution ----
    _build_mini_repo()
    proc = _run_pytest(["tests_npu/", "-m", "cpu", "-q"], device="cuda")
    assert proc.returncode == 0, f"`-m cpu` (explicit cuda) must exit successfully:\n{proc.stdout}\n{proc.stderr}"
    collection_record = _read_json(PROBE_ROOT / NPU_RECORD_NAME)
    execution_record = _read_json(PROBE_ROOT / NPU_EXEC_RECORD_NAME)
    assert collection_record["nanotron_device"] == "cuda", collection_record
    assert execution_record["nanotron_device"] == "cuda", execution_record


#: Isolated real-repo ``-m cpu --collect-only`` probe: a sitecustomize on PYTHONPATH blocks
#: ``torch_npu`` (and records import attempts / process env / sys.modules state). No
#: repository file is touched.
_CPU_ISOLATION_SITECUSTOMIZE = """
import atexit
import json
import os
import sys

_ATTEMPTS = []


class _BlockTorchNpu:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "torch_npu" or fullname.startswith("torch_npu."):
            _ATTEMPTS.append(fullname)
            raise ImportError("torch_npu is blocked by the W4 CPU-isolation probe")
        return None


sys.meta_path.insert(0, _BlockTorchNpu())


def _dump():
    out = os.environ.get("W4_CPU_ISOLATION_RECORD")
    if not out:
        return
    payload = {
        "nanotron_device": os.environ.get("NANOTRON_DEVICE"),
        "torch_npu_attempts": list(_ATTEMPTS),
        "torch_npu_in_sys_modules": "torch_npu" in sys.modules,
    }
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)


atexit.register(_dump)
"""


@pytest.mark.cpu
def test_cpu_collection_does_not_import_torch_npu():
    """Real repo ``-m cpu --collect-only`` must succeed in an interpreter where ``torch_npu`` is blocked.

    Anti-regression: module-level imports must not pull ``torch_npu``, and conftest must not
    set ``NANOTRON_DEVICE`` at collection time. No real network / NPU is involved.
    """
    if CPU_ISOLATION_PROBE.exists():
        shutil.rmtree(CPU_ISOLATION_PROBE)
    CPU_ISOLATION_PROBE.mkdir(parents=True)
    (CPU_ISOLATION_PROBE / "sitecustomize.py").write_text(_CPU_ISOLATION_SITECUSTOMIZE, encoding="utf-8")
    record_path = CPU_ISOLATION_PROBE / "record.json"

    env = dict(os.environ)
    env.pop("NANOTRON_DEVICE", None)
    env.pop("PYTEST_ADDOPTS", None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    # On a host without torch_npu, torch does not autoload that backend; on a verification
    # machine that does have torch_npu, the same official switch simulates "no backend
    # entry point" behaviour.
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(CPU_ISOLATION_PROBE) + (os.pathsep + existing_pythonpath if existing_pythonpath else "")
    env["W4_CPU_ISOLATION_RECORD"] = str(record_path)

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "tests_npu/",
            "-m",
            "cpu",
            "--collect-only",
            "-q",
            "-p",
            "no:cacheprovider",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert (
        proc.returncode == 0
    ), f"with torch_npu blocked, `-m cpu --collect-only` must succeed:\n{proc.stdout}\n{proc.stderr}"

    collected = [line.strip() for line in proc.stdout.splitlines() if "::" in line]
    assert collected, f"`-m cpu --collect-only` must collect tests:\n{proc.stdout}"
    assert any("test_p1_platform.py::test_decision_function_over_triples" in line for line in collected), collected[
        :20
    ]

    record = _read_json(record_path)
    assert record["nanotron_device"] is None, f"`-m cpu --collect-only` must not set NANOTRON_DEVICE: {record}"
    assert (
        record["torch_npu_attempts"] == []
    ), f"`-m cpu` collection-time module imports must not attempt to import torch_npu: {record['torch_npu_attempts']}"
    assert record["torch_npu_in_sys_modules"] is False, f"`-m cpu` collection must not load torch_npu: {record}"
