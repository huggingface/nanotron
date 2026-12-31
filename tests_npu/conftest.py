"""pytest fixtures and sys.path conventions for tests_npu/.

**This file only affects `tests_npu/`; the collection and behaviour of upstream `tests/`
are untouched.**
pytest loads conftest.py only from the argument directories and their ancestors (up to
confcutdir/rootdir); this directory ships its own `tests_npu/pytest.ini` with
rootdir = tests_npu/, so this file is never triggered by `pytest tests/` and does not
change the semantics of upstream `tests/pytest.ini` (`-n 35`).

Bare `pytest` guard (W4)
------------------------
The `[pytest]` section in `pyproject.toml` is a **dead section** (pytest only honours
`[tool.pytest.ini_options]`), and `pyproject.toml` is an **upstream file that must not be
modified** => a **bare `pytest` run at the repository root** (no arguments) has no
inifile (rootdir = repo root) and would also pull `tests_npu/` into collection. Two
consequences:

1. this file would insert `<repo>` / `<repo>/tests` into `sys.path` at collection time
   (process-level state that cannot be rolled back), which **pollutes** the collection and
   execution of upstream `tests/` in the same process;
2. modules such as `tests_npu/test_p2_position_ids.py` may produce a collection error at
   collection time because `flash_attn` is missing (you must use
   `python -m pytest tests_npu/`, CWD=repo root, `unset PYTEST_ADDOPTS`).

This file therefore **first decides "does this invocation target `tests_npu`"**
(:func:`invocation_targets_tests_npu`, first from argv, then authoritatively re-checked in
`pytest_configure(config)` via `config.args` / `config.invocation_params.dir`). When the
invocation does **not** target `tests_npu`: it sets `collect_ignore_glob` so that **no
test at all** in this directory is collected, **skips** the `sys.path` setup entirely and
emits a warning explaining the reason and the correct invocation. Supported invocations
(`python -m pytest tests_npu/ -m cpu` / `-m npu` / a single file / CWD=tests_npu) keep
their collection behaviour unchanged; collection time never sets `NANOTRON_DEVICE`, so
`-m cpu` can run on a pure CPU host without `torch_npu` / CANN.

Hard rule (C19', identical in four places)
------------------------------------------
> **You must go through an entry point + explicitly set `NANOTRON_DEVICE=npu`** (criterion
> C19', same wording in `docs/ascend_npu_training.md`, `examples/npu/README.md`, this file
> and `examples/npu/*.sh`).

* **Must go through an entry point**: only five sanctioned activation points load NPU
  support -- (1) the top-of-file hook in `run_train.py` / `run_generate.py`
  (2) `python -m nanotron.npu.entry` / `generate_entry` (torchrun uses `-m`, a script path
  would lose the shim / patches with the new interpreter) (3) this file
  `tests_npu/conftest.py` (lazy `bootstrap.install()` inside `-m npu` / `require_npu`)
  (4) the out-of-repo driver `run_bundle.py --require-npu` (5) ad-hoc
  `python -c "from nanotron.npu import bootstrap; bootstrap.install(); ..."`;
  a **bare `import nanotron` does not activate** (missing the entry point = upstream base
  behaviour: `ModuleNotFoundError` when `flash_attn` is missing, no silent downgrade).
* **Must explicitly set `NANOTRON_DEVICE=npu`**: going through an entry point without
  setting that env var (or with a value other than `npu`) => the entry point fails fast
  (`NpuExplicitOptInRequired`, before any shim / patch is installed); with
  `NANOTRON_DEVICE=cuda` `install()` is a pure no-op.
* This file is sanctioned activation point (2); it **is not an exception to the rule**:
  at collection time it only extends `sys.path`, does not set `NANOTRON_DEVICE` and never
  installs; only a real `bootstrap.install()` inside `-m npu` / `require_npu` counts as
  "went through the entry point", and only those two places call
  `os.environ.setdefault("NANOTRON_DEVICE", "npu")` before activation (never overriding a
  value the user passed explicitly).

Activation rules (v4.1 V4-04: lazy activation)
-----------------------------------------------
* At module level / collection time, **only** `<repo>` and `<repo>/tests` are inserted
  into `sys.path`; `NANOTRON_DEVICE` is **not set** and nothing is activated:
  `bootstrap.install()` never runs at module level / collection time. Hence `-m cpu` runs
  on a pure CPU host without `torch_npu` / CANN and never switches this process's default
  backend to NPU.
* Activation happens in exactly two places (`os.environ.setdefault("NANOTRON_DEVICE",
  "npu")` right before activation, never overriding an explicit user value):
  1. `-m npu` (session-scoped autouse fixture, only when the `-m` expression selects `npu`
     and does not contain `cpu`);
  2. the `require_npu` fixture (when a single test explicitly asks for NPU).
* `-m cpu` **never installs and never sets `NANOTRON_DEVICE`**: at session end
  `_assert_cpu_session_not_activated` asserts `bootstrap.is_installed() is False` /
  `registry.applied_ids() == ()` / that `sys.modules` holds no shim shadow module.
* `--collect-only` runs no fixture -> zero environment side effects and zero NPU usage at
  collection time.

HCCL socket port (multi-process on a single host)
-------------------------------------------------
* The HCCL NPU network adapter socket listens on **16666** by default; when two ranks bind
  the same IP of the same card, the second `hcclCommInitRootInfoConfig` reports
  `error code is 7 (resource unavailable)` / `Communication_Error_Bind_IP_Port(EI0020)`
  (the HCCL error itself asks you to configure a port range via
  `HCCL_NPU_SOCKET_PORT_RANGE`).
* Therefore a **multi-process NPU session must set that variable before any
  `init_process_group`**: :func:`ensure_hccl_npu_socket_port_range` is called only in the
  `-m npu` session fixture (**never in `-m cpu`, never at module import time**, so it can
  never leak into a CUDA process), and `test_tied_weights_determinism.py::_launch` calls
  it once more explicitly **before** `mp.spawn` (`spawn` starts a new interpreter, but
  `os.environ` is inherited).
* The port window is derived from the pid (`>= 64` ports), avoiding both the default 16666
  and concurrent jobs.

Runtime replacement of upstream `available_gpus()` (W22)
--------------------------------------------------------
* Upstream `tests/helpers/utils.py::available_gpus()` uses `torch.cuda.is_available()` /
  `torch.cuda.get_device_properties()` and **always returns 0** on an NPU host (R1 forbids
  modifying that file).
* This directory provides the `upstream_available_gpus_on_npu` fixture: with
  `pytest.MonkeyPatch` it **temporarily** swaps `helpers.utils.available_gpus` for
  `visible_npu_device_count` (`torch.npu.device_count()`); function scope ->
  **automatic restore** at test teardown.
* The fixture is visible only inside `tests_npu/` (pytest loads conftest only from the
  argument directory and its ancestors); upstream `tests/` collection and behaviour are
  unaffected.
* What gets replaced is `helpers.utils` (`tests/` has no `__init__.py`, so imports are flat
  only), **not** `nanotron.tests.helpers.utils` -- the latter is not importable in this
  repository.

sys.path conventions
--------------------
* `<repo>`        -- lets `import nanotron` / `import examples.*` resolve even in an
                     uninstalled checkout (normally the editable install already points at
                     `<repo>/src`).
* `<repo>/tests`  -- upstream tests use flat imports such as
                     `from helpers.distributed_tensor import ...` (`tests/` has no
                     `__init__.py`, pytest's prepend mode puts `tests/` itself into
                     sys.path). To reuse upstream helpers from this directory the same path
                     must be added, otherwise `import helpers` raises ModuleNotFoundError.
"""

from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path
from typing import Iterable, List, Sequence

import pytest

# tests_npu/conftest.py -> tests_npu -> <repo>
TESTS_NPU_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_NPU_DIR.parent
UPSTREAM_TESTS_DIR = REPO_ROOT / "tests"

# Single-wording constant for the C19' rule shared by four places (**a pure string: it
# takes part in no runtime logic / changes no behaviour**): same phrasing as
# docs/ascend_npu_training.md, examples/npu/README.md and examples/npu/*.sh.
NPU_OPT_IN_WORDING = (
    "must go through an entry point + must explicitly set NANOTRON_DEVICE=npu"
    " (entry points = python -m nanotron.npu.entry / tests_npu/conftest.py / "
    "out-of-repo driver run_bundle.py --require-npu / ad-hoc bootstrap.install(); "
    "a bare import nanotron does not activate)"
)


# --------------------------------------------------------------------------- #
# W4 -- bare `pytest` guard: does this invocation target tests_npu?
# --------------------------------------------------------------------------- #
#
# The decision must **lean towards "yes"** (better to keep the existing behaviour than to
# break a supported invocation): only when **no** argument points at tests_npu **and** the
# invocation directory is not inside tests_npu do we conclude "not targeting tests_npu",
# thereby blocking collection and skipping the environment side effects.

#: Hint about supported invocations (used in the warning text).
SUPPORTED_INVOCATION = (
    "cd <repo-root> && unset PYTEST_ADDOPTS && python -m pytest tests_npu/ -m cpu  "
    "(NPU: NANOTRON_DEVICE=npu python -m pytest tests_npu/ -m npu)"
)


def _path_candidates(args: Iterable[str], invocation_dir: Path) -> List[Path]:
    """Every **path-like** token of ``args``, resolved against ``invocation_dir``.

    * a token starting with ``-`` is a flag; only its ``--flag=value`` payload is considered
      (so ``--rootdir=tests_npu`` / ``-c=tests_npu/pytest.ini`` still count as "targets");
    * a node id is reduced to its file part (``tests_npu/test_x.py::test_y[param]``
      -> ``tests_npu/test_x.py``).
    """
    candidates: List[Path] = []
    for raw in args:
        token = str(raw)
        if not token:
            continue
        if token.startswith("-"):
            if "=" not in token:
                continue
            token = token.split("=", 1)[1]
        token = token.split("::", 1)[0]
        if not token:
            continue
        path = Path(token)
        if not path.is_absolute():
            path = Path(invocation_dir) / path
        candidates.append(path)
    return candidates


def _is_inside_tests_npu(path: Path) -> bool:
    try:
        resolved = path.resolve()
    except OSError:  # pragma: no cover - defensive (unresolvable path)
        resolved = path
    return resolved == TESTS_NPU_DIR or TESTS_NPU_DIR in resolved.parents


def invocation_targets_tests_npu(args: Sequence[str], invocation_dir: Path) -> bool:
    """True when this pytest invocation actually targets ``tests_npu``.

    Rules (deliberately conservative -- an unknown invocation keeps today's behaviour):

    1. any path-like argument that resolves to ``tests_npu`` or below  -> ``True``
       (``tests_npu/``, ``tests_npu/test_x.py``, ``tests_npu/test_x.py::test_y``,
       ``--rootdir=tests_npu`` ...);
    2. path-like arguments exist but **none** mentions ``tests_npu``  -> ``False``
       (``pytest tests/``, bare ``pytest`` at the repo root -- pytest passes the invocation
       directory as the single argument);
    3. **no** path-like argument at all (``pytest -q -m cpu``) -> ``True`` only when the
       invocation directory itself is ``tests_npu`` or below.
    """
    candidates = _path_candidates(args, invocation_dir)
    if any(_is_inside_tests_npu(candidate) for candidate in candidates):
        return True
    if candidates:
        return False
    return _is_inside_tests_npu(Path(invocation_dir))


#: ``collect_ignore_glob`` is the mechanism that keeps this directory out of a bare run.
#: ``["*"]`` makes pytest skip **every** entry below ``tests_npu`` (files *and* sub-dirs);
#: ``[]`` (the default) is today's behaviour and leaves collection untouched.
collect_ignore_glob: List[str] = []

#: What this module changed in the process, so a late authoritative re-check can undo it.
_APPLIED_SYS_PATH: List[str] = []
_GUARDED = False
_WARNED = False


def _apply_tests_npu_env() -> None:
    """Insert ``<repo>`` / ``<repo>/tests`` into ``sys.path`` (and touch nothing else).

    The only collection-time side effect of this conftest.  It never sets
    ``NANOTRON_DEVICE`` -- the NPU backend default is applied lazily, only right before
    ``bootstrap.install()`` inside the ``-m npu`` session fixture / :func:`require_npu`
    fixture (and never overrides an explicit operator value).  This keeps ``-m cpu``
    runnable on a host without ``torch_npu`` / CANN.

    The side effect is **revertible** (:func:`_revert_tests_npu_env`) so that an
    authoritative re-check in :func:`pytest_configure` can still undo it when the
    invocation turns out not to target ``tests_npu``.
    """
    for candidate in (REPO_ROOT, UPSTREAM_TESTS_DIR):
        path = str(candidate)
        if path not in sys.path:  # insert only when missing, to avoid order drift from duplicates.
            sys.path.insert(0, path)
            _APPLIED_SYS_PATH.append(path)


def _revert_tests_npu_env() -> None:
    """Undo **only** what :func:`_apply_tests_npu_env` added (``sys.path`` entries)."""
    for path in reversed(_APPLIED_SYS_PATH):
        try:
            sys.path.remove(path)
        except ValueError:  # pragma: no cover - someone else already removed it
            pass
    _APPLIED_SYS_PATH.clear()


def _warn_once(message: str) -> None:
    global _WARNED

    if _WARNED:
        return
    _WARNED = True
    warnings.warn(message, UserWarning, stacklevel=2)


def _guard_bare_pytest(reason: str) -> None:
    """Refuse to be collected and undo / skip every process-level side effect."""
    global _GUARDED

    _GUARDED = True
    collect_ignore_glob[:] = ["*"]
    _revert_tests_npu_env()
    _warn_once(
        "tests_npu/conftest.py: this pytest invocation does not target tests_npu "
        f"({reason}); tests_npu is NOT collected and sys.path was not touched "
        "(NANOTRON_DEVICE is never set at collection time), so the upstream tests/ in the "
        f"same process stay unpolluted. Supported invocation: {SUPPORTED_INVOCATION}"
    )


def _enable_tests_npu(reason: str = "") -> None:
    """Restore the historical behaviour (collect + env / sys.path side effects)."""
    global _GUARDED

    _GUARDED = False
    collect_ignore_glob[:] = []
    _apply_tests_npu_env()
    if reason:
        _warn_once(f"tests_npu/conftest.py: tests_npu collection re-enabled ({reason}).")


# module-level decision (argv view) -- pytest has no `config` yet when it imports this
# file, so use `sys.argv` here; `pytest_configure` then authoritatively re-checks with
# `config.args` (**including the PYTEST_ADDOPTS expansion**) and
# `config.invocation_params.dir`, rolling back / redoing the side effects above as needed.
_ARGV_DECISION = invocation_targets_tests_npu(sys.argv[1:], Path.cwd())
if _ARGV_DECISION:
    _apply_tests_npu_env()
else:
    _guard_bare_pytest("no argument of this invocation points at tests_npu")


def pytest_configure(config) -> None:
    """Authoritative re-check with the real ``config`` (historic hook: fires even when this
    conftest is imported *during* collection, which is exactly the bare-`pytest` case)."""
    try:
        args = [str(arg) for arg in getattr(config, "args", []) or []]
        invocation_dir = Path(str(getattr(getattr(config, "invocation_params", None), "dir", Path.cwd())))
    except Exception:  # pragma: no cover - defensive: an exotic config must never break pytest
        return
    decision = invocation_targets_tests_npu(args, invocation_dir)
    if decision and not _ARGV_DECISION:
        _enable_tests_npu(f"config.args={args}")
    elif not decision and _ARGV_DECISION:
        _guard_bare_pytest(f"config.args={args}")
    elif not decision:
        _warn_once(
            "tests_npu/conftest.py: this pytest invocation does not target tests_npu "
            f"(config.args={args}); tests_npu is NOT collected, sys.path was not touched "
            "and NANOTRON_DEVICE is never set at collection time. "
            f"Supported invocation: {SUPPORTED_INVOCATION}"
        )


def npu_available() -> bool:
    """Whether this machine has a **usable** NPU runtime environment.

    Decision = `torch_npu` is importable **and** `torch.npu.is_available()` is true.
    Any exception during probing is treated as "unavailable" (`import torch_npu` may raise
    OSError instead of ImportError when the wheel is missing / CANN is broken, and a torch
    build may lack the `npu` submodule).

    Note: this function is a **hardware availability** probe; it does not describe the
    active backend of the current process, which is decided by `nanotron.npu.device`
    (`NANOTRON_DEVICE`).
    """
    try:
        import torch_npu  # noqa: F401  (importing it registers torch.npu)
    except Exception:
        return False
    try:
        import torch

        npu_module = getattr(torch, "npu", None)
        if npu_module is None:
            return False
        return bool(npu_module.is_available())
    except Exception:
        return False


def visible_npu_device_count() -> int:
    """Number of NPU cards **actually visible** to this process (`torch.npu.device_count()`).

    Difference from :func:`npu_available`: the latter answers "can NPU be used", this one
    answers "how many cards are usable". Any exception (missing wheel / broken CANN / no
    `torch.npu` submodule) yields 0 -- callers (the tied-weights tests) use that to
    `pytest.skip` and report the observed card count instead of fabricating a failure.
    """
    try:
        import torch
        import torch_npu  # noqa: F401  (importing it registers torch.npu)
    except Exception:
        return 0
    npu_module = getattr(torch, "npu", None)
    if npu_module is None:
        return 0
    try:
        return int(npu_module.device_count())
    except Exception:
        return 0


def activate_npu_bootstrap() -> None:
    """One of the five sanctioned activation points (v4.1 V4-03 (2)): explicitly trigger
    `bootstrap.install()`.

    Called only inside `-m npu` / `require_npu`; idempotent, repeated calls have no side
    effects.
    """
    from nanotron.npu import bootstrap

    bootstrap.install()


#: Number of HCCL NPU socket ports reserved per session (HCCL wants a **range** for
#: multi-process on a single host, `>= 64`).
HCCL_NPU_SOCKET_PORT_WINDOW = 128
#: Lower bound of the port base: **above** the HCCL default 16666, so the window can never
#: collide with it.
_HCCL_PORT_BASE_FLOOR = 20000
#: pid-derived spread -> base in [20000, 31999], window upper bound <= 32127
#: (below the usual ephemeral lower bound 32768, and a different pid means no collision
#: with concurrent jobs).
_HCCL_PORT_BASE_SPAN = 12000

HCCL_NPU_SOCKET_PORT_RANGE_ENV_VAR = "HCCL_NPU_SOCKET_PORT_RANGE"


def ensure_hccl_npu_socket_port_range() -> str:
    """Prepare an `HCCL_NPU_SOCKET_PORT_RANGE` for this process's HCCL comm domain that
    **cannot collide on ports**.

    The HCCL NPU network adapter socket binds 16666 by default; with multi-process on a
    single host (`mp.spawn` starting 2 ranks) the second rank hits
    `Communication_Error_Bind_IP_Port(EI0020)` /
    `hcclCommInitRootInfoConfig ... error code is 7 (resource unavailable)`.

    * window size `HCCL_NPU_SOCKET_PORT_WINDOW` (`>= 64`); the base is derived from
      `os.getpid()`, so it avoids both the default 16666 and other concurrently running
      jobs;
    * when the caller already exported the variable it is **respected as is** (the
      operator's choice is never overridden);
    * this function is called only in the `-m npu` session fixture / before `mp.spawn`,
      **never at module import time**, so it cannot leak into `-m cpu` or CUDA processes.

    Returns:
        The effective `HCCL_NPU_SOCKET_PORT_RANGE` value.
    """
    existing = os.environ.get(HCCL_NPU_SOCKET_PORT_RANGE_ENV_VAR, "").strip()
    if existing:
        return existing
    base = _HCCL_PORT_BASE_FLOOR + (os.getpid() % _HCCL_PORT_BASE_SPAN)
    value = f"{base}-{base + HCCL_NPU_SOCKET_PORT_WINDOW - 1}"
    os.environ[HCCL_NPU_SOCKET_PORT_RANGE_ENV_VAR] = value
    return value


def _markexpr(config) -> str:
    try:
        return str(config.getoption("markexpr", default="") or "")
    except Exception:  # pragma: no cover - fallback for pytest version differences
        return ""


def _selects_npu(config) -> bool:
    """Whether the `-m` expression selects `npu` (and does **not** contain `cpu`)."""
    expr = _markexpr(config)
    return "npu" in expr and "cpu" not in expr


def _selects_cpu(config) -> bool:
    expr = _markexpr(config)
    return "cpu" in expr and "npu" not in expr


def _assert_cpu_session_not_activated() -> None:
    """A `-m cpu` session **must not** activate the NPU bootstrap (v4.1 V4-04 hard rule)."""
    from nanotron.npu import bootstrap, registry

    assert (
        bootstrap.is_installed() is False
    ), "a `-m cpu` session must not activate the NPU bootstrap (v4.1 V4-04): is_installed() is True"
    assert (
        registry.applied_ids() == ()
    ), f"a `-m cpu` session must not apply any registry entry, observed {registry.applied_ids()}"
    shadow = [
        key for key, module in list(sys.modules.items()) if bootstrap.SHIM_MARKER in getattr(module, "__dict__", {})
    ]
    assert not shadow, f"a `-m cpu` session must not load shim shadow modules, observed {shadow}"


@pytest.fixture(scope="session", autouse=True)
def _npu_bootstrap_session(request):
    """Activate once at session start for `-m npu`; never for `-m cpu` or other expressions.

    It is instantiated only when at least one test is selected for execution, so
    `--collect-only` stays side-effect free.
    """
    config = request.config
    if _selects_npu(config) and npu_available():
        # fill in the default backend only right before the real activation (never
        # override an explicit value; nothing is set at collection time / for `-m cpu`).
        os.environ.setdefault("NANOTRON_DEVICE", "npu")
        # must happen before any init_process_group (`mp.spawn` children inherit os.environ).
        ensure_hccl_npu_socket_port_range()
        activate_npu_bootstrap()
    yield
    if _selects_cpu(config):
        _assert_cpu_session_not_activated()


@pytest.fixture
def require_npu():
    """`pytest.skip` when NPU is unavailable instead of failing; otherwise trigger lazy activation.

    Meant for tests marked `@pytest.mark.npu`; the test body does not probe again.
    `setdefault("NANOTRON_DEVICE", "npu")` runs only before activation and never overrides an
    explicit user value.
    """
    if not npu_available():
        pytest.skip("NPU unavailable (torch_npu cannot be imported or torch.npu.is_available() is False)")
    os.environ.setdefault("NANOTRON_DEVICE", "npu")
    activate_npu_bootstrap()
    return True


@pytest.fixture
def upstream_available_gpus_on_npu(monkeypatch):
    """**Temporarily** swap upstream `helpers.utils.available_gpus` for the "actually visible
    NPU card count".

    Why this is needed (v4.1 R1): upstream `tests/helpers/utils.py::available_gpus()` goes
    through `torch.cuda.is_available()` / `torch.cuda.get_device_properties()` and is
    always 0 on an NPU host, which makes **all** `pp=2` tied-weights tests skip silently.
    R1 forbids modifying that shared file, so the replacement has to happen at runtime.

    Scope and restore:
    * function-scoped fixture + `monkeypatch` (`pytest.MonkeyPatch`) -> **automatic
      restore** when the test finishes, without polluting later tests in the same process;
    * affects only `tests_npu/` (the conftest loading scope); upstream `tests/` is
      untouched;
    * the replaced object is `helpers.utils` (`tests/` has no `__init__.py`, so imports are
      flat only); `nanotron.tests.helpers.utils` is not importable in this repository.

    Yields:
        `visible_npu_device_count` (the replacement function that was installed).
    """
    import helpers.utils as upstream_helpers

    assert "nanotron.tests" not in sys.modules, (
        "upstream tests/ is not a package: the importable name is helpers.utils, "
        "no nanotron.tests.* module should appear"
    )
    original = upstream_helpers.available_gpus
    assert (
        original.__module__ == "helpers.utils"
    ), f"the symbol to replace should come from upstream helpers.utils, observed {original.__module__!r}"
    monkeypatch.setattr(upstream_helpers, "available_gpus", visible_npu_device_count, raising=True)
    yield visible_npu_device_count


@pytest.fixture(autouse=True)
def _reset_entry_activation_flags():
    """Keep per-test activation flags independent (entry/generate_entry module flags)."""
    modules = []
    for name, attr in (
        ("nanotron.npu.entry", "_TRAINING_ACTIVATED"),
        ("nanotron.npu.generate_entry", "_GENERATION_ACTIVATED"),
    ):
        module = sys.modules.get(name)
        if module is not None and hasattr(module, attr):
            setattr(module, attr, False)
            modules.append((module, attr))
    yield
    for module, attr in modules:
        if hasattr(module, attr):
            setattr(module, attr, False)
