"""Import-surface guard: verify that "CUDA behaviour is unchanged" holds on the **import surface**.

Every test in this file only proves "the import surface is intact / active backend resolution
is unchanged"; it does **not prove CUDA numerical equivalence** -- numerical equivalence
belongs to integration verification (out-of-repo driver / integration verification cases).

Design points
-------------
* `nanotron.npu.device` resolves `NANOTRON_DEVICE` once **at import time** and caches it
  (`ACTIVE_BACKEND`); changing the env var inside the same process has no effect. Each
  backend-semantics test therefore runs the import-surface probe in a **separate subprocess**
  (`sys.executable -c ...`) with the backend set explicitly in the env.
* All probing happens **inside the test body** (subprocess); module import time touches
  neither torch / torch_npu / nanotron -- guaranteeing zero side effects, zero errors and no
  NPU usage during collection.
* **The probe subprocess installs the bootstrap itself** (v4.1 V4-04): the lazy activation in
  conftest does not cross process boundaries, and without installing, the NPU side raises
  `ModuleNotFoundError` for the missing `flash_attn` -> classified as
  optional-dependency-missing -> **silently skipped**. On the `cuda` side `install()` is a
  pure no-op (v4.1 V4-03), and the `installed` assertion also pins down that
  zero-side-effect semantics.
* Failure classification: only when the error matches "optional third-party dependency
  missing" (grouped_gemm / triton / flash_attn / mamba_ssm / causal_conv1d) do we treat it as
  an **explicit skip + recorded original error** (an environment problem, not an
  import-surface regression); any other failure is a **fail**.
* `examples.moe.llamoe` is **not** in `IMPORT_SURFACE_MODULES` (the "must import" set):
  LLaMoE is out of scope for this round of restoration (v4.1 V4-07) and its upstream
  dependency `stk` is not installed (`examples/moe/moe.py:7 import stk`; `stk` is not a
  `pyproject.toml` dependency and pip install is forbidden this round). It is handled by
  `test_llamoe_import_surface_out_of_scope` as an **explicit out-of-scope skip** and is
  **not** folded into the optional-dependency-missing silent-skip class.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SENTINEL = "NANOTRON_NPU_GUARD_REPORT "

# Import-surface targets for cases A / C (order = probe order) -- the set that **must import this round**.
IMPORT_SURFACE_MODULES = (
    "nanotron",
    "nanotron.models.llama",
    "nanotron.models.starcoder2",
    "nanotron.models.qwen",
)

# Explicitly out of scope (v4.1 V4-07: mamba / LLaMoE / v16-v22 are not restored): not part
# of the assertion set above; `test_llamoe_import_surface_out_of_scope` does a dedicated
# explicit out-of-scope skip.
OUT_OF_SCOPE_MODULES = ("examples.moe.llamoe",)

# examples/moe/llamoe.py uses flat imports (`from config_llamoe import ...`), so that
# directory must be added to sys.path before it can be imported as `examples.moe.llamoe`.
# It only matters for out-of-scope modules now; kept so the probe semantics stay unchanged
# if LLaMoE is restored later.
EXTRA_IMPORT_PATHS = (REPO_ROOT / "examples" / "moe",)

# Current-state record of case B's "upstream public re-export symbols".
# Observed state of this branch under NANOTRON_DEVICE=cuda (recorded only, not judged):
#   * nanotron.nn.attention.create_block_mask      -> missing (symbol now in nanotron.nn.flex_attention)
#   * nanotron.nn.attention.flash_attn_func        -> missing (conditional import inside attention.py:
#                                                     injected only with flash-attn>=2.10 or an NPU backend)
#   * nanotron.nn.attention.flex_attention_forward -> present
#   * nanotron.nn.attention.sdpa_attention_forward -> present
# Whether to delete or keep them is not decided yet -> all recorded with xfail(strict=False):
# present=XPASS, missing=XFAIL, **never a hard fail**, but never a "silent pass" either
# (xpassed/xfailed are visible in the pytest report).
PUBLIC_REEXPORT_SYMBOLS = (
    ("nanotron.nn.attention", "create_block_mask"),
    ("nanotron.nn.attention", "flex_attention_forward"),
    ("nanotron.nn.attention", "sdpa_attention_forward"),
    ("nanotron.nn.attention", "flash_attn_func"),
)

# A hit means "optional third-party dependency missing" (an environment problem), not an
# import-surface regression.
_OPTIONAL_DEP_MARKERS = (
    "grouped_gemm",
    "Grouped GEMM",
    "triton",
    "flash_attn",
    "mamba_ssm",
    "causal_conv1d",
)

_PROBE_HEADER = """\
import json
import sys

"""

_PROBE_BODY = """

for _path in [repo] + list(extra_paths):
    if _path not in sys.path:
        sys.path.insert(0, _path)

report = {
    "backend": None,
    "backend_error": None,
    "bootstrap_error": None,
    "installed": None,
    "is_cuda_available": None,
    "is_npu_available": None,
    "imports": {},
    "symbols": {},
}

# v4.1 V4-04: the probe subprocess **must install by itself** (conftest does not cross
# process boundaries). Otherwise `import nanotron.models.llama` on the NPU side raises
# ModuleNotFoundError for the missing flash_attn and is classified by
# `_classify_import_failure` as optional-dependency-missing -> **silently skipped**.
# With backend=cuda, install() is a pure no-op (v4.1 V4-03) and adds no side effects.
try:
    from nanotron.npu import bootstrap as _bootstrap

    _bootstrap.install()
    report["installed"] = bool(_bootstrap.is_installed())
except BaseException as exc:  # noqa: BLE001 - record the real failure, do not swallow it
    report["bootstrap_error"] = "%s: %s" % (type(exc).__name__, exc)

try:
    import nanotron.npu.device as _device

    report["backend"] = _device.get_active_backend()
    report["is_cuda_available"] = _device.is_cuda_available()
    report["is_npu_available"] = _device.is_npu_available()
except BaseException as exc:  # noqa: BLE001 - record the real failure, do not swallow it
    report["backend_error"] = "%s: %s" % (type(exc).__name__, exc)

for _name in modules:
    try:
        __import__(_name)
        report["imports"][_name] = {"ok": True, "error": None}
    except BaseException as exc:  # noqa: BLE001 - record the real failure, do not swallow it
        report["imports"][_name] = {"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)}

import importlib
import importlib.util

for _mod_name, _attr_names in symbols.items():
    entry = {"spec": None, "error": None, "attributes": {}}
    try:
        _spec = importlib.util.find_spec(_mod_name)
        entry["spec"] = _spec is not None
        if _spec is not None:
            _module = importlib.import_module(_mod_name)
            for _attr in _attr_names:
                entry["attributes"][_attr] = hasattr(_module, _attr)
    except BaseException as exc:  # noqa: BLE001 - record the real failure, do not swallow it
        entry["error"] = "%s: %s" % (type(exc).__name__, exc)
    report["symbols"][_mod_name] = entry

print("NANOTRON_NPU_GUARD_REPORT " + json.dumps(report))
"""

_PROBE_CACHE: dict = {}


def _probe_source(modules, symbols, extra_paths) -> str:
    return (
        _PROBE_HEADER
        + "repo = %r\n" % str(REPO_ROOT)
        + "extra_paths = %r\n" % [str(p) for p in extra_paths]
        + "modules = %r\n" % list(modules)
        + "symbols = %r\n" % {k: list(v) for k, v in dict(symbols).items()}
        + _PROBE_BODY
    )


def _run_probe(backend, modules=(), symbols=None, extra_paths=(), timeout=900) -> dict:
    """Run the import-surface probe in a separate subprocess with `NANOTRON_DEVICE=<backend>` (cached per key)."""
    symbols = symbols or {}
    key = (backend, tuple(modules), repr(sorted(symbols.items())), tuple(str(p) for p in extra_paths))
    if key in _PROBE_CACHE:
        return _PROBE_CACHE[key]

    env = dict(os.environ)
    env["NANOTRON_DEVICE"] = backend
    completed = subprocess.run(
        [sys.executable, "-c", _probe_source(modules, symbols, extra_paths)],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    report = None
    for line in completed.stdout.splitlines():
        if line.startswith(SENTINEL):
            report = json.loads(line[len(SENTINEL) :])
    result = {
        "report": report,
        "returncode": completed.returncode,
        "stdout_tail": completed.stdout[-2000:],
        "stderr_tail": completed.stderr[-2000:],
    }
    _PROBE_CACHE[key] = result
    return result


def _classify_import_failure(error: str) -> str:
    """`optional-dependency-missing` (environment problem) / `regression` (import-surface regression)."""
    text = error or ""
    for marker in _OPTIONAL_DEP_MARKERS:
        if marker in text:
            return "optional-dependency-missing"
    return "regression"


def _assert_bootstrap_state(backend: str, report: dict) -> None:
    """The probe subprocess **must install by itself** (v4.1 V4-04), and the activation result must
    match the backend.

    * `npu`  -> `bootstrap.is_installed()` must be True (otherwise a later import failure is
      classified by `_classify_import_failure` as optional-dependency-missing and
      **silently skipped**);
    * `cuda` -> `install()` is a pure no-op (v4.1 V4-03): nothing must be installed.
    """
    assert (
        report["bootstrap_error"] is None
    ), f"probe subprocess bootstrap.install() failed (backend={backend}): {report['bootstrap_error']}"
    expected = backend == "npu"
    assert report["installed"] is expected, (
        f"with backend={backend} the probe subprocess is_installed() should be {expected}, "
        f"observed {report['installed']}"
    )


def _assert_import_surface(backend: str, modules, extra_paths=()) -> None:
    """Import-surface assertions: the backend resolves correctly + every target module imports.

    Missing optional third-party dependency -> explicit skip (with the original error);
    any other failure -> fail.
    """
    result = _run_probe(backend, modules=modules, extra_paths=extra_paths)
    report = result["report"]
    assert report is not None, (
        f"probe subprocess produced no report (backend={backend}, returncode={result['returncode']})\n"
        f"stdout_tail={result['stdout_tail']!r}\nstderr_tail={result['stderr_tail']!r}"
    )

    _assert_bootstrap_state(backend, report)
    assert report["backend_error"] is None, f"nanotron.npu.device import failed: {report['backend_error']}"
    assert report["backend"] == backend, f"active backend should be {backend!r}, observed {report['backend']!r}"

    failures = {name: info for name, info in report["imports"].items() if not info["ok"]}
    if failures:
        regressions = {
            name: info["error"]
            for name, info in failures.items()
            if _classify_import_failure(info["error"]) == "regression"
        }
        if regressions:
            raise AssertionError(
                f"import-surface regression (backend={backend}): "
                f"{json.dumps(regressions, ensure_ascii=False, indent=2)}"
            )
        pytest.skip(
            "optional third-party dependency missing, import surface cannot be verified in this environment "
            "(not a code regression): " + json.dumps({n: i["error"] for n, i in failures.items()}, ensure_ascii=False)
        )


# --------------------------------------------------------------------------- #
# Case A: import surface under CUDA semantics
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
def test_cuda_backend_resolves_to_cuda():
    """This test does not prove CUDA numerical equivalence, only that the import surface is intact.

    Under `NANOTRON_DEVICE=cuda` `nanotron.npu.device` must resolve to the cuda backend
    (`is_cuda_available()` true, `is_npu_available()` false).
    """
    result = _run_probe("cuda")
    report = result["report"]
    assert report is not None, (
        f"probe subprocess produced no report (returncode={result['returncode']})\n"
        f"stdout_tail={result['stdout_tail']!r}\nstderr_tail={result['stderr_tail']!r}"
    )
    _assert_bootstrap_state("cuda", report)
    assert report["backend_error"] is None, f"nanotron.npu.device import failed: {report['backend_error']}"
    assert report["backend"] == "cuda", f"active backend should be 'cuda', observed {report['backend']!r}"
    assert report["is_cuda_available"] is True, "is_cuda_available() should be True"
    assert (
        report["is_npu_available"] is False
    ), "is_npu_available() should be False (an explicit cuda process must not take NPU semantics)"


@pytest.mark.cpu
def test_cuda_import_surface():
    """This test does not prove CUDA numerical equivalence, only that the import surface is intact.

    Under `NANOTRON_DEVICE=cuda` `nanotron` and the three model modules all import, and the
    active backend stays cuda. `examples.moe.llamoe` is not in this set (see
    `test_llamoe_import_surface_out_of_scope`).
    """
    _assert_import_surface("cuda", IMPORT_SURFACE_MODULES, extra_paths=EXTRA_IMPORT_PATHS)


# --------------------------------------------------------------------------- #
# Case B: current state of upstream public re-export symbols (pending P0-10 decision)
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("module_name", "symbol"),
    PUBLIC_REEXPORT_SYMBOLS,
    ids=[f"{m}.{s}" for m, s in PUBLIC_REEXPORT_SYMBOLS],
)
@pytest.mark.xfail(
    strict=False,
    reason="pending P0-10 decision: whether upstream public re-export symbols are kept is undecided "
    "(this test only records the current state)",
)
def test_public_reexport_symbols_present(module_name, symbol):
    """This test does not prove CUDA numerical equivalence, only that the import surface is intact.

    It asserts that upstream public re-export symbols still exist. On this branch
    `nanotron.nn.attention.create_block_mask` is observed to be **missing** (the symbol now
    lives in `nanotron.nn.flex_attention`), so the whole group is marked
    `xfail(strict=False)`: missing -> xfailed, present -> xpassed. Neither outcome is a hard
    fail, and neither is "turned into a pass" -- the difference is visible in the report and
    left to P0-10.
    """
    result = _run_probe("cuda", symbols={module_name: (symbol,)})
    report = result["report"]
    assert report is not None, (
        f"probe subprocess produced no report (returncode={result['returncode']})\n"
        f"stdout_tail={result['stdout_tail']!r}\nstderr_tail={result['stderr_tail']!r}"
    )
    _assert_bootstrap_state("cuda", report)
    entry = report["symbols"].get(module_name)
    assert entry is not None, f"probe result lacks {module_name}: {report['symbols']!r}"
    assert entry["error"] is None, f"{module_name} resolution failed: {entry['error']}"
    assert entry["spec"] is True, f"module {module_name} does not exist (find_spec returned None)"
    assert entry["attributes"].get(symbol) is True, (
        f"public re-export symbol {module_name}.{symbol} is missing; "
        f"observed attributes of the module = {sorted(entry['attributes'].items())}"
    )


# --------------------------------------------------------------------------- #
# Case C: import surface under NPU semantics (needs require_npu)
# --------------------------------------------------------------------------- #


@pytest.mark.npu
def test_npu_backend_resolves_to_npu(require_npu):
    """This test does not prove CUDA numerical equivalence, only that the import surface is intact.

    Under `NANOTRON_DEVICE=npu` `nanotron.npu.device` must resolve to the npu backend.
    """
    result = _run_probe("npu")
    report = result["report"]
    assert report is not None, (
        f"probe subprocess produced no report (returncode={result['returncode']})\n"
        f"stdout_tail={result['stdout_tail']!r}\nstderr_tail={result['stderr_tail']!r}"
    )
    _assert_bootstrap_state("npu", report)
    assert report["backend_error"] is None, f"nanotron.npu.device import failed: {report['backend_error']}"
    assert report["backend"] == "npu", f"active backend should be 'npu', observed {report['backend']!r}"
    assert report["is_npu_available"] is True, "is_npu_available() should be True"


@pytest.mark.npu
def test_npu_import_surface(require_npu):
    """This test does not prove CUDA numerical equivalence, only that the import surface is intact.

    Under `NANOTRON_DEVICE=npu` **the same** import-surface targets as on the CUDA side all
    import, proving the NPU branch introduces no extra breakage at import time.
    `examples.moe.llamoe` is not in this set (see
    `test_llamoe_import_surface_out_of_scope`).
    """
    _assert_import_surface("npu", IMPORT_SURFACE_MODULES, extra_paths=EXTRA_IMPORT_PATHS)


# --------------------------------------------------------------------------- #
# Case D: explicitly out of scope (LLaMoE) -- not in the "must import" set and no silent classification
# --------------------------------------------------------------------------- #


@pytest.mark.npu
@pytest.mark.cpu
@pytest.mark.parametrize("module_name", OUT_OF_SCOPE_MODULES)
def test_llamoe_import_surface_out_of_scope(module_name):
    """`examples.moe.llamoe` is **explicitly out of scope**; this test only skips with a reason, no probing.

    Why it is not in `IMPORT_SURFACE_MODULES`: v4.1 V4-07 states that mamba / LLaMoE /
    v16-v22 are **not restored**, while `import stk` at `examples/moe/moe.py:7` is a
    third-party package that is not a `pyproject.toml` dependency, is not installed in this
    environment, and pip install is forbidden this round.

    Why it **must not** fall under `_classify_import_failure`'s optional-dependency-missing:
    that class means "the environment lacks an optional dependency, the import surface itself
    is fine", so a genuine LLaMoE regression would be silently skipped too. Here it becomes a
    **test-level explicit skip** whose reason states out-of-scope + missing dependency, so it
    is visible in the report and is not misread as "the import surface was verified".
    """
    stk_spec = importlib.util.find_spec("stk")
    pytest.skip(
        f"out of scope: {module_name} (LLaMoE) is not restored this round"
        " (v4.1 V4-07: mamba / LLaMoE / v16-v22 are not restored) + "
        "upstream dependency stk is not installed (examples/moe/moe.py:7 `import stk`; stk is not a "
        "pyproject.toml dependency, "
        f"pip install is forbidden this round; observed find_spec('stk')={stk_spec!r})."
        "This module was removed from IMPORT_SURFACE_MODULES (the must-import set) and "
        "does not belong to the optional-dependency-missing silent-skip class."
    )
