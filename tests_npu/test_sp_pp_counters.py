"""SP / PP exact-count **opt-in in-process assertion skeleton** (user decision 5: do not touch `src/`, `tests/`).

Purpose
-------
* Goal: provide an in-process assertion **skeleton** for SP/PP exact counts **14/5/19/18/9/8 and 20/20**.
* Status: **the P1 launcher is not implemented yet**; this file **does not execute any counting assertions**; all cases
  are expressed as `pytest.mark.skipif` + `pytest.skip(reason=...)` — **must not fake a pass**.
* Known available in-process counts (from **out-of-repo** historical evidence; no corresponding files in the repo) are
  written into comments and skip reasons as **recording assertions**, so they can be turned into real assertions
  directly once P1 lands.

Hard prohibitions (user decision 5)
-----------------------------------
* **Forbidden**: `sitecustomize` injection or `builtins.__import__` hooks (any import-time interception).
  Counting must come from explicit in-process wrapping (a `record_comm()`-style context manager provided by this
  directory when implemented); it must not rely on process-level import hijacking.
* **Forbidden**: modifying `src/**` or `tests/**` to "manufacture" counts; this file only adds `tests_npu/**`.
* **Forbidden**: writing unverified counts as pass: skip when not enabled, and put the original expected values in
  the skip reason.

E2E expected counts (recorded, semantics pending P1 alignment)
--------------------------------------------------------------
    E2E_EXPECTED_COUNTS = {
        "sp_pp_sequence": (14, 5, 19, 18, 9, 8),   # sequence given by user decision 5
        "pair": (20, 20),                            # paired counts given by user decision 5
    }

> The **key-name semantics of these numbers are not yet fixed in the repo** (determined by the P1 launcher
> collection convention). Before the launcher lands, this file **only records, never asserts**, to avoid turning an
> unaligned convention into "passed".

Known in-process counts (recorded, from out-of-repo historical evidence; no corresponding files in the repo)
----------------------------------------------------------------------
    F05 async REDUCE_SCATTER (tp=2):
        reduce_scatter_tensor == 2 ; reduce_scatter_tensor_async == 1
        all_gather_into_tensor  == 3 ; all_gather_into_tensor_async  == 3
    F05 sync REDUCE_SCATTER (tp=2):
        reduce_scatter_tensor == 2 ; all_gather_into_tensor == 3 ; async == 0
    F05 ALL_REDUCE control (tp=2):
        reduce_scatter_tensor == 0 ; all_gather_into_tensor == 0 ; all_reduce == 2
    F12 recompute (tp=2):
        on  -> checkpoint == 1, column == 2, row == 2
        off -> checkpoint == 0, column == 1, row == 1
    F05 fp32 accumulate (dp=2):
        all_reduce == 1 ; reduce_scatter_tensor == 0
    F08 PP (pp=2):
        isend + irecv + batch_isend_irecv > 0 ; afab vs 1f1b loss difference <= 1e-4

That is, the user-mentioned "2/1/3/3" = reduce_scatter 2 / async reduce_scatter 1 /
all_gather 3 / async all_gather 3.

How to run
----------
```bash
cd <repo-root>
unset PYTEST_ADDOPTS
python -m pytest tests_npu/test_sp_pp_counters.py --collect-only -q -o addopts=""   # collection only
# After the P1 launcher lands (explicit opt-in; both switches must be set):
NANOTRON_SP_PP_COUNTERS=1 NANOTRON_SP_PP_COUNTERS_LAUNCHER=1 \
    python -m pytest tests_npu/test_sp_pp_counters.py -o addopts=""
```
"""

from __future__ import annotations

import ast
import os
from pathlib import Path

import pytest

# --------------------------------------------------------------------------------------
# opt-in switches: both must be 1 to consider "the P1 launcher has landed and this run explicitly opts in".
# Missing either one → skipif skips directly (not pass, not xfail).
# --------------------------------------------------------------------------------------
OPT_IN_ENV = "NANOTRON_SP_PP_COUNTERS"
LAUNCHER_ENV = "NANOTRON_SP_PP_COUNTERS_LAUNCHER"

OPT_IN = os.environ.get(OPT_IN_ENV, "") == "1"
LAUNCHER_READY = os.environ.get(LAUNCHER_ENV, "") == "1"

PENDING_REASON = (
    "Enable after the P1 launcher lands: SP/PP exact-count skeleton "
    "(user decision 5, do not touch src/tests). "
    f"Enabling requires setting both {OPT_IN_ENV}=1 and {LAUNCHER_ENV}=1; currently "
    f"{OPT_IN_ENV}={os.environ.get(OPT_IN_ENV, 'UNSET')}, "
    f"{LAUNCHER_ENV}={os.environ.get(LAUNCHER_ENV, 'UNSET')}."
)

# --------------------------------------------------------------------------------------
# Recording data (**not assertions**, visible only in skip reasons and comments)
# --------------------------------------------------------------------------------------
E2E_EXPECTED_COUNTS: dict[str, tuple[int, ...]] = {
    # E2E expected sequence from user decision 5; key-name semantics await alignment with the P1 launcher
    # collection convention, so do not assert before it lands.
    "sp_pp_sequence": (14, 5, 19, 18, 9, 8),
    "pair": (20, 20),
}

# Known in-process counts (recording only; sourced from out-of-repo historical evidence, no files in repo).
KNOWN_INPROCESS_COUNTS: dict[str, dict[str, int]] = {
    "f05_async_reduce_scatter_tp2": {
        "reduce_scatter_tensor": 2,
        "reduce_scatter_tensor_async": 1,
        "all_gather_into_tensor": 3,
        "all_gather_into_tensor_async": 3,
    },
    "f05_sync_reduce_scatter_tp2": {
        "reduce_scatter_tensor": 2,
        "all_gather_into_tensor": 3,
        "reduce_scatter_tensor_async": 0,
        "all_gather_into_tensor_async": 0,
    },
    "f05_all_reduce_control_tp2": {
        "reduce_scatter_tensor": 0,
        "all_gather_into_tensor": 0,
        "all_reduce": 2,
    },
    "f12_recompute_on_tp2": {"checkpoint": 1, "column": 2, "row": 2},
    "f12_recompute_off_tp2": {"checkpoint": 0, "column": 1, "row": 1},
    "f05_fp32_accumulate_dp2": {"all_reduce": 1, "reduce_scatter_tensor": 0},
}

_FORBIDDEN_IMPORT_ROOTS = ("sitecustomize", "usercustomize")


# --------------------------------------------------------------------------------------
# Skeleton cases: all skipped (not enabled), skip reasons carry recorded values — never fake a pass
# --------------------------------------------------------------------------------------


@pytest.mark.npu
@pytest.mark.skipif(not LAUNCHER_READY, reason=PENDING_REASON)
def test_sp_counter_expectations_pending_launcher():
    """SP exact-count skeleton (14/5/19/18/9/8).

    Before the P1 launcher lands, **only records**: known in-process counts
    `reduce_scatter_tensor=2 / reduce_scatter_tensor_async=1 /
    all_gather_into_tensor=3 / all_gather_into_tensor_async=3` (tp=2, REDUCE_SCATTER async).
    The key-name semantics of the E2E expected sequence 14/5/19/18/9/8 are not yet aligned,
    so this is **skipped, not passed**.
    """
    pytest.skip(
        "Recording assertion (not enabled; must not fake a pass): "
        f"E2E expectation {E2E_EXPECTED_COUNTS['sp_pp_sequence']}; "
        f"known in-process counts {KNOWN_INPROCESS_COUNTS['f05_async_reduce_scatter_tp2']}"
    )


@pytest.mark.npu
@pytest.mark.skipif(not LAUNCHER_READY, reason=PENDING_REASON)
def test_pp_counter_expectations_pending_launcher():
    """PP exact-count skeleton (20/20).

    Before the P1 launcher lands, **only records**: known in-process counts
    `isend + irecv + batch_isend_irecv > 0` (pp=2 P2P round trip),
    afab vs 1f1b loss difference <= 1e-4. The key-name semantics of the E2E expectation 20/20 are not yet aligned,
    so this is **skipped, not passed**.
    """
    pytest.skip(
        "Recording assertion (not enabled; must not fake a pass): "
        f"E2E expectation {E2E_EXPECTED_COUNTS['pair']}; "
        "known in-process counts: pp=2 P2P round trip isend/irecv/batch_isend_irecv > 0, "
        "afab vs 1f1b loss difference <= 1e-4"
    )


# --------------------------------------------------------------------------------------
# Self-check guardrail: the skeleton itself must not install any import-time hook
# (this is a **real assertion**, unrelated to the counters)
# --------------------------------------------------------------------------------------


@pytest.mark.cpu
def test_skeleton_installs_no_import_hooks():
    """This module must not import `sitecustomize` / `usercustomize`, nor rewrite `__import__`.

    This is a static (AST) check of **this file's own source**; it does not involve any SP/PP counting
    assertions, so its pass **does not mean** the counters were verified — the counter cases are still all
    skipped.
    """
    source = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)

    offenders: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in _FORBIDDEN_IMPORT_ROOTS:
                    offenders.append("import %s" % alias.name)
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in _FORBIDDEN_IMPORT_ROOTS:
                offenders.append("from %s import ..." % node.module)
        elif isinstance(node, ast.Attribute):
            # Forbid builtins.<dunder-import> style attribute access
            if (
                isinstance(node.value, ast.Name)
                and node.value.id == "builtins"
                and node.attr.startswith("__")
                and node.attr.endswith("import")
            ):
                offenders.append("builtins attribute access: %s" % node.attr)
        elif isinstance(node, ast.Name):
            if node.id.startswith("__") and node.id.endswith("import"):
                offenders.append("dunder import hook reference: %s" % node.id)

    assert not offenders, "This skeleton must not use an import-time hook: %s" % offenders
