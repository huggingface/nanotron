"""Static proof cases (C2' / C3' / C4' / C16') — `tests_npu/test_p1_static_proofs.py`.

**Criterion nature declaration**: all cases in this file are **static / environment-free proofs**, not real
CUDA machine verification. This machine's torch is `2.14.0+cpu` (no GPU, no CUDA);
`torch.cuda.set_device()` raises `AttributeError`; this plan **did not change any CUDA-related code**;
public files are byte-identical to base `a1d47c7e` (C1').

Covered criteria
----------------
======================================  =====================================================
Case                                    Criterion / assertion points
======================================  =====================================================
``test_c2_default_path_is_torch_free``  C2': under ``env -u NANOTRON_DEVICE`` ``import nanotron``
                                        succeeds and ``torch`` is not in ``sys.modules``
``test_c3_import_with_torch_blocked``   C3': after blocking ``torch`` / ``torch_npu``, ``import nanotron``
                                        still succeeds (blocker inlined in ``python -c``, **not stored in tests_npu/**)
``test_c4_cuda_side_zero_side_effect``  C4': under ``NANOTRON_DEVICE=cuda`` ``install()`` is a pure no-op
                                        (not installed / no shim keys / ``applied_ids()==()`` /
                                        torch API identity unchanged / ``apply_patch`` rejected with ``PatchError``)
``test_c16_no_global_import_hooks``     C16': no runtime hook + source AST has no "installation actions"
======================================  =====================================================

Why C5' is not covered
----------------------
C5' (comparing the upstream `tests/` collection surface with the base tree) needs **another base source tree** and
cannot be self-proven inside pytest, so it remains a **main-agent-level comparison during closure** (evidence in
`p1_step5/upstream_collect_diff.txt`). This file **does not** fabricate a substitute case for C5'.

Run conventions
---------------
* All cases carry the **registered `cpu` marker** (C21': no new markers).
* C2' / C3' / C4' always run in **separate subprocesses + explicit env** (v4.1 V4-04 / C10'), never sharing
  activation state with this pytest process.
* This file **makes no `torch.cuda.*` runtime calls**; the C4' subprocess only reads the object identity of
  ``torch.Tensor.to`` / ``torch.optim.AdamW``.
* **Does not touch torch / torch_npu / nanotron at module import time** (zero side effects during collection).
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SENTINEL = "NANOTRON_NPU_STATIC_PROOF "

#: Module roots that C16' forbids importing (D1 ①).
FORBIDDEN_IMPORT_ROOTS = ("sitecustomize", "usercustomize")

#: Method names that C16' forbids calling on ``<something>.meta_path`` (installation-action definition).
FORBIDDEN_META_PATH_METHODS = ("append", "insert", "remove")

#: C16' static scan scope (installation-action definition; ignores comments / docstrings).
SCAN_ROOTS = ("src/nanotron/npu", "tests_npu")


def _run_probe(code: str, *, device: Optional[str], timeout: int = 300) -> Tuple[int, str, str, Dict[str, Any]]:
    """Run a `python -c` probe in a separate subprocess; return (returncode, stdout, stderr, payload).

    Args:
        code: probe source; must print one line ``SENTINEL + json.dumps(payload)``.
        device: explicit value of ``NANOTRON_DEVICE``; ``None`` means **unset** (`env -u`).
    """
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if device is None:
        env.pop("NANOTRON_DEVICE", None)
    else:
        env["NANOTRON_DEVICE"] = device

    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    payload: Dict[str, Any] = {}
    for line in proc.stdout.splitlines():
        if line.startswith(SENTINEL):
            payload = json.loads(line[len(SENTINEL) :])
    return proc.returncode, proc.stdout, proc.stderr, payload


def _assert_probe_ok(returncode: int, stdout: str, stderr: str, payload: Dict[str, Any], what: str) -> None:
    assert returncode == 0, f"{what} subprocess exit code {returncode}\nstdout:\n{stdout}\nstderr:\n{stderr}"
    assert (
        payload
    ), f"{what} subprocess did not report a {SENTINEL!r} evidence line\nstdout:\n{stdout}\nstderr:\n{stderr}"


# --------------------------------------------------------------------------- #
# C2'
# --------------------------------------------------------------------------- #

_C2_CODE = r"""
import json, sys
import nanotron
payload = {
    "nanotron_file": nanotron.__file__,
    "version": getattr(nanotron, "__version__", None),
    "torch_in_sys_modules": "torch" in sys.modules,
    "torch_npu_in_sys_modules": "torch_npu" in sys.modules,
    "npu_pkg_in_sys_modules": "nanotron.npu" in sys.modules,
}
print("NANOTRON_NPU_STATIC_PROOF " + json.dumps(payload))
"""


@pytest.mark.cpu
def test_c2_default_path_is_torch_free():
    """C2': default path (`NANOTRON_DEVICE` unset) `import nanotron` does not blow up and is torch-free."""
    returncode, stdout, stderr, payload = _run_probe(_C2_CODE, device=None)
    _assert_probe_ok(returncode, stdout, stderr, payload, "C2'")

    assert (
        payload["torch_in_sys_modules"] is False
    ), f"default path must not pull in torch, sys.modules has torch ({payload})"
    assert payload["torch_npu_in_sys_modules"] is False, f"default path must not pull in torch_npu ({payload})"
    assert (
        payload["npu_pkg_in_sys_modules"] is False
    ), f"`import nanotron` must not implicitly import nanotron.npu (activation must be explicit), got {payload}"
    assert payload["version"] == "0.4", f"nanotron.__version__ should be base's '0.4', got {payload['version']!r}"


# --------------------------------------------------------------------------- #
# C3'
# --------------------------------------------------------------------------- #

#: The blocker uses `sys.modules[name] = None` (CPython raises ImportError directly when importing that name),
#: **introducing no import hook**, so it does not self-reference C16'; the blocker is inlined in `python -c`,
#: not stored in tests_npu/.
_C3_CODE = r"""
import json, sys

BLOCKED = ("torch", "torch_npu")
for _name in BLOCKED:
    sys.modules[_name] = None

blocked = {}
for _name in BLOCKED:
    try:
        __import__(_name)
        blocked[_name] = "NOT-BLOCKED"
    except ImportError as _exc:
        blocked[_name] = type(_exc).__name__

import nanotron

payload = {
    "blocked": blocked,
    "nanotron_file": nanotron.__file__,
    "version": getattr(nanotron, "__version__", None),
    "torch_is_none": sys.modules.get("torch") is None,
}
print("NANOTRON_NPU_STATIC_PROOF " + json.dumps(payload))
"""


@pytest.mark.cpu
def test_c3_import_with_torch_blocked():
    """C3': after blocking `torch` / `torch_npu`, `import nanotron` still succeeds."""
    returncode, stdout, stderr, payload = _run_probe(_C3_CODE, device=None)
    _assert_probe_ok(returncode, stdout, stderr, payload, "C3'")

    blocked = payload["blocked"]
    for name in ("torch", "torch_npu"):
        # ModuleNotFoundError is a subclass of ImportError; the blocker only requires "import must fail".
        assert blocked[name] in (
            "ImportError",
            "ModuleNotFoundError",
        ), f"blocker ineffective: {name} was not blocked, got {blocked[name]!r} ({payload})"
    assert payload["torch_is_none"] is True, f"torch shadow did not stay blocked ({payload})"
    assert payload["version"] == "0.4", f"nanotron.__version__ should be base's '0.4', got {payload['version']!r}"


# --------------------------------------------------------------------------- #
# C4' — the only zero-side-effect criterion
# --------------------------------------------------------------------------- #

_C4_CODE = r"""
import json, os, sys
import torch

from nanotron.npu import bootstrap, patches, registry

# Start from a clean slate so the payload proves install() itself does not set it.
os.environ.pop("CUDA_DEVICE_MAX_CONNECTIONS", None)
before = {"tensor_to": id(torch.Tensor.to), "adamw": id(torch.optim.AdamW)}
report = bootstrap.install()

shadow = [
    key
    for key, module in list(sys.modules.items())
    if bootstrap.SHIM_MARKER in getattr(module, "__dict__", {})
]

refusals = {}
for spec in registry.enabled_patches():
    pid = spec.id
    try:
        patches.apply_patch(spec)
        refusals[pid] = "APPLIED"
    except patches.PatchError as exc:
        refusals[pid] = type(exc).__name__
    except BaseException as exc:  # noqa: BLE001 - non-PatchError exceptions must be exposed truthfully
        refusals[pid] = f"{type(exc).__name__}: {exc}"

payload = {
    "is_installed": bootstrap.is_installed(),
    "report_installed": report.installed,
    "report_mode": report.mode,
    "applied_ids": list(registry.applied_ids()),
    "skipped_ids": list(registry.skipped_ids()),
    "shadow_keys": shadow,
    "tensor_to_identity_unchanged": id(torch.Tensor.to) == before["tensor_to"],
    "adamw_identity_unchanged": id(torch.optim.AdamW) == before["adamw"],
    "refusals": refusals,
    "enabled_patch_ids": [spec.id for spec in registry.enabled_patches()],
    "cuda_device_max_connections": os.environ.get("CUDA_DEVICE_MAX_CONNECTIONS"),
}
print("NANOTRON_NPU_STATIC_PROOF " + json.dumps(payload))
"""


@pytest.mark.cpu
def test_c4_cuda_side_zero_side_effect():
    """C4': in a `NANOTRON_DEVICE=cuda` process, `install()` is a pure no-op with zero side effects.

    Assertions: ``is_installed() is False`` / no shim keys / ``applied_ids()==()`` /
    ``torch.Tensor.to`` and ``torch.optim.AdamW`` identity unchanged /
    **every** enabled patch's ``apply_patch`` is rejected with ``PatchError`` (the id set is derived
    from the registry, not hard-coded).
    """
    returncode, stdout, stderr, payload = _run_probe(_C4_CODE, device="cuda")
    _assert_probe_ok(returncode, stdout, stderr, payload, "C4'")

    assert payload["is_installed"] is False, f"CUDA process must not install NPU bootstrap ({payload})"
    assert payload["report_installed"] is False, f"InstallReport.installed must be False ({payload})"
    assert (
        payload["report_mode"] == "explicit-other"
    ), f"mode for NANOTRON_DEVICE=cuda should be 'explicit-other', got {payload['report_mode']!r}"
    assert payload["applied_ids"] == [], f"CUDA process must not apply any entry ({payload})"
    assert payload["skipped_ids"] == [], f"CUDA process must not mark anything skipped ({payload})"
    assert payload["shadow_keys"] == [], f"CUDA process must not have shim shadow modules ({payload})"
    assert payload["tensor_to_identity_unchanged"] is True, "torch.Tensor.to identity must not change"
    assert payload["adamw_identity_unchanged"] is True, "torch.optim.AdamW identity must not change"
    assert (
        payload["cuda_device_max_connections"] is None
    ), f"install() in a CUDA process must not write CUDA_DEVICE_MAX_CONNECTIONS ({payload})"

    enabled = payload["enabled_patch_ids"]
    refusals = payload["refusals"]
    assert enabled, "no enabled patch in the registry (probe lost its target)"
    assert set(refusals) == set(enabled), (
        f"must probe every enabled patch one by one: missing {sorted(set(enabled) - set(refusals))} "
        f"extra {sorted(set(refusals) - set(enabled))}"
    )
    not_refused = {pid: verdict for pid, verdict in refusals.items() if verdict != "PatchError"}
    assert (
        not not_refused
    ), f"in a CUDA process every enabled patch must be rejected with PatchError, got {not_refused}"


# --------------------------------------------------------------------------- #
# C16'
# --------------------------------------------------------------------------- #


def _scan_install_actions() -> List[str]:
    """AST scan for "actions that install import hooks" (C16' installation-action definition).

    Matched forms:
      * ``import sitecustomize`` / ``from usercustomize import ...``;
      * ``<expr>.meta_path.append|insert|remove(...)``;
      * assignment to ``__import__`` (``builtins.__import__ = ...`` or ``__import__ = ...``).

    Only **actions** are considered, not comments / docstrings / variable names (plan §8 fix 2).
    """
    offenders: List[str] = []
    for root in SCAN_ROOTS:
        base = REPO_ROOT / root
        if not base.exists():
            continue
        for path in sorted(base.rglob("*.py")):
            try:
                tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            except SyntaxError as exc:  # pragma: no cover - syntax errors must be exposed
                offenders.append(f"{path}: SyntaxError {exc}")
                continue
            rel = path.relative_to(REPO_ROOT)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.split(".")[0] in FORBIDDEN_IMPORT_ROOTS:
                            offenders.append(f"{rel}:{node.lineno}: import {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    root_name = (node.module or "").split(".")[0]
                    if root_name in FORBIDDEN_IMPORT_ROOTS:
                        offenders.append(f"{rel}:{node.lineno}: from {node.module} import ...")
                elif isinstance(node, ast.Call):
                    func = node.func
                    if (
                        isinstance(func, ast.Attribute)
                        and func.attr in FORBIDDEN_META_PATH_METHODS
                        and isinstance(func.value, ast.Attribute)
                        and func.value.attr == "meta_path"
                    ):
                        offenders.append(f"{rel}:{node.lineno}: {func.attr}() on .meta_path")
                elif isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    for target in targets:
                        if isinstance(target, ast.Attribute) and target.attr == "__import__":
                            offenders.append(f"{rel}:{node.lineno}: assign to {target.attr}")
                        elif isinstance(target, ast.Name) and target.id == "__import__":
                            offenders.append(f"{rel}:{node.lineno}: rebind __import__")
    return offenders


@pytest.mark.cpu
def test_c16_no_global_import_hooks():
    """C16': no global hooks — zero runtime hooks + zero "installation actions" in source."""
    from nanotron.npu import bootstrap

    assert "sitecustomize" not in sys.modules, "`sitecustomize` must not be loaded into this process"
    assert "usercustomize" not in sys.modules, "`usercustomize` must not be loaded into this process"

    hooks = bootstrap._nanotron_import_hooks()
    assert hooks == [], f"nanotron must not have any import hook, got {hooks}"

    offenders = _scan_install_actions()
    assert not offenders, "Found import hook installation actions: " + "; ".join(offenders)
