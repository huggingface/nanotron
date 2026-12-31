"""Plan A: CPU cases for upstream entry-point ``NANOTRON_DEVICE=npu`` activation hooks — **no NPU / torch**.

Why this file exists
--------------------
To keep the launch style consistent with upstream (``torchrun ... run_train.py`` / ``python run_generate.py``),
a hook block is added at the top of ``run_train.py`` / ``run_generate.py``: **before** importing ``nanotron`` /
``torch``, it checks ``NANOTRON_DEVICE`` (normalized ``strip().lower() == "npu"``) and, on a hit, calls
``activate_for_training()`` / ``activate_for_generation()``. This file uses AST + separate subprocesses to verify:

* the hook is located **before the first import** of ``nanotron`` / ``torch``;
* the condition matches the normalized ``npu`` exactly (env unset / ``cuda`` / other values do not trigger at all);
* inside the branch, only the corresponding activate function is imported and called;
* when env is unset / non-npu, executing the hook node **does not** import ``nanotron.npu.entry`` /
  ``nanotron.npu.generate_entry``;
* positive control: with ``npu`` / `` NPU `` / ``Npu``, the **stub** activate function is indeed called (never
  importing the real ``nanotron.npu`` and never activating any NPU entry).

Runtime prerequisites
---------------------
* All cases carry the registered ``cpu`` marker; module import time does not touch torch / torch_npu / nanotron;
* The subprocess probe only ``exec``s the hook ``if`` node extracted from the AST, not the rest of the script;
* The positive control injects fake modules into the subprocess ``sys.modules``, so the real ``bootstrap.install()``
  is never called.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

#: Script under test -> (imported activate module, activate function name)
HOOK_SCRIPTS: Dict[str, Dict[str, str]] = {
    "run_train.py": {
        "module": "nanotron.npu.entry",
        "activate": "activate_for_training",
    },
    "run_generate.py": {
        "module": "nanotron.npu.generate_entry",
        "activate": "activate_for_generation",
    },
}

#: The normalized condition must appear verbatim in the source.
HOOK_CONDITION_TEXT = 'os.environ.get("NANOTRON_DEVICE", "").strip().lower() == "npu"'

_PROBE_SENTINEL = "NANOTRON_HOOK_PROBE "


def _parse(script_name: str) -> ast.Module:
    path = REPO_ROOT / script_name
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _hook_node(tree: ast.Module, script_name: str) -> ast.If:
    """Return the module-level ``if`` node whose test mentions ``NANOTRON_DEVICE``."""
    for node in tree.body:
        if not isinstance(node, ast.If):
            continue
        segment = ast.unparse(node.test) if hasattr(ast, "unparse") else ""
        if "NANOTRON_DEVICE" in segment or "NANOTRON_DEVICE" in ast.dump(node.test):
            return node
    raise AssertionError(f"{script_name}: cannot find module-level NANOTRON_DEVICE activation hook")


def _first_nanotron_or_torch_import_line(tree: ast.Module) -> int:
    lines = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".", 1)[0] in ("nanotron", "torch"):
                    lines.append(node.lineno)
        elif isinstance(node, ast.ImportFrom):
            module = (node.module or "").split(".", 1)[0]
            if module in ("nanotron", "torch"):
                lines.append(node.lineno)
    assert lines, "script contains no module-level nanotron / torch import"
    return min(lines)


def _os_import_line(tree: ast.Module) -> int:
    for node in tree.body:
        if isinstance(node, ast.Import):
            if any(alias.name == "os" for alias in node.names):
                return node.lineno
    raise AssertionError("missing import os at the top of the script")


# --------------------------------------------------------------------------- #
# AST-level structure
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
@pytest.mark.parametrize("script_name", sorted(HOOK_SCRIPTS))
def test_hook_is_before_nanotron_and_torch_imports(script_name):
    """The hook must precede the first nanotron / torch import (and import os must precede the hook)."""
    tree = _parse(script_name)
    hook = _hook_node(tree, script_name)
    first_import = _first_nanotron_or_torch_import_line(tree)
    assert hook.lineno < first_import, (
        f"{script_name}: hook must come before nanotron/torch import: "
        f"hook@{hook.lineno} first_import@{first_import}"
    )
    assert _os_import_line(tree) < hook.lineno, f"{script_name}: import os must precede the hook"

    # Top level must not unconditionally import the target activate module outside the hook.
    spec = HOOK_SCRIPTS[script_name]
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == spec["module"]:
            raise AssertionError(
                f"{script_name}: {spec['module']} must not be unconditionally imported at top level outside the hook"
            )
        if isinstance(node, ast.Import) and any(alias.name == spec["module"] for alias in node.names):
            raise AssertionError(
                f"{script_name}: {spec['module']} must not be unconditionally imported at top level outside the hook"
            )


@pytest.mark.cpu
@pytest.mark.parametrize("script_name", sorted(HOOK_SCRIPTS))
def test_hook_condition_and_activate_call(script_name):
    """Condition matches normalized npu exactly; branch imports and calls the correct activate function."""
    path = REPO_ROOT / script_name
    source = path.read_text(encoding="utf-8")
    assert (
        source.count(HOOK_CONDITION_TEXT) == 1
    ), f"{script_name}: the top hook must use the normalized condition verbatim {HOOK_CONDITION_TEXT!r}"

    tree = _parse(script_name)
    hook = _hook_node(tree, script_name)
    spec = HOOK_SCRIPTS[script_name]

    imported = False
    called = False
    for node in ast.walk(hook):
        if isinstance(node, ast.ImportFrom) and node.module == spec["module"]:
            if any(alias.name == spec["activate"] for alias in node.names):
                imported = True
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == spec["activate"]:
            assert (
                not node.args and not node.keywords
            ), f"{script_name}: {spec['activate']}() must be called with no arguments"
            called = True
    assert imported, f"{script_name}: hook did not import {spec['activate']} from {spec['module']}"
    assert called, f"{script_name}: hook did not call {spec['activate']}()"


@pytest.mark.cpu
def test_activate_functions_are_public():
    """Both activate functions are public module APIs (included in __all__, callable)."""
    from nanotron.npu import entry, generate_entry

    assert "activate_for_training" in entry.__all__
    assert "activate_for_generation" in generate_entry.__all__
    assert callable(entry.activate_for_training)
    assert callable(generate_entry.activate_for_generation)


# --------------------------------------------------------------------------- #
# Isolated subprocess probe: executing ONLY the extracted hook node
# --------------------------------------------------------------------------- #

_PROBE = r"""
import ast, importlib.abc, importlib.util, json, os, sys, types

script_path, target_module, activate_name = sys.argv[1], sys.argv[2], sys.argv[3]

source = open(script_path, encoding="utf-8").read()
tree = ast.parse(source, filename=script_path)
hook = None
for node in tree.body:
    if isinstance(node, ast.If):
        dumped = ast.dump(node.test)
        if "NANOTRON_DEVICE" in dumped:
            hook = node
            break
assert hook is not None, "hook not found"
code = compile(ast.fix_missing_locations(ast.Module(body=[hook], type_ignores=[])), script_path, "exec")

attempts = []


class _Spy(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == target_module or fullname.startswith(target_module + "."):
            attempts.append(fullname)
            raise ImportError(f"spy: {fullname} must not be imported when the hook is inactive")
        return None


sys.meta_path.insert(0, _Spy())
PARENTS = ("nanotron", "nanotron.npu")

cases = []
for raw in (None, "", "cuda", "cpu", "gpu", "npu2", "npu", " NPU ", "Npu"):
    # reset fake nanotron modules + env
    for key in (target_module, *PARENTS):
        sys.modules.pop(key, None)
    attempts.clear()
    calls = []
    fired = raw is not None and raw.strip().lower() == "npu"

    if fired:
        # Positive control: inject fake package hierarchy + stub activate — no real import.
        for parent in PARENTS:
            mod = types.ModuleType(parent)
            mod.__path__ = []
            sys.modules[parent] = mod
        target = types.ModuleType(target_module)
        target.__path__ = []
        setattr(target, activate_name, lambda *a, **k: calls.append(activate_name))
        sys.modules[target_module] = target

    if raw is None:
        os.environ.pop("NANOTRON_DEVICE", None)
    else:
        os.environ["NANOTRON_DEVICE"] = raw

    try:
        exec(code, {"os": os, "__name__": "__nanotron_hook_probe__"})
        error = None
    except BaseException as exc:  # noqa: BLE001
        error = type(exc).__name__ + ": " + str(exc)

    cases.append(
        {
            "env": raw,
            "fired": fired,
            "calls": calls,
            "attempts": list(attempts),
            "target_imported": target_module in sys.modules,
            "error": error,
        }
    )

print("NANOTRON_HOOK_PROBE " + json.dumps({"cases": cases}))
"""


@pytest.mark.cpu
@pytest.mark.parametrize("script_name", sorted(HOOK_SCRIPTS))
def test_hook_is_inert_without_npu_and_fires_only_for_normalized_npu(script_name):
    """env unset / non-npu ⇒ hook node imports nothing; npu (any case/space) ⇒ calls stub activate."""
    spec = HOOK_SCRIPTS[script_name]
    env = dict(os.environ)
    env.pop("NANOTRON_DEVICE", None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            _PROBE,
            str(REPO_ROOT / script_name),
            spec["module"],
            spec["activate"],
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert proc.returncode == 0, f"probe failed: {proc.stdout}\n{proc.stderr}"
    lines = [line for line in proc.stdout.splitlines() if line.startswith(_PROBE_SENTINEL)]
    assert lines, f"probe did not report an evidence line: {proc.stdout}\n{proc.stderr}"
    payload = json.loads(lines[-1][len(_PROBE_SENTINEL) :])

    for case in payload["cases"]:
        assert case["error"] is None, case
        if case["fired"]:
            assert case["calls"] == [spec["activate"]], f"{script_name} env={case['env']!r}: {case}"
        else:
            assert case["calls"] == [], f"{script_name} env={case['env']!r} must not trigger activate: {case}"
            assert case["attempts"] == [], f"{script_name} env={case['env']!r} must not attempt import: {case}"
            assert case["target_imported"] is False, f"{script_name} env={case['env']!r}: {case}"
