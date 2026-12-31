"""Mechanical check of the **escalating sites** of fused-kernel fallback (BLOCKER 3).

Why this file exists
--------------------
``nanotron.npu.fallback.record_fallback``'s ``escalate`` argument **defaults to ``True``**, and the
**default mode of ``NANOTRON_NPU_FUSED_FALLBACK`` is ``strict``**. So **every call site that does not
pass an explicit ``escalate`` decision raises ``FusedKernelFallbackError`` under the default
configuration** -- i.e. "an unsupported call shape aborts training by default".

The docs used to claim only the RMSNorm branch of ``kernels/layer_norm`` records and escalates; that
was **false**: there are also "fused kernel raised" in ``kernels/attention.py``, two in
``kernels/rotary.py``, two in ``kernels/moe_grouped.py``, P44 in ``patches/logging_.py`` and three
AdamW paths in ``patches/_torch_proxy.py``.

This file turns that contract into a mechanical assertion:

* enumerate **every** ``record_fallback(...)`` call site under ``src/nanotron/npu/**``;
* each call site either passes an **explicit** ``escalate=`` decision (which may be "do not
  escalate"), or it must appear in the default-escalating call-site table of
  ``docs/ascend_npu_training.md`` section 4.1.

Hence a **newly added call site** can no longer silently become fatal without a docs change.

Preconditions
-------------
* every test carries the **registered `cpu` marker** (C21': no new markers).
* pure AST / text check: **module import time touches neither torch / torch_npu / nanotron** (zero
  side effects at collection time).
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
NPU_SRC = REPO_ROOT / "src" / "nanotron" / "npu"
DOCS = REPO_ROOT / "docs" / "ascend_npu_training.md"

#: The path cell in the "escalating call sites" table must start with this (so every row points at npu source).
_DOC_PATH_PREFIX = "src/nanotron/npu/"


def _module_string_consts(tree: ast.Module) -> Dict[str, str]:
    """Module-level ``NAME = "literal"`` table."""
    consts: Dict[str, str] = {}
    for node in tree.body:
        targets: List[ast.expr] = []
        value: Optional[ast.expr] = None
        if isinstance(node, ast.Assign):
            targets = list(node.targets)
            value = node.value
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
            value = node.value
        if value is None or not isinstance(value, ast.Constant) or not isinstance(value.value, str):
            continue
        for target in targets:
            if isinstance(target, ast.Name):
                consts[target.id] = value.value
    return consts


def _reason_text(node: Optional[ast.expr]) -> Optional[str]:
    """Normalised ``reason`` argument of a ``record_fallback`` call.

    Literal strings are returned as-is; f-strings are reduced to the concatenation of
    their **constant** parts (stripped), so ``f"NpuFusedAdamW does not implement {x}"``
    becomes ``"NpuFusedAdamW does not implement"``.
    """
    if node is None:
        return None
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        parts = [
            value.value for value in node.values if isinstance(value, ast.Constant) and isinstance(value.value, str)
        ]
        joined = "".join(parts).strip()
        return joined or None
    return None


def _record_fallback_sites() -> List[Tuple[str, int, bool, Optional[str]]]:
    """``[(relative path, lineno, has_explicit_escalate, reason)]`` for every call site."""
    sites: List[Tuple[str, int, bool, Optional[str]]] = []
    for path in sorted(NPU_SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        consts = _module_string_consts(tree)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
            if name != "record_fallback":
                continue
            explicit = any(keyword.arg == "escalate" for keyword in node.keywords)
            reason_node = node.args[1] if len(node.args) >= 2 else None
            if reason_node is None:
                for keyword in node.keywords:
                    if keyword.arg == "reason":
                        reason_node = keyword.value
                        break
            # Allow alias constants besides ``record_fallback(op=..., reason=...)`` (consts as fallback).
            reason = _reason_text(reason_node)
            if reason is None and isinstance(reason_node, ast.Name):
                reason = consts.get(reason_node.id)
            relative = str(path.relative_to(REPO_ROOT)).replace("\\", "/")
            sites.append((relative, node.lineno, explicit, reason))
    return sites


def _documented_escalating_sites() -> Set[Tuple[str, str]]:
    """``{(relative path, reason)}`` rows of the "escalating call sites" table in the docs."""
    documented: Set[Tuple[str, str]] = set()
    for line in DOCS.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not (stripped.startswith("|") and stripped.endswith("|")):
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if len(cells) < 3:
            continue
        file_cell = cells[0].strip("`").strip()
        if not file_cell.startswith(_DOC_PATH_PREFIX):
            continue
        reason_cell = cells[1].strip("`").strip()
        if not reason_cell:
            continue
        documented.add((file_cell, reason_cell))
    return documented


@pytest.mark.cpu
def test_every_record_fallback_site_is_documented_or_explicit():
    """Every ``record_fallback(`` call site either passes ``escalate`` explicitly or is listed as escalating in the
    docs."""
    sites = _record_fallback_sites()
    assert sites, "no record_fallback call site found under src/nanotron/npu/** (did the scan break?)"

    documented = _documented_escalating_sites()
    assert (
        documented
    ), f"{DOCS} has no 'escalating call sites' table (its first column must be a `{_DOC_PATH_PREFIX}...` path)"

    undocumented: List[str] = []
    explicit_sites: List[str] = []
    escalating: List[str] = []
    for relative, lineno, explicit, reason in sites:
        label = f"{relative}:{lineno} reason={reason!r}"
        if explicit:
            explicit_sites.append(label)
            continue
        escalating.append(label)
        if reason is None:
            undocumented.append(
                f"{label} -- reason is not a statically resolvable literal, " "the docs cannot check it row by row"
            )
            continue
        if (relative, reason) not in documented:
            undocumented.append(f"{label} -- not listed in the docs' 'escalating call sites' table")

    assert not undocumented, (
        "these record_fallback call sites have **no** explicit escalate decision, so they raise "
        "FusedKernelFallbackError in the default strict mode, yet the docs do not list them as "
        "escalating (a new call site must also update the docs):\n  - " + "\n  - ".join(undocumented)
    )

    # Anti-vacuity: there must really be a "default escalating" call site (otherwise the default escalate=True
    # claim is empty).
    assert (
        escalating
    ), "no default-escalating record_fallback call site at all (the default escalate=True claim has no subject)"
    # Explicit-decision call sites must really exist (the two precondition dispatchers in attention).
    assert (
        explicit_sites
    ), "no call site passes escalate explicitly (the conditional-escalation claim in attention has no subject)"


@pytest.mark.cpu
def test_documented_escalating_sites_all_exist():
    """Every row of the docs table must map to a call site that really exists and has **no** explicit escalate."""
    sites = _record_fallback_sites()
    live = {(relative, reason) for relative, _, explicit, reason in sites if not explicit and reason}
    documented = _documented_escalating_sites()

    stale = sorted(documented - live)
    assert (
        not stale
    ), f"the escalating call site listed in the docs no longer exists (or now passes escalate explicitly): {stale}"

    # The default mode must still be strict (the premise of this contract).
    from nanotron.npu import fallback

    assert (
        fallback.DEFAULT_FALLBACK_MODE == "strict"
    ), "this file's contract assumes the default strict; if the default changes, update the docs and this test too"
    assert fallback.FALLBACK_MODES == ("record", "strict")
