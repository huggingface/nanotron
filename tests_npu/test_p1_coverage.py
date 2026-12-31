"""Invariant tests for the three-layer coverage reconciliation (``nanotron.npu.coverage``).

Covered criteria
----------------
===========================================  ======  =================================================
Test                                         marker  What is asserted
===========================================  ======  =================================================
``test_coverage_import_is_torch_free``      cpu     `import nanotron.npu.coverage` pulls in neither
                                                     torch / torch_npu / any ``nanotron.npu.patches.*``
                                                     (L2 must be imported lazily)
``test_build_report_shape``                 cpu     `build_report()` schema / three layers /
                                                     classification / allow_list / violations /
                                                     consistent shape
``test_l1_applied_subset_of_l2``            cpu     ``L1_applied <= (L2_applied | L2_skipped_with_reason)``
                                                     -- four branches of a synthetic report + the real
                                                     report
``test_zero_hit_training_path_breaks``      cpu     a TRAINING_PATH_IDS member with zero hits =>
                                                     `assert_consistent` raises
                                                     ``CoverageInconsistencyError``; no raise with hits
``test_zero_step_resume_has_no_violation``  cpu     zero-step / already-finished resume (loop-gated ids
                                                     have zero hits) **must not** produce a coverage
                                                     violation (BLOCKER 1 regression)
``test_training_path_ids_have_record_hit``  cpu     every TRAINING_PATH_IDS id has at least one
                                                     reachable ``record_hit`` site under
                                                     ``src/nanotron/npu/**`` (R1)
``test_allow_list_members_are_exempt``      cpu     ALLOW_LIST members with zero hits are **not**
                                                     violations
``test_hit_counter_round_trip``             cpu     `record_hit` / `get_hits` / `reset_hits` round trip
                                                     + copy semantics
``test_training_path_ids_are_enabled``      cpu     every TRAINING_PATH_IDS id is registered, enabled
                                                     and disjoint from MODEL_CONDITIONAL_IDS / ALLOW_LIST
``test_every_patch_id_is_classified``       cpu     the four buckets (training-path / model-conditional
                                                     / allow-listed / unclassified) cover every patch id
                                                     exactly once, with no duplicates across or within
                                                     buckets
``test_position_ids_branch_ids_match_the_applier``  cpu  ``coverage.POSITION_IDS_BRANCH_IDS`` and
                                                     ``position_ids.BRANCH_HIT_IDS`` share one source
                                                     (anti-drift), and branch ids are not registry entries
``test_position_ids_branch_hit_breaks_training_invariant``  cpu  any ``P6x/position_ids`` branch hit > 0 in
                                                     a training report => violation + fail-loud; entry
                                                     hits do not trigger; exemptions must be explicit with
                                                     a reason
``test_position_ids_branch_hits_helper``     cpu     ``position_ids_branch_hits`` only returns non-zero
                                                     branch hits
===========================================  ======  =================================================

Preconditions
-------------
* every test carries the **registered `cpu` marker** (C21': no new markers).
* **module import time touches neither torch / torch_npu / nanotron** (zero side effects at
  collection time).
* violation checks are always driven by a **synthetic report** through
  `coverage.violations` / `assert_consistent` -- so the "zero hits must explode" invariant
  can be proven in a `-m cpu` session without NPU or install, instead of relying on a real
  training run.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
NPU_SRC = REPO_ROOT / "src" / "nanotron" / "npu"
SENTINEL = "NANOTRON_NPU_COVERAGE_PROBE "

#: The four classification buckets (one-to-one with the values of ``coverage._classification``).
BUCKETS = ("allow-listed", "training-path", "model-conditional", "unclassified")

#: BLOCKER 1 -- a **deliberate** golden: **all** call sites of these four ids live inside
#: ``trainer.train()``'s iteration loop / behind the step-range gate / after the generator's
#: first ``next()``, so a **legitimate** zero-step run (``initial_iter_step > last_iter_step``,
#: e.g. resuming at the last step) records **zero hits** for them. They **must** stay in
#: ``MODEL_CONDITIONAL_IDS``; moving them back into ``TRAINING_PATH_IDS`` would make a run
#: that did nothing wrong exit non-zero. Changing this table = changing the classification,
#: which must also change the membership rule of ``coverage.TRAINING_PATH_IDS``.
LOOP_GATED_IDS = ("P45", "P46", "P48", "P56")


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def _synthetic_report(
    applied: Iterable[str] = (),
    *,
    l2_applied: Iterable[str] = (),
    hits: Optional[Dict[str, int]] = None,
    registry_skips: Optional[Dict[str, str]] = None,
    applier_skipped_targets: Optional[Dict[str, Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """Minimal L1/L2/L3 report accepted by :func:`coverage.violations` / ``assert_consistent``.

    ``assert_consistent`` recomputes ``violations`` when the report carries no
    ``"violations"`` key, so the synthetic report deliberately omits it.
    """
    applied_ids = list(applied)
    l2_applied_ids = list(l2_applied)
    applier_skipped_targets = applier_skipped_targets or {}
    entries: Dict[str, Any] = {}
    for entry_id in applied_ids:
        record: Dict[str, Any] = {
            "state": "applied" if entry_id in l2_applied_ids else "not-applied",
            "detail": "synthetic",
            "module": "synthetic",
        }
        if entry_id in applier_skipped_targets:
            record["skipped_targets"] = dict(applier_skipped_targets[entry_id])
        entries[entry_id] = record
    return {
        "schema": "synthetic",
        "l1_intent": {
            "applied": applied_ids,
            "skipped_reasons": dict(registry_skips or {}),
        },
        "l2_applier": {"entries": entries, "applied": l2_applied_ids},
        "l3_runtime": {"hits": dict(hits or {})},
    }


# --------------------------------------------------------------------------- #
# import purity
# --------------------------------------------------------------------------- #

_PROBE = r"""
import json, sys
import nanotron.npu.coverage as coverage

payload = {
    "torch": "torch" in sys.modules,
    "torch_npu": "torch_npu" in sys.modules,
    "patch_modules": sorted(name for name in sys.modules if name.startswith("nanotron.npu.patches")),
    "schema": coverage.REPORT_SCHEMA,
    "training_path_ids": list(coverage.TRAINING_PATH_IDS),
}
print("NANOTRON_NPU_COVERAGE_PROBE " + json.dumps(payload))
"""


@pytest.mark.cpu
def test_coverage_import_is_torch_free():
    """`import nanotron.npu.coverage` must be torch-free and **must not** pull in any applier module.

    L2 (the applier truth) may only be imported lazily inside :func:`coverage.build_report` --
    otherwise "the audit module drags the audited object into the process itself" would make
    the L1/L2 observations pollute each other.
    """
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.pop("NANOTRON_DEVICE", None)
    proc = subprocess.run(
        [sys.executable, "-c", _PROBE],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert (
        proc.returncode == 0
    ), f"probe subprocess exit code {proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"

    payload: Dict[str, Any] = {}
    for line in proc.stdout.splitlines():
        if line.startswith(SENTINEL):
            payload = json.loads(line[len(SENTINEL) :])
    assert payload, f"probe returned no evidence line\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"

    assert payload["torch"] is False, f"importing coverage must not pull in torch ({payload})"
    assert payload["torch_npu"] is False, f"importing coverage must not pull in torch_npu ({payload})"
    assert payload["patch_modules"] == [], f"importing coverage must not pull in applier modules ({payload})"
    assert payload["training_path_ids"], "TRAINING_PATH_IDS is empty (did the classification table drift?)"


# --------------------------------------------------------------------------- #
# report shape
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
def test_build_report_shape():
    """Shape of `build_report()`: schema / three layers / classification / allow_list / violation fields."""
    from nanotron.npu import coverage, registry

    report = coverage.build_report()

    assert report["schema"] == coverage.REPORT_SCHEMA
    for layer in ("l1_intent", "l2_applier", "l3_runtime"):
        assert isinstance(report[layer], dict), f"{layer} must be a dict"
    assert "error" not in report["l1_intent"], f"the L1 layer itself failed: {report['l1_intent'].get('error')}"
    assert "error" not in report["l2_applier"], f"the L2 layer itself failed: {report['l2_applier'].get('error')}"
    assert "error" not in report["l3_runtime"], f"the L3 layer itself failed: {report['l3_runtime'].get('error')}"

    assert set(report["l2_applier"]) >= {"entries", "applied", "not_applied", "not_applicable", "errors"}
    assert set(report["l3_runtime"]) >= {"hits", "hit_ids", "fallback_counts", "fallback_events"}
    assert report["allow_list"] == dict(coverage.ALLOW_LIST)
    assert report["training_path_ids"] == list(coverage.TRAINING_PATH_IDS)

    # classification must match the registry entry by entry (nothing missing, nothing extra).
    entry_ids = {entry.id for entry in registry.dump()}
    assert set(report["classification"]) == entry_ids, (
        f"classification disagrees with the registry: missing {sorted(entry_ids - set(report['classification']))} "
        f"extra {sorted(set(report['classification']) - entry_ids)}"
    )
    assert set(report["classification"].values()) <= set(BUCKETS)

    assert isinstance(report["violations"], list)
    assert report["consistent"] is (not report["violations"])

    # In an unactivated process L1 claims nothing -> it is necessarily self-consistent.
    assert report["l1_intent"]["applied"] == list(registry.applied_ids())
    assert coverage.format_report(report).startswith("nanotron.npu coverage")


# --------------------------------------------------------------------------- #
# invariant 1: L1_applied ⊆ (L2_applied ∪ L2_skipped_with_reason)
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
def test_l1_applied_subset_of_l2():
    """Every id L1 claims as applied must be confirmed installed by L2, **or** come with an explicit skip reason."""
    from nanotron.npu import coverage, registry

    # The target id is derived from MODEL_CONDITIONAL_IDS (not a training-path member), so this
    # test only checks the first invariant and is not disturbed by the "zero hits" one.
    patch_ids = {entry.id for entry in registry.dump_patches()}
    candidates = [entry_id for entry_id in coverage.MODEL_CONDITIONAL_IDS if entry_id in patch_ids]
    assert candidates, "no registered patch in MODEL_CONDITIONAL_IDS (did the classification table drift?)"
    target = candidates[0]
    hits = {target: 1}

    # (1) L2 confirms installed -> no violation
    confirmed = _synthetic_report([target], l2_applied=[target], hits=hits)
    assert coverage.violations(confirmed) == [], coverage.violations(confirmed)

    # (2) L2 not installed, but the registry records a skip reason -> no violation
    registry_skip = _synthetic_report([target], hits=hits, registry_skips={target: "optional dependency missing"})
    assert coverage.violations(registry_skip) == [], coverage.violations(registry_skip)

    # (3) L2 not installed, but the applier records skipped_targets -> no violation
    applier_skip = _synthetic_report(
        [target],
        hits=hits,
        applier_skipped_targets={target: {"mod::sym": "ImportError: datatrove"}},
    )
    assert coverage.violations(applier_skip) == [], coverage.violations(applier_skip)

    # (4) neither installed nor any reason given -> must report a violation naming that id
    silent = _synthetic_report([target], hits=hits)
    problems = coverage.violations(silent)
    assert problems, "L1 claims applied while L2 neither confirms nor gives a reason: a violation must be reported"
    assert any(target in problem for problem in problems), problems

    # The real report satisfies the same invariant (an unactivated process has an empty L1 -> trivially true).
    report = coverage.build_report()
    l1_applied = set(report["l1_intent"]["applied"])
    l2_applied = set(report["l2_applier"]["applied"])
    l1_skipped = set(report["l1_intent"].get("skipped_reasons") or {})
    applier_skipped = {
        entry_id for entry_id, record in report["l2_applier"]["entries"].items() if record.get("skipped_targets")
    }
    uncovered = l1_applied - (l2_applied | l1_skipped | applier_skipped)
    assert not uncovered, f"L1 claims applied but neither L2 confirms nor a skip reason exists: {sorted(uncovered)}"


# --------------------------------------------------------------------------- #
# invariant 2: training-path entries must show runtime hits
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
def test_zero_hit_training_path_breaks():
    """A TRAINING_PATH_IDS member with zero hits -> `assert_consistent` must raise CoverageInconsistencyError."""
    from nanotron.npu import coverage

    assert coverage.TRAINING_PATH_IDS, "TRAINING_PATH_IDS is empty (the invariant has no subject)"

    for entry_id in coverage.TRAINING_PATH_IDS:
        silent = _synthetic_report([entry_id], l2_applied=[entry_id], hits={})
        problems = coverage.violations(silent)
        assert any(
            entry_id in problem for problem in problems
        ), f"{entry_id}: zero hits must report a violation, observed {problems}"
        with pytest.raises(coverage.CoverageInconsistencyError) as excinfo:
            coverage.assert_consistent(silent)
        assert entry_id in str(excinfo.value)

        # The same id is not a violation as soon as it has a hit (proving the assertion above is not vacuous).
        live = _synthetic_report([entry_id], l2_applied=[entry_id], hits={entry_id: 3})
        assert coverage.violations(live) == [], coverage.violations(live)
        assert coverage.assert_consistent(live) is live

    # A training-path id that was not applied claims nothing -> not a violation.
    not_applied = _synthetic_report([], hits={})
    assert coverage.violations(not_applied) == []


@pytest.mark.cpu
def test_allow_list_members_are_exempt():
    """ALLOW_LIST members report no violation even with zero hits (an exemption must be explicit and explainable one
    by one)."""
    from nanotron.npu import coverage

    assert coverage.ALLOW_LIST, "ALLOW_LIST is empty (the exemption mechanism has no subject)"
    for entry_id, reason in coverage.ALLOW_LIST.items():
        assert reason.strip(), f"{entry_id}: an exemption must carry a reason"
        report = _synthetic_report([entry_id], l2_applied=[entry_id], hits={})
        assert (
            coverage.violations(report) == []
        ), f"{entry_id} is in ALLOW_LIST, zero hits must not report a violation: {coverage.violations(report)}"
        assert coverage.assert_consistent(report) is report
        assert coverage._classification(entry_id) == "allow-listed"


@pytest.mark.cpu
def test_zero_step_resume_has_no_violation():
    """BLOCKER 1 regression: a zero-step / already-finished resume **must not** produce a coverage violation.

    Scenario: ``initial_iter_step = metadata.last_train_step + 1`` > ``last_iter_step =
    config.tokens.train_steps`` (e.g. ``examples/npu/v6_resume.yaml`` with
    ``--resume-from v1_llama/30``, or ``r1_smollm2_real.yaml`` resuming at 200) -> the loop body
    never executes once, and the four "only triggered inside the loop" ids legitimately record
    **zero hits**. The assertion is that `assert_consistent` passes; a positive control is kept
    as well: an unconditional patch that is really dead **still** has to explode.
    """
    from nanotron.npu import coverage

    training = set(coverage.TRAINING_PATH_IDS)
    conditional = set(coverage.MODEL_CONDITIONAL_IDS)

    # (1) the classification itself: loop-gated ids must already be out of TRAINING_PATH_IDS
    #     (otherwise the assertion below would fail spuriously).
    assert set(LOOP_GATED_IDS) <= conditional, (
        f"loop-gated ids must be classified model-conditional, "
        f"observed missing {sorted(set(LOOP_GATED_IDS) - conditional)}"
    )
    assert not (
        set(LOOP_GATED_IDS) & training
    ), f"loop-gated ids must not stay in TRAINING_PATH_IDS: {sorted(set(LOOP_GATED_IDS) & training)}"
    assert training, "TRAINING_PATH_IDS is empty (the invariant has no subject)"

    # (2) synthetic report of a zero-step resume: every entry applied and confirmed by L2.
    #     training-path ids **before/outside** the loop hit as usual (they are unrelated to the
    #     step range); the four loop-gated ids legitimately have zero hits.
    applied = sorted(training | set(LOOP_GATED_IDS))
    hits = {entry_id: 1 for entry_id in training}
    report = _synthetic_report(applied, l2_applied=applied, hits=hits)
    assert all(int(report["l3_runtime"]["hits"].get(entry_id, 0)) == 0 for entry_id in LOOP_GATED_IDS)
    problems = coverage.violations(report)
    assert problems == [], f"a zero-step resume must be self-consistent, observed violations: {problems}"
    assert coverage.assert_consistent(report) is report

    # (3) anti-vacuity / positive control: if any **unconditional** training-path id among the
    #     same "zero hit" set is really dead, it must explode.
    dead = sorted(training)[0]
    dead_report = _synthetic_report([dead], l2_applied=[dead], hits={})
    dead_problems = coverage.violations(dead_report)
    assert any(
        dead in problem for problem in dead_problems
    ), f"{dead} is an unconditional training-path id, zero hits must report a violation, observed {dead_problems}"
    with pytest.raises(coverage.CoverageInconsistencyError):
        coverage.assert_consistent(dead_report)


# --------------------------------------------------------------------------- #
# R1: every TRAINING_PATH_IDS id has a reachable record_hit call site
# --------------------------------------------------------------------------- #


def _module_string_consts(tree: ast.Module) -> Dict[str, str]:
    """Module-level ``NAME = "literal"`` table (``P01 = "P01"`` / ``PATCH_ID = "P06"``)."""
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


def _resolve_id(node: ast.expr, consts: Dict[str, str]) -> Optional[str]:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name):
        return consts.get(node.id)
    return None


def _record_hit_ids() -> "Dict[str, Set[str]]":
    """``id -> {anchor kind}`` for every reachable ``record_hit`` anchor under ``src/nanotron/npu``.

    Three anchor kinds are recognised (all of them end in a ``coverage.record_hit`` call):

    * ``record_hit(<id>)``           -- direct, static call site;
    * ``setattr(<w>, _PATCH_MARK, <id>)`` -- the wrapper is stamped with the id and the
      ``_torch_proxy`` factory hook :func:`_record_wrapper_hit` records the hit from that
      mark (this is how every ``WRAP-PROXY`` id such as P51 records hits);
    * ``_install_proxy_on(<id>, ...)`` -- the trainer's chained proxy installer, which stamps
      the same mark (P52).
    """
    found: Dict[str, Set[str]] = {}
    for path in sorted(NPU_SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        consts = _module_string_consts(tree)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
            if name == "record_hit" and node.args:
                entry_id = _resolve_id(node.args[0], consts)
                if entry_id:
                    found.setdefault(entry_id, set()).add("record_hit")
            elif name == "setattr" and len(node.args) >= 3:
                attribute = node.args[1]
                marker = (
                    attribute.value
                    if isinstance(attribute, ast.Constant) and isinstance(attribute.value, str)
                    else consts.get(attribute.id)
                    if isinstance(attribute, ast.Name)
                    else None
                )
                if marker == "__nanotron_npu_patch__":
                    entry_id = _resolve_id(node.args[2], consts)
                    if entry_id:
                        found.setdefault(entry_id, set()).add("mark-stamp")
            elif name == "_install_proxy_on" and node.args:
                entry_id = _resolve_id(node.args[0], consts)
                if entry_id:
                    found.setdefault(entry_id, set()).add("proxy-install")
    return found


@pytest.mark.cpu
def test_training_path_ids_have_record_hit():
    """R1: every ``TRAINING_PATH_IDS`` id has at least one reachable ``record_hit`` site.

    Deleting a ``record_hit`` call inside some wrapper (or deleting the proxy mark stamp) makes
    this test fail, turning "the coverage counter silently loses its subject" into a test
    failure instead of an empty assertion at runtime.
    """
    from nanotron.npu import coverage

    assert coverage.TRAINING_PATH_IDS, "TRAINING_PATH_IDS is empty (the invariant has no subject)"

    # Premise of the dynamic anchors: the proxy factory really converts the mark into a record_hit.
    proxy_source = (NPU_SRC / "patches" / "_torch_proxy.py").read_text(encoding="utf-8")
    assert (
        "_record_wrapper_hit" in proxy_source
    ), "the L3 counting hook of the proxy was deleted (WRAP-PROXY ids would lose their hits)"
    assert (
        "_coverage.record_hit(str(mark))" in proxy_source
    ), "the L3 counting hook of the proxy no longer calls record_hit"

    found = _record_hit_ids()
    missing = {
        entry_id: sorted(found.get(entry_id, set()))
        for entry_id in coverage.TRAINING_PATH_IDS
        if not found.get(entry_id)
    }
    assert not missing, (
        "these TRAINING_PATH_IDS members have no reachable record_hit site under src/nanotron/npu/**:" f"{missing}"
    )
    # Anti-vacuity: the scan must really have matched something (otherwise the assertion above is vacuous).
    assert found, "the scan found no record_hit site at all (is the scanning logic broken?)"


# --------------------------------------------------------------------------- #
# L3 hit counter
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
def test_hit_counter_round_trip():
    """`record_hit` / `get_hits` / `reset_hits` round trip, and `get_hits` returns a copy."""
    from nanotron.npu import coverage

    coverage.reset_hits()
    try:
        assert coverage.get_hits() == {}

        coverage.record_hit("P01")
        coverage.record_hit("P01")
        coverage.record_hit("P56")

        hits = coverage.get_hits()
        assert hits == {"P01": 2, "P56": 1}, hits

        # Copy semantics: mutating the returned value must not pollute the module's internal counter.
        hits["P01"] = 99
        assert coverage.get_hits()["P01"] == 2

        # An unregistered id is still just counted (a diagnostic counter must not raise on unknown ids).
        coverage.record_hit("NOT-A-REGISTRY-ID")
        assert coverage.get_hits()["NOT-A-REGISTRY-ID"] == 1
    finally:
        coverage.reset_hits()
    assert coverage.get_hits() == {}


# --------------------------------------------------------------------------- #
# W4 -- training invariant: no position_ids branch may be taken in a training report
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
def test_position_ids_branch_ids_match_the_applier():
    """``coverage.POSITION_IDS_BRANCH_IDS`` and the applier's ``BRANCH_HIT_IDS`` are the same set of ids.

    Each side keeps its own literal list (coverage must be torch-free and **must not** pull in
    the applier module), so this test is their only anti-drift anchor. A branch id is **not** a
    registry id: it must not enter any classification table and must not affect
    ``_classification``.
    """
    from nanotron.npu import coverage, registry
    from nanotron.npu.patches import position_ids as pid

    assert coverage.POSITION_IDS_BRANCH_SUFFIX == pid.BRANCH_HIT_SUFFIX == "/position_ids"
    assert coverage.POSITION_IDS_BRANCH_IDS == tuple(pid.BRANCH_HIT_IDS[patch_id] for patch_id in pid.PATCH_IDS)
    assert len(set(coverage.POSITION_IDS_BRANCH_IDS)) == len(coverage.POSITION_IDS_BRANCH_IDS)

    registry_ids = {entry.id for entry in registry.dump()}
    assert not (
        set(coverage.POSITION_IDS_BRANCH_IDS) & registry_ids
    ), "a branch hit id is not a registry entry and must not be confused with the classification tables"
    for branch_id in coverage.POSITION_IDS_BRANCH_IDS:
        patch_id, _, keyword = branch_id.partition("/")
        assert patch_id in pid.PATCH_IDS, branch_id
        assert keyword == "position_ids", branch_id
        assert (
            coverage._classification(branch_id) == "unclassified"
        ), "a branch id must not be caught by the classification table (it is not a registry entry)"


@pytest.mark.cpu
def test_position_ids_branch_hit_breaks_training_invariant():
    """Training invariant (W4): any ``P6x/position_ids`` branch hit > 0 => violation + fail-loud.

    Rationale: coverage is only produced by ``nanotron.npu.entry`` (the training entry point), and
    training calls the model **without** passing ``position_ids``, so a branch hit in a training
    report means "training reached code that only the generation path should take". Three
    boundaries are pinned as well: an entry hit on its own does **not** trigger (training really
    does hit the P62-P67 entry counters); zero branch hits do **not** trigger; an exemption must be
    explicit and carry a reason.
    """
    from nanotron.npu import coverage

    assert coverage.POSITION_IDS_BRANCH_IDS, "the branch id table is empty (the invariant has no subject)"
    assert (
        coverage.TRAINING_POSITION_IDS_ALLOW_LIST == {}
    ), "the exemption table must be empty by default -- any exemption must be an explicit, reasoned change"

    for branch_id in coverage.POSITION_IDS_BRANCH_IDS:
        report = _synthetic_report([], hits={branch_id: 3})
        problems = coverage.violations(report)
        assert any(
            branch_id in problem for problem in problems
        ), f"{branch_id}: a branch hit in a training report must report a violation, observed {problems}"
        assert any(
            "3 branch hit(s)" in problem for problem in problems
        ), f"{branch_id}: the violation must name the hit count, observed {problems}"
        assert any("must never take the position_ids branch" in problem for problem in problems), problems
        with pytest.raises(coverage.CoverageInconsistencyError) as excinfo:
            coverage.assert_consistent(report)
        assert branch_id in str(excinfo.value)

    # Zero branch hits => no trigger (the invariant is not a vacuous assertion).
    clean = _synthetic_report([], hits={})
    assert coverage.violations(clean) == []
    assert coverage.assert_consistent(clean) is clean

    # An entry hit (**does** happen during training) must not be misjudged as a branch hit.
    entry_only = _synthetic_report(["P62"], l2_applied=["P62"], hits={"P62": 5})
    assert coverage.violations(entry_only) == [], coverage.violations(entry_only)

    # An explicit exemption must carry a reason and only removes that single id (the others still explode).
    branch_id = coverage.POSITION_IDS_BRANCH_IDS[0]
    other_id = coverage.POSITION_IDS_BRANCH_IDS[-1]
    coverage.TRAINING_POSITION_IDS_ALLOW_LIST[branch_id] = "unit-test exemption"
    try:
        exempt = _synthetic_report([], hits={branch_id: 1, other_id: 1})
        problems = coverage.violations(exempt)
        assert not any(branch_id in problem for problem in problems), problems
        assert any(other_id in problem for problem in problems), problems
    finally:
        coverage.TRAINING_POSITION_IDS_ALLOW_LIST.pop(branch_id, None)


@pytest.mark.cpu
def test_position_ids_branch_hits_helper():
    """``position_ids_branch_hits`` returns only non-zero branch hits and can read the live counter."""
    from nanotron.npu import coverage

    assert coverage.position_ids_branch_hits({}) == {}
    assert coverage.position_ids_branch_hits({"P62": 4, "P01": 1}) == {}
    branch_id = coverage.POSITION_IDS_BRANCH_IDS[0]
    assert coverage.position_ids_branch_hits({branch_id: 2}) == {branch_id: 2}

    coverage.reset_hits()
    try:
        coverage.record_hit(branch_id)
        assert coverage.position_ids_branch_hits() == {branch_id: 1}
    finally:
        coverage.reset_hits()


# --------------------------------------------------------------------------- #
# classification tables
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
def test_training_path_ids_are_enabled():
    """Every TRAINING_PATH_IDS id: registered + enabled + a patch, and disjoint from the other two tables."""
    from nanotron.npu import coverage, registry

    training = set(coverage.TRAINING_PATH_IDS)
    conditional = set(coverage.MODEL_CONDITIONAL_IDS)
    allow = set(coverage.ALLOW_LIST)

    assert training, "TRAINING_PATH_IDS is empty"
    for entry_id in sorted(training):
        spec = registry.get(entry_id)
        assert spec is not None, f"{entry_id} is not registered"
        assert isinstance(spec, registry.PatchSpec), f"{entry_id} must be a patch (not a shim)"
        assert spec.enabled is True, f"{entry_id} claims to protect a training path but is a disabled entry"
        assert entry_id not in conditional, f"{entry_id} also appears in MODEL_CONDITIONAL_IDS"
        assert entry_id not in allow, f"{entry_id} also appears in ALLOW_LIST"

    assert not (training & conditional), f"training ∩ conditional = {sorted(training & conditional)}"
    assert not (training & allow), f"training ∩ allow = {sorted(training & allow)}"
    assert not (conditional & allow), f"conditional ∩ allow = {sorted(conditional & allow)}"


@pytest.mark.cpu
def test_every_patch_id_is_classified():
    """The four buckets cover every patch id exactly once, with no duplicates across or within buckets."""
    from nanotron.npu import coverage, registry

    patch_ids = [entry.id for entry in registry.dump_patches()]
    assert patch_ids, "the registry has no patch entries"

    # No duplicates inside a bucket (the tuple / dict itself must not hold duplicate keys).
    for name, collection in (
        ("TRAINING_PATH_IDS", coverage.TRAINING_PATH_IDS),
        ("MODEL_CONDITIONAL_IDS", coverage.MODEL_CONDITIONAL_IDS),
    ):
        assert len(set(collection)) == len(collection), f"{name} contains duplicate ids"

    buckets: Dict[str, List[str]] = {bucket: [] for bucket in BUCKETS}
    for entry_id in patch_ids:
        membership = [
            entry_id in coverage.TRAINING_PATH_IDS,
            entry_id in coverage.MODEL_CONDITIONAL_IDS,
            entry_id in coverage.ALLOW_LIST,
        ]
        assert sum(membership) <= 1, f"{entry_id} appears in several classification tables at once: {membership}"
        bucket = coverage._classification(entry_id)
        assert bucket in BUCKETS, f"{entry_id}: unknown classification {bucket!r}"
        buckets[bucket].append(entry_id)

    classified = {entry_id for ids in buckets.values() for entry_id in ids}
    assert classified == set(
        patch_ids
    ), f"the classification tables do not cover every patch id: missing {sorted(set(patch_ids) - classified)}"
    assert sum(len(ids) for ids in buckets.values()) == len(
        patch_ids
    ), "the classification result contains duplicate counts"

    # The derived buckets must agree with the explicit tables (not two different definitions).
    assert set(buckets["training-path"]) == set(coverage.TRAINING_PATH_IDS)
    assert set(buckets["model-conditional"]) == set(coverage.MODEL_CONDITIONAL_IDS)
    assert set(buckets["allow-listed"]) == set(coverage.ALLOW_LIST)

    # unclassified may only hold disabled entries (today exactly G01 / G01-windowed / P20).
    for entry_id in buckets["unclassified"]:
        spec = registry.get(entry_id)
        assert (
            spec is not None and spec.enabled is False
        ), f"{entry_id} is unclassified yet not a disabled entry: the classification table missed it"
