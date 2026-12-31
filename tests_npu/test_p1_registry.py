"""Registry auditability cases (C7') -- `tests_npu/test_p1_registry.py`.

Covered criteria
----------------
===============================================  ======  ==================================================
case                                             marker  assertion points
===============================================  ======  ==================================================
``test_registry_rows_match_patches_plus_shims``  cpu     row count == patch count + shim count; ids
                                                         unique; entry sets consistent
``test_every_entry_has_target_condition_test``  cpu     every `target` / `condition` / `test` is
                                                         non-empty and valid
``test_every_test_pointer_resolves``            cpu     **every `test` field points at a real case**
                                                         (AST-parsed, never imported)
``test_enabled_patches_have_appliers``          cpu     every enabled patch has a target in
                                                         `APPLIER_MODULES`, and the applier module
                                                         source really declares that id (AST, no
                                                         import)
``test_repl_entries_carry_fingerprints``        cpu     every REPL has a parseable fingerprint that
                                                         matches the upstream source on disk
``test_disabled_entries_are_not_applied``       cpu     the 4 disabled ones (G01/G02/G01-windowed/
                                                         P20) carry a reason, are never applied, and
                                                         `apply_patch` refuses them with
                                                         `PatchError`
``test_triton_stub_decorators``                 cpu     every symbol declared by S10-S12b has a
                                                         source; the stub decorator self-test passes
                                                         (R6: real triton is installed -> stub path
                                                         is only statically checked)
``test_family_blocked_fails_fast_unless_forced`` cpu    a family blocked by the real package fails
                                                         fast by default (``ShimError`` with root /
                                                         reason / ids / FORCE_SHIM hint), writes
                                                         nothing to sys.modules and marks nothing
                                                         skipped; with
                                                         ``NANOTRON_NPU_FORCE_SHIM=1`` it logs a
                                                         WARNING and force-installs
``test_triton_family_blocked_warns_and_skips``   cpu     when the real ``triton`` package
                                                         (triton_ascend) is importable the old
                                                         semantics apply: WARNING + the whole family
                                                         is skipped (no exception, no shadow modules
                                                         left behind)
``test_shim_entries``                           npu      every shim is either applied (shadow module
                                                         owned correctly + declared symbols present)
                                                         or skipped (with a reason and no shadow
                                                         module left behind); the provider is
                                                         importable
``test_install_is_idempotent``                  npu     a second `install()` returns the same
                                                         report, the applied set and the shadow
                                                         module set are unchanged, and `selfcheck()`
                                                         is still ok
===============================================  ======  ==================================================

Prerequisites
-------------
* `cpu` cases import **only** `nanotron.npu.registry` / `nanotron.npu.patches` /
  `nanotron.npu.shims.triton` (all torch-free), activate nothing, and never call `torch.cuda.*`.
* `npu` cases need an available NPU (`require_npu` fixture); a `-m cpu` session does not activate
  bootstrap.
* **No torch / torch_npu / nanotron imports at module import time** (zero side effects at collection).
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

#: Allowed prefix for the `test` field in the registry (all entries in this round point to tests_npu/).
TEST_POINTER_ROOT = "tests_npu/"

#: **Explicit golden (intentional drift guard)** -- the set of disabled patches in the registry is
#: **exactly** these four: the two global torch patches (G01 / G02) + the windowed Tensor.to
#: reservation (G01-windowed) + P20 (`LlamaRMSNorm.forward` dtype coerce, disabled by default).
#: Adding / removing a disabled entry is a **design change** that must be edited here explicitly --
#: deriving the "disabled set" and the "enabled set" from the same source would degrade this
#: assertion into `X == X` and it could no longer catch accidental changes.
GOLDEN_DISABLED_IDS = frozenset({"G01", "G02", "G01-windowed", "P20"})

#: **Explicit golden (intentional drift guard)** -- the total number of shim entries in the registry.
#: The W10 sys.modules shadow-module table is both an **audit list** and a **load contract**, so a
#: change in the entry count is a design change.
GOLDEN_SHIM_COUNT = 16

#: **Explicit golden (intentional drift guard)** -- the registry id set of the triton-family stubs
#: provided by ``nanotron.npu.shims.triton``. The stub symbol-table check covers only these four;
#: one extra / one missing must be edited here explicitly.
GOLDEN_TRITON_STUB_IDS = frozenset({"S10", "S11", "S12", "S12b"})


# --------------------------------------------------------------------------- #
# Pure static helpers (never import the module under test)
# --------------------------------------------------------------------------- #


def _parse(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _module_string_consts(tree: ast.Module) -> Dict[str, str]:
    """Module-level `NAME = "literal"` table (used to resolve forms like `APPLYERS = {P01: apply_p01}`)."""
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


def _declared_patch_ids(tree: ast.Module) -> Set[str]:
    """Set of patch ids declared by an applier module (a single `PATCH_ID` or an `APPLYERS` mapping)."""
    consts = _module_string_consts(tree)
    declared: Set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = list(node.targets)
            value: Optional[ast.expr] = node.value
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
            value = node.value
        else:
            continue
        for target in targets:
            if not isinstance(target, ast.Name) or value is None:
                continue
            if target.id == "PATCH_ID" and isinstance(value, ast.Constant):
                if isinstance(value.value, str):
                    declared.add(value.value)
            if target.id == "APPLYERS" and isinstance(value, ast.Dict):
                for key in value.keys:
                    if isinstance(key, ast.Constant) and isinstance(key.value, str):
                        declared.add(key.value)
                    elif isinstance(key, ast.Name):
                        declared.add(consts.get(key.id, key.id))
    return declared


def _module_level_test_names(tree: ast.Module) -> Set[str]:
    names: Set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(node.name)
        elif isinstance(node, ast.ClassDef):
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    names.add(f"{node.name}::{child.name}")
    return names


def _split_test_pointer(pointer: str) -> Tuple[str, str]:
    """`tests_npu/x.py::test_y[param]` -> (`tests_npu/x.py`, `test_y`)."""
    path_part, _, node = pointer.partition("::")
    node = node.split("[", 1)[0].strip()
    return path_part.strip(), node


# --------------------------------------------------------------------------- #
# C7' -- row counts / fields / appliers / fingerprints / test pointers
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
def test_registry_rows_match_patches_plus_shims():
    """C7': `len(dump()) == len(dump_patches()) + len(dump_shims())`, ids are unique."""
    from nanotron.npu import registry

    entries = registry.dump()
    patches = registry.dump_patches()
    shims = registry.dump_shims()

    assert len(entries) == len(patches) + len(
        shims
    ), f"registry row counts inconsistent: dump={len(entries)} patches={len(patches)} shims={len(shims)}"
    ids = [entry.id for entry in entries]
    assert len(ids) == len(set(ids)), f"duplicate registry ids: {[i for i in ids if ids.count(i) > 1]}"
    assert {entry.id for entry in patches} | {entry.id for entry in shims} == set(ids)
    assert registry.validate() == [], f"registry.validate() reported problems: {registry.validate()}"


@pytest.mark.cpu
def test_every_entry_has_target_condition_test():
    """C7': every `target` / `condition` / `test` is non-empty; condition is always the single D1 (1) value."""
    from nanotron.npu import registry

    problems: List[str] = []
    for entry in registry.dump():
        for field in ("id", "condition", "test", "work_item"):
            value = getattr(entry, field, "")
            if not isinstance(value, str) or not value.strip():
                problems.append(f"{entry.id}: {field} is empty")
        if entry.condition != registry.CONDITION_NPU:
            problems.append(f"{entry.id}: condition={entry.condition!r}")
        target = getattr(entry, "target", None) or getattr(entry, "sys_modules_key", None)
        if not isinstance(target, str) or not target.strip():
            problems.append(f"{entry.id}: target/sys_modules_key is empty")
        if not getattr(entry, "risk", "").strip():
            problems.append(f"{entry.id}: risk is empty")
    assert not problems, "missing registry fields: " + "; ".join(problems)


@pytest.mark.cpu
def test_every_test_pointer_resolves():
    """C7': **every `test` field must point at a case that really exists** (AST-parsed, never imported).

    Pointer form: ``tests_npu/<file>.py::test_name`` (an optional parametrization suffix is stripped
    when parsing). Missing file / missing case name / pointing outside `tests_npu/` -> all fail.
    """
    from nanotron.npu import registry

    broken: List[str] = []
    checked = 0
    for entry in registry.dump():
        pointer = entry.test
        if not pointer.startswith(TEST_POINTER_ROOT):
            broken.append(f"{entry.id}: test pointer is not under {TEST_POINTER_ROOT} -> {pointer!r}")
            continue
        rel_path, node = _split_test_pointer(pointer)
        path = REPO_ROOT / rel_path
        if not path.is_file():
            broken.append(f"{entry.id}: file does not exist -> {rel_path}")
            continue
        if not node:
            broken.append(f"{entry.id}: pointer is missing the case name -> {pointer!r}")
            continue
        names = _module_level_test_names(_parse(path))
        if node not in names:
            broken.append(f"{entry.id}: case {node!r} does not exist in {rel_path}")
            continue
        checked += 1

    assert not broken, "dangling registry test pointers: " + "; ".join(broken)
    assert checked == len(registry.dump()), f"should check all {len(registry.dump())} entries, measured {checked}"


@pytest.mark.cpu
def test_enabled_patches_have_appliers():
    """C7': every enabled patch has an applier target, and the applier module source declares that id."""
    from nanotron.npu import registry
    from nanotron.npu.patches import APPLIER_MODULES

    problems: List[str] = []
    enabled = registry.enabled_patches()
    assert enabled, "no enabled patch in the registry (unexpected)"

    for spec in enabled:
        module_name = APPLIER_MODULES.get(spec.id)
        if module_name is None:
            problems.append(f"{spec.id}: enabled but has no target in APPLIER_MODULES")
            continue
        module_path = REPO_ROOT / "src" / (module_name.replace(".", "/") + ".py")
        if not module_path.is_file():
            problems.append(f"{spec.id}: applier module file does not exist -> {module_path}")
            continue
        declared = _declared_patch_ids(_parse(module_path))
        if spec.id not in declared:
            problems.append(f"{spec.id}: {module_name} does not declare this id (declared set {sorted(declared)})")

    assert not problems, "enabled patch missing applier: " + "; ".join(problems)

    # Disabled entries may have no applier (as with G01 / G02 / G01-windowed), but must carry a reason.
    for spec in registry.dump_patches():
        if not spec.enabled:
            assert spec.disabled_reason.strip(), f"{spec.id}: disabled but has no disabled_reason"


@pytest.mark.cpu
def test_repl_entries_carry_fingerprints():
    """C7': every REPL has a non-empty, parseable `upstream_fingerprint` matching the upstream source on disk."""
    from nanotron.npu import fingerprint, registry

    repl_specs = [spec for spec in registry.dump_patches() if spec.kind == "REPL"]
    assert repl_specs, "no REPL entries in the registry (does not match the W11b expectation)"

    problems: List[str] = []
    verified: List[str] = []
    for spec in repl_specs:
        pinned = spec.upstream_fingerprint
        if not pinned or not str(pinned).strip():
            problems.append(f"{spec.id}: REPL has no upstream_fingerprint")
            continue
        try:
            fingerprint.parse(pinned)
        except Exception as exc:  # noqa: BLE001 - collect into one readable problem
            problems.append(f"{spec.id}: fingerprint is not parseable: {exc}")
            continue
        matched, detail = fingerprint.check_pinned(pinned)
        if matched:
            verified.append(f"{spec.id}({detail})")
        else:
            problems.append(f"{spec.id}: fingerprint drifted from upstream source -> {detail}")

    assert not problems, "REPL fingerprint problems: " + "; ".join(problems)
    assert len(verified) == len(repl_specs), f"should check all {len(repl_specs)} REPLs, measured {len(verified)}"


@pytest.mark.cpu
def test_fingerprint_blob_only_drift_is_warning_but_ast_drift_fails():
    """Blob-only drift (AST matches) is a WARNING and passes; AST drift fails."""
    from nanotron.npu import fingerprint, registry

    repl_specs = [spec for spec in registry.dump_patches() if spec.kind == "REPL"]
    assert repl_specs, "no REPL entries in the registry (does not match the W11b expectation)"
    parsed = fingerprint.parse(repl_specs[0].upstream_fingerprint)

    different_blob = "f" * len(parsed.blob) if parsed.blob != "f" * len(parsed.blob) else "0" * len(parsed.blob)
    blob_drifted = fingerprint.format_fingerprint(parsed.path, parsed.symbol, different_blob, parsed.ast)
    matched, detail = fingerprint.check_pinned(blob_drifted)
    assert matched is True, f"blob-only drift (AST matches) should pass: {detail}"
    assert detail.startswith("WARNING"), f"blob-only drift must carry a WARNING: {detail!r}"

    different_ast = "f" * len(parsed.ast) if parsed.ast != "f" * len(parsed.ast) else "0" * len(parsed.ast)
    ast_drifted = fingerprint.format_fingerprint(parsed.path, parsed.symbol, parsed.blob, different_ast)
    matched, detail = fingerprint.check_pinned(ast_drifted)
    assert matched is False, f"AST drift must fail: {detail}"
    assert detail.startswith("DRIFT"), f"AST drift detail must start with DRIFT: {detail!r}"


@pytest.mark.cpu
def test_determinism_invalid_env_raises_bootstrap_error():
    """Invalid determinism env values raise ``NpuBootstrapError`` (not ``ValueError``)."""
    import importlib

    from nanotron.npu import bootstrap

    determinism = importlib.import_module("nanotron.npu.determinism")

    with pytest.raises(bootstrap.NpuBootstrapError):
        determinism._parse_level("3")
    with pytest.raises(bootstrap.NpuBootstrapError):
        determinism._parse_bool("maybe")


@pytest.mark.cpu
def test_disabled_entries_are_not_applied():
    """C7': **every** disabled entry carries a reason, is never applied, and refuses to install.

    The assertions come in two layers:

    * **explicit golden (intentional drift guard)** -- the disabled set is **exactly**
      :data:`GOLDEN_DISABLED_IDS`. This table is **deliberately** hard-coded: adding / removing a
      disabled entry is a **design change** that must be edited here explicitly, rather than letting
      a self-proving "both sides derived from the same source" assertion swallow it silently.
    * **derived invariants (still kept)** -- disabled (+) enabled == all patches, disjoint sets,
      every entry carries a reason, never applied, `apply_patch` must refuse.

    `apply_patch` raises `PatchError` for a disabled spec **before importing the applier**, so this
    case performs zero activation and zero torch imports in a `-m cpu` session.
    """
    from nanotron.npu import registry
    from nanotron.npu.patches import PatchError, apply_patch

    all_patches = registry.dump_patches()
    disabled = [spec for spec in all_patches if not spec.enabled]
    enabled_ids = {spec.id for spec in registry.enabled_patches()}
    disabled_ids = {spec.id for spec in disabled}

    assert (
        disabled
    ), "no disabled patch in the registry (does not match the design: this round has globally disabled entries)"
    # Explicit golden (drift guard): changing this table = a design change.
    assert disabled_ids == GOLDEN_DISABLED_IDS, (
        f"disabled set drifted: measured {sorted(disabled_ids)}, golden {sorted(GOLDEN_DISABLED_IDS)}. "
        "Adding / removing a disabled entry is a design change; GOLDEN_DISABLED_IDS must be updated explicitly."
    )
    assert disabled_ids | enabled_ids == {spec.id for spec in all_patches}, (
        f"disabled (+) enabled must cover all patches: disabled={sorted(disabled_ids)} "
        f"enabled={sorted(enabled_ids)} all={sorted(spec.id for spec in all_patches)}"
    )
    assert not (
        disabled_ids & enabled_ids
    ), f"disabled and enabled sets intersect: {sorted(disabled_ids & enabled_ids)}"

    for spec in disabled:
        assert spec.disabled_reason.strip(), f"{spec.id}: missing disabled_reason"
        assert registry.is_applied(spec.id) is False, f"{spec.id}: disabled entry was marked applied"
        with pytest.raises(PatchError):
            apply_patch(spec)

    assert registry.validate() == [], f"registry.validate() reported problems: {registry.validate()}"


@pytest.mark.cpu
def test_apply_all_marks_each_patch_before_a_later_failure(monkeypatch):
    """``on_applied`` fires right after each applied patch, so a later failure keeps it."""
    from nanotron.npu import patches, platform, registry

    monkeypatch.setenv("NANOTRON_DEVICE", "npu")
    monkeypatch.setattr(platform, "assert_supported", lambda *a, **k: None)

    specs = registry.enabled_patches()[:2]
    assert len(specs) == 2, f"at least 2 enabled patches are required, measured {len(specs)}"

    attempted: List[str] = []

    def _fake_apply_impl(spec):
        attempted.append(spec.id)
        if len(attempted) == 2:
            raise RuntimeError("second patch failed")
        return spec.id

    monkeypatch.setattr(patches, "_apply_patch_impl", _fake_apply_impl)

    seen: List[str] = []
    with pytest.raises(RuntimeError, match="second patch failed"):
        patches.apply_all(specs, on_applied=seen.append)

    assert attempted == [specs[0].id, specs[1].id], attempted
    assert seen == [specs[0].id], f"on_applied should only receive the patch that succeeded before the failure: {seen}"


@pytest.mark.cpu
def test_apply_patches_records_progress_before_failure_and_retry_skips(monkeypatch):
    """A mid-batch failure keeps per-patch marks; a retry only applies the remaining patch."""
    from nanotron.npu import bootstrap, patches, registry

    specs = registry.enabled_patches()[:2]
    assert len(specs) == 2, f"at least 2 enabled patches are required, measured {len(specs)}"
    applied = set()
    attempts = []

    def _mark_applied(*ids):
        applied.update(ids)
        return tuple(spec.id for spec in specs if spec.id in applied)

    def _fake_apply_all(batch, on_applied=None, platform_triple=None):
        ids = [spec.id for spec in batch]
        attempts.append(ids)
        if len(attempts) == 1:
            on_applied(ids[0])
            raise RuntimeError("mid-batch failure")
        for patch_id in ids:
            on_applied(patch_id)
        return tuple(ids)

    monkeypatch.setattr(registry, "enabled_patches", lambda: tuple(specs))
    monkeypatch.setattr(registry, "applied_ids", lambda: tuple(spec.id for spec in specs if spec.id in applied))
    monkeypatch.setattr(registry, "mark_applied", _mark_applied)
    monkeypatch.setattr(patches, "apply_all", _fake_apply_all)

    with pytest.raises(RuntimeError, match="mid-batch failure"):
        bootstrap._apply_patches()

    assert applied == {specs[0].id}, applied
    assert attempts == [[specs[0].id, specs[1].id]], attempts

    result = bootstrap._apply_patches()
    assert attempts[1] == [specs[1].id], attempts
    assert result == (specs[0].id, specs[1].id), result


@pytest.mark.cpu
def test_shims_install_all_rolls_back_partial_failure(monkeypatch):
    """A failure in a later shim family removes the shadow modules written by earlier families."""
    import sys
    from types import SimpleNamespace

    from nanotron.npu import platform
    from nanotron.npu import shims as shims_module
    from nanotron.npu.registry import ShimSpec
    from nanotron.npu.shims import _module, install_all

    keys = ("flash_attn", "grouped_gemm")
    specs = tuple(
        ShimSpec(
            id=f"T-ROLLBACK-{index}",
            sys_modules_key=key,
            provider="nanotron.npu.shims._module",
            symbols=("x",),
            risk="test-only: rollback",
            test="tests_npu/test_p1_registry.py::test_shims_install_all_rolls_back_partial_failure",
            work_item="P1-3",
            enabled=True,
        )
        for index, key in enumerate(keys)
    )
    monkeypatch.setenv("NANOTRON_DEVICE", "npu")
    monkeypatch.setattr(platform, "assert_supported", lambda *a, **k: ("Ascend910B3", "9.2.0", "2.14.0"))
    monkeypatch.setattr(_module, "family_blocked", lambda root, family_keys: None)

    saved = {key: sys.modules.pop(key, None) for key in keys}
    calls = []

    class _Builder:
        def __init__(self, root):
            self.root = root

        def install(self, family_specs):
            calls.append(self.root)
            if self.root == "grouped_gemm":
                raise RuntimeError("second family failed")
            for key, spec in family_specs.items():
                module = _module.make_shadow_module(key, spec.id, is_package=False)
                _module.publish(module)
            return tuple(family_specs)

    def _fake_import(name, *args, **kwargs):
        if name == "nanotron.npu.shims.flash_attn":
            return _Builder("flash_attn")
        if name == "nanotron.npu.shims.grouped_gemm":
            return _Builder("grouped_gemm")
        raise AssertionError(f"unexpected import {name}")

    monkeypatch.setattr(shims_module, "importlib", SimpleNamespace(import_module=_fake_import))
    try:
        with pytest.raises(RuntimeError, match="second family failed"):
            install_all(specs)
        assert calls == ["flash_attn", "grouped_gemm"], calls
        for key in keys:
            assert key not in sys.modules, f"{key}: shadow module was not rolled back"
    finally:
        for key, value in saved.items():
            if value is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value


@pytest.mark.cpu
def test_applier_modules_only_cover_registered_entries():
    """Invariant: ids in `APPLIER_MODULES` that are not enabled patches **must be disabled entries**.

    The forward direction (already in this file) is covered by ``test_enabled_patches_have_appliers``:
    every enabled patch must have an applier target; this case covers the other half: the applier
    table must not contain phantom ids that are "neither registered nor explicitly disabled" (which
    would make `apply_patch` raise ImportError / silently do nothing).
    """
    from nanotron.npu import registry
    from nanotron.npu.patches import APPLIER_MODULES

    enabled_ids = {spec.id for spec in registry.enabled_patches()}
    orphans = sorted(set(APPLIER_MODULES) - enabled_ids)

    # (1) Every id in the applier table must really be registered in the registry (otherwise
    #     apply_patch would blow up at import time / silently do nothing).
    unregistered = sorted(entry_id for entry_id in APPLIER_MODULES if registry.get(entry_id) is None)
    assert not unregistered, f"APPLIER_MODULES contains unregistered ids: {unregistered}"

    # (2) Ids without an enabled patch target can only come from **explicitly disabled** entries
    #     (today that is just P20) -- an id that is neither enabled nor explicitly disabled means
    #     the applier table and the registry have drifted apart.
    for entry_id in orphans:
        spec = registry.get(entry_id)
        assert (
            spec is not None and spec.enabled is False
        ), f"{entry_id}: in APPLIER_MODULES but neither an enabled patch nor a disabled entry"
        assert spec.disabled_reason.strip(), f"{entry_id}: disabled but missing disabled_reason"


# --------------------------------------------------------------------------- #
# R6 -- static check of the triton stubs (S10-S12b)
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
def test_triton_stub_decorators():
    """S10 / S11 (and S12 / S12b): the stub symbol table covers every symbol the registry declares,
    plus a decorator self-check.

    R6: the real `triton` is installed on this machine, the whole shim family is skipped, and the
    stub path **cannot be verified on hardware**; what is done here is a static check (symbol source
    table vs registry `symbols`) + the stub's own self-check (`stub_selftest()`, which only uses the
    stub objects and never touches real triton). The report must note "stub path not verified on
    hardware".
    """
    from nanotron.npu import registry
    from nanotron.npu.shims import triton as triton_stub

    shims = registry.dump_shims()
    specs = [spec for spec in shims if spec.sys_modules_key.split(".")[0] == "triton"]
    assert specs, "no triton-family shim in the registry (the stub symbol-table check would have nothing to check)"

    # Explicit golden (drift guard): the triton-family stubs are exactly S10 / S11 / S12 / S12b.
    # This table is **deliberately** hard-coded -- replacing it with the two-sided same-source
    # derivation "provider points at this stub == sys.modules keys rooted at triton" would make
    # "the stub family silently gains/loses one entry" completely silent.
    assert {spec.id for spec in specs} == GOLDEN_TRITON_STUB_IDS, (
        f"triton-family shim ids drifted: measured {sorted(spec.id for spec in specs)}, "
        f"golden {sorted(GOLDEN_TRITON_STUB_IDS)}"
    )

    # Derived invariant (still kept): the set of shims whose provider points at this stub ==
    # the set of keys rooted at triton (internal registry consistency).
    stub_provider_ids = {spec.id for spec in shims if spec.provider == f"{triton_stub.__name__}"}
    assert stub_provider_ids == {spec.id for spec in specs}, (
        f"triton-family shims and stub provider set are inconsistent: "
        f"keys={sorted(spec.id for spec in specs)} provider={sorted(stub_provider_ids)}"
    )

    missing: List[str] = []
    for spec in specs:
        table = triton_stub._SYMBOL_TABLES.get(spec.sys_modules_key, {})
        children = triton_stub._CHILDREN.get(spec.sys_modules_key, ())
        for symbol in spec.symbols:
            if symbol not in table and symbol not in children:
                missing.append(f"{spec.sys_modules_key}.{symbol}")
    assert not missing, f"triton stub is missing symbol sources: {missing}"

    # Decorator / annotation evaluation self-check (@jit / @heuristics / @autotune / tl.constexpr).
    triton_stub.stub_selftest()


@pytest.mark.cpu
def test_family_blocked_fails_fast_unless_forced(monkeypatch):
    """P1-5: a blocked family fails fast by default; ``NANOTRON_NPU_FORCE_SHIM=1`` forces install.

    Default assertions:
      * ``install_all`` raises ``ShimError`` whose message contains the family root, the
        reason, the skipped registry ids and the ``NANOTRON_NPU_FORCE_SHIM=1`` hint;
      * no shadow module is written to ``sys.modules`` and nothing is marked skipped.

    Forced assertions (``NANOTRON_NPU_FORCE_SHIM=1``):
      * a WARNING is logged and the shadow modules are force-installed (``installed_ids``
        non-empty, shadow modules present for both keys).
    """
    import logging
    import types

    from nanotron.npu import platform, registry
    from nanotron.npu.registry import ShimSpec
    from nanotron.npu.shims import _LOGGER as _shims_logger
    from nanotron.npu.shims import _module, install_all
    from nanotron.npu.shims._module import ShimError

    family_root = "grouped_gemm"
    keys = ("grouped_gemm", "grouped_gemm.ops")
    specs = (
        ShimSpec(
            id="T-BLOCK-1",
            sys_modules_key="grouped_gemm",
            provider="nanotron.npu.shims.grouped_gemm",
            symbols=("ops",),
            risk="test-only: family blocked warning",
            test="tests_npu/test_p1_registry.py::test_family_blocked_fails_fast_unless_forced",
            work_item="P1-5",
            enabled=True,
        ),
        ShimSpec(
            id="T-BLOCK-2",
            sys_modules_key="grouped_gemm.ops",
            provider="nanotron.npu.shims.grouped_gemm",
            symbols=("gmm",),
            risk="test-only: family blocked warning",
            test="tests_npu/test_p1_registry.py::test_family_blocked_fails_fast_unless_forced",
            work_item="P1-5",
            enabled=True,
        ),
    )

    # install_all requires NANOTRON_DEVICE=npu and the measured-platform gate; stub the
    # gate with a supported triple and make the real package "importable" for family_blocked.
    monkeypatch.setenv("NANOTRON_DEVICE", "npu")
    monkeypatch.delenv("NANOTRON_NPU_FORCE_SHIM", raising=False)
    monkeypatch.setattr(platform, "assert_supported", lambda *a, **k: ("Ascend910B3", "9.2.0", "2.14.0"))
    monkeypatch.setattr(_module, "real_package_available", lambda root: root == family_root)

    fake_provider = types.ModuleType("nanotron.npu.kernels.moe_grouped")
    fake_provider.gmm = lambda *a, **k: None
    monkeypatch.setitem(sys.modules, "nanotron.npu.kernels.moe_grouped", fake_provider)

    saved = {key: sys.modules.pop(key, None) for key in keys}
    skipped_before = registry.skipped_ids()
    try:
        with pytest.raises(ShimError) as excinfo:
            install_all(specs)
        message = str(excinfo.value)
        assert family_root in message, f"ShimError is missing the family root: {message!r}"
        assert "importable" in message, f"ShimError is missing the reason: {message!r}"
        assert "T-BLOCK-1" in message and "T-BLOCK-2" in message, f"ShimError is missing registry ids: {message!r}"
        assert "NANOTRON_NPU_FORCE_SHIM=1" in message, f"ShimError is missing the escape-hatch hint: {message!r}"
        for key in keys:
            assert not _module.is_shadow_module(
                sys.modules.get(key)
            ), f"{key}: blocked family left a shadow module behind"
        assert registry.skipped_ids() == skipped_before, "the default fail-fast must not mark anything skipped"

        monkeypatch.setenv("NANOTRON_NPU_FORCE_SHIM", "1")
        records = []

        class _Recorder(logging.Handler):
            def emit(self, record):
                records.append(record)

        handler = _Recorder(level=logging.WARNING)
        _shims_logger.addHandler(handler)
        try:
            result = install_all(specs)
        finally:
            _shims_logger.removeHandler(handler)

        assert result.installed_ids, "with FORCE_SHIM=1 the shadow modules must be installed successfully"
        assert set(result.installed_ids) == {"T-BLOCK-1", "T-BLOCK-2"}, result.installed_ids
        assert set(result.installed_keys) == set(keys), result.installed_keys
        for key in keys:
            assert _module.is_shadow_module(
                sys.modules.get(key)
            ), f"{key}: a shadow module should exist after the forced install"
        warnings = [record for record in records if record.levelno == logging.WARNING]
        assert warnings, "the FORCE_SHIM=1 forced install must log a WARNING"
        warning_text = "\n".join(record.getMessage() for record in warnings)
        assert family_root in warning_text and "NANOTRON_NPU_FORCE_SHIM" in warning_text, warning_text
    finally:
        for key, value in saved.items():
            if value is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value


@pytest.mark.cpu
def test_triton_family_blocked_warns_and_skips(monkeypatch):
    """When the real ``triton`` package (provided by ``triton_ascend``) is importable that is a normal
    environment: log a WARNING + skip the whole family, no failure.
    """
    import logging

    from nanotron.npu import platform
    from nanotron.npu.registry import ShimSpec
    from nanotron.npu.shims import _LOGGER as _shims_logger
    from nanotron.npu.shims import _module, install_all

    family_root = "triton"
    keys = ("triton", "triton.language")
    specs = (
        ShimSpec(
            id="T-TRITON-1",
            sys_modules_key="triton",
            provider="nanotron.npu.shims.triton",
            symbols=("jit",),
            risk="test-only: triton family blocked skip",
            test="tests_npu/test_p1_registry.py::test_triton_family_blocked_warns_and_skips",
            work_item="P1-5",
            enabled=True,
        ),
        ShimSpec(
            id="T-TRITON-2",
            sys_modules_key="triton.language",
            provider="nanotron.npu.shims.triton",
            symbols=("constexpr",),
            risk="test-only: triton family blocked skip",
            test="tests_npu/test_p1_registry.py::test_triton_family_blocked_warns_and_skips",
            work_item="P1-5",
            enabled=True,
        ),
    )

    monkeypatch.setenv("NANOTRON_DEVICE", "npu")
    monkeypatch.delenv("NANOTRON_NPU_FORCE_SHIM", raising=False)
    monkeypatch.setattr(platform, "assert_supported", lambda *a, **k: ("Ascend910B3", "9.2.0", "2.14.0"))
    monkeypatch.setattr(_module, "real_package_available", lambda root: root == family_root)

    saved = {key: sys.modules.pop(key, None) for key in keys}
    records = []

    class _Recorder(logging.Handler):
        def emit(self, record):
            records.append(record)

    handler = _Recorder(level=logging.WARNING)
    _shims_logger.addHandler(handler)
    try:
        result = install_all(specs)
    finally:
        _shims_logger.removeHandler(handler)
        for key, value in saved.items():
            if value is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value

    assert result.installed_keys == ()
    assert result.installed_ids == ()
    assert set(result.skipped) == {"T-TRITON-1", "T-TRITON-2"}
    for entry_id, reason in result.skipped.items():
        assert family_root in reason and "importable" in reason, f"{entry_id}: skip reason incomplete -> {reason!r}"
    assert result.family_status[family_root].startswith("skipped: ")
    assert "importable" in result.family_status[family_root]
    for key in keys:
        assert not _module.is_shadow_module(sys.modules.get(key)), f"{key}: blocked triton left a shadow module behind"

    warnings = [record for record in records if record.levelno == logging.WARNING]
    assert len(warnings) == 1, f"exactly 1 WARNING should be logged, measured {len(warnings)}"
    message = warnings[0].getMessage()
    assert family_root in message, f"WARNING is missing the family root: {message!r}"
    assert "importable" in message, f"WARNING is missing the reason: {message!r}"
    assert "T-TRITON-1" in message and "T-TRITON-2" in message, f"WARNING is missing registry ids: {message!r}"
    assert (
        "CUDA-only" in message and "incompatible with NPU" in message
    ), f"WARNING is missing the CUDA-only hint: {message!r}"


# --------------------------------------------------------------------------- #
# NPU session cases
# --------------------------------------------------------------------------- #


@pytest.mark.npu
def test_shim_entries(require_npu):
    """S1-S12b: every shim is either applied (shadow module owned correctly + declared symbols
    present) or skipped.

    This case is also the proof case for S1b / S4 / S6 / S8 (those four used to point at the never
    created `test_p1_kernels.py` / `test_p1_attention.py`; W22 changed the registry `test` field to
    point at this case -- see the registry fix list in `p1_step5/summary.md`).
    """
    import importlib.util

    from nanotron.npu import bootstrap, registry
    from nanotron.npu.shims import _module
    from nanotron.npu.shims import selfcheck as shim_selfcheck

    specs = registry.dump_shims()
    assert specs, "no shim entries in the registry"
    assert len({spec.id for spec in specs}) == len(specs), "duplicate shim ids"
    # Explicit golden (drift guard): the total shim entry count must be exactly 16.
    # Hard-coding this number forces "the shim table gains / loses one entry" to be confirmed
    # explicitly; `assert specs` (non-empty) would degrade it to "passes as long as one shim exists".
    assert (
        len(specs) == GOLDEN_SHIM_COUNT
    ), f"shim entry count drifted: measured {len(specs)}, golden {GOLDEN_SHIM_COUNT}"

    problems: List[str] = []
    applied_ids: List[str] = []
    skipped_ids: List[str] = []
    for spec in specs:
        assert spec.condition == registry.CONDITION_NPU, spec.id
        assert spec.enabled is True, f"{spec.id}: shim should be enabled"
        try:
            if importlib.util.find_spec(spec.provider) is None:
                problems.append(f"{spec.id}: provider {spec.provider} is not importable")
        except Exception as exc:  # noqa: BLE001
            problems.append(f"{spec.id}: probing provider {spec.provider} raised {exc}")

        if registry.is_applied(spec.id):
            applied_ids.append(spec.id)
            module = sys.modules.get(spec.sys_modules_key)
            if module is None:
                problems.append(f"{spec.id}: applied but sys.modules has no {spec.sys_modules_key}")
                continue
            owner = _module.shim_id_of(module)
            if owner != spec.id:
                problems.append(f"{spec.id}: shadow module owner is {owner!r}")
            module_dict = getattr(module, "__dict__", {})
            for symbol in spec.symbols:
                if symbol not in module_dict:
                    problems.append(f"{spec.id}: missing declared symbol {spec.sys_modules_key}.{symbol}")
        elif registry.is_skipped(spec.id):
            skipped_ids.append(spec.id)
            reason = registry.skipped_reasons().get(spec.id, "")
            if not reason.strip():
                problems.append(f"{spec.id}: skipped but has no reason")
            if _module.is_shadow_module(sys.modules.get(spec.sys_modules_key)):
                problems.append(f"{spec.id}: skipped yet left a shadow module behind")
        else:
            problems.append(f"{spec.id}: neither applied nor skipped")

    assert not problems, "shim audit problems: " + "; ".join(problems)

    report = shim_selfcheck(specs)
    assert report.ok, f"shims.selfcheck failed: {report.errors}"

    # Local facts recorded here: flash_attn / grouped_gemm have no real package -> applied;
    # triton has a real package -> skipped.
    assert set(applied_ids) | set(skipped_ids) == {spec.id for spec in specs}
    assert bootstrap.is_installed() is True, "require_npu should have activated bootstrap"


@pytest.mark.npu
def test_install_is_idempotent(require_npu):
    """`bootstrap.install()` is idempotent: the second call returns the same report and process state is unchanged."""
    from nanotron.npu import bootstrap, registry

    first = bootstrap.install()
    assert bootstrap.is_installed() is True
    assert bootstrap.get_install_report() is first

    applied_before = registry.applied_ids()
    shadow_before = sorted(
        key for key, module in list(sys.modules.items()) if bootstrap.SHIM_MARKER in getattr(module, "__dict__", {})
    )
    skipped_before = registry.skipped_ids()

    second = bootstrap.install()

    assert second is first, "the second install() should return the same cached InstallReport"
    assert registry.applied_ids() == applied_before, "the second install() must not change the applied set"
    assert registry.skipped_ids() == skipped_before, "the second install() must not change the skipped set"
    shadow_after = sorted(
        key for key, module in list(sys.modules.items()) if bootstrap.SHIM_MARKER in getattr(module, "__dict__", {})
    )
    assert shadow_after == shadow_before, "the second install() must not add or lose shadow modules"

    check = bootstrap.selfcheck()
    assert check.ok, f"selfcheck failed after the second install(): {check.errors}"


@pytest.mark.npu
def test_install_retry_after_selfcheck_failure_does_not_double_wrap(require_npu, monkeypatch):
    """A retry after a selfcheck failure must not re-apply already-applied patches.

    Regression: a failed ``selfcheck()`` resets ``_INSTALLED`` to False while the appliers
    stay installed; a retry used to call every applier again and double-wrap stacked
    wrappers (P47/P58 on ``DistributedTrainer.__init__``, P48/P52, P36/P53).
    """
    from nanotron.npu import bootstrap, patches, registry
    from nanotron.trainer import DistributedTrainer

    def _chain_depth(func):
        depth = 0
        seen = set()
        while func is not None and id(func) not in seen:
            seen.add(id(func))
            depth += 1
            func = getattr(func, "__nanotron_npu_wrapped__", None)
        return depth

    assert bootstrap.is_installed() is True, "require_npu should have installed the bootstrap"
    init_before = DistributedTrainer.__dict__.get("__init__")
    depth_before = _chain_depth(init_before)
    applied_before = registry.applied_ids()

    calls = []
    original_apply_all = patches.apply_all

    def counting_apply_all(specs, on_applied=None, platform_triple=None):
        calls.append(tuple(spec.id for spec in specs))
        return original_apply_all(specs, on_applied=on_applied, platform_triple=platform_triple)

    monkeypatch.setattr(patches, "apply_all", counting_apply_all)
    # Simulate the state after a selfcheck failure: the patches are still installed, but
    # the cached "installed" flag was reset so the next install() runs the full path again.
    monkeypatch.setattr(bootstrap, "_INSTALLED", False)
    monkeypatch.setattr(bootstrap, "_INSTALL_REPORT", None)

    report = bootstrap.install()

    assert report.installed is True
    assert calls == [], f"retry must not re-apply already-applied patches, got {calls}"
    assert registry.applied_ids() == applied_before
    assert (
        _chain_depth(DistributedTrainer.__dict__.get("__init__")) == depth_before
    ), "retry double-wrapped DistributedTrainer.__init__"
    assert bootstrap.selfcheck().ok, "retry must leave the bootstrap selfcheck green"
