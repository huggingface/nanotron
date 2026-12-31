"""Tests for the NPU generation entry point (``nanotron.npu.generate_entry``) -- **none of them touch NPU / torch**.

Why this file exists
--------------------
The upstream generation path (``run_generate.py`` -> ``nanotron.generation.decode``) hard-codes
``device="cuda"`` in 9 places, while the registry explicitly excludes the inference path from the patch
surface. ``generate_entry`` solves this with one **added** entry point: explicit opt-in -> single / multi
machine guard (single machine with world size > 2 logs a WARNING and passes, multi machine is refused)
-> ``bootstrap.install()`` -> ``transfer_to_npu`` -> in-process ``runpy`` delegation to
``run_generate.py``. This file pins that **order** and the whitelist rule "upstream may only gain the
top ``NANOTRON_DEVICE=npu`` activation hook (scheme A)".

=================================================  ======  ==============================================
Test                                               marker  What is asserted
=================================================  ======  ==============================================
``test_opt_in_is_required_before_anything``        cpu     no opt-in / ``cuda`` => ``NpuExplicitOptInRequired``,
                                                           and **zero shim / zero patch / zero transfer_to_npu**
``test_single_card_guard_is_reused``               cpu     the entry calls ``bootstrap.require_single_card``
                                                           (reused, not re-implemented) and does so
                                                           **before** ``install()``
``test_two_card_guard_is_allowed``                 cpu     world size == 2 => guard passes and install /
                                                           transfer / run proceed as usual
``test_multi_card_is_warned_then_installs``        cpu     single machine with world size > 2 => WARNING, then
                                                           install / transfer / run proceed as usual
``test_multi_node_is_refused_before_install``      cpu     multi node (LOCAL_WORLD_SIZE < WORLD_SIZE) =>
                                                           ``NpuMultiCardUnsupported``, registry / shim state
                                                           untouched
``test_missing_local_world_size_is_refused_before_install`` cpu
                                                           ``WORLD_SIZE > 1`` without ``LOCAL_WORLD_SIZE`` =>
                                                           also refused before install, zero state change
``test_order_is_optin_guard_install_transfer_run`` cpu     call order = (1) -> (1a) -> (2) -> (3a) -> (3b) -> (4)
                                                           (not reorderable)
``test_device_capability_env_default_and_override`` cpu    ``TORCH_NPU_DEVICE_CAPABILITY`` only setdefault, never
                                                           overrides an explicit operator value
``test_argv_is_forwarded_unchanged``               cpu     ``sys.argv == [<repo>/run_generate.py, *argv]``,
                                                           ``run_name="__main__"``, no flag stripped / rewritten
``test_npu_only_flag_is_parsed_and_stripped``     cpu     ``--max-micro-batch-size`` is parsed in both
                                                           spellings, **stripped from argv** and written into
                                                           the NPU-only env var
``test_npu_only_flag_rejects_invalid_values``     cpu     0 / negative / non-integer / duplicated / value
                                                           starting with ``--`` / missing value => ``ValueError``
                                                           with **zero install / transfer / run**
``test_absent_flag_keeps_default_behaviour``      cpu     no flag => env var not written, argv forwarded
                                                           verbatim (upstream's hard-coded
                                                           ``max_micro_batch_size=2`` still applies)
``test_flag_is_validated_before_install``         cpu     an invalid value fails fast **before** ``install()``
``test_upstream_diff_respects_whitelist``         cpu     the upstream diff outside the whitelist is empty
                                                           (allow-set semantics; the whitelist does not
                                                           require every entry to change; untracked files
                                                           included)
``test_module_import_is_torch_free``              cpu     import time pulls neither ``torch`` / ``torch_npu``
                                                           (subprocess probe)
``test_no_upstream_file_is_modified``             cpu     ``git status`` shows only whitelist + adaptation
                                                           path changes (allow-set semantics; untracked files
                                                           included)
``test_transfer_to_npu_self_guards_opt_in``       cpu     the **first statement** of ``install_transfer_to_npu``
                                                           is the opt-in guard (AST static check)
``test_transfer_to_npu_refuses_without_opt_in``   cpu     no opt-in => ``NpuExplicitOptInRequired`` and
                                                           **zero import attempts** (meta_path spy)
``test_transfer_to_npu_has_zero_side_effects``    cpu     no opt-in => ``torch.cuda`` / ``torch.Tensor.to`` /
                                                           ``torch.nn.Module.to`` are verbatim unchanged
                                                           (subprocess + positive control)
=================================================  ======  ==============================================

Preconditions
-------------
* every test carries the registered ``cpu`` marker; **module import time touches neither torch / torch_npu /
  nanotron**;
* ``bootstrap.install`` / ``install_transfer_to_npu`` / ``runpy.run_path`` are all replaced by sentinels, so
  nothing is **ever** activated, ``torch_npu`` is never imported and no NPU is used.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

import pytest

#: tests_npu/ -> <repo>
REPO_ROOT = Path(__file__).resolve().parents[1]

#: Source path of this entry point (static check only; no import, no activation).
ENTRY_SOURCE = REPO_ROOT / "src" / "nanotron" / "npu" / "generate_entry.py"

#: Allowed adaptation prefixes -- any other path counts as an **upstream file**.
ADAPTATION_PREFIXES = ("src/nanotron/npu/", "tests_npu/", "examples/npu/")

#: The **only** upstream files that may be modified (scheme A: top NPU activation hook + resume fix).
UPSTREAM_EDIT_WHITELIST = (
    "README.md",
    "run_train.py",
    "run_generate.py",
    "src/nanotron/helpers.py",
    "src/nanotron/serialize/optimizer.py",
    "src/nanotron/data/dataloader.py",
    ".pre-commit-config.yaml",
)

#: Exclusions outside the adaptation paths (no other upstream path may change, whitelist excepted).
ZERO_DIFF_EXCLUDES = (
    ":!src/nanotron/npu",
    ":!tests_npu",
    ":!examples/npu",
    ":!docs/ascend_npu_training.md",
)

#: Untracked files that are not upstream changes (e.g. local scratch artifacts).
UNTRACKED_IGNORE_PREFIXES = ("extra-info/",)

#: Base commit fallback: prefer env ``NANOTRON_UPSTREAM_BASE`` / ``origin/main`` merge-base.
BASE_COMMIT = "a1d47c7e"


def _resolve_base_commit() -> str:
    """Base commit: env ``NANOTRON_UPSTREAM_BASE`` -> ``merge-base HEAD origin/main`` -> ``BASE_COMMIT``."""
    env_base = os.environ.get("NANOTRON_UPSTREAM_BASE")
    if env_base and env_base.strip():
        return env_base.strip()
    proc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "merge-base", "HEAD", "origin/main"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if proc.returncode == 0:
        resolved = proc.stdout.strip()
        if resolved:
            return resolved
    return BASE_COMMIT


def _changed_upstream_paths(base: str) -> set:
    """Upstream changed paths: ``base`` tree-diff (committed + worktree changes) union untracked files (``??``)."""
    changed = set()
    for revision_args, is_status in (
        (["diff", "--name-only", base], False),
        (["status", "--porcelain", "--untracked-files=all"], True),
    ):
        proc = subprocess.run(
            ["git", "-C", str(REPO_ROOT), *revision_args, "--", ".", *ZERO_DIFF_EXCLUDES],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if proc.returncode != 0:  # pragma: no cover - not a git checkout / base commit missing
            pytest.skip(f"git {revision_args[0]} unavailable: {proc.stderr.strip()}")
        if is_status:
            for line in proc.stdout.splitlines():
                if line.startswith("?? "):
                    path = line[3:].strip()
                    if not path:
                        continue
                    if path == "extra-info" or path.startswith(UNTRACKED_IGNORE_PREFIXES):
                        continue
                    changed.add(path)
        else:
            changed.update(line.strip() for line in proc.stdout.splitlines() if line.strip())
    return changed


def _assert_only_whitelisted_upstream_changes() -> None:
    """Only whitelisted upstream paths may change (allow-set semantics; untracked files count as changes)."""
    base = _resolve_base_commit()
    changed = _changed_upstream_paths(base)
    offenders = sorted(changed - set(UPSTREAM_EDIT_WHITELIST))
    assert not offenders, (
        f"upstream files outside the whitelist were modified (base {base}): {offenders}\n"
        f"allowed upstream whitelist: {sorted(UPSTREAM_EDIT_WHITELIST)}"
    )


class _Reached(RuntimeError):
    """Sentinel raised by a stubbed step (proves the previous steps let us through)."""


def _record_calls(monkeypatch) -> Dict[str, List[str]]:
    """Stub steps 2 / 3b / 4 with recorders; returns ``{"install": [...], "transfer": [...], "run": [...]}``.

    3a ``ensure_device_capability_env`` only does ``os.environ.setdefault``, so it is **not** replaced
    (it must really take effect; ``test_device_capability_env_default_and_override`` checks it).
    """
    from nanotron.npu import bootstrap, generate_entry

    calls: Dict[str, List[str]] = {"install": [], "transfer": [], "run": []}

    def _install(*args, **kwargs):
        calls["install"].append("install")

    def _transfer(*args, **kwargs):
        calls["transfer"].append("transfer")

    def _run_path(path, *args, **kwargs):
        calls["run"].append(f"{path}|run_name={kwargs.get('run_name')}|argv={sys.argv}")

    monkeypatch.delenv(generate_entry.DEVICE_CAPABILITY_ENV_VAR, raising=False)
    monkeypatch.setattr(bootstrap, "install", _install, raising=True)
    monkeypatch.setattr(generate_entry, "install_transfer_to_npu", _transfer, raising=True)
    monkeypatch.setattr(generate_entry.runpy, "run_path", _run_path, raising=True)
    return calls


def _snapshot():
    """``(applied_ids, is_installed, shadow modules)`` -- used to prove "nothing was installed"."""
    from nanotron.npu import bootstrap, registry

    shadow = {
        key for key, module in list(sys.modules.items()) if bootstrap.SHIM_MARKER in getattr(module, "__dict__", {})
    }
    return registry.applied_ids(), bootstrap.is_installed(), shadow


# --------------------------------------------------------------------------- #
# (a) explicit opt-in
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
@pytest.mark.parametrize("device", [None, "", "cuda", "cpu", "gpu"])
def test_opt_in_is_required_before_anything(monkeypatch, device):
    """Without an explicit ``NANOTRON_DEVICE=npu`` => the entry fails fast and installs no shim / patch."""
    from nanotron.npu import bootstrap, generate_entry

    before = _snapshot()
    if device is None:
        monkeypatch.delenv("NANOTRON_DEVICE", raising=False)
    else:
        monkeypatch.setenv("NANOTRON_DEVICE", device)
    calls = _record_calls(monkeypatch)

    with pytest.raises(bootstrap.NpuExplicitOptInRequired) as excinfo:
        generate_entry.main(["--ckpt-path", "unused"])

    message = str(excinfo.value)
    assert "No shim and no patch has been installed" in message, message
    assert "nanotron.npu.generate_entry" in message, "the error message must give the actionable usage of this entry"
    assert calls == {"install": [], "transfer": [], "run": []}, f"without opt-in no step may be reached: {calls}"
    assert _snapshot() == before, "without opt-in the registry / bootstrap / sys.modules state must not change"


# --------------------------------------------------------------------------- #
# (b) single-card guard is reused (not re-implemented)
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
def test_single_card_guard_is_reused(monkeypatch):
    """The entry must call ``bootstrap.require_single_card`` (reused), and do so before ``install()``."""
    from nanotron.npu import bootstrap, generate_entry

    order: List[str] = []

    def _guard():
        order.append("guard")
        return 1

    monkeypatch.setenv("NANOTRON_DEVICE", "npu")
    monkeypatch.delenv(generate_entry.DEVICE_CAPABILITY_ENV_VAR, raising=False)
    monkeypatch.setattr(bootstrap, "require_single_card", _guard, raising=True)
    monkeypatch.setattr(bootstrap, "install", lambda *a, **k: order.append("install"), raising=True)
    monkeypatch.setattr(
        generate_entry,
        "ensure_device_capability_env",
        lambda: order.append("capability"),
        raising=True,
    )
    monkeypatch.setattr(generate_entry, "install_transfer_to_npu", lambda *a, **k: order.append("transfer"))
    monkeypatch.setattr(generate_entry.runpy, "run_path", lambda *a, **k: order.append("run"))

    assert generate_entry.main(["--ckpt-path", "unused"]) == 0
    assert order == ["guard", "install", "capability", "transfer", "run"], f"the order must not be changed: {order}"


@pytest.mark.cpu
def test_two_card_guard_is_allowed(monkeypatch):
    """world size == 2 (two cards) => the guard passes and install / transfer / runpy proceed as usual."""
    from nanotron.npu import bootstrap, generate_entry

    monkeypatch.setenv("NANOTRON_DEVICE", "npu")
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    monkeypatch.delenv(bootstrap.MULTI_CARD_OVERRIDE_ENV_VAR, raising=False)
    calls = _record_calls(monkeypatch)

    original_argv = list(sys.argv)
    try:
        assert generate_entry.main(["--ckpt-path", "unused"]) == 0
    finally:
        sys.argv = original_argv

    assert calls["install"] == ["install"], f"a two-card start must install as usual: {calls}"
    assert calls["transfer"] == ["transfer"], calls
    assert len(calls["run"]) == 1, calls


@pytest.mark.cpu
def test_multi_card_is_warned_then_installs(monkeypatch):
    """world size > 2 (single machine) => logs a WARNING and passes, then install / transfer / runpy as usual."""
    import logging

    from nanotron.npu import bootstrap, generate_entry

    monkeypatch.setenv("NANOTRON_DEVICE", "npu")
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    monkeypatch.delenv(bootstrap.MULTI_CARD_OVERRIDE_ENV_VAR, raising=False)
    calls = _record_calls(monkeypatch)

    records = []

    class _Recorder(logging.Handler):
        def emit(self, record):
            records.append(record)

    handler = _Recorder(level=logging.WARNING)
    bootstrap._LOGGER.addHandler(handler)
    original_argv = list(sys.argv)
    try:
        assert generate_entry.main(["--ckpt-path", "unused"]) == 0
    finally:
        bootstrap._LOGGER.removeHandler(handler)
        sys.argv = original_argv

    warnings = [record.getMessage() for record in records if record.levelno >= logging.WARNING]
    assert any("UNTESTED" in message or "untested" in message for message in warnings), warnings
    assert calls["install"] == ["install"], f"a >2 card start must install as usual: {calls}"
    assert calls["transfer"] == ["transfer"], calls
    assert len(calls["run"]) == 1, calls


@pytest.mark.cpu
def test_multi_node_is_refused_before_install(monkeypatch):
    """Multi node (WORLD_SIZE=4 / LOCAL_WORLD_SIZE=2) => the existing ``NpuMultiCardUnsupported``, zero shim / patch
    / transfer."""
    from nanotron.npu import bootstrap, generate_entry

    before = _snapshot()
    monkeypatch.setenv("NANOTRON_DEVICE", "npu")
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    monkeypatch.delenv(bootstrap.MULTI_CARD_OVERRIDE_ENV_VAR, raising=False)
    calls = _record_calls(monkeypatch)

    with pytest.raises(bootstrap.NpuMultiCardUnsupported) as excinfo:
        generate_entry.main(["--ckpt-path", "unused"])

    assert bootstrap.MULTI_CARD_OVERRIDE_ENV_VAR in str(excinfo.value)
    assert calls == {"install": [], "transfer": [], "run": []}, f"a multi-node start must not reach install: {calls}"
    assert _snapshot() == before, "a multi-node start must not apply any entry / load any shim"


@pytest.mark.cpu
def test_missing_local_world_size_is_refused_before_install(monkeypatch):
    """``WORLD_SIZE > 1`` without ``LOCAL_WORLD_SIZE`` => refused before ``install()`` as multi-node / unknown
    layout."""
    from nanotron.npu import bootstrap, generate_entry

    before = _snapshot()
    monkeypatch.setenv("NANOTRON_DEVICE", "npu")
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)
    monkeypatch.delenv(bootstrap.MULTI_CARD_OVERRIDE_ENV_VAR, raising=False)
    calls = _record_calls(monkeypatch)

    with pytest.raises(bootstrap.NpuMultiCardUnsupported) as excinfo:
        generate_entry.main(["--ckpt-path", "unused"])

    assert bootstrap.MULTI_CARD_OVERRIDE_ENV_VAR in str(excinfo.value)
    assert calls == {
        "install": [],
        "transfer": [],
        "run": [],
    }, f"missing LOCAL_WORLD_SIZE must not reach install: {calls}"
    assert _snapshot() == before, "a refusal path must not apply any entry / load any shim"


# --------------------------------------------------------------------------- #
# (c) ordering + argv forwarding
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
def test_activate_for_generation_is_idempotent_when_already_installed(monkeypatch):
    """Already installed (generate_entry.main -> runpy -> run_generate.py hook) => no second activation / parse."""
    from nanotron.npu import bootstrap, generate_entry

    def _forbidden(*args, **kwargs):  # pragma: no cover - fails as soon as it is called
        raise AssertionError("the idempotent path must not call install / parse / transfer again")

    monkeypatch.setenv("NANOTRON_DEVICE", "npu")
    monkeypatch.setattr(generate_entry, "_GENERATION_ACTIVATED", True, raising=False)
    monkeypatch.setattr(bootstrap, "install", _forbidden, raising=True)
    monkeypatch.setattr(generate_entry, "parse_npu_flags", _forbidden, raising=True)
    monkeypatch.setattr(generate_entry, "install_transfer_to_npu", _forbidden, raising=True)

    original_argv = list(sys.argv)
    try:
        sys.argv = ["run_generate.py", "--ckpt-path", "ckpt/200", "--max-new-tokens", "32"]
        assert generate_entry.activate_for_generation() == [
            "--ckpt-path",
            "ckpt/200",
            "--max-new-tokens",
            "32",
        ]
        assert sys.argv == ["run_generate.py", "--ckpt-path", "ckpt/200", "--max-new-tokens", "32"]
    finally:
        sys.argv = original_argv


@pytest.mark.cpu
def test_order_is_optin_guard_install_transfer_run(monkeypatch):
    """(1) opt-in -> (1a) single/multi machine guard -> (2) install -> (3a) capability -> (3b) transfer_to_npu ->
    (4) runpy."""
    from nanotron.npu import bootstrap, generate_entry

    order: List[str] = []

    monkeypatch.setenv("NANOTRON_DEVICE", "npu")
    monkeypatch.setattr(bootstrap, "require_explicit_opt_in", lambda: order.append("option") or "npu", raising=True)
    monkeypatch.setattr(bootstrap, "require_single_card", lambda: order.append("guard") or 1, raising=True)
    monkeypatch.setattr(bootstrap, "install", lambda *a, **k: order.append("install"), raising=True)
    monkeypatch.setattr(generate_entry, "ensure_device_capability_env", lambda: order.append("capability"))
    monkeypatch.setattr(generate_entry, "install_transfer_to_npu", lambda *a, **k: order.append("transfer"))
    monkeypatch.setattr(generate_entry.runpy, "run_path", lambda *a, **k: order.append("run"))

    generate_entry.main(["--ckpt-path", "unused"])
    assert order == [
        "option",
        "guard",
        "install",
        "capability",
        "transfer",
        "run",
    ], f"the order must not be changed: {order}"


@pytest.mark.cpu
def test_device_capability_env_default_and_override(monkeypatch):
    """``TORCH_NPU_DEVICE_CAPABILITY`` only ``setdefault``: default when unset, an explicit value is respected as
    is."""
    import os

    from nanotron.npu import generate_entry

    monkeypatch.delenv(generate_entry.DEVICE_CAPABILITY_ENV_VAR, raising=False)
    assert generate_entry.ensure_device_capability_env() == generate_entry.DEVICE_CAPABILITY_DEFAULT
    assert os.environ[generate_entry.DEVICE_CAPABILITY_ENV_VAR] == generate_entry.DEVICE_CAPABILITY_DEFAULT

    monkeypatch.setenv(generate_entry.DEVICE_CAPABILITY_ENV_VAR, "9.0")
    assert (
        generate_entry.ensure_device_capability_env() == "9.0"
    ), "a value explicitly exported by the operator must not be overridden"
    assert os.environ[generate_entry.DEVICE_CAPABILITY_ENV_VAR] == "9.0"


@pytest.mark.cpu
@pytest.mark.parametrize(
    "argv",
    [
        ["--ckpt-path", "ckpt/200"],
        ["--ckpt-path", "ckpt/200", "--max-new-tokens", "32"],
        ["--ckpt-path=ckpt/200", "--use-cache", "--dp", "1", "--tp", "1", "--pp", "1"],
        [],
    ],
)
def test_argv_is_forwarded_unchanged(monkeypatch, argv):
    """argv is forwarded **verbatim**: nothing added, stripped or rewritten; ``run_name="__main__"``; in-process
    delegation."""
    from nanotron.npu import generate_entry

    monkeypatch.setenv("NANOTRON_DEVICE", "npu")
    for name in ("WORLD_SIZE", "LOCAL_WORLD_SIZE"):
        monkeypatch.delenv(name, raising=False)
    calls = _record_calls(monkeypatch)

    original_argv = list(sys.argv)
    try:
        assert generate_entry.main(argv) == 0
    finally:
        sys.argv = original_argv

    assert calls["install"] == ["install"] and calls["transfer"] == ["transfer"]
    assert len(calls["run"]) == 1, calls
    path, _, rest = calls["run"][0].partition("|")
    assert Path(path) == REPO_ROOT / "run_generate.py", f"must delegate to upstream run_generate.py: {path}"
    assert "run_name=__main__" in rest, rest
    assert f"argv={[str(REPO_ROOT / 'run_generate.py'), *argv]}" in rest, rest


# --------------------------------------------------------------------------- #
# (c2) the single NPU-only flag: --max-micro-batch-size
# --------------------------------------------------------------------------- #


def _forwarded_argv(calls: Dict[str, List[str]]) -> List[str]:
    """The argv ``run_generate.py`` actually sees (taken from the run record of ``_record_calls``)."""
    assert len(calls["run"]) == 1, calls
    rest = calls["run"][0].partition("|")[2]
    marker = "argv="
    assert marker in rest, rest
    return ast.literal_eval(rest[rest.index(marker) + len(marker) :])


@pytest.mark.cpu
@pytest.mark.parametrize(
    "argv,expected_forwarded,expected_value",
    [
        (
            ["--ckpt-path", "ckpt/200", "--max-micro-batch-size", "1"],
            ["--ckpt-path", "ckpt/200"],
            "1",
        ),
        (
            ["--max-micro-batch-size=1", "--ckpt-path=ckpt/200", "--max-new-tokens", "32"],
            ["--ckpt-path=ckpt/200", "--max-new-tokens", "32"],
            "1",
        ),
        (
            ["--max-micro-batch-size", "4", "--use-cache"],
            ["--use-cache"],
            "4",
        ),
    ],
)
def test_npu_only_flag_is_parsed_and_stripped(monkeypatch, argv, expected_forwarded, expected_value):
    """``--max-micro-batch-size`` is parsed and **stripped from argv**; the value is written into the NPU-only env var.

    ``run_generate.py``'s ``argparse`` does not know this flag, so forwarding it would end in
    ``SystemExit(2)``; stripping is therefore a hard requirement, not a style preference.
    """
    from nanotron.npu import generate_entry

    monkeypatch.setenv("NANOTRON_DEVICE", "npu")
    for name in ("WORLD_SIZE", "LOCAL_WORLD_SIZE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv(generate_entry.MAX_MICRO_BATCH_SIZE_ENV_VAR, raising=False)
    calls = _record_calls(monkeypatch)

    original_argv = list(sys.argv)
    try:
        assert generate_entry.main(argv) == 0
    finally:
        sys.argv = original_argv

    forwarded = _forwarded_argv(calls)
    assert forwarded == [str(REPO_ROOT / "run_generate.py"), *expected_forwarded], forwarded
    for token in forwarded:
        assert (
            generate_entry.MAX_MICRO_BATCH_SIZE_FLAG not in token
        ), f"the NPU-only flag must never appear in run_generate.py's argv: {forwarded}"
    assert (
        expected_value not in forwarded
    ), f"the flag value must be stripped too (otherwise upstream treats it as a positional arg): {forwarded}"

    assert (
        os.environ[generate_entry.MAX_MICRO_BATCH_SIZE_ENV_VAR] == expected_value
    ), f"the validated value must be written into {generate_entry.MAX_MICRO_BATCH_SIZE_ENV_VAR}"
    assert calls["install"] == ["install"], "the normal path must reach install() as usual"


@pytest.mark.cpu
@pytest.mark.parametrize(
    "argv",
    [
        ["--max-micro-batch-size", "0"],
        ["--max-micro-batch-size", "-1"],
        ["--max-micro-batch-size=-3"],
        ["--max-micro-batch-size", "abc"],
        ["--max-micro-batch-size", "2.0"],
        ["--max-micro-batch-size", "2_0"],
        ["--max-micro-batch-size", "+2"],
        ["--max-micro-batch-size", ""],
        ["--max-micro-batch-size"],
        ["--max-micro-batch-size", "1", "--max-micro-batch-size", "2"],
        ["--max-micro-batch-size=1", "--max-micro-batch-size=2"],
        ["--max-micro-batch-size", "1", "--max-micro-batch-size=2"],
        ["--max-micro-batch-size", "--ckpt-path", "ckpt/200"],
        ["--max-micro-batch-size=--ckpt-path=ckpt/200"],
    ],
)
def test_npu_only_flag_rejects_invalid_values(monkeypatch, argv):
    """Invalid values fail fast (``entry.py``'s existing validation style): ``ValueError`` + **zero**
    install/transfer/run."""
    from nanotron.npu import generate_entry

    before = _snapshot()
    monkeypatch.setenv("NANOTRON_DEVICE", "npu")
    for name in ("WORLD_SIZE", "LOCAL_WORLD_SIZE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv(generate_entry.MAX_MICRO_BATCH_SIZE_ENV_VAR, raising=False)
    calls = _record_calls(monkeypatch)

    original_argv = list(sys.argv)
    try:
        with pytest.raises(ValueError) as excinfo:
            generate_entry.main(argv)
    finally:
        sys.argv = original_argv

    message = str(excinfo.value)
    assert generate_entry.MAX_MICRO_BATCH_SIZE_FLAG in message, f"the error must name the offending flag: {message}"
    assert calls == {"install": [], "transfer": [], "run": []}, f"an invalid value must not reach any step: {calls}"
    assert generate_entry.MAX_MICRO_BATCH_SIZE_ENV_VAR not in os.environ, "an invalid value must not write the env var"
    assert _snapshot() == before, "an invalid value must not change the registry / bootstrap / sys.modules state"


@pytest.mark.cpu
def test_flag_is_validated_before_install(monkeypatch):
    """An invalid value fails fast **before** ``bootstrap.install()`` (zero shim / zero patch)."""
    from nanotron.npu import bootstrap, generate_entry

    order: List[str] = []
    monkeypatch.setenv("NANOTRON_DEVICE", "npu")
    for name in ("WORLD_SIZE", "LOCAL_WORLD_SIZE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv(generate_entry.MAX_MICRO_BATCH_SIZE_ENV_VAR, raising=False)
    monkeypatch.setattr(bootstrap, "install", lambda *a, **k: order.append("install"), raising=True)
    monkeypatch.setattr(generate_entry, "install_transfer_to_npu", lambda *a, **k: order.append("transfer"))
    monkeypatch.setattr(generate_entry.runpy, "run_path", lambda *a, **k: order.append("run"))

    with pytest.raises(ValueError):
        generate_entry.main(["--ckpt-path", "unused", "--max-micro-batch-size", "0"])
    assert order == [], f"validation must happen before install(), observed order {order}"


@pytest.mark.cpu
def test_absent_flag_keeps_default_behaviour(monkeypatch):
    """No flag => env var not written, argv forwarded verbatim => upstream's hard-coded ``max_micro_batch_size=2``
    still applies."""
    from nanotron.npu import generate_entry

    monkeypatch.setenv("NANOTRON_DEVICE", "npu")
    for name in ("WORLD_SIZE", "LOCAL_WORLD_SIZE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv(generate_entry.MAX_MICRO_BATCH_SIZE_ENV_VAR, raising=False)
    calls = _record_calls(monkeypatch)

    argv = ["--ckpt-path", "ckpt/200", "--max-new-tokens", "32"]
    original_argv = list(sys.argv)
    try:
        assert generate_entry.main(argv) == 0
    finally:
        sys.argv = original_argv

    assert (
        generate_entry.MAX_MICRO_BATCH_SIZE_ENV_VAR not in os.environ
    ), "without the flag no env var may be written (otherwise P68 would start overriding the upstream default)"
    assert _forwarded_argv(calls) == [str(REPO_ROOT / "run_generate.py"), *argv]


@pytest.mark.cpu
def test_parse_npu_flags_keeps_order_and_unknown_tokens():
    """Pure function level: the remaining tokens are forwarded in order, an unknown flag is untouched byte for byte."""
    from nanotron.npu import generate_entry

    argv = ["--a", "1", "--max-micro-batch-size", "2", "--b=2", "-x", "tail"]
    options, forwarded = generate_entry.parse_npu_flags(argv)
    assert options == {generate_entry.MAX_MICRO_BATCH_SIZE_OPTION: "2"}
    assert forwarded == ["--a", "1", "--b=2", "-x", "tail"]

    # No flag => options is empty and forwarded is byte-identical to argv.
    assert generate_entry.parse_npu_flags([]) == ({}, [])
    assert generate_entry.parse_npu_flags(["--a", "1"]) == ({}, ["--a", "1"])


@pytest.mark.cpu
def test_export_only_touches_env_when_flag_is_given(monkeypatch):
    """``export_max_micro_batch_size``: with no flag there are **zero** env side effects (including not deleting the
    operator's value)."""
    from nanotron.npu import generate_entry

    monkeypatch.delenv(generate_entry.MAX_MICRO_BATCH_SIZE_ENV_VAR, raising=False)
    assert generate_entry.export_max_micro_batch_size({}) is None
    assert generate_entry.MAX_MICRO_BATCH_SIZE_ENV_VAR not in os.environ

    # A value manually exported by the operator is **not** erased by a flagless call (the documented manual escape
    # hatch).
    monkeypatch.setenv(generate_entry.MAX_MICRO_BATCH_SIZE_ENV_VAR, "7")
    assert generate_entry.export_max_micro_batch_size({}) is None
    assert os.environ[generate_entry.MAX_MICRO_BATCH_SIZE_ENV_VAR] == "7"

    assert generate_entry.export_max_micro_batch_size({generate_entry.MAX_MICRO_BATCH_SIZE_OPTION: "1"}) == 1
    assert os.environ[generate_entry.MAX_MICRO_BATCH_SIZE_ENV_VAR] == "1"


@pytest.mark.cpu
def test_upstream_diff_respects_whitelist():
    """Upstream diff whitelist (allow-set semantics): no upstream change outside the whitelist
    (untracked files included).

    Scheme A (consistent with the upstream launch style) and the resume fix allow modifying:
    ``README.md`` / ``run_train.py`` / ``run_generate.py`` / ``src/nanotron/helpers.py`` /
    ``src/nanotron/serialize/optimizer.py`` / ``src/nanotron/data/dataloader.py`` /
    ``.pre-commit-config.yaml``.
    Base is taken from env ``NANOTRON_UPSTREAM_BASE`` -> ``merge-base HEAD origin/main`` -> ``a1d47c7e``;
    definition: ``base`` tree-diff (committed + worktree changes) union untracked files (``extra-info/``
    ignored). It no longer requires every whitelist file to have changes (allow set, not must-change set).
    """
    _assert_only_whitelisted_upstream_changes()


# --------------------------------------------------------------------------- #
# (d) torch-free import surface
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
def test_module_import_is_torch_free(monkeypatch):
    """Import time pulls neither ``torch`` / ``torch_npu`` (source AST + independent subprocess probe)."""
    tree = ast.parse(ENTRY_SOURCE.read_text(encoding="utf-8"), filename=str(ENTRY_SOURCE))
    module_level_imports = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))]
    for node in module_level_imports:
        names = [alias.name for alias in node.names]
        roots = {name.split(".")[0] for name in names}
        if isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
        assert not (roots & {"torch", "torch_npu"}), f"import time must not import torch / torch_npu: {ast.dump(node)}"

    probe = (
        "import sys; import nanotron.npu.generate_entry as m; "
        "print('SENTINEL', 'torch' in sys.modules, 'torch_npu' in sys.modules, m.RUN_GENERATE_SCRIPT)"
    )
    env = dict(os.environ)
    env.pop("NANOTRON_DEVICE", None)  # the probe does **not** opt in and does not install -> can never touch NPU
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )
    assert proc.returncode == 0, f"probe failed: {proc.stdout}\n{proc.stderr}"
    line = next(line for line in proc.stdout.splitlines() if line.startswith("SENTINEL"))
    _, torch_loaded, torch_npu_loaded, script = line.split()
    assert torch_loaded == "False", f"import time must not pull torch: {proc.stdout}"
    assert torch_npu_loaded == "False", f"import time must not pull torch_npu: {proc.stdout}"
    assert script == "run_generate.py", script


# --------------------------------------------------------------------------- #
# (d2) W4 -- install_transfer_to_npu() guards itself (opt-in) with zero side effects
# --------------------------------------------------------------------------- #


def _install_transfer_to_npu_function() -> ast.FunctionDef:
    tree = ast.parse(ENTRY_SOURCE.read_text(encoding="utf-8"), filename=str(ENTRY_SOURCE))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "install_transfer_to_npu":
            return node
    raise AssertionError("install_transfer_to_npu() is not in generate_entry.py (renamed/deleted?)")


@pytest.mark.cpu
def test_transfer_to_npu_self_guards_opt_in():
    """The **first statement** of ``install_transfer_to_npu`` (skipping the docstring) is the opt-in guard.

    The guard must come before any import / global rewrite: otherwise someone calling it directly in a
    CUDA process would globally replace ``torch.cuda`` with ``torch.npu`` (a side effect of that import).
    """
    from nanotron.npu import bootstrap

    function = _install_transfer_to_npu_function()
    body = list(function.body)
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        body = body[1:]  # docstring
    assert body, "install_transfer_to_npu() has no statements at all"

    first = body[0]
    assert isinstance(first, ast.Expr) and isinstance(first.value, ast.Call), ast.dump(first)
    call = first.value
    assert isinstance(call.func, ast.Attribute), ast.dump(call)
    assert (
        call.func.attr == "require_explicit_opt_in"
    ), f"the first statement must be the opt-in guard, observed {ast.dump(first)}"
    assert isinstance(call.func.value, ast.Name) and call.func.value.id == "bootstrap", ast.dump(call)
    assert (
        not call.args and not call.keywords
    ), "the guard must be called without arguments (keeps the existing semantics)"
    assert callable(getattr(bootstrap, "require_explicit_opt_in", None))


class _TorchNpuImportSpy:
    """``sys.meta_path`` spy: any import attempt of ``torch_npu*`` is recorded **and refused**."""

    def __init__(self) -> None:
        self.attempts: List[str] = []

    def find_spec(self, fullname, path=None, target=None):  # noqa: D401 - importlib protocol
        if fullname == "torch_npu" or fullname.startswith("torch_npu."):
            self.attempts.append(fullname)
            raise ImportError(f"spy: {fullname} must not be imported in an un-opted-in process")
        return None


@pytest.mark.cpu
@pytest.mark.parametrize("device", [None, "", "cuda", "cpu", "gpu", "npu2"])
def test_transfer_to_npu_refuses_without_opt_in(monkeypatch, device):
    """Without an explicit ``NANOTRON_DEVICE=npu`` => ``install_transfer_to_npu`` raises itself and
    performs **zero import**.

    (``NANOTRON_DEVICE`` normalisation is ``bootstrap``'s existing rule -- ``"NPU "`` is stripped/lowered to
    ``npu`` and **passes** the guard, so it is not in this test's "must refuse" set.)
    """
    from nanotron.npu import bootstrap, generate_entry

    before = _snapshot()
    before_modules = set(sys.modules)
    if device is None:
        monkeypatch.delenv("NANOTRON_DEVICE", raising=False)
    else:
        monkeypatch.setenv("NANOTRON_DEVICE", device)

    spy = _TorchNpuImportSpy()
    monkeypatch.setattr(sys, "meta_path", [spy, *list(sys.meta_path)], raising=True)

    with pytest.raises(bootstrap.NpuExplicitOptInRequired) as excinfo:
        generate_entry.install_transfer_to_npu()

    assert generate_entry.TRANSFER_TO_NPU_MODULE in str(excinfo.value) or "NANOTRON_DEVICE" in str(excinfo.value)
    assert spy.attempts == [], f"without opt-in no import of torch_npu may be attempted: {spy.attempts}"
    new_modules = set(sys.modules) - before_modules
    assert new_modules == set(), f"without opt-in no new module may be imported: {sorted(new_modules)}"
    assert _snapshot() == before, "without opt-in the registry / bootstrap / sys.modules state must not change"


#: Subprocess probe: proves "no opt-in => zero global rewrite", with a **positive control** showing the probe
#: really catches a leak.
_TRANSFER_PROBE = r"""
import importlib.abc, importlib.util, json, os, sys
import torch

attempts = []


def _mutate_torch(module):
    # Stand-in: the global rewrite of the real ``transfer_to_npu`` (torch.cuda -> torch.npu, Tensor.to / Module.to)
    torch.cuda = getattr(torch, "npu", module)
    torch.Tensor.to = lambda self, *args, **kwargs: self
    torch.nn.Module.to = lambda self, *args, **kwargs: self


class _Loader(importlib.abc.Loader):
    def __init__(self, name):
        self.name = name

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        attempts.append(self.name)
        if self.name == "torch_npu.contrib.transfer_to_npu":
            _mutate_torch(module)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "torch_npu" or fullname.startswith("torch_npu."):
            # ``torch_npu`` / ``torch_npu.contrib`` must be packages (have ``__path__``), otherwise
            # ``from torch_npu.contrib import transfer_to_npu`` raises "'torch_npu' is not a package" in an
            # environment without preloading; leaf modules stay regular modules.
            is_package = fullname in ("torch_npu", "torch_npu.contrib")
            return importlib.util.spec_from_loader(fullname, _Loader(fullname), is_package=is_package)
        return None


sys.meta_path.insert(0, _Finder())

from nanotron.npu import bootstrap, generate_entry


def snapshot():
    return {
        "cuda": id(torch.cuda),
        "cuda_is_npu": torch.cuda is getattr(torch, "npu", None),
        "tensor_to": id(torch.Tensor.to),
        "module_to": id(torch.nn.Module.to),
    }


before = snapshot()
torch_npu_preimported = "torch_npu" in sys.modules  # in this venv, importing torch already pulls torch_npu
os.environ.pop("NANOTRON_DEVICE", None)
raised = None
try:
    generate_entry.install_transfer_to_npu()
except bootstrap.NpuExplicitOptInRequired as exc:
    raised = type(exc).__name__
except BaseException as exc:  # noqa: BLE001 - report any other exception honestly
    raised = "UNEXPECTED:" + type(exc).__name__
after = snapshot()

payload = {
    "raised": raised,
    "attempts_without_opt_in": list(attempts),
    "unchanged": before == after,
    "torch_npu_preimported": torch_npu_preimported,
}

# ---- positive control: the same call **does** import and rewrite torch after opt-in (proves the probe catches
# leaks) ----
os.environ["NANOTRON_DEVICE"] = "npu"
attempts.clear()
try:
    payload["control_returned"] = generate_entry.install_transfer_to_npu()
except BaseException as exc:  # noqa: BLE001
    payload["control_returned"] = "RAISED:" + type(exc).__name__
payload["control_attempts"] = list(attempts)
payload["control_changed"] = after != snapshot()

print("NANOTRON_NPU_TRANSFER_PROBE " + json.dumps(payload))
"""

_TRANSFER_SENTINEL = "NANOTRON_NPU_TRANSFER_PROBE "


@pytest.mark.cpu
def test_transfer_to_npu_has_zero_side_effects():
    """No opt-in => ``torch.cuda`` / ``torch.Tensor.to`` / ``torch.nn.Module.to`` are verbatim unchanged.

    The probe installs a **torch-mutating stand-in** ``torch_npu.contrib.transfer_to_npu`` on
    ``sys.meta_path``: with the guard in effect it is never imported (zero rewrite); the positive control
    (the same call after opt-in) imports the stand-in and really mutates torch -- proving this assertion
    is not vacuous.
    """
    env = dict(os.environ)
    env.pop("NANOTRON_DEVICE", None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", _TRANSFER_PROBE],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert (
        proc.returncode == 0
    ), f"probe subprocess exit code {proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    lines = [line for line in proc.stdout.splitlines() if line.startswith(_TRANSFER_SENTINEL)]
    assert lines, f"probe returned no evidence line\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    payload = json.loads(lines[-1][len(_TRANSFER_SENTINEL) :])

    assert payload["raised"] == "NpuExplicitOptInRequired", payload
    assert payload["attempts_without_opt_in"] == [], payload
    assert payload["unchanged"] is True, f"without opt-in torch must not be rewritten: {payload}"

    # Positive control: once the guard is lifted, the same call really imports the stand-in and mutates torch
    # (probe works).
    assert payload["control_returned"] == "torch_npu.contrib.transfer_to_npu", payload
    assert "torch_npu.contrib.transfer_to_npu" in payload["control_attempts"], payload
    assert (
        payload["control_changed"] is True
    ), f"positive control failed: the probe cannot catch a global rewrite: {payload}"


# --------------------------------------------------------------------------- #
# (e) upstream files stay byte-identical
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
def test_no_upstream_file_is_modified():
    """Upstream changes (committed, worktree and untracked files) may only land inside the whitelist (allow-set
    semantics)."""
    _assert_only_whitelisted_upstream_changes()
