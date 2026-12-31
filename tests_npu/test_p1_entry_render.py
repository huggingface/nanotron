"""Tests for NPU entry config rendering (``nanotron.npu.entry``) -- ``${VAR}`` / the two NPU-only
flags / out-of-repo output.

Covered criteria
----------------
=============================================  ======  ==================================================
Test                                           marker  What is asserted
=============================================  ======  ==================================================
``test_env_substitution``                      cpu     `${VAR}` is expanded from `os.environ`; no `${`
                                                       remains in the rendered result
``test_unset_env_var_fails_fast``              cpu     an unset `${VAR}` -> `ValueError` naming every
                                                       missing variable
``test_checkpoints_path_override``             cpu     `--checkpoints-path` overrides
                                                       `checkpoints.checkpoints_path` (a non-absolute
                                                       path must be refused)
``test_resume_from_rewrites_resume_path``      cpu     `--resume-from <run>/<step>` rewrites
                                                       `checkpoints.resume_checkpoint_path`; a
                                                       malformed value must be refused
``test_rendered_file_is_outside_repo``         cpu     the rendered artifact lands **outside the repo**;
                                                       the in-repo yaml is byte-for-byte unchanged
``test_npu_flags_are_stripped_from_argv``      cpu     the two NPU-only flags are stripped, the rest of
                                                       argv is forwarded in order; `--config-file` is
                                                       replaced by the rendered path; a duplicated flag
                                                       (`--flag v1 --flag v2` and `--flag=v1 --flag=v2`,
                                                       both spellings) must be refused
``test_interleaved_flags_are_rejected``        cpu     a flag immediately followed by another flag (both
                                                       spellings) must raise `ValueError` naming the
                                                       offending flag (BLOCKER 2)
``test_entry_wires_coverage_emission``         cpu     `entry.py` registers the atexit fallback and the
                                                       success path emits with `strict=True` after
                                                       `runpy` (R2)
``test_rendered_temp_dirs_are_cleaned_up``     cpu     rendered temp dirs are tracked + cleaned at exit +
                                                       capped (R9, no leak)
``test_coverage_out_inside_repo_is_refused``   cpu     `NANOTRON_NPU_COVERAGE_OUT` pointing inside the repo
                                                       / a relative path -> refused
=============================================  ======  ==================================================

Preconditions
-------------
* every test carries the **registered `cpu` marker**; importing `nanotron.npu.entry` is torch-free
  (it only imports `bootstrap` / `coverage`), so no shim / patch is activated.
* **module import time touches neither torch / torch_npu / nanotron** (zero side effects at
  collection time).
* tests only write to `tmp_path` (outside the repo) and `tempfile.mkdtemp()` (outside the repo);
  **no byte is written into the repository**.
"""

from __future__ import annotations

import ast
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

#: An in-repo yaml (rendering it is exactly what proves "the in-repo yaml is never modified").
REPO_YAML = Path("examples") / "npu" / "v1_llama.yaml"

#: Source path of ``nanotron.npu.entry`` (R2 AST/grep level check; no import, no activation).
ENTRY_SOURCE = Path(__file__).resolve().parents[1] / "src" / "nanotron" / "npu" / "entry.py"


def _write_yaml(directory: Path, name: str, text: str) -> Path:
    path = directory / name
    path.write_text(text, encoding="utf-8")
    return path


def _load_yaml(path: Path) -> Dict[str, Any]:
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# ${VAR} substitution
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
def test_env_substitution(tmp_path, monkeypatch):
    """`${VAR}` is expanded from `os.environ` (no `${` may remain in the rendered result)."""
    from nanotron.npu import entry

    monkeypatch.setenv("NANOTRON_NPU_TEST_CKPT_ROOT", str(tmp_path / "ckpt"))
    source = _write_yaml(
        tmp_path,
        "subst.yaml",
        "checkpoints:\n"
        "  checkpoints_path: ${NANOTRON_NPU_TEST_CKPT_ROOT}/run\n"
        "  resume_checkpoint_path: null\n"
        "tokens:\n"
        "  train_steps: 3\n",
    )
    rendered = entry.render_config(str(source))
    try:
        text = rendered.read_text(encoding="utf-8")
        assert "${" not in text, text
        data = _load_yaml(rendered)
        assert data["checkpoints"]["checkpoints_path"] == str(tmp_path / "ckpt" / "run")
        assert data["tokens"]["train_steps"] == 3
        # The source file must not be rewritten.
        assert source.read_text(encoding="utf-8").count("${NANOTRON_NPU_TEST_CKPT_ROOT}") == 1
    finally:
        shutil.rmtree(rendered.parent, ignore_errors=True)


@pytest.mark.cpu
def test_unset_env_var_fails_fast(tmp_path, monkeypatch):
    """An unset `${VAR}` -> fail-fast, with the error naming every missing variable (no half-baked output)."""
    from nanotron.npu import entry

    monkeypatch.delenv("NANOTRON_NPU_TEST_UNSET_A", raising=False)
    monkeypatch.delenv("NANOTRON_NPU_TEST_UNSET_B", raising=False)
    source = _write_yaml(
        tmp_path,
        "unset.yaml",
        "checkpoints:\n"
        "  checkpoints_path: ${NANOTRON_NPU_TEST_UNSET_A}/x\n"
        "  resume_checkpoint_path: ${NANOTRON_NPU_TEST_UNSET_B}\n",
    )
    with pytest.raises(ValueError) as excinfo:
        entry.render_config(str(source))
    message = str(excinfo.value)
    assert "NANOTRON_NPU_TEST_UNSET_A" in message, message
    assert "NANOTRON_NPU_TEST_UNSET_B" in message, message


# --------------------------------------------------------------------------- #
# --checkpoints-path / --resume-from
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
def test_checkpoints_path_override(tmp_path):
    """`--checkpoints-path` overrides `checkpoints.checkpoints_path`; a non-absolute path must be refused."""
    from nanotron.npu import entry

    source = _write_yaml(
        tmp_path,
        "ckpt.yaml",
        "checkpoints:\n"
        "  checkpoints_path: /somewhere/else\n"
        "  resume_checkpoint_path: null\n"
        "tokens:\n"
        "  train_steps: 2\n",
    )
    override = tmp_path / "outside" / "ckpt"
    rendered = entry.render_config(str(source), checkpoints_path=str(override))
    try:
        data = _load_yaml(rendered)
        assert data["checkpoints"]["checkpoints_path"] == str(override)
        # All other keys stay as they are.
        assert data["checkpoints"]["resume_checkpoint_path"] is None
        assert data["tokens"]["train_steps"] == 2
    finally:
        shutil.rmtree(rendered.parent, ignore_errors=True)

    with pytest.raises(ValueError) as excinfo:
        entry.render_config(str(source), checkpoints_path="relative/path")
    assert entry.CHECKPOINTS_PATH_FLAG in str(excinfo.value)


@pytest.mark.cpu
def test_resume_from_rewrites_resume_path(tmp_path):
    """`--resume-from <run>/<step>` rewrites `resume_checkpoint_path`; a malformed value must be refused."""
    from nanotron.npu import entry

    source = _write_yaml(
        tmp_path,
        "resume.yaml",
        "checkpoints:\n"
        "  checkpoints_path: /yaml/root\n"
        "  resume_checkpoint_path: null\n"
        "tokens:\n"
        "  train_steps: 2\n",
    )

    # (1) the base is the checkpoints_path from the yaml.
    rendered = entry.render_config(str(source), resume_from="my_run/10")
    try:
        data = _load_yaml(rendered)
        assert data["checkpoints"]["resume_checkpoint_path"] == "/yaml/root/my_run/10"
        assert data["checkpoints"]["checkpoints_path"] == "/yaml/root"
    finally:
        shutil.rmtree(rendered.parent, ignore_errors=True)

    # (2) when --checkpoints-path is given too, the base is the command-line override.
    override = tmp_path / "outside" / "ckpt"
    rendered = entry.render_config(str(source), checkpoints_path=str(override), resume_from="my_run/10")
    try:
        data = _load_yaml(rendered)
        assert data["checkpoints"]["checkpoints_path"] == str(override)
        assert data["checkpoints"]["resume_checkpoint_path"] == f"{override}/my_run/10"
    finally:
        shutil.rmtree(rendered.parent, ignore_errors=True)

    # (3) a malformed value (not <run>/<step>) must be refused instead of guessing a path.
    for malformed in ("only_run", "run/10/extra", ""):
        with pytest.raises(ValueError) as excinfo:
            entry.render_config(str(source), resume_from=malformed)
        assert entry.RESUME_FROM_FLAG in str(excinfo.value)


# --------------------------------------------------------------------------- #
# rendered file location + repo yaml immutability
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
def test_rendered_file_is_outside_repo(tmp_path, monkeypatch):
    """The rendered artifact must land **outside the repo**, and the in-repo yaml must stay byte-identical."""
    from nanotron.npu import entry

    source = entry.repo_root() / REPO_YAML
    if not source.is_file():
        pytest.skip(f"{REPO_YAML} does not exist (is examples/ being rewritten?)")

    monkeypatch.setenv("NANOTRON_NPU_CKPT_ROOT", str(tmp_path / "ckpt"))
    before = source.read_bytes()

    rendered = entry.render_config(str(source), checkpoints_path=str(tmp_path / "ckpt" / "run"))
    try:
        root = entry.repo_root()
        assert entry._is_inside(rendered, root) is False, f"the rendered artifact landed inside the repo: {rendered}"
        assert entry._is_inside(rendered.parent, root) is False
        assert rendered.is_file()

        data = _load_yaml(rendered)
        assert data["checkpoints"]["checkpoints_path"] == str(tmp_path / "ckpt" / "run")
        # Rendering only replaced ${VAR} and the two override keys; the rest of the config must still be there.
        assert data["tokens"]["train_steps"] > 0
    finally:
        shutil.rmtree(rendered.parent, ignore_errors=True)

    after = source.read_bytes()
    assert after == before, f"the in-repo yaml was modified: {source}"


# --------------------------------------------------------------------------- #
# argv handling
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
def test_npu_flags_are_stripped_from_argv(tmp_path):
    """The two NPU-only flags must be stripped; the rest of argv keeps its order; `--config-file` becomes the
    rendered path."""
    from nanotron.npu import entry

    raw: List[str] = [
        "--config-file",
        "examples/npu/v1_llama.yaml",
        "--checkpoints-path",
        str(tmp_path / "ckpt"),
        "--resume-from",
        "my_run/10",
        "--other-flag",
        "value",
    ]
    options, forwarded = entry.parse_npu_flags(raw)
    assert options == {"checkpoints_path": str(tmp_path / "ckpt"), "resume_from": "my_run/10"}
    assert forwarded == ["--config-file", "examples/npu/v1_llama.yaml", "--other-flag", "value"], forwarded
    assert entry.CHECKPOINTS_PATH_FLAG not in forwarded
    assert entry.RESUME_FROM_FLAG not in forwarded

    # The `--flag=value` form is stripped as well.
    options_eq, forwarded_eq = entry.parse_npu_flags(
        [f"--checkpoints-path={tmp_path / 'ckpt'}", "--config-file=x.yaml"]
    )
    assert options_eq == {"checkpoints_path": str(tmp_path / "ckpt")}
    assert forwarded_eq == ["--config-file=x.yaml"]

    # Giving the same flag twice must be an error (no silent last-wins) -- **both spellings** have to
    # be caught: the `--flag value` form used to look up the un-normalised flag name in `options`
    # (which never matched), silently overwriting the first value; now `parse_npu_flags` normalises
    # the flag token first (leading `--` and `=value` suffix stripped) and compares, so both spellings
    # raise the **same** actionable error.
    for duplicated in (
        ["--resume-from=a/1", "--resume-from=b/2"],
        ["--resume-from", "a/1", "--resume-from", "b/2"],
        ["--checkpoints-path", "/a", "--checkpoints-path", "/b"],
        ["--checkpoints-path=/a", "--checkpoints-path=/b"],
        ["--checkpoints-path", "/a", "--checkpoints-path=/b"],
        ["--checkpoints-path=/a", "--checkpoints-path", "/b"],
    ):
        with pytest.raises(ValueError) as excinfo:
            entry.parse_npu_flags(duplicated)
        message = str(excinfo.value)
        assert "twice" in message, message
        assert entry.CHECKPOINTS_PATH_FLAG in message or entry.RESUME_FROM_FLAG in message, message

    # Normalisation itself: both spellings map to the same option key.
    assert entry._normalise_flag("--checkpoints-path") == "checkpoints_path"
    assert entry._normalise_flag("--checkpoints-path=/abs/x") == "checkpoints_path"
    assert entry._normalise_flag("--resume-from") == "resume_from"
    assert entry._normalise_flag("--resume-from=run/1") == "resume_from"

    # A missing value must be an error as well.
    with pytest.raises(ValueError):
        entry.parse_npu_flags(["--checkpoints-path"])

    # After rendering, --config-file in argv points at the out-of-repo artifact.
    rendered = tmp_path / "rendered" / "v1_llama.npu.yaml"
    replaced = entry._replace_config_file(forwarded, rendered)
    assert replaced == ["--config-file", str(rendered), "--other-flag", "value"], replaced
    assert entry._config_file_of(forwarded) == "examples/npu/v1_llama.yaml"


# --------------------------------------------------------------------------- #
# BLOCKER 2: a following flag must never be swallowed as a value
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
def test_interleaved_flags_are_rejected():
    """A flag immediately followed by another flag (both spellings) must raise `ValueError` naming it.

    Two bugs observed before the fix:
    * ``['--checkpoints-path', '--resume-from=x', ...]`` parsed to
      ``checkpoints_path='--resume-from=x'`` and **silently dropped** ``--resume-from``;
    * ``['--checkpoints-path', '--resume-from', 'x']`` parsed to
      ``checkpoints_path='--resume-from'`` and forwarded a stray ``x`` to run_train.py.

    Both spellings must be rejected (the `=`-form branch used to check duplicates only, not
    "another flag is waiting for a value").
    """
    from nanotron.npu import entry

    cases = [
        # flag immediately followed by another flag in `=`-form
        (["--checkpoints-path", "--resume-from=x", "--config-file", "c.yaml"], "--resume-from"),
        (["--resume-from", "--checkpoints-path=/abs/ckpt"], "--checkpoints-path"),
        # flag immediately followed by another flag in space-separated form
        (["--checkpoints-path", "--resume-from", "x"], "--resume-from"),
        (["--resume-from", "--checkpoints-path", "/abs/ckpt"], "--checkpoints-path"),
        # flag immediately followed by an **unrelated** flag (also must not be swallowed as a value)
        (["--checkpoints-path", "--config-file", "c.yaml"], "--config-file"),
        # the value of the `=`-form is itself a flag
        (["--checkpoints-path=--resume-from=x"], "--resume-from"),
        (["--resume-from=--checkpoints-path"], "--checkpoints-path"),
    ]
    for argv, offending in cases:
        with pytest.raises(ValueError) as excinfo:
            entry.parse_npu_flags(argv)
        message = str(excinfo.value)
        assert (
            offending in message
        ), f"{argv}: the error must name the offending flag {offending}, observed {message!r}"
        assert "requires a value" in message, f"{argv}: the error must be actionable, observed {message!r}"

    # Anti-vacuity: valid forms must still pass (proving the parser was not simply disabled above).
    options, forwarded = entry.parse_npu_flags(
        ["--checkpoints-path", "/abs/ckpt", "--resume-from", "run/10", "--config-file", "c.yaml"]
    )
    assert options == {"checkpoints_path": "/abs/ckpt", "resume_from": "run/10"}
    assert forwarded == ["--config-file", "c.yaml"]


# --------------------------------------------------------------------------- #
# R2: entry.py's coverage wiring
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
def test_entry_wires_coverage_emission():
    """`entry.py` must register the atexit fallback, and the success path must emit with `strict=True`
    after `runpy`.

    AST/grep level check (no import, no activation): in the shared activation function
    ``activate_for_training()`` ``atexit.register(_atexit_emit)`` must exist (and be registered
    only once), and ``main()`` reuses that activation function; on the success path
    ``_emit_coverage(strict=True)`` must appear **after** ``runpy.run_path(...)``; on the exception
    path ``_emit_coverage(strict=False)`` must still exist (a coverage failure must not hide the
    original exception).
    """
    source = ENTRY_SOURCE.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(ENTRY_SOURCE))

    activate = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "activate_for_training"
    )
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")

    # (1) atexit fallback (both the name and the registration are in the source) + a one-shot registration flag
    assert "_atexit_emit" in source, "entry.py lacks the atexit fallback function _atexit_emit"
    assert "_COVERAGE_ATEXIT_REGISTERED" in source, "entry.py lacks the atexit one-shot registration flag"
    registers = [
        node
        for node in ast.walk(activate)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "register"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "atexit"
        and any(isinstance(arg, ast.Name) and arg.id == "_atexit_emit" for arg in node.args)
    ]
    assert registers, "activate_for_training() does not call atexit.register(_atexit_emit)"
    # main() must reuse activate_for_training().
    reuse_calls = [
        node
        for node in ast.walk(main)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "activate_for_training"
    ]
    assert reuse_calls, "main() does not reuse activate_for_training()"

    # (2) the success path uses strict=True and comes after runpy
    runpy_lines = [
        node.lineno
        for node in ast.walk(main)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "run_path"
    ]
    assert runpy_lines, "main() has no runpy.run_path(...)"
    runpy_line = max(runpy_lines)

    strict_emits = [
        node
        for node in ast.walk(main)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_emit_coverage"
        and any(
            keyword.arg == "strict" and isinstance(keyword.value, ast.Constant) and keyword.value.value is True
            for keyword in node.keywords
        )
    ]
    assert strict_emits, "main()'s success path has no _emit_coverage(strict=True)"
    assert all(node.lineno > runpy_line for node in strict_emits), (
        f"the strict=True emission must appear after runpy: runpy@{runpy_line} "
        f"emit@{[node.lineno for node in strict_emits]}"
    )

    # (3) the exception path must still be strict=False (does not mask the original exception)
    lenient_emits = [
        node
        for node in ast.walk(main)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_emit_coverage"
        and any(
            keyword.arg == "strict" and isinstance(keyword.value, ast.Constant) and keyword.value.value is False
            for keyword in node.keywords
        )
    ]
    assert lenient_emits, "main()'s exception-path _emit_coverage(strict=False) is gone"
    assert _atexit_is_non_strict(source), "_atexit_emit must emit with strict=False"


def _atexit_is_non_strict(source: str) -> bool:
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "_atexit_emit":
            return any(
                isinstance(child, ast.Call)
                and isinstance(child.func, ast.Name)
                and child.func.id == "_emit_coverage"
                and any(
                    keyword.arg == "strict"
                    and isinstance(keyword.value, ast.Constant)
                    and keyword.value.value is False
                    for keyword in child.keywords
                )
                for child in ast.walk(node)
            )
    return False


# --------------------------------------------------------------------------- #
# R9: rendered-config temp dirs must not leak
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# activate_for_training(): shared activation function (scheme A)
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
def test_activate_for_training_renders_config_and_rewrites_sysargv(tmp_path, monkeypatch):
    """``activate_for_training`` performs activation + NPU flag stripping + config rendering + sys.argv rewrite."""
    from nanotron.npu import bootstrap, entry

    monkeypatch.setenv("NANOTRON_DEVICE", "npu")
    for name in ("WORLD_SIZE", "LOCAL_WORLD_SIZE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv(bootstrap.MULTI_CARD_OVERRIDE_ENV_VAR, raising=False)
    monkeypatch.delenv(entry.COVERAGE_OUT_ENV_VAR, raising=False)
    monkeypatch.setenv("NANOTRON_NPU_TEST_CKPT_ROOT", str(tmp_path / "ckpt"))

    source = _write_yaml(
        tmp_path,
        "act.yaml",
        "checkpoints:\n"
        "  checkpoints_path: ${NANOTRON_NPU_TEST_CKPT_ROOT}/run\n"
        "  resume_checkpoint_path: null\n"
        "tokens:\n"
        "  train_steps: 2\n",
    )

    installs = []
    monkeypatch.setattr(bootstrap, "install", lambda *a, **k: installs.append("install"), raising=True)

    original_argv = list(sys.argv)
    try:
        sys.argv = [
            "run_train.py",
            "--config-file",
            str(source),
            "--checkpoints-path",
            str(tmp_path / "override"),
            "--resume-from",
            "my_run/10",
            "--other-flag",
            "value",
        ]
        forwarded = entry.activate_for_training()
        assert installs == ["install"], "activate_for_training must call bootstrap.install()"
        assert forwarded[0] == "--config-file", forwarded
        rendered = Path(forwarded[1])
        assert rendered.is_file() and not entry._is_inside(rendered, entry.repo_root())
        assert forwarded[2:] == ["--other-flag", "value"], forwarded
        data = _load_yaml(rendered)
        assert data["checkpoints"]["checkpoints_path"] == str(tmp_path / "override")
        assert data["checkpoints"]["resume_checkpoint_path"] == f"{tmp_path / 'override'}/my_run/10"
        assert sys.argv == [
            "run_train.py",
            *forwarded,
        ], f"sys.argv must be rewritten to the original argv0 + forwarded: {sys.argv}"
        shutil.rmtree(rendered.parent, ignore_errors=True)
        if rendered.parent in entry._RENDERED_CONFIG_DIRS:
            entry._RENDERED_CONFIG_DIRS.remove(rendered.parent)
    finally:
        sys.argv = original_argv


@pytest.mark.cpu
def test_activate_for_training_is_idempotent_when_already_installed(monkeypatch):
    """Already installed (entry.main -> runpy -> run_train.py hook) => no second render / install / register."""
    from nanotron.npu import bootstrap, entry

    monkeypatch.setenv("NANOTRON_DEVICE", "npu")

    def _forbidden(*args, **kwargs):  # pragma: no cover - fails as soon as it is called
        raise AssertionError("the idempotent path must not call install / parse / render / atexit.register again")

    from types import SimpleNamespace

    monkeypatch.setattr(entry, "_TRAINING_ACTIVATED", True, raising=False)
    monkeypatch.setattr(bootstrap, "install", _forbidden, raising=True)
    monkeypatch.setattr(entry, "parse_npu_flags", _forbidden, raising=True)
    monkeypatch.setattr(entry, "render_config", _forbidden, raising=True)
    monkeypatch.setattr(entry, "atexit", SimpleNamespace(register=_forbidden), raising=True)

    original_argv = list(sys.argv)
    try:
        sys.argv = ["run_train.py", "--config-file", "/tmp/already.npu.yaml", "--other", "value"]
        assert entry.activate_for_training() == ["--config-file", "/tmp/already.npu.yaml", "--other", "value"]
        assert sys.argv == ["run_train.py", "--config-file", "/tmp/already.npu.yaml", "--other", "value"]
    finally:
        sys.argv = original_argv


@pytest.mark.cpu
def test_rendered_temp_dirs_are_cleaned_up(tmp_path):
    """R9: the temp dir rendered by `render_config` must be tracked + cleaned up (no longer leaking one per call)."""
    from nanotron.npu import entry

    source = _write_yaml(
        tmp_path,
        "leak.yaml",
        "checkpoints:\n"
        "  checkpoints_path: /yaml/root\n"
        "  resume_checkpoint_path: null\n"
        "tokens:\n"
        "  train_steps: 2\n",
    )

    before = len(entry._RENDERED_CONFIG_DIRS)
    rendered = entry.render_config(str(source))
    directory = rendered.parent
    assert directory.is_dir()
    assert (
        len(entry._RENDERED_CONFIG_DIRS) == before + 1
    ), "the rendered directory was not recorded in the cleanup ledger"
    assert directory in entry._RENDERED_CONFIG_DIRS

    # The retention cap is an **explicit constant** (a long-lived process must not accumulate forever).
    assert isinstance(entry._MAX_RENDERED_CONFIG_DIRS, int)
    assert entry._MAX_RENDERED_CONFIG_DIRS > 0
    assert len(entry._RENDERED_CONFIG_DIRS) <= entry._MAX_RENDERED_CONFIG_DIRS

    # The atexit hook must be registered (long-lived / short-lived processes both clean up on exit).
    assert entry._CLEANUP_REGISTERED is True, "the atexit cleanup hook is not registered"

    removed = entry.cleanup_rendered_configs()
    assert removed >= 1
    assert entry._RENDERED_CONFIG_DIRS == []
    assert not directory.exists(), "the directory still exists after cleanup_rendered_configs() (still leaking)"


# --------------------------------------------------------------------------- #
# NANOTRON_NPU_COVERAGE_OUT
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
def test_coverage_out_inside_repo_is_refused(tmp_path, monkeypatch):
    """The coverage artifact path must be outside the repo (an absolute path), otherwise `main()` refuses before
    starting."""
    from nanotron.npu import entry

    root = entry.repo_root()

    monkeypatch.setenv(entry.COVERAGE_OUT_ENV_VAR, str(root / "coverage.json"))
    with pytest.raises(ValueError) as excinfo:
        entry._coverage_out_path()
    assert entry.COVERAGE_OUT_ENV_VAR in str(excinfo.value)

    monkeypatch.setenv(entry.COVERAGE_OUT_ENV_VAR, "relative/coverage.json")
    with pytest.raises(ValueError) as excinfo:
        entry._coverage_out_path()
    assert "ABSOLUTE" in str(excinfo.value)

    monkeypatch.setenv(entry.COVERAGE_OUT_ENV_VAR, str(tmp_path / "coverage.json"))
    resolved = entry._coverage_out_path()
    assert resolved == tmp_path / "coverage.json"

    monkeypatch.delenv(entry.COVERAGE_OUT_ENV_VAR, raising=False)
    assert entry._coverage_out_path() is None

    monkeypatch.setenv(entry.COVERAGE_OUT_ENV_VAR, "   ")
    assert entry._coverage_out_path() is None
