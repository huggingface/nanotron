"""NPU-only training entry point (v4.1 V4-02).

Usage
-----
::

    NANOTRON_DEVICE=npu python -m nanotron.npu.entry --config-file examples/config_tiny_llama.yaml

    # torchrun must use -m (a script path would lose the shims); this release **verifies
    # single-machine single-card / two-card** runs; single-machine world size > 2 is
    # untested (the entry logs a WARNING and continues), multi-node is refused.
    NANOTRON_DEVICE=npu torchrun --nproc_per_node=1 --master-addr 127.0.0.1 --master-port 29500 \
        -m nanotron.npu.entry --config-file examples/config_tiny_llama.yaml

    # NPU-only flags (parsed here and **stripped** before run_train.py sees argv)
    NANOTRON_DEVICE=npu python -m nanotron.npu.entry \
        --config-file examples/config_tiny_llama.yaml \
        --checkpoints-path /abs/path/outside/repo \
        --resume-from my_run/10

Order (do not reorder)
----------------------
1. Check ``NANOTRON_DEVICE == "npu"``; otherwise the **entry fails fast** (actionable
   message; no shim / patch is installed at this point);
1a. **Single-machine / multi-node guard** ``bootstrap.require_single_card()`` (function
   name kept for import compatibility): **multi-node** (``WORLD_SIZE`` and
   ``LOCAL_WORLD_SIZE`` both declared with ``LOCAL_WORLD_SIZE < WORLD_SIZE``) fails fast
   (``NpuMultiCardUnsupported``; escape hatch ``NANOTRON_NPU_ALLOW_MULTI_CARD=1`` allows
   it with a WARNING, unverified, at your own risk); **single-machine world size > 2 is
   untested**: log a WARNING (UNTESTED) and continue (no longer refused); single-card and
   two-card (single-machine world size <= 2, dp=2 / tp=2 / pp=2, MoE is DP=2 with EP=1;
   EP>1 is not implemented upstream and fails at runtime) are verified and pass the guard
   silently;
2. ``nanotron.npu.bootstrap.install()``;
3. **Config rendering**: read the yaml from ``--config-file``, expand ``${VAR}`` (unset
   variables fail fast), apply ``--checkpoints-path`` / ``--resume-from``, write the
   rendered result to a temporary directory **outside the repository**, and replace
   ``--config-file`` with the rendered path (**the yaml inside the repository is never
   modified**);
4. **In-process** ``runpy.run_path(<repo>/run_train.py, run_name="__main__")`` with the
   remaining argv forwarded;
5. Coverage finalisation: :func:`nanotron.npu.coverage.build_report` +
   ``assert_consistent``, and write the JSON to ``NANOTRON_NPU_COVERAGE_OUT``.

Option A (launch matches upstream): the top of ``run_train.py`` inserts a normalised
``NANOTRON_DEVICE`` guard before importing ``nanotron`` / ``torch`` and calls
:func:`activate_for_training` when it matches ``npu``; ``entry.main`` reuses the same
function (so the two calls must be idempotent: when ``bootstrap.is_installed()`` it
returns the already-forwarded argv without re-rendering / re-registering / re-installing).

Why it must be in-process (no ``os.execv`` / child interpreter)
---------------------------------------------------------------
Shims are shadow modules written into ``sys.modules``; patches are attribute replacements
on **already imported module objects**.  Starting another interpreter would drop the
whole ``sys.modules`` table, the shims / patches would stop working, and the process
would silently fall back to base behaviour (``ModuleNotFoundError: flash_attn``).
Therefore the delegation must stay in-process.

Skipping the entry = base behaviour, **no silent downgrade** (v4.1 V4-03).

This module does not touch torch / torch_npu at import time: only step 2
``bootstrap.install()`` pulls them into the process.
"""

from __future__ import annotations

import atexit
import json
import logging as _stdlib_logging
import os
import re
import runpy
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from nanotron.npu import bootstrap, coverage

__all__ = [
    "RUN_TRAIN_SCRIPT",
    "COVERAGE_OUT_ENV_VAR",
    "CHECKPOINTS_PATH_FLAG",
    "RESUME_FROM_FLAG",
    "CONFIG_FILE_FLAG",
    "repo_root",
    "parse_npu_flags",
    "render_config",
    "cleanup_rendered_configs",
    "activate_for_training",
    "main",
]


#: Delegated upstream training script (relative to the repository root).
RUN_TRAIN_SCRIPT = "run_train.py"

#: Absolute path **outside the repository** the coverage JSON is written to (optional).
COVERAGE_OUT_ENV_VAR = "NANOTRON_NPU_COVERAGE_OUT"

#: NPU-only flags: parsed here and stripped before run_train.py sees ``sys.argv``.
CHECKPOINTS_PATH_FLAG = "--checkpoints-path"
RESUME_FROM_FLAG = "--resume-from"
CONFIG_FILE_FLAG = "--config-file"

#: ``${VAR}`` token of the config renderer.
_ENV_TOKEN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")

_LOGGER = _stdlib_logging.getLogger("nanotron.npu.entry")

#: ``True`` once the coverage report was emitted (the atexit fallback must not emit twice).
_COVERAGE_EMITTED = False

#: ``True`` once the atexit coverage fallback hook was registered (idempotent registration).
_COVERAGE_ATEXIT_REGISTERED = False

#: ``True`` once activate_for_training completed in this process (module-local idempotence;
#: an unrelated ad-hoc ``bootstrap.install()`` must NOT short-circuit flag parsing/rendering).
_TRAINING_ACTIVATED = False


def repo_root() -> Path:
    """Repository root = ``Path(nanotron.__file__).resolve().parents[2]``.

    ``<repo>/src/nanotron/__init__.py`` -> ``parents[0]=<repo>/src/nanotron`` ->
    ``parents[1]=<repo>/src`` -> ``parents[2]=<repo>``.
    """
    import nanotron  # path only; base ``nanotron/__init__.py`` only defines ``__version__``

    return Path(nanotron.__file__).resolve().parents[2]


def _is_inside(path: Path, root: Path) -> bool:
    resolved = Path(os.path.realpath(str(path)))
    root_resolved = Path(os.path.realpath(str(root)))
    return resolved == root_resolved or root_resolved in resolved.parents


# --------------------------------------------------------------------------- #
# argv parsing (NPU-only flags are stripped)
# --------------------------------------------------------------------------- #


def _normalise_flag(token: str) -> str:
    """``--checkpoints-path`` / ``--checkpoints-path=/x`` -> ``checkpoints_path``.

    The ``=value`` suffix (when present) and the leading dashes are stripped, so both
    spellings of a flag normalise to the **same** option key.  Comparing the raw token
    against :data:`options` never matches (the keys are normalised), which used to let a
    repeated ``--flag value`` silently overwrite the first value.
    """
    return token.split("=", 1)[0].lstrip("-").replace("-", "_")


def _reject_flag_like_value(flag: str, value: str) -> None:
    """Refuse a value token that is itself a flag (both spellings of ``flag``).

    ``--checkpoints-path --resume-from=x`` used to parse as
    ``checkpoints_path='--resume-from=x'`` and **silently drop** ``--resume-from``;
    ``--checkpoints-path --resume-from x`` used to parse as
    ``checkpoints_path='--resume-from'`` and forward a stray ``x``.  Both are refused
    with an actionable error that names the offending flag.
    """
    if value.startswith("--"):
        raise ValueError(
            f"{flag} requires a value, but the next token {value!r} is itself a flag "
            f"(offending flag: {value.split('=', 1)[0]}). "
            f"Fix: pass the value explicitly, e.g. {flag} <value>."
        )


def parse_npu_flags(argv: Sequence[str]) -> Tuple[Dict[str, str], List[str]]:
    """Split the NPU-only flags off ``argv``.

    Both ``--flag value`` and ``--flag=value`` are accepted.  Everything else is forwarded
    to ``run_train.py`` **unchanged and in order** -- the two NPU flags are removed, never
    passed through (upstream ``argparse`` would reject them).

    Returns:
        ``(options, forwarded)`` where ``options`` may hold ``"checkpoints_path"`` /
        ``"resume_from"``.

    Raises:
        ValueError: a flag is missing its value, is repeated -- in **both** spellings
            (``--flag a --flag b`` and ``--flag=a --flag=b`` raise the same error; the
            flag token is normalised before it is compared against the option set) -- or
            its value token is itself a flag (a value that starts with ``--`` is refused in
            **both** spellings, so a following flag can never be swallowed as a value).
    """
    options: Dict[str, str] = {}
    forwarded: List[str] = []
    pending: Optional[str] = None
    index = 0
    while index < len(argv):
        argument = argv[index]
        index += 1
        if pending is not None:
            # A value token that looks like a flag means the value of ``pending`` was
            # omitted.  Consuming it here would swallow the second flag silently.
            _reject_flag_like_value(f"--{pending.replace('_', '-')}", argument)
            options[pending] = argument
            pending = None
            continue
        for flag in (CHECKPOINTS_PATH_FLAG, RESUME_FROM_FLAG):
            if argument == flag:
                if _normalise_flag(argument) in options or pending is not None:
                    raise ValueError(f"{flag} was given twice; pass it exactly once.")
                pending = _normalise_flag(argument)
                break
            if argument.startswith(flag + "="):
                key = _normalise_flag(argument)
                # ``pending is not None`` here would mean a preceding flag is still waiting
                # for its value; refuse instead of silently dropping that flag.
                if key in options or pending is not None:
                    raise ValueError(f"{flag} was given twice; pass it exactly once.")
                _reject_flag_like_value(flag, argument[len(flag) + 1 :])
                options[key] = argument[len(flag) + 1 :]
                break
        else:
            forwarded.append(argument)
    if pending is not None:
        raise ValueError(
            f"--{pending.replace('_', '-')} requires a value (e.g. --{pending.replace('_', '-')} <value>)."
        )
    return options, forwarded


def _config_file_of(argv: Sequence[str]) -> Optional[str]:
    """The ``--config-file`` value of ``argv`` (``None`` when the flag is absent)."""
    for index, argument in enumerate(argv):
        if argument == CONFIG_FILE_FLAG and index + 1 < len(argv):
            return argv[index + 1]
        if argument.startswith(CONFIG_FILE_FLAG + "="):
            return argument[len(CONFIG_FILE_FLAG) + 1 :]
    return None


def _replace_config_file(argv: Sequence[str], rendered: Path) -> List[str]:
    forwarded: List[str] = []
    skip_next = False
    for index, argument in enumerate(argv):
        if skip_next:
            skip_next = False
            continue
        if argument == CONFIG_FILE_FLAG and index + 1 < len(argv):
            forwarded.extend([CONFIG_FILE_FLAG, str(rendered)])
            skip_next = True
            continue
        if argument.startswith(CONFIG_FILE_FLAG + "="):
            forwarded.append(f"{CONFIG_FILE_FLAG}={rendered}")
            continue
        forwarded.append(argument)
    return forwarded


# --------------------------------------------------------------------------- #
# config renderer
# --------------------------------------------------------------------------- #


def _temp_dir_outside_repo() -> Path:
    """A fresh temp directory that is guaranteed **outside** the repository.

    The directory is tracked in :data:`_RENDERED_CONFIG_DIRS` so it is removed at process
    exit (:func:`cleanup_rendered_configs`, registered via :mod:`atexit` on first use) and
    so a long-lived process cannot accumulate rendered configs without bound
    (:data:`_MAX_RENDERED_CONFIG_DIRS` keeps only the most recent ones).
    """
    root = repo_root()
    path = Path(tempfile.mkdtemp(prefix="nanotron-npu-config-"))
    if _is_inside(path, root):
        raise ValueError(
            f"the temp dir {path} (from TMPDIR/TMP/TEMP) is inside the nanotron repo {root}; "
            "the rendered config must never land in the repository. "
            "Fix: point TMPDIR at a directory outside the repo (e.g. /tmp)."
        )
    _track_rendered_dir(path)
    return path


#: Rendered-config temp dirs created in this process, oldest first.
_RENDERED_CONFIG_DIRS: "List[Path]" = []

#: Upper bound on retained rendered-config temp dirs (R9).  ``main()`` renders exactly one
#: config, so this only ever matters for a long-lived process that renders repeatedly.
_MAX_RENDERED_CONFIG_DIRS = 16

#: ``True`` once the atexit cleanup hook was registered.
_CLEANUP_REGISTERED = False


def cleanup_rendered_configs() -> int:
    """Remove every rendered-config temp dir tracked in this process; returns how many.

    Registered once via :mod:`atexit` (see :func:`_track_rendered_dir`) so a plain run never
    leaks a directory.  Never raises -- cleanup must not be able to fail a finished run.
    """
    removed = 0
    while _RENDERED_CONFIG_DIRS:
        directory = _RENDERED_CONFIG_DIRS.pop()
        try:
            shutil.rmtree(directory, ignore_errors=True)
            removed += 1
        except Exception:  # pragma: no cover - cleanup must never raise
            pass
    return removed


def _track_rendered_dir(path: Path) -> None:
    """Track ``path`` for cleanup and prune the oldest dirs beyond the retention cap."""
    global _CLEANUP_REGISTERED
    if not _CLEANUP_REGISTERED:
        atexit.register(cleanup_rendered_configs)
        _CLEANUP_REGISTERED = True
    _RENDERED_CONFIG_DIRS.append(path)
    while len(_RENDERED_CONFIG_DIRS) > _MAX_RENDERED_CONFIG_DIRS:
        stale = _RENDERED_CONFIG_DIRS.pop(0)
        shutil.rmtree(stale, ignore_errors=True)


def render_config(
    config_file: str,
    *,
    checkpoints_path: Optional[str] = None,
    resume_from: Optional[str] = None,
) -> Path:
    """Render ``config_file`` into a temp yaml **outside the repo**; returns its path.

    Steps:

    1. ``${VAR}`` tokens are substituted from ``os.environ`` -- an unset variable is a
       **fail-fast** error naming every missing variable (nothing is silently left as
       ``${VAR}``);
    2. ``--checkpoints-path`` overrides ``checkpoints.checkpoints_path``;
    3. ``--resume-from <run>/<step>`` overrides ``checkpoints.resume_checkpoint_path`` to
       ``<checkpoints-path-or-yaml-value>/<run>/<step>``;
    4. the result is written to a temp dir outside the repository -- the repo yaml is
       **never** modified.  The temp dir is tracked and removed at process exit
       (:func:`cleanup_rendered_configs`, registered via :mod:`atexit`), and only the most
       recent :data:`_MAX_RENDERED_CONFIG_DIRS` dirs are retained, so a long-lived process
       cannot accumulate rendered configs without bound (R9).

    Raises:
        ValueError: an ``${VAR}`` is unset, a flag value is malformed, the yaml is not a
            mapping, or the rendered file would land inside the repository.
    """
    import yaml  # local import: PyYAML is only needed when a config is actually rendered

    source = Path(config_file)
    if not source.is_file():
        raise FileNotFoundError(f"--config-file {config_file!r} does not exist (resolved to {source}).")
    text = source.read_text(encoding="utf-8")

    missing = sorted({name for name in _ENV_TOKEN.findall(text) if name not in os.environ})
    if missing:
        raise ValueError(
            f"{config_file}: the config references environment variable(s) {missing} through "
            "$VAR / ${VAR} tokens, but they are not set.\n"
            "Fix: export them before launching (e.g. "
            + ", ".join(f"{name}=<value>" for name in missing)
            + f") or remove the token(s) from {config_file}. Nothing was started."
        )
    text = _ENV_TOKEN.sub(lambda match: os.environ[match.group(1)], text)

    data: Any = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError(f"{config_file}: expected a YAML mapping at the top level, got {type(data).__name__}.")

    if checkpoints_path is not None:
        if not Path(checkpoints_path).is_absolute():
            raise ValueError(
                f"{CHECKPOINTS_PATH_FLAG} must be an ABSOLUTE path, got {checkpoints_path!r}. "
                "Fix: pass e.g. --checkpoints-path /abs/path/outside/repo."
            )

    if checkpoints_path is None and resume_from is None:
        rendered_text = text  # only the ${VAR} substitution happened -- keep the formatting
    else:
        checkpoints = data.get("checkpoints")
        if checkpoints is None:
            checkpoints = {}
            data["checkpoints"] = checkpoints
        if not isinstance(checkpoints, dict):
            raise ValueError(f"{config_file}: 'checkpoints' must be a mapping, got {type(checkpoints).__name__}.")
        if checkpoints_path is not None:
            checkpoints["checkpoints_path"] = str(checkpoints_path)
        if resume_from is not None:
            parts = [part for part in str(resume_from).replace("\\", "/").split("/") if part]
            if len(parts) != 2:
                raise ValueError(
                    f"{RESUME_FROM_FLAG} must be '<run>/<step>', got {resume_from!r}. "
                    "Fix: pass e.g. --resume-from my_run/10."
                )
            run_name, step = parts
            base = checkpoints_path if checkpoints_path is not None else checkpoints.get("checkpoints_path")
            if not base:
                raise ValueError(
                    f"{RESUME_FROM_FLAG} needs a checkpoints path: the config has no "
                    "'checkpoints.checkpoints_path' and no --checkpoints-path was given."
                )
            checkpoints["resume_checkpoint_path"] = f"{str(base).rstrip('/')}/{run_name}/{step}"
        rendered_text = yaml.safe_dump(data, sort_keys=False, allow_unicode=True, default_flow_style=False)

    directory = _temp_dir_outside_repo()
    target = directory / f"{source.stem}.npu.yaml"
    target.write_text(rendered_text, encoding="utf-8")
    _LOGGER.info(
        "nanotron.npu: rendered config %s -> %s (checkpoints_path=%s resume_from=%s)",
        config_file,
        target,
        checkpoints_path,
        resume_from,
    )
    return target


# --------------------------------------------------------------------------- #
# coverage emission (L1 / L2 / L3 reconciliation)
# --------------------------------------------------------------------------- #


def _coverage_out_path() -> Optional[Path]:
    """Validated ``NANOTRON_NPU_COVERAGE_OUT`` (``None`` when unset)."""
    raw = os.environ.get(COVERAGE_OUT_ENV_VAR)
    if raw is None or not raw.strip():
        return None
    path = Path(raw.strip()).expanduser()
    if not path.is_absolute():
        raise ValueError(
            f"{COVERAGE_OUT_ENV_VAR} must be an ABSOLUTE path, got {raw!r}. "
            "Fix: export e.g. NANOTRON_NPU_COVERAGE_OUT=/abs/path/outside/repo/coverage.json."
        )
    if _is_inside(path, repo_root()):
        raise ValueError(
            f"{COVERAGE_OUT_ENV_VAR}={raw!r} points inside the nanotron repo; the coverage "
            "artefact must be written outside the repository. "
            "Fix: use a path outside the repo (e.g. under /tmp or a reports dir)."
        )
    return path


def _emit_coverage(strict: bool) -> None:
    """Build / log / persist the coverage report; assert the invariants when ``strict``."""
    global _COVERAGE_EMITTED
    if _COVERAGE_EMITTED:
        return
    _COVERAGE_EMITTED = True

    report = coverage.build_report()
    # NOTE: one log call per line -- nanotron's ``NewLineStreamHandler`` splits ``record.msg``
    # on "\n" and re-emits every line with the *same* ``record.args``, so a multi-line message
    # with %-args raises "not all arguments converted during string formatting".
    for line in coverage.format_report(report).splitlines():
        _LOGGER.info("nanotron.npu coverage | %s", line)

    out = _coverage_out_path()
    if out is not None:
        try:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(report, indent=2, sort_keys=False, default=str), encoding="utf-8")
            _LOGGER.info("nanotron.npu coverage JSON written to %s", out)
        except OSError as exc:
            _LOGGER.error("nanotron.npu: cannot write %s to %s: %s", COVERAGE_OUT_ENV_VAR, out, exc)

    if strict:
        coverage.assert_consistent(report)
    elif report.get("violations"):
        # The run already failed (or is exiting): report loudly but never mask the original
        # error with a coverage failure.
        _LOGGER.error("nanotron.npu coverage violations: %s", report["violations"])


def _atexit_emit() -> None:
    """atexit fallback: a ``sys.exit`` / exception inside run_train.py still emits."""
    try:
        _emit_coverage(strict=False)
    except Exception as exc:  # noqa: BLE001 - an atexit hook must never raise
        _LOGGER.error("nanotron.npu: coverage emission failed at exit: %s", exc)


# --------------------------------------------------------------------------- #
# entry point
# --------------------------------------------------------------------------- #


def activate_for_training(argv: Optional[Sequence[str]] = None) -> List[str]:
    """Activate NPU support for training and stage the forwarded ``run_train.py`` argv.

    Runs, in this order:

    ① explicit opt-in check (``NANOTRON_DEVICE=npu``);
    ①a single-machine / multi-node guard (multi-node fails fast; single-machine world size > 2
       logs a WARNING (UNTESTED) and continues);
    ①b coverage artefact path validation;
    ② ``bootstrap.install()``;
    ③ parse and strip NPU-only flags (``--checkpoints-path`` / ``--resume-from``);
    ④ when ``--config-file`` is present, render the config (``${VAR}`` expansion included)
       into a temp file outside the repo and rewrite that argv entry;
    ⑤ register the atexit coverage fallback once;
    ⑥ rewrite ``sys.argv`` to ``[argv0, *forwarded]`` and return ``forwarded``.

    Idempotent: when ``bootstrap.install()`` already completed in this process (e.g.
    ``entry.main`` ran ``activate_for_training`` and then ``runpy`` executes ``run_train.py``
    whose top-level hook calls this function again), nothing is re-installed / re-rendered /
    re-registered; the current forwarded argv is returned unchanged.
    """
    global _COVERAGE_ATEXIT_REGISTERED, _TRAINING_ACTIVATED

    if _TRAINING_ACTIVATED:
        # Already activated by this module (entry.main -> runpy -> run_train.py hook):
        # never render the already-rendered config again or install twice.
        return list(sys.argv[1:] if argv is None else argv)

    # 1. env guard -- entry fails fast: no shim / patch has been installed yet.
    bootstrap.require_explicit_opt_in()
    # 1a. single-machine / multi-node guard -- multi-node is refused (NpuMultiCardUnsupported;
    #     escape hatch NANOTRON_NPU_ALLOW_MULTI_CARD=1 allows it + WARNING); single-machine
    #     world size > 2 is untested: log a WARNING and continue (not refused); single-card /
    #     two-card (world size <= 2) pass silently.
    bootstrap.require_single_card()
    # ①b coverage artefact path is validated **before** anything runs (fail fast, actionable).
    _coverage_out_path()
    # 2. activate (shim install + patch apply + selfcheck).
    bootstrap.install()

    raw: List[str] = list(sys.argv[1:] if argv is None else argv)
    options, forwarded = parse_npu_flags(raw)

    config_file = _config_file_of(forwarded)
    if config_file is not None:
        rendered = render_config(
            config_file,
            checkpoints_path=options.get("checkpoints_path"),
            resume_from=options.get("resume_from"),
        )
        forwarded = _replace_config_file(forwarded, rendered)

    argv0 = sys.argv[0] if sys.argv else ""
    sys.argv = [argv0, *forwarded]
    if not _COVERAGE_ATEXIT_REGISTERED:
        atexit.register(_atexit_emit)
        _COVERAGE_ATEXIT_REGISTERED = True
    _TRAINING_ACTIVATED = True
    return forwarded


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Activate NPU support and run ``run_train.py`` in-process; returns the exit code."""
    forwarded = activate_for_training(argv)

    # 3. in-process delegation.
    script = repo_root() / RUN_TRAIN_SCRIPT
    if not script.is_file():
        raise FileNotFoundError(
            f"{RUN_TRAIN_SCRIPT} not found under the nanotron repo root {script.parent} "
            f"(expected {script}). Nothing was started."
        )

    sys.argv = [str(script), *forwarded]
    try:
        runpy.run_path(str(script), run_name="__main__")
    except BaseException:
        # emit (log + JSON) but never mask the original failure with a coverage assertion
        _emit_coverage(strict=False)
        raise
    _emit_coverage(strict=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
