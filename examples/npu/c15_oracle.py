"""C15' RESUME ORACLE -- **QUARANTINED DIAGNOSTIC**.  NOT a registry entry.  NOT an applier.

.. warning::

   **THIS MODULE MUST NEVER BE ADDED TO ``nanotron.npu.registry``, TO
   ``nanotron.npu.patches.APPLIER_MODULES`` OR TO ``nanotron.npu.shims.FAMILY_BUILDERS``,
   AND MUST NEVER MOVE UNDER ``src/nanotron/npu/**``.**

   It is a *diagnostic oracle*: a one-shot, operator-driven control experiment that
   compensates three **upstream, device-independent** resume defects **at runtime, in
   memory**, so that a resumed run can be compared bit-for-bit against a continuous run.
   It patches public files (``src/nanotron/**``) through context managers that restore
   every touched attribute on exit -- the repository is never modified on disk.

   It is deliberately **quarantined**:

   * it lives under ``examples/npu/`` (never ``src/nanotron/npu/**``);
   * it is **not** registered anywhere -- ``nanotron.npu.registry`` knows nothing about
     it, ``APPLIER_MODULES`` does not map any id to it, ``shims.FAMILY_BUILDERS`` does
     not name it;
   * it has **no import-time side effects** (module level imports stdlib only; every
     ``nanotron`` import happens inside a function);
   * its **first action** is the quarantine guard :func:`assert_quarantine`, which
     asserts ``nanotron.npu.bootstrap.is_installed() is False and
     nanotron.npu.registry.applied_ids() == ()`` -- i.e. this module may only run in a
     process that has **not** opted in (``NANOTRON_DEVICE`` unset or ``cuda``).  A
     process that already activated the NPU patch set must never be compensated after
     the fact.

Why it exists
-------------
``docs/ascend_npu_training.md`` section 4.2 records the resume evidence and its caveats.
The attribution (out-of-repo audit evidence) blames three **public-file,
device-independent** upstream defects:

``(1a)`` ``src/nanotron/serialize/optimizer.py:360-370`` -- ``load_lr_scheduler()`` calls
        ``lr_scheduler._initial_step()`` **after** ``load_state_dict()``; torch's
        ``_initial_step()`` runs ``step()``, so ``last_epoch`` advances by one
        (checkpoint stores 10 -> 11 on resume).
``(1b)`` ``src/nanotron/helpers.py:163-170`` -- ``lr_scheduler_builder()`` builds each
        ``lr_lambda`` partial with ``initial_lr=param_group["lr"]``; on resume
        ``load_optimizer()`` (``trainer.py:215``) has already restored
        ``param_group["lr"]`` to the **checkpoint's** lr, so the decay amplitude and the
        normalisation divisor are anchored to the checkpoint lr while ``base_lrs`` stays
        at the configured lr (scale ``1.22246`` at the min-decay floor).
``(2)``  ``src/nanotron/data/dataloader.py::dummy_infinite_data_generator`` has no
        consumed-sample offset, and ``run_train.py:85-101`` ignores
        ``consumed_train_samples_stage`` for the dummy branch, so a resumed run restarts
        the dummy stream at sample 0.

Compensating all three in memory and re-running the resume produced a step-30 checkpoint
that is **bitwise identical** to the continuous run (weights 14/14, optimizer 42/42,
lr_scheduler, random states).  That is the evidence that the NPU side introduced **no
extra fork**; this module is the in-repo, auditable form of that control experiment.

Usage
-----
::

    # B (resume) with the three upstream defects compensated, 10 dummy batches skipped
    NANOTRON_NPU_CKPT_ROOT=<abs path outside the repo> \
      python examples/npu/c15_oracle.py \
        --config-file examples/npu/v6_resume.yaml \
        --skip-batches 10

    # A (continuous) reference: no compensation needed, same script, --skip-batches 0
    python examples/npu/c15_oracle.py --config-file examples/npu/v1_llama.yaml

The script performs, in this order:

1. :func:`assert_quarantine` -- refuse to run inside an already-activated process;
2. explicit opt-in + ``nanotron.npu.bootstrap.install()`` (deliberate, local to this
   process: the NPU patch set must be active or the run is not the one being audited);
3. render the repository yaml through ``nanotron.npu.entry.render_config`` (so
   ``${VAR}`` placeholders work and the rendered file lands **outside** the repo);
4. enter the three compensation context managers;
5. ``runpy.run_path(<repo>/run_train.py, run_name="__main__")`` -- same process, so the
   shims / patches / compensations all stay live;
6. leave the context managers (every patched attribute is restored) and return the exit
   code.

Nothing is written into the repository.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import runpy
import sys
from pathlib import Path
from typing import Any, Callable, Iterator, List, Optional, Sequence, Tuple

__all__ = [
    "QUARANTINE_BANNER",
    "assert_quarantine",
    "compensate_extra_initial_step",
    "compensate_initial_lr_anchor",
    "compensate_dummy_stream_offset",
    "resume_oracle_compensation",
    "build_parser",
    "main",
]


#: Single-line banner, also printed at run time so an operator can never mistake this
#: module for part of the patch set.
QUARANTINE_BANNER = (
    "c15_oracle: QUARANTINED DIAGNOSTIC ORACLE -- not a registry entry, not an applier; "
    "never add it to APPLIER_MODULES / registry.py / shims.FAMILY_BUILDERS"
)


# --------------------------------------------------------------------------- #
# quarantine guard (FIRST ACTION of every entry point)
# --------------------------------------------------------------------------- #


def assert_quarantine() -> None:
    """Refuse to run unless this process has **not** opted into the NPU patch set.

    The assertion is the first statement of every entry point of this module.  ``nanotron``
    is imported lazily here so that importing this module stays side-effect free.

    Raises:
        AssertionError: the NPU bootstrap already ran in this process, the registry
            already reports applied ids, or ``NANOTRON_DEVICE`` is already ``npu``.
    """
    from nanotron.npu import bootstrap, registry

    assert bootstrap.is_installed() is False and registry.applied_ids() == (), (
        f"{QUARANTINE_BANNER}\n"
        "This oracle may only run in a process that has NOT opted in: "
        "nanotron.npu.bootstrap.is_installed() must be False and "
        "nanotron.npu.registry.applied_ids() must be ().  Compensating public files "
        "after the NPU patch set is already live would audit a different process than "
        "the one that produced the evidence."
    )
    env_value = (os.environ.get("NANOTRON_DEVICE") or "").strip().lower()
    assert env_value in ("", "cuda"), (
        f"{QUARANTINE_BANNER}\n"
        f"NANOTRON_DEVICE must be unset or 'cuda' when the oracle starts, got {env_value!r}. "
        "The oracle performs its own explicit opt-in (see main()); it must never be "
        "launched from an already opted-in environment."
    )


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #


def _repo_root() -> Path:
    """Repository root = ``examples/npu/c15_oracle.py`` -> ``parents[2]``."""
    return Path(__file__).resolve().parents[2]


def _log(message: str) -> None:
    print(f"[ORACLE] {message}", flush=True)


@contextlib.contextmanager
def _rebound(module: Any, attribute: str, replacement: Any) -> Iterator[None]:
    """Temporarily rebind ``module.attribute``; always restore the original object."""
    original = getattr(module, attribute)
    setattr(module, attribute, replacement)
    try:
        yield
    finally:
        setattr(module, attribute, original)


def _rebind_everywhere(names: Sequence[Tuple[str, str]], replacement: Any) -> List[Tuple[Any, str]]:
    """Rebind ``(module_name, attribute)`` pairs, tolerating an absent module/attribute.

    Returns the list of ``(module, attribute)`` that were actually rebound so the caller
    can restore them in a ``finally``.
    """
    import importlib

    rebound: List[Tuple[Any, str]] = []
    for module_name, attribute in names:
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:  # noqa: BLE001 - an absent module simply has nothing to compensate
            _log(f"skip {module_name}.{attribute}: {type(exc).__name__}: {exc}")
            continue
        if not hasattr(module, attribute):
            _log(f"skip {module_name}.{attribute}: attribute not present")
            continue
        setattr(module, attribute, replacement)
        rebound.append((module, attribute))
    return rebound


@contextlib.contextmanager
def _restoring(rebound: Sequence[Tuple[Any, str]]) -> Iterator[None]:
    """Restore every attribute collected by :func:`_rebind_everywhere`."""
    originals = [(module, attribute, getattr(module, attribute)) for module, attribute in rebound]
    try:
        yield
    finally:
        for module, attribute, original in originals:
            setattr(module, attribute, original)


# --------------------------------------------------------------------------- #
# (1a) drop the extra `_initial_step()` after `load_state_dict`
# --------------------------------------------------------------------------- #


@contextlib.contextmanager
def compensate_extra_initial_step() -> Iterator[None]:
    """``(1a)`` restore the LR scheduler **without** the extra ``_initial_step()``.

    Upstream (``serialize/optimizer.py:360-370``) calls ``lr_scheduler._initial_step()``
    after ``load_state_dict(state_dict)``; torch's ``_initial_step()`` resets
    ``optimizer._step_count`` and runs ``step()``, so ``last_epoch`` ends up one step
    ahead of the checkpoint.  The compensation loads the state dict and then restores
    exactly what the checkpoint stored (``_last_lr`` per param group and
    ``optimizer._step_count``) instead of stepping.
    """
    import nanotron.serialize.optimizer as serialize_optimizer
    import torch

    def oracle_load_lr_scheduler(lr_scheduler, is_zero, parallel_context, root_folder):
        folder = Path(root_folder) / "lr_scheduler"
        state = torch.load(folder / serialize_optimizer.lr_scheduler_filename(parallel_context, is_zero))
        lr_scheduler.load_state_dict(state)
        optimizer = lr_scheduler.optimizer
        for group, lr in zip(optimizer.param_groups, state.get("_last_lr", [])):
            group["lr"] = lr
        if "_step_count" in state:
            optimizer._step_count = state["_step_count"]
        _log(
            "1a restored lr_scheduler WITHOUT _initial_step(): "
            f"last_epoch={lr_scheduler.last_epoch} _step_count={optimizer._step_count} "
            f"group_lr={optimizer.param_groups[0]['lr']!r}"
        )

    rebound = _rebind_everywhere(
        (
            ("nanotron.serialize.optimizer", "load_lr_scheduler"),
            ("nanotron.serialize", "load_lr_scheduler"),
            ("nanotron.trainer", "load_lr_scheduler"),
        ),
        oracle_load_lr_scheduler,
    )
    with _restoring(rebound):
        yield


# --------------------------------------------------------------------------- #
# (1b) anchor `lr_lambda(initial_lr=...)` on the CONFIGURED base lr
# --------------------------------------------------------------------------- #


@contextlib.contextmanager
def compensate_initial_lr_anchor() -> Iterator[None]:
    """``(1b)`` build the ``lr_lambda`` partials against the configured base lr.

    Upstream (``helpers.py:163-170``) reads ``param_group["lr"]``, which on resume is the
    **checkpoint's** lr because ``load_optimizer`` (``trainer.py:215``) runs first.  A
    fresh run would still see the configured lr here, so the compensation temporarily
    rewrites ``param_group["lr"]`` to the configured base lr while the original builder
    runs, then restores what the builder produced.
    """
    import nanotron.helpers as helpers

    original_builder = helpers.lr_scheduler_builder

    def oracle_lr_scheduler_builder(optimizer, lr_scheduler_args, total_training_steps):
        base_optimizer = optimizer.get_base_optimizer()
        seen = [group.get("lr") for group in base_optimizer.param_groups]
        for group in base_optimizer.param_groups:
            # `initial_lr` is the configured base lr recorded by the first LambdaLR;
            # fall back to the configured learning rate when it is absent.
            group["lr"] = group.get("initial_lr", lr_scheduler_args.learning_rate)
        scheduler = original_builder(optimizer, lr_scheduler_args, total_training_steps)
        lambdas = getattr(scheduler, "lr_lambdas", [])
        keywords = getattr(lambdas[0], "keywords", None) if lambdas else None
        _log(
            "1b lr_scheduler_builder: group['lr'] "
            f"{seen[0]!r} -> {base_optimizer.param_groups[0]['lr']!r}; "
            f"lr_lambdas[0] keywords={keywords!r} base_lrs[0]={scheduler.base_lrs[0]!r}"
        )
        return scheduler

    rebound = _rebind_everywhere(
        (
            ("nanotron.helpers", "lr_scheduler_builder"),
            ("nanotron.trainer", "lr_scheduler_builder"),
        ),
        oracle_lr_scheduler_builder,
    )
    with _restoring(rebound):
        yield


# --------------------------------------------------------------------------- #
# (2) honour the consumed-sample offset in the dummy stream
# --------------------------------------------------------------------------- #


@contextlib.contextmanager
def compensate_dummy_stream_offset(skip_batches: int) -> Iterator[None]:
    """``(2)`` advance the dummy data stream by ``skip_batches`` before yielding.

    Upstream ``dummy_infinite_data_generator`` has no offset parameter and
    ``run_train.py:85-101`` ignores ``consumed_train_samples_stage`` for the dummy branch,
    so a resumed run restarts at sample 0.  ``skip_batches`` must be the number of batches
    the continuous run consumed before the resume point (10 for
    ``v1_llama.yaml`` step 10 -> ``v6_resume.yaml``).
    """
    import nanotron.data.dataloader as dataloader

    original_generator = dataloader.dummy_infinite_data_generator
    skip = int(skip_batches)

    def oracle_dummy_infinite_data_generator(*args: Any, **kwargs: Any) -> Callable[[], Iterator[Any]]:
        generator_factory = original_generator(*args, **kwargs)

        def skipping() -> Iterator[Any]:
            iterator = generator_factory()
            for _ in range(skip):
                next(iterator)
            _log(f"2 dummy stream advanced by {skip} batches before yielding")
            yield from iterator

        return skipping

    rebound = _rebind_everywhere(
        (
            ("nanotron.data.dataloader", "dummy_infinite_data_generator"),
            ("nanotron.data", "dummy_infinite_data_generator"),
        ),
        oracle_dummy_infinite_data_generator,
    )
    with _restoring(rebound):
        yield


@contextlib.contextmanager
def resume_oracle_compensation(skip_batches: int) -> Iterator[None]:
    """All three upstream-defect compensations, restored on exit (in reverse order)."""
    with compensate_extra_initial_step(), compensate_initial_lr_anchor(), compensate_dummy_stream_offset(skip_batches):
        yield


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="c15_oracle.py",
        description=(
            "C15' resume oracle (QUARANTINED DIAGNOSTIC -- not a registry entry, not an "
            "applier).  Compensates the three upstream resume defects in memory and "
            "delegates to the untouched run_train.py in the same process."
        ),
    )
    parser.add_argument("--config-file", required=True, help="repository yaml (rendered outside the repo)")
    parser.add_argument(
        "--skip-batches",
        type=int,
        default=0,
        help="dummy-stream batches the continuous run consumed before the resume point (default 0)",
    )
    parser.add_argument("--checkpoints-path", default=None, help="absolute path outside the repo")
    parser.add_argument("--resume-from", default=None, help="'<run>/<step>'")
    parser.add_argument(
        "extra",
        nargs=argparse.REMAINDER,
        help="everything after '--' is forwarded to run_train.py unchanged",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    # ① FIRST ACTION (kept as the very first statement on purpose -- the quarantine guard
    #    must run before anything else, including any nanotron import):
    #    the process must not have opted in yet.
    assert_quarantine()

    # ② explicit, local opt-in ③ yaml rendered outside the repo
    # ④ compensated same-process delegation ⑤ every attribute restored on exit.
    args = build_parser().parse_args(list(sys.argv[1:] if argv is None else argv))
    repo_root = _repo_root()
    script = repo_root / "run_train.py"
    if not script.is_file():
        raise FileNotFoundError(f"run_train.py not found under the repository root {repo_root}")

    _log(QUARANTINE_BANNER)
    _log(f"config={args.config_file} skip_batches={args.skip_batches}")

    # ② explicit, local opt-in: the audited run needs the NPU patch set (shims + patches).
    os.environ["NANOTRON_DEVICE"] = "npu"
    from nanotron.npu import bootstrap, entry

    bootstrap.require_explicit_opt_in()
    bootstrap.install()

    # ③ render the repository yaml outside the repository (${VAR} + NPU-only flags).
    rendered = entry.render_config(
        args.config_file,
        checkpoints_path=args.checkpoints_path,
        resume_from=args.resume_from,
    )

    forwarded: List[str] = ["--config-file", str(rendered)]
    extra = list(args.extra)
    if extra and extra[0] == "--":
        extra = extra[1:]
    forwarded.extend(extra)

    # ④ compensated, same-process delegation; ⑤ every attribute restored on exit.
    sys.argv = [str(script), *forwarded]
    with resume_oracle_compensation(args.skip_batches):
        runpy.run_path(str(script), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
