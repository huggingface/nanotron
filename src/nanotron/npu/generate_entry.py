"""NPU-only generation / inference entry point (the NPU counterpart of ``run_generate.py``).

Usage
-----
::

    NANOTRON_DEVICE=npu python -m nanotron.npu.generate_entry --ckpt-path <abs>/ckpt/200

    # All other flags match upstream run_generate.py **exactly and are forwarded verbatim**.
    NANOTRON_DEVICE=npu ASCEND_RT_VISIBLE_DEVICES=<free card id> \
        python -m nanotron.npu.generate_entry --ckpt-path <abs>/ckpt/200 --max-new-tokens 32

    # The single **NPU-only** flag: parsed here and **stripped from argv** (run_generate.py
    # never sees it; upstream argparse would reject an unknown flag).  Omitting it = behaviour
    # byte-identical to upstream.
    NANOTRON_DEVICE=npu python -m nanotron.npu.generate_entry \
        --ckpt-path <abs>/ckpt/200 --max-micro-batch-size 1

    # torchrun must use -m (a script path would lose the shims); this release **verifies
    # single-machine single-card / two-card** runs; single-machine world size > 2 is
    # untested (the entry logs a WARNING and continues), multi-node is refused.
    NANOTRON_DEVICE=npu torchrun --nproc_per_node=1 --master-addr 127.0.0.1 --master-port 29500 \
        -m nanotron.npu.generate_entry --ckpt-path <abs>/ckpt/200

Order (do not reorder)
----------------------
1. Check ``NANOTRON_DEVICE == "npu"``; otherwise the **entry fails fast** (actionable
   message; no shim / patch is installed at this point, identical to
   :mod:`nanotron.npu.entry`);
1a. **Single-machine / multi-node guard** ``bootstrap.require_single_card()`` -- **reuses**
    the existing guard (not re-implemented; function name kept for import compatibility):
    **multi-node** (``WORLD_SIZE`` and ``LOCAL_WORLD_SIZE`` both declared with
    ``LOCAL_WORLD_SIZE < WORLD_SIZE``) fails fast (``NpuMultiCardUnsupported``; escape
    hatch ``NANOTRON_NPU_ALLOW_MULTI_CARD=1`` allows it + WARNING, unverified, at your own
    risk); **single-machine world size > 2 is untested**: log a WARNING (UNTESTED) and
    continue (no longer refused); single-card and two-card (single-machine world size <= 2,
    dp=2 / tp=2 / pp=2, MoE is DP=2 with EP=1; EP>1 is not implemented upstream and fails
    at runtime) are verified and pass the guard silently;
1b. **NPU-only flag** ``--max-micro-batch-size <int>``: parse + validate + **strip from
    argv**, and write the value to ``NANOTRON_NPU_GEN_MAX_MICRO_BATCH_SIZE`` (see below).
    Runs **before** ``install()``, so a bad value fails fast before any shim / patch is
    installed;
2. ``nanotron.npu.bootstrap.install()`` (shim install + patch apply + selfcheck);
3. **NPU path only**: first ``os.environ.setdefault("TORCH_NPU_DEVICE_CAPABILITY", "8.0")``
   (torch_npu's official PyTorch compatibility knob, see below), then
   ``from torch_npu.contrib import transfer_to_npu``;
4. **In-process** ``runpy.run_path(<repo>/run_generate.py, run_name="__main__")`` with the
   remaining argv forwarded verbatim (``--max-micro-batch-size`` was already stripped, so
   upstream ``argparse`` never sees it).

Option A (launch matches upstream): the top of ``run_generate.py`` inserts a normalised
``NANOTRON_DEVICE`` guard before importing ``torch`` / ``nanotron`` and calls
:func:`activate_for_generation` when it matches ``npu``; ``generate_entry.main`` reuses
the same function (the two calls must be idempotent: when ``bootstrap.is_installed()`` it
returns the already-forwarded argv without a second install / transfer).

Why ``--max-micro-batch-size`` is needed (step 1b)
--------------------------------------------------
Upstream ``run_generate.py:186`` **hardcodes** ``max_micro_batch_size=2`` in the
``decode_text(...)`` branch, and ``get_args()`` (``run_generate.py:60-68``) has **no** CLI
flag to change it; the ``decode_tokenized`` branch (``:226``, batch=1) is only reached when
``AutoTokenizer is None`` (``:157``).  The official entry can therefore never run at
batch=1 and always hits the batch>1 axis bug in ``decode.py:314`` (output rows come back
out of order).

Upstream files are **forbidden** to change except for the top ``NANOTRON_DEVICE=npu``
activation hook (option A), so the compensation lives on the NPU side:
``generate_entry`` parses this NPU-only flag itself -> writes it to the environment
variable -> registry entry **P68** (:mod:`nanotron.npu.patches.generation`) installs a
**thin wrapper** around ``nanotron.generation.decode.decode_text`` that overrides the
``max_micro_batch_size`` kwarg only when the environment variable is present and legal.

* **Flag not passed** => this entry does not write the environment variable => P68's
  wrapper forwards verbatim => behaviour is **identical** to today (upstream's hardcoded
  2 stays in effect); note P68 is now only applied when the variable is set (see "Timing"
  below).
* **Flag passed** => the flag wins (**overrides** the upstream hardcoded 2 on conflict).
* The environment variable itself is also a documented manual escape hatch (exporting it
  directly without going through the entry works too).

Timing (why the install-time wrapper is picked up by ``run_generate.py``)
------------------------------------------------------------------------
``bootstrap.install()`` -> ``_apply_patches()`` -> ``patches.apply_all(...)`` -> the
``P68`` applier **eagerly** calls
``importlib.import_module("nanotron.generation.decode")`` and
``setattr(module, "decode_text", wrapper)``; step 4 ``runpy.run_path`` then executes
``run_generate.py``'s module-level ``from nanotron.generation.decode import decode_text``
(``:24-29``) -- ``nanotron.generation.decode`` is already in ``sys.modules``, so
``IMPORT_FROM`` goes through ``getattr(module, "decode_text")`` and picks up the wrapper.
**The order cannot be changed.**

Why step 3 needs ``TORCH_NPU_DEVICE_CAPABILITY``
------------------------------------------------
``torch_npu`` officially provides this PyTorch compatibility knob: when it is unset,
``torch.npu.get_device_capability()`` returns ``None``; after ``transfer_to_npu``,
``tensor.is_cuda`` is true, so in torch 2.14's ``torch.distributed.broadcast`` the
expression ``tensor.is_cuda and torch.cuda.get_device_capability(tensor.device)[0] >= 9``
becomes ``None[0]`` -> ``TypeError`` (measured hit path: ``run_generate.py`` ->
``nanotron.random.get_synced_random_state`` -> ``broadcast_object_list``).  This entry
uses ``setdefault`` to provide a default and **never overrides** an operator's explicit
value; the variable only affects PyTorch compatibility heuristics (the FP8 broadcast
uint8-view workaround) and does not affect numerics.

Why step 3 needs ``transfer_to_npu``
------------------------------------
The upstream generation path has 9 hardcoded ``device="cuda"`` sites
(``src/nanotron/generation/decode.py`` lines 117 / 118 / 150 / 151 / 283 / 437 / 851 and
``run_generate.py`` lines 221 / 222), and ``nanotron.npu.registry`` explicitly excludes
these sites from the patch surface (the inference path is out of this round's patch
scope).  ``transfer_to_npu`` globally rewrites ``torch.Tensor.to`` /
``torch.nn.Module.to`` / ``torch.cuda.*`` at **import time** (``torch.cuda`` becomes
``torch.npu``), so those hardcoded sites land on NPU and **upstream generation logic needs
no changes** (only the top ``NANOTRON_DEVICE=npu`` activation hook, option A).

* It is imported only in step 3 of this entry, and only in a process that explicitly set
  ``NANOTRON_DEVICE=npu``; :func:`install_transfer_to_npu` **itself** also has an opt-in
  self-guard (W4), so even a direct call from another module fails fast with zero side
  effects in a non-opted-in process (it will not swap ``torch.cuda`` for ``torch.npu``);
* ``decode.py`` has no ``torch.cuda.is_available()`` / ``device_count`` branch, so the
  ``torch.cuda`` -> ``torch.npu`` remapping is safe on the generation path;
* it disables ``torch.jit.script`` (and logs a RuntimeWarning) -- the inference path does
  not use torch.jit, so the warning is harmless.

Why it must be in-process (no ``os.execv`` / child interpreter)
---------------------------------------------------------------
Shims are shadow modules written into ``sys.modules``; patches are attribute replacements
on **already imported module objects**, and ``transfer_to_npu`` also rewrites the
``torch`` object already loaded in **this process**.  Starting another interpreter would
drop the whole ``sys.modules`` table, the shims / patches / remap would stop working, and
the process would silently fall back to base behaviour (``ModuleNotFoundError:
flash_attn`` / ``Torch not compiled with CUDA enabled``).  Therefore the delegation must
stay in-process.

Skipping the entry = base behaviour, **no silent downgrade** (v4.1 V4-03)
-------------------------------------------------------------------------
Bare ``python run_generate.py`` activates nothing: on an NPU host it still fails at the
hardcoded ``device="cuda"`` sites; on a CUDA host it still works.  **GPU users keep using
``run_generate.py`` directly; this entry changes nothing and touches not a single byte of
upstream.**

This module does not touch torch / torch_npu at import time: only steps 2 / 3 pull them
into the process (same discipline as :mod:`nanotron.npu.entry`).

Differences from :mod:`nanotron.npu.entry` (deliberate)
-------------------------------------------------------
* the delegated target is ``run_generate.py`` instead of ``run_train.py``;
* no config rendering; **only** one NPU-only flag (``--max-micro-batch-size``) is
  stripped, all other argv is forwarded 100% verbatim;
* no training coverage report is emitted (``nanotron.npu.coverage`` is the training path's
  L1/L2/L3 reconciliation; the inference path necessarily has zero hits, so
  ``assert_consistent`` would fail fast).
"""

from __future__ import annotations

import logging as _stdlib_logging
import os
import re
import runpy
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from nanotron.npu import bootstrap

__all__ = [
    "RUN_GENERATE_SCRIPT",
    "TRANSFER_TO_NPU_MODULE",
    "DEVICE_CAPABILITY_ENV_VAR",
    "DEVICE_CAPABILITY_DEFAULT",
    "MAX_MICRO_BATCH_SIZE_FLAG",
    "MAX_MICRO_BATCH_SIZE_OPTION",
    "MAX_MICRO_BATCH_SIZE_ENV_VAR",
    "repo_root",
    "parse_npu_flags",
    "parse_max_micro_batch_size",
    "export_max_micro_batch_size",
    "ensure_device_capability_env",
    "install_transfer_to_npu",
    "activate_for_generation",
    "main",
]


#: Delegated upstream generation script (relative to the repository root).
RUN_GENERATE_SCRIPT = "run_generate.py"

#: Module imported in step 3 (NPU path only; this module does **not** import it at import time).
TRANSFER_TO_NPU_MODULE = "torch_npu.contrib.transfer_to_npu"

#: torch_npu's official PyTorch compatibility knob (``torch_npu/npu/__init__.py::get_device_capability``).
#: When unset, ``torch.npu.get_device_capability()`` returns ``None``; after ``transfer_to_npu``
#: the expression in torch 2.14's ``torch.distributed.broadcast``
#: ``tensor.is_cuda and torch.cuda.get_device_capability(tensor.device)[0] >= 9``
#: becomes ``None[0]`` -> ``TypeError: 'NoneType' object is not subscriptable``.
#: This variable only affects PyTorch compatibility heuristics (the FP8 broadcast uint8-view
#: workaround), not numerics.
DEVICE_CAPABILITY_ENV_VAR = "TORCH_NPU_DEVICE_CAPABILITY"

#: Default ``8.0`` ("not sm90") => torch does not apply the CUDA-only uint8-view rewrite to
#: FP8 tensors, and the generation path does not touch FP8 anyway.  An operator's explicit
#: value is **respected verbatim** (``setdefault``).
DEVICE_CAPABILITY_DEFAULT = "8.0"

#: The **single** NPU-only flag: parsed here and **stripped from argv** (``run_generate.py``'s
#: ``argparse`` does not know it and would exit with ``SystemExit(2)``).
#: Both spellings are accepted: ``--max-micro-batch-size 1`` / ``--max-micro-batch-size=1``.
MAX_MICRO_BATCH_SIZE_FLAG = "--max-micro-batch-size"

#: Key of this flag in the options dict returned by :func:`parse_npu_flags` (normalised by ``_normalise_flag``).
MAX_MICRO_BATCH_SIZE_OPTION = "max_micro_batch_size"

#: Run-time channel: step 1b writes the validated value into this **NPU-only** environment
#: variable; registry entry **P68** (``nanotron.npu.patches.generation``) reads it inside the
#: ``decode_text`` call window.  Without the flag => this entry **does not write** the
#: variable => P68 forwards verbatim => default behaviour is byte-identical.
MAX_MICRO_BATCH_SIZE_ENV_VAR = "NANOTRON_NPU_GEN_MAX_MICRO_BATCH_SIZE"

#: Strict decimal integer token (**do not** use ``int()``: it accepts ``2_0`` / surrounding
#: whitespace / Unicode digits / a leading plus sign and would silently "repair" a typo).
#: A leading minus sign is allowed into the parser so the exact "must be >= 1" error can be
#: reported.
_INT_TOKEN = re.compile(r"-?[0-9]+")

_LOGGER = _stdlib_logging.getLogger("nanotron.npu.generate_entry")

#: ``True`` once activate_for_generation completed in this process (module-local idempotence).
_GENERATION_ACTIVATED = False


def repo_root() -> Path:
    """Repository root = ``Path(nanotron.__file__).resolve().parents[2]``.

    ``<repo>/src/nanotron/__init__.py`` -> ``parents[0]=<repo>/src/nanotron`` ->
    ``parents[1]=<repo>/src`` -> ``parents[2]=<repo>``.

    **Same implementation** as :func:`nanotron.npu.entry.repo_root` (this module does not
    import :mod:`nanotron.npu.entry`, so the training entry's coverage dependencies are not
    pulled into the inference process).
    """
    import nanotron  # path only; base ``nanotron/__init__.py`` only defines ``__version__``

    return Path(nanotron.__file__).resolve().parents[2]


# --------------------------------------------------------------------------- #
# argv parsing (the single NPU-only flag is stripped)
# --------------------------------------------------------------------------- #
#
# Style matches :func:`nanotron.npu.entry.parse_npu_flags` **exactly** (same normalisation /
# duplicate detection / "a value that is itself a flag is refused" rules), except there is
# only one flag here and this module deliberately does **not** import
# :mod:`nanotron.npu.entry` (see :func:`repo_root`: the training entry's coverage dependencies
# must not be pulled into the inference process).


def _normalise_flag(token: str) -> str:
    """``--max-micro-batch-size`` / ``--max-micro-batch-size=1`` -> ``max_micro_batch_size``.

    The ``=value`` suffix (when present) and the leading dashes are stripped, so both
    spellings of the flag normalise to the **same** option key.  Comparing the raw token
    against :data:`MAX_MICRO_BATCH_SIZE_OPTION` would never match (the key is normalised),
    which would let a repeated flag silently overwrite the first value.
    """
    return token.split("=", 1)[0].lstrip("-").replace("-", "_")


def _reject_flag_like_value(flag: str, value: str) -> None:
    """Refuse a value token that is itself a flag (both spellings of ``flag``).

    ``--max-micro-batch-size --ckpt-path=/x`` used to parse as
    ``max_micro_batch_size='--ckpt-path=/x'`` and **silently drop** ``--ckpt-path``;
    ``--max-micro-batch-size --ckpt-path x`` used to parse as
    ``max_micro_batch_size='--ckpt-path'`` and forward a stray ``x``.  Both are refused with
    an actionable error that names the offending flag.
    """
    if value.startswith("--"):
        raise ValueError(
            f"{flag} requires a value, but the next token {value!r} is itself a flag "
            f"(offending flag: {value.split('=', 1)[0]}). "
            f"Fix: pass the value explicitly, e.g. {flag} 1."
        )


def parse_npu_flags(argv: Sequence[str]) -> Tuple[Dict[str, str], List[str]]:
    """Split the single NPU-only flag off ``argv``.

    Both ``--flag value`` and ``--flag=value`` are accepted.  Everything else is forwarded to
    ``run_generate.py`` **unchanged and in order** -- :data:`MAX_MICRO_BATCH_SIZE_FLAG` (and
    its value) are removed, never passed through (upstream ``argparse`` would reject an
    unknown flag with ``SystemExit(2)``).

    Returns:
        ``(options, forwarded)`` where ``options`` holds at most
        :data:`MAX_MICRO_BATCH_SIZE_OPTION`.

    Raises:
        ValueError: the flag is missing its value, is repeated -- in **both** spellings
            (``--flag 1 --flag 2`` and ``--flag=1 --flag=2`` raise the same error; the flag
            token is normalised before it is compared against the option set) -- or its value
            token is itself a flag (a value that starts with ``--`` is refused in **both**
            spellings, so a following flag can never be swallowed as a value).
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
        if argument == MAX_MICRO_BATCH_SIZE_FLAG:
            if _normalise_flag(argument) in options or pending is not None:
                raise ValueError(f"{MAX_MICRO_BATCH_SIZE_FLAG} was given twice; pass it exactly once.")
            pending = _normalise_flag(argument)
            continue
        if argument.startswith(MAX_MICRO_BATCH_SIZE_FLAG + "="):
            key = _normalise_flag(argument)
            # ``pending is not None`` here would mean a preceding flag is still waiting for
            # its value; refuse instead of silently dropping that flag.
            if key in options or pending is not None:
                raise ValueError(f"{MAX_MICRO_BATCH_SIZE_FLAG} was given twice; pass it exactly once.")
            _reject_flag_like_value(MAX_MICRO_BATCH_SIZE_FLAG, argument[len(MAX_MICRO_BATCH_SIZE_FLAG) + 1 :])
            options[key] = argument[len(MAX_MICRO_BATCH_SIZE_FLAG) + 1 :]
            continue
        forwarded.append(argument)
    if pending is not None:
        raise ValueError(f"--{pending.replace('_', '-')} requires a value (e.g. --{pending.replace('_', '-')} 1).")
    return options, forwarded


def parse_max_micro_batch_size(raw: str) -> int:
    """Validate the raw flag value; returns a positive ``int``.

    Strictness is deliberate: surrounding whitespace is stripped, but ``int()`` alone would
    also accept ``"2_0"`` (Python numeric literal underscores), ``"٢"`` (Unicode digits)
    and ``"+2"``, so a typo could be silently "repaired" into a plausible-looking batch
    size.  :data:`_INT_TOKEN` only admits ASCII digits with an optional leading minus sign.

    Raises:
        ValueError: the value is not an integer at all, or it is an integer ``< 1``
            (``0`` / negative).  ``0`` would make ``decode.chunks`` assert
            (``assert chunk_size >= 1``), so it is refused here with an actionable message
            instead of failing deep inside the generation loop.
    """
    text = str(raw).strip()
    if not _INT_TOKEN.fullmatch(text):
        raise ValueError(
            f"{MAX_MICRO_BATCH_SIZE_FLAG} must be an integer, got {raw!r}. "
            f"Fix: pass e.g. {MAX_MICRO_BATCH_SIZE_FLAG} 1 "
            "(upstream run_generate.py:186 hardcodes max_micro_batch_size=2 and exposes no flag)."
        )
    value = int(text)
    if value < 1:
        raise ValueError(
            f"{MAX_MICRO_BATCH_SIZE_FLAG} must be >= 1, got {value}. "
            f"Fix: pass e.g. {MAX_MICRO_BATCH_SIZE_FLAG} 1 "
            "(decode.chunks asserts chunk_size >= 1)."
        )
    return value


def export_max_micro_batch_size(options: Dict[str, str]) -> Optional[int]:
    """Validate + publish the parsed flag through :data:`MAX_MICRO_BATCH_SIZE_ENV_VAR`.

    **The flag being absent is not a no-op by omission -- it is an explicit contract**: this
    function returns ``None`` and touches **nothing** (no ``setdefault``, no ``delenv``), so
    the run-time side (:mod:`nanotron.npu.patches.generation`, registry id ``P68``) sees no
    override and passes ``max_micro_batch_size`` straight through, i.e. the upstream
    hardcoded ``2`` stays in effect and the default behaviour is byte-for-byte unchanged.
    An operator who exports the variable by hand keeps that value (documented escape hatch).

    Returns:
        The validated value, or ``None`` when the flag was not given.

    Raises:
        ValueError: the flag was given but its value is invalid (see
            :func:`parse_max_micro_batch_size`).  Raised **before** ``bootstrap.install()``.
    """
    raw = options.get(MAX_MICRO_BATCH_SIZE_OPTION)
    if raw is None:
        return None
    value = parse_max_micro_batch_size(raw)
    os.environ[MAX_MICRO_BATCH_SIZE_ENV_VAR] = str(value)
    _LOGGER.info(
        "nanotron.npu.generate_entry: %s=%s -> %s=%s (P68 overrides decode_text's "
        "max_micro_batch_size; upstream run_generate.py:186 hardcodes 2)",
        MAX_MICRO_BATCH_SIZE_FLAG,
        value,
        MAX_MICRO_BATCH_SIZE_ENV_VAR,
        value,
    )
    return value


def ensure_device_capability_env() -> str:
    """Give ``torch.npu.get_device_capability()`` a non-``None`` compatible value (``setdefault``).

    Why this is needed (before step 3)
    ----------------------------------
    After ``transfer_to_npu``, ``torch.cuda`` is ``torch.npu`` and ``tensor.is_cuda`` is
    ``tensor.is_npu``; and torch 2.14's ``torch.distributed.broadcast`` contains

        ``sm90_or_more = not (tensor.is_cuda and torch.cuda.get_device_capability(tensor.device)[0] >= 9)``

    ``torch.npu.get_device_capability()`` returns ``None`` when ``TORCH_NPU_DEVICE_CAPABILITY``
    is unset => ``None[0]`` => ``TypeError: 'NoneType' object is not subscriptable``
    (measured: ``run_generate.py`` -> ``get_synced_random_state`` -> ``broadcast_object_list``).
    This variable is torch_npu's **official** PyTorch compatibility knob; it only affects the
    FP8 heuristic above and not numerics.  This function uses ``setdefault`` and **never
    overrides** an operator's explicit value.

    Returns:
        The effective ``TORCH_NPU_DEVICE_CAPABILITY`` value.
    """
    value = os.environ.setdefault(DEVICE_CAPABILITY_ENV_VAR, DEVICE_CAPABILITY_DEFAULT)
    _LOGGER.info(
        "nanotron.npu.generate_entry: %s=%s (torch_npu PyTorch-compat knob)", DEVICE_CAPABILITY_ENV_VAR, value
    )
    return value


def install_transfer_to_npu() -> str:
    """Import ``torch_npu.contrib.transfer_to_npu`` (**NPU path only**).

    The import has global side effects: ``torch.Tensor.to`` / ``torch.nn.Module.to`` with
    ``device="cuda"`` are rewritten to ``npu``, and ``torch.cuda.*`` points to ``torch.npu.*``.
    The 9 hardcoded ``device="cuda"`` sites in the upstream generation path therefore land on
    NPU while **upstream files stay byte-identical**.

    **Self-guard (W4)**: this function performs its **own** opt-in check first (same semantics
    as ``shims/__init__.py::_require_npu_opt_in``, ``patches/__init__.py::require_npu_opt_in``
    and the scope guard in ``patches/_torch_proxy.py``), so in a process that did not
    explicitly set ``NANOTRON_DEVICE=npu`` it **fails fast with zero global rewrites** --
    previously it relied only on the call site (:func:`main` step 1), and a direct caller in
    a CUDA process would globally swap ``torch.cuda`` for ``torch.npu``.  The guard is the
    **first statement** of this function, before any import / side effect.

    Returns:
        ``__name__`` of the imported module.

    Raises:
        NpuExplicitOptInRequired: this process did not explicitly set ``NANOTRON_DEVICE=npu``
            -- **zero side effects** (no import happens; neither ``torch`` nor ``torch_npu``
            is pulled into the process).
        NpuBootstrapError: ``torch_npu`` cannot be imported (the shims / patches are already
            installed at this point, so the error explains how to fix it instead of letting a
            raw ``ImportError`` escape).
    """
    # 1. opt-in self-guard -- must be the first statement: when not opted in, import nothing
    #    and rewrite no global symbols.
    bootstrap.require_explicit_opt_in()
    try:
        from torch_npu.contrib import transfer_to_npu  # noqa: F401  (import activates it)
    except Exception as exc:  # noqa: BLE001 - ImportError / OSError (broken CANN) must stay actionable
        raise bootstrap.NpuBootstrapError(
            f"cannot import {TRANSFER_TO_NPU_MODULE}: {exc!r}\n"
            "The NPU bootstrap is already installed, but the generation path needs "
            f'{TRANSFER_TO_NPU_MODULE} to land its hardcoded device="cuda" sites on NPU.\n'
            "Fix: install a torch_npu wheel matching this torch build (and a working CANN "
            "runtime), or run generation on a CUDA host with the untouched run_generate.py.\n"
            "Nothing was generated."
        ) from exc
    name = getattr(transfer_to_npu, "__name__", TRANSFER_TO_NPU_MODULE)
    _LOGGER.info("nanotron.npu.generate_entry: %s imported (device='cuda' -> 'npu')", name)
    return name


def activate_for_generation(argv: Optional[Sequence[str]] = None) -> List[str]:
    """Activate NPU support for generation and stage the forwarded ``run_generate.py`` argv.

    Runs, in this order:

    ① explicit opt-in check (``NANOTRON_DEVICE=npu``; generation-specific hint);
    ①a single-machine / multi-node guard (multi-node fails fast; single-machine world size > 2
       logs a WARNING (UNTESTED) and continues);
    ①b parse + validate + strip the NPU-only ``--max-micro-batch-size`` flag and export its
       value through :data:`MAX_MICRO_BATCH_SIZE_ENV_VAR` (before ``install()``);
    ② ``bootstrap.install()``;
    ③ :func:`ensure_device_capability_env` + :func:`install_transfer_to_npu`;
    ④ rewrite ``sys.argv`` to ``[argv0, *forwarded]`` and return ``forwarded``.

    Idempotent: when ``bootstrap.install()`` already completed in this process (e.g.
    ``generate_entry.main`` ran ``activate_for_generation`` and then ``runpy`` executes
    ``run_generate.py`` whose top-level hook calls this function again), nothing is
    re-installed / re-transferred; the current forwarded argv is returned unchanged.
    """
    global _GENERATION_ACTIVATED

    if _GENERATION_ACTIVATED:
        return list(sys.argv[1:] if argv is None else argv)

    # 1. env guard -- entry fails fast: no shim / patch has been installed yet.
    try:
        bootstrap.require_explicit_opt_in()
    except bootstrap.NpuExplicitOptInRequired as exc:
        raise bootstrap.NpuExplicitOptInRequired(
            f"{exc}\n"
            "This is the GENERATION entry: "
            f"{bootstrap.BACKEND_ENV_VAR}=npu python -m nanotron.npu.generate_entry --ckpt-path <abs>/ckpt/<step> "
            "(GPU hosts keep using the untouched run_generate.py)."
        ) from exc
    # 1a. single-machine / multi-node guard -- reuse the existing guard (not re-implemented):
    #     multi-node is refused (NpuMultiCardUnsupported; escape hatch
    #     NANOTRON_NPU_ALLOW_MULTI_CARD=1 allows it + WARNING); single-machine world size > 2
    #     is untested: log a WARNING and continue (not refused).
    bootstrap.require_single_card()
    # 1b. NPU-only flag -- parse + validate + strip from argv, completed **before install()**,
    #     so a bad value (e.g. 0 / negative / non-integer / repeated / value itself is a flag)
    #     fails fast before any shim / patch is installed; without the flag the environment
    #     variable is not touched at all (default behaviour is byte-identical).
    raw: List[str] = list(sys.argv[1:] if argv is None else argv)
    options, forwarded = parse_npu_flags(raw)
    export_max_micro_batch_size(options)
    # 2. activate (shim install + patch apply + selfcheck).  P68's wrapper is installed here
    #    when NANOTRON_NPU_GEN_MAX_MICRO_BATCH_SIZE is set (eager import
    #    ``nanotron.generation.decode`` + setattr), so step 4's run_generate.py
    #    ``from nanotron.generation.decode import decode_text`` picks up the wrapper.
    bootstrap.install()
    # 3. NPU path only: globally rewrite device="cuda" / torch.cuda.* to NPU (upstream
    #    generation logic unchanged).  First give torch_npu's PyTorch compatibility knob a
    #    default (otherwise after transfer_to_npu torch.distributed.broadcast would index
    #    into get_device_capability()'s None).
    ensure_device_capability_env()
    install_transfer_to_npu()

    argv0 = sys.argv[0] if sys.argv else ""
    sys.argv = [argv0, *forwarded]
    _GENERATION_ACTIVATED = True
    return forwarded


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Activate NPU support and run ``run_generate.py`` in-process; returns the exit code."""
    forwarded = activate_for_generation(argv)

    # 4. in-process delegation; remaining argv is forwarded verbatim (--max-micro-batch-size
    #    has already been stripped).
    script = repo_root() / RUN_GENERATE_SCRIPT
    if not script.is_file():
        raise FileNotFoundError(
            f"{RUN_GENERATE_SCRIPT} not found under the nanotron repo root {script.parent} "
            f"(expected {script}). Nothing was started."
        )

    sys.argv = [str(script), *forwarded]
    runpy.run_path(str(script), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
