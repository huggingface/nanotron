"""P68 -- ``nanotron.generation.decode.decode_text`` ``max_micro_batch_size`` override (WRAP).

Why this module exists
----------------------
``run_generate.py:186`` calls the text branch with a **hardcoded** micro-batch size::

    outputs = decode_text(
        input_iter=(GenerationInput(text=text) for text in dummy_inputs),
        ...
        max_micro_batch_size=2,          # <- run_generate.py:186, no CLI flag can change it
        ...
    )

and ``get_args()`` (``run_generate.py:60-68``) declares no flag that could change it.  The
``decode_tokenized`` branch (``run_generate.py:226``, which does use ``max_micro_batch_size=1``)
is only reached when ``AutoTokenizer is None`` (``run_generate.py:157``), so on a normal host the
official generation entry can **never** run at ``batch=1`` and always hits the ``batch > 1`` axis
bug in ``decode.py:314`` (output rows come back out of order).

Upstream files are **forbidden** to change (zero upstream diff is a hard constraint), so the
compensation lives entirely on the NPU side:

1. :mod:`nanotron.npu.generate_entry` parses the NPU-only flag ``--max-micro-batch-size <int>``,
   **strips it from argv** (``run_generate.py`` must never see it -- its ``argparse`` would
   ``SystemExit(2)``) and publishes the validated value through
   :data:`OVERRIDE_ENV_VAR` (``NANOTRON_NPU_GEN_MAX_MICRO_BATCH_SIZE``);
2. this module installs a **thin wrapper** around ``nanotron.generation.decode.decode_text``
   that -- and only when that environment variable is present and legal -- overrides the
   ``max_micro_batch_size`` keyword argument of the call.

What is *not* changed
---------------------
* **Zero behaviour change when the variable is unset** -- the wrapper binds the signature,
  finds nothing to override and forwards ``*args`` / ``**kwargs`` **verbatim**; the upstream
  hardcoded ``2`` stays in effect, i.e. the default run is byte-for-byte what it was before
  this entry existed;
* **no other kwarg is touched** -- only ``max_micro_batch_size`` is rewritten, every other
  bound argument is re-dispatched unchanged (position / keyword split included);
* ``decode_tokenized`` is **not** patched, and no upstream file is read for anything but its
  import (the upstream body is **never copied**, so there is no drift surface and
  :mod:`nanotron.npu.registry` needs no ``upstream_fingerprint`` for this WRAP entry);
* the return value is passed straight through -- ``decode_text`` is a **generator function**
  (``@torch.inference_mode()`` decorated), so the wrapper is a plain function that returns
  whatever ``orig(...)`` returns.  Laziness is preserved: nothing is consumed eagerly, and
  the ``inference_mode`` context still wraps every ``next()`` exactly as upstream.

Timing (generation-only application)
------------------------------------
``bootstrap._apply_patches()`` hands ``P68`` to ``patches.apply_all(...)`` **only** when
``NANOTRON_NPU_GEN_MAX_MICRO_BATCH_SIZE`` is set (the generation entry sets it from
``--max-micro-batch-size`` before ``bootstrap.install()``).  Without that variable P68 is
marked skipped and the training path no longer eager-imports ``nanotron.generation.decode``.
When the variable is set, :func:`apply` eagerly imports
``nanotron.generation.decode`` and ``setattr``s the wrapper onto that module object before
``runpy.run_path("run_generate.py")`` runs; ``run_generate.py:24-29`` then executes
``from nanotron.generation.decode import decode_text`` and picks up the wrapper.  (D1 hard
limit ① forbids import hooks, which is exactly why the applier must import the target
eagerly -- see :mod:`nanotron.npu.patches`.)

Illegal environment values never degrade silently
-------------------------------------------------
An **unset** variable means "no override".  A variable that is **set but illegal** (``0``, a
negative number, a non-integer) raises :class:`~nanotron.npu.patches.PatchError` instead of
quietly falling back to the upstream value: the entry point already validates the flag before
exporting it, so an illegal value can only come from a hand-written ``export``, and silently
ignoring it would make "I asked for batch=1" indistinguishable from "the override was dropped".
A number that is legal but ``< 1`` is refused for the same reason (``decode.chunks`` asserts
``chunk_size >= 1``).

Activation guard
----------------
:func:`apply` and the installed wrapper both call
:func:`nanotron.npu.patches.require_npu_opt_in` **before** anything else (in particular before
``nanotron.generation.decode`` / ``torch`` are imported), so a CUDA/CPU process is refused with
:class:`~nanotron.npu.patches.PatchError` and nothing is patched.  This module is **torch-free
at import time** (D1 ①, C2' / C4').
"""

from __future__ import annotations

import functools
import importlib
import inspect
import logging as _stdlib_logging
import os
import re
import sys
from typing import Any, Callable, Dict, Optional

from nanotron.npu import coverage as _coverage
from nanotron.npu.patches import PatchError, require_npu_opt_in

__all__ = [
    "PATCH_ID",
    "TARGET_MODULE",
    "TARGET_SYMBOL",
    "OVERRIDE_ENV_VAR",
    "OVERRIDE_PARAM",
    "UPSTREAM_TARGETS",
    "read_override",
    "apply",
    "is_applied",
]


PATCH_ID = "P68"

#: The module whose attribute is replaced (``run_generate.py:24-29`` imports from it).
TARGET_MODULE = "nanotron.generation.decode"

#: The single symbol that is wrapped.
TARGET_SYMBOL = "decode_text"

#: Run-time channel written by :func:`nanotron.npu.generate_entry.export_max_micro_batch_size`.
#: Kept as a plain literal (not imported from ``generate_entry``) so this applier never pulls
#: the entry module -- and therefore never ``runpy`` -- into a training process.
OVERRIDE_ENV_VAR = "NANOTRON_NPU_GEN_MAX_MICRO_BATCH_SIZE"

#: The single keyword argument this entry is allowed to override.
OVERRIDE_PARAM = "max_micro_batch_size"

#: Marker attribute stamped on the installed wrapper.
_PATCH_MARK = "__nanotron_npu_patch__"

#: ``patch id -> the upstream object that was wrapped`` (audit + test evidence).
UPSTREAM_TARGETS: "Dict[str, Any]" = {}

#: Strict ASCII decimal integer token -- ``int()`` alone would accept ``"2_0"``, surrounding
#: whitespace and Unicode digits, silently "repairing" a typo into a plausible batch size.
_INT_TOKEN = re.compile(r"[+-]?[0-9]+")

_LOGGER = _stdlib_logging.getLogger("nanotron.npu.patches.generation")


def read_override() -> Optional[int]:
    """The requested ``max_micro_batch_size`` override, or ``None`` when not requested.

    Returns:
        ``None`` when :data:`OVERRIDE_ENV_VAR` is **unset** (or set to an empty / whitespace
        only string) -- the caller must then forward the upstream call untouched.

    Raises:
        PatchError: the variable is set but holds something that is not an integer ``>= 1``.
            Never a silent fallback (see the module docstring).
    """
    raw = os.environ.get(OVERRIDE_ENV_VAR)
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    if not _INT_TOKEN.fullmatch(text):
        raise PatchError(
            f"{PATCH_ID}: {OVERRIDE_ENV_VAR}={raw!r} is not an integer. "
            f"Fix: export {OVERRIDE_ENV_VAR}=1 (or drop it to keep the upstream value)."
        )
    value = int(text)
    if value < 1:
        raise PatchError(
            f"{PATCH_ID}: {OVERRIDE_ENV_VAR}={raw!r} must be >= 1 (decode.chunks asserts "
            f"chunk_size >= 1). Fix: export {OVERRIDE_ENV_VAR}=1."
        )
    return value


def _make_decode_text_wrapper(orig: Callable[..., Any]) -> Callable[..., Any]:
    """Build the ``WRAP`` around upstream ``decode_text`` (binds + applies the defaults).

    ``inspect.signature`` follows ``__wrapped__``, so the ``@torch.inference_mode()`` decorator
    on ``decode_text`` is transparent and ``max_micro_batch_size`` is visible / bindable.
    """
    signature = inspect.signature(orig)

    @functools.wraps(orig)
    def npu_decode_text(*args: Any, **kwargs: Any) -> Any:
        require_npu_opt_in(PATCH_ID)
        _coverage.record_hit(PATCH_ID)  # L3 observability (additive)
        override = read_override()
        if override is None:
            # Nothing requested -> forward **verbatim** (no bind, no apply_defaults): the
            # upstream hardcoded max_micro_batch_size=2 stays in effect.
            return orig(*args, **kwargs)
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        if OVERRIDE_PARAM not in bound.arguments:
            raise PatchError(
                f"{PATCH_ID}: {TARGET_MODULE}.{TARGET_SYMBOL} no longer declares "
                f"{OVERRIDE_PARAM!r} (signature: {signature}); refusing to guess a replacement "
                "-- nothing was overridden."
            )
        bound.arguments[OVERRIDE_PARAM] = override
        _LOGGER.info(
            "nanotron.npu: %s overriding %s.%s(%s=...) -> %d (%s)",
            PATCH_ID,
            TARGET_MODULE,
            TARGET_SYMBOL,
            OVERRIDE_PARAM,
            override,
            OVERRIDE_ENV_VAR,
        )
        return orig(*bound.args, **bound.kwargs)

    setattr(npu_decode_text, _PATCH_MARK, PATCH_ID)
    npu_decode_text.__nanotron_npu_wrapped__ = orig  # type: ignore[attr-defined]
    return npu_decode_text


def apply() -> None:
    """Install the wrapper on ``nanotron.generation.decode.decode_text`` (idempotent)."""
    require_npu_opt_in(PATCH_ID)
    try:
        module = importlib.import_module(TARGET_MODULE)
    except ImportError as exc:  # pragma: no cover - defensive
        raise PatchError(f"{PATCH_ID}: target module {TARGET_MODULE} is not importable: {exc}") from exc

    current = getattr(module, TARGET_SYMBOL, None)
    if current is None:
        raise PatchError(f"{PATCH_ID}: {TARGET_MODULE} does not provide {TARGET_SYMBOL}()")
    if getattr(current, _PATCH_MARK, None) == PATCH_ID:
        return  # already applied

    # Fail fast at install time (not at the first generation call) when upstream renamed or
    # dropped the parameter this entry exists to override.
    try:
        parameters = inspect.signature(current).parameters
    except (TypeError, ValueError) as exc:  # pragma: no cover - defensive
        raise PatchError(f"{PATCH_ID}: cannot introspect {TARGET_MODULE}.{TARGET_SYMBOL}: {exc}") from exc
    if OVERRIDE_PARAM not in parameters:
        raise PatchError(
            f"{PATCH_ID}: {TARGET_MODULE}.{TARGET_SYMBOL} does not declare {OVERRIDE_PARAM!r} "
            f"(signature: {inspect.signature(current)}); refusing to install a wrapper that "
            "could never do anything."
        )

    UPSTREAM_TARGETS[PATCH_ID] = current
    wrapper = _make_decode_text_wrapper(current)
    setattr(module, TARGET_SYMBOL, wrapper)
    _LOGGER.info("nanotron.npu: %s installed on %s.%s", PATCH_ID, TARGET_MODULE, TARGET_SYMBOL)


def is_applied(patch_id: str = PATCH_ID) -> bool:
    """True when the NPU wrapper is the live ``nanotron.generation.decode.decode_text``.

    Deliberately reads ``sys.modules`` instead of importing the target: an audit process must
    not be the reason ``torch`` / the generation module get pulled in, and :func:`apply` always
    imports the module eagerly, so presence in ``sys.modules`` is a sound signal.  Safe on any
    process -- a module that was never imported simply means "not applied".
    """
    if patch_id != PATCH_ID:
        return False
    module = sys.modules.get(TARGET_MODULE)
    if module is None:
        return False
    current: Optional[Any] = getattr(module, TARGET_SYMBOL, None)
    return getattr(current, _PATCH_MARK, None) == PATCH_ID
