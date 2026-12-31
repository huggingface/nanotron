"""Unified NPU opt-in predicate (torch-free).

Every behaviour change gated on ``NANOTRON_DEVICE=npu`` must use the same
normalised comparison.  Centralising it here keeps the shared upstream files
(``helpers.py`` / ``serialize/optimizer.py`` / ``data/dataloader.py``) free of
inline ``os.environ`` checks and guarantees identical normalisation semantics
(strip + lower-case, unset/empty -> not opted in).

Only ``os`` is imported: importing this module never pulls ``torch`` /
``torch_npu`` and has no side effect (D1 ①).
"""

from __future__ import annotations

import os

__all__ = ["BACKEND_ENV_VAR", "NPU", "normalized_backend", "is_npu_opt_in"]

BACKEND_ENV_VAR = "NANOTRON_DEVICE"
NPU = "npu"


def normalized_backend() -> str:
    """Return the normalised ``NANOTRON_DEVICE`` value (``""`` when unset)."""
    raw = os.environ.get(BACKEND_ENV_VAR)
    return raw.strip().lower() if raw is not None else ""


def is_npu_opt_in() -> bool:
    """True iff the process explicitly opted in to NPU (``NANOTRON_DEVICE=npu``)."""
    return normalized_backend() == NPU
