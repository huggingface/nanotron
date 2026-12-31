"""P06 -- NPU distributed backend: ``hccl`` instead of ``nccl`` (W13).

Target
------
``src/nanotron/distributed.py::initialize_torch_distributed`` -- **REPL** (the whole
function body is re-implemented for NPU, plan §1.4 row P06).

Why a patch and not a shared-file edit
--------------------------------------
``nanotron/parallel/context.py`` reaches the function through **module attribute
lookup** (``import nanotron.distributed as dist`` ... ``dist.initialize_torch_distributed()``),
so replacing the attribute on the already-imported module is enough; the shared file
stays byte-identical to base (plan §1.2 A2 "this plan defaults to P06").

What changes / what does not
----------------------------
===============================  ==========================================
base (CUDA)                      NPU (this patch)
===============================  ==========================================
``torch.cuda.is_available()``    ``torch.npu.is_available()``
``torch.cuda.set_device(...)``   ``torch.npu.set_device(...)``
``backend = "nccl"``             ``backend = "hccl"``
``NotImplementedError`` when no  ``NotImplementedError`` when no NPU
CUDA                             (same shape of failure)
===============================  ==========================================

Everything else is copied verbatim from base: ``RANK`` / ``WORLD_SIZE`` / ``LOCAL_RANK``
parsing, ``MASTER_PORT`` -> ``find_free_port()`` fallback, ``env://localhost:{port}``
init method, ``timeout=dist.default_pg_timeout`` and the ``return True``.

The patch is applied only when ``NANOTRON_DEVICE == "npu"`` (:func:`require_npu_opt_in`),
so a CUDA/CPU process keeps the upstream function object untouched.
"""

from __future__ import annotations

import importlib
import os
from typing import Any, Optional

from nanotron.npu import coverage as _coverage
from nanotron.npu.patches import PatchError, require_npu_opt_in

__all__ = [
    "PATCH_ID",
    "TARGET_MODULE",
    "TARGET_SYMBOL",
    "BACKEND",
    "npu_initialize_torch_distributed",
    "apply",
    "is_applied",
]

PATCH_ID = "P06"
TARGET_MODULE = "nanotron.distributed"
TARGET_SYMBOL = "initialize_torch_distributed"
#: distributed backend used on NPU (base uses ``"nccl"``).
BACKEND = "hccl"


def npu_initialize_torch_distributed() -> bool:
    """NPU replacement of ``nanotron.distributed.initialize_torch_distributed``.

    Mirrors the upstream body one-to-one; the only differences are the device module
    (``torch.npu`` instead of ``torch.cuda``) and the backend (``hccl`` instead of
    ``nccl``).  Port / init_method / timeout handling is byte-identical to base.
    """
    # Imported inside the function on purpose: the applier runs while
    # ``nanotron/__init__.py`` is still executing, and ``nanotron.utils`` imports
    # ``nanotron.distributed`` at module level, so a module-level import here could
    # observe a half-initialised package.
    import torch
    from torch import distributed as dist

    from nanotron.npu.device import get_device_module
    from nanotron.utils import find_free_port

    _coverage.record_hit(PATCH_ID)  # L3 observability (additive)
    rank = int(os.getenv("RANK", "0"))
    world_size = int(os.getenv("WORLD_SIZE", "1"))
    local_rank = int(os.getenv("LOCAL_RANK", "0"))

    device_module = get_device_module()  # torch.npu on an opted-in NPU process
    if not device_module.is_available():
        # Same shape of failure as base ("CUDA was not found: ..."), NPU wording.
        raise NotImplementedError(f"NPU was not found: torch.npu.is_available(): {device_module.is_available()}")

    # Set the device id.
    # `torch.npu.device_count` should return the number of device on a single node.
    # We assume the nodes to be homogeneous (same number of npus per node)
    device_id = local_rank
    device_module.set_device(device_module.device(device_id))
    backend = BACKEND

    # Call the init process.

    port = os.getenv("MASTER_PORT")
    if port is None:
        port = find_free_port()
    else:
        port = int(port)

    init_method = f"env://localhost:{port}"
    dist.init_process_group(
        init_method=init_method, backend=backend, world_size=world_size, rank=rank, timeout=dist.default_pg_timeout
    )
    return True


def _target_module():
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError as exc:  # pragma: no cover - defensive
        raise PatchError(f"{PATCH_ID}: target module {TARGET_MODULE} is not importable: {exc}") from exc


def apply() -> None:
    """Replace ``nanotron.distributed.initialize_torch_distributed`` (idempotent)."""
    require_npu_opt_in(PATCH_ID)
    module = _target_module()
    current: Optional[Any] = getattr(module, TARGET_SYMBOL, None)
    if current is None:
        raise PatchError(f"{PATCH_ID}: {TARGET_MODULE} does not provide {TARGET_SYMBOL}()")
    if current is npu_initialize_torch_distributed:
        return  # already applied
    module.initialize_torch_distributed = npu_initialize_torch_distributed


def is_applied() -> bool:
    """True when the NPU replacement is the live attribute of the target module.

    Safe to call from any process: a target module that cannot be imported (e.g. a CUDA
    process without ``flash_attn``) simply means "not applied".
    """
    try:
        module = _target_module()
    except PatchError:
        return False
    return getattr(module, TARGET_SYMBOL, None) is npu_initialize_torch_distributed
