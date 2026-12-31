"""step 7b6 -- "no opt-in means pure no-op" + audit-health cases.

Covers the real-data-path compensations (**P60** / **P61**).

Why a separate file
-------------------
The P60 / P61 behavior cases in ``tests_npu/test_p1_data.py`` / ``tests_npu/test_p1_trainer.py``
need an **activated** NPU process (`require_npu` / `npu_pg`). This file answers a different question
only: **without an explicit opt-in, do these two compensations change even a single byte?**

* In an **independent subprocess** with ``NANOTRON_DEVICE=cuda``: ``bootstrap.install()`` is a pure
  no-op, ``apply_p60()`` / ``apply_p61()`` are refused with ``PatchError``, the target modules
  (``nanotron.data.dataloader`` / ``nanotron.trainer``) are **not imported at all** (the guard takes
  effect before any import), ``registry.applied_ids() == ()``, ``registry.validate() == []``,
  ``bootstrap.selfcheck().ok``.
* In the same process (`-m cpu`, not activated) the registry / selfcheck health is double-checked.

These two compensate for **device-independent upstream defects** (two shared files; also present on
`origin/main`), so a CUDA process **keeping the upstream bug** (``TypeError`` / ``AttributeError``)
is a **deliberate** divergence, explicitly registered in the R1 row of section 6 in
``docs/ascend_npu_training.md``.

Prerequisites
-------------
* Every case carries the **registered `cpu` marker** (C21': no new markers).
* The probe runs in an **independent subprocess + explicit env** (v4.1 V4-04 / C10'), so it does not
  share activation state with this pytest process.
* **No torch / torch_npu / nanotron imports at module import time** (zero side effects at collection).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SENTINEL = "NANOTRON_NPU_REAL_DATA_PROBE "

#: The two ids audited by this file (independent of the registry `test` pointers -- those point at behavior cases).
PATCH_IDS = ("P60", "P61")

_PROBE = r"""
import json, sys

from nanotron.npu import bootstrap, registry
from nanotron.npu.patches import PatchError
from nanotron.npu.patches import data as npu_data
from nanotron.npu.patches import trainer as npu_trainer

report = bootstrap.install()

refusals = {}
for applier in (npu_data.apply_p60, npu_trainer.apply_p61):
    try:
        applier()
        refusals[applier.__name__] = "APPLIED"
    except PatchError as exc:
        refusals[applier.__name__] = type(exc).__name__
    except BaseException as exc:  # noqa: BLE001 - any other verdict must surface
        refusals[applier.__name__] = f"{type(exc).__name__}: {exc}"

check = bootstrap.selfcheck()

payload = {
    "is_installed": bootstrap.is_installed(),
    "report_installed": report.installed,
    "report_mode": report.mode,
    "applied_ids": list(registry.applied_ids()),
    "skipped_ids": list(registry.skipped_ids()),
    "refusals": refusals,
    "data_module_imported": "nanotron.data.dataloader" in sys.modules,
    "trainer_module_imported": "nanotron.trainer" in sys.modules,
    "torch_in_sys_modules": "torch" in sys.modules,
    "validate": registry.validate(),
    "selfcheck_ok": check.ok,
    "selfcheck_errors": list(check.errors),
    "registered": {
        patch_id: {
            "kind": registry.get(patch_id).kind,
            "enabled": registry.get(patch_id).enabled,
            "condition": registry.get(patch_id).condition,
            "fingerprint": registry.get(patch_id).upstream_fingerprint,
        }
        for patch_id in ("P60", "P61")
    },
}
print("NANOTRON_NPU_REAL_DATA_PROBE " + json.dumps(payload))
"""


def _run_probe(code: str, *, device: Optional[str], timeout: int = 300) -> Tuple[int, str, str, Dict[str, Any]]:
    """Run a ``python -c`` probe in a throwaway process; return (rc, stdout, stderr, payload)."""
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if device is None:
        env.pop("NANOTRON_DEVICE", None)
    else:
        env["NANOTRON_DEVICE"] = device

    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    payload: Dict[str, Any] = {}
    for line in proc.stdout.splitlines():
        if line.startswith(SENTINEL):
            payload = json.loads(line[len(SENTINEL) :])
    return proc.returncode, proc.stdout, proc.stderr, payload


@pytest.mark.cpu
def test_p60_p61_are_noops_without_opt_in():
    """``NANOTRON_DEVICE=cuda``: neither compensation lands, and the target modules are not even imported."""
    returncode, stdout, stderr, payload = _run_probe(_PROBE, device="cuda")
    assert returncode == 0, f"probe subprocess exit code {returncode}\nstdout:\n{stdout}\nstderr:\n{stderr}"
    assert payload, f"probe did not return the {SENTINEL!r} evidence line\nstdout:\n{stdout}\nstderr:\n{stderr}"

    assert payload["is_installed"] is False, f"a CUDA process must not install the NPU bootstrap ({payload})"
    assert payload["report_installed"] is False
    assert payload["report_mode"] == "explicit-other"
    assert payload["applied_ids"] == [], f"a CUDA process must not apply any entry: {payload['applied_ids']}"
    assert payload["skipped_ids"] == []

    assert payload["refusals"] == {
        "apply_p60": "PatchError",
        "apply_p61": "PatchError",
    }, f"both appliers must be refused with PatchError, measured {payload['refusals']}"
    # The guard must take effect **before** any target module import (otherwise a side effect occurred).
    assert payload["data_module_imported"] is False, "must not import nanotron.data.dataloader without opt-in"
    assert payload["trainer_module_imported"] is False, "must not import nanotron.trainer without opt-in"
    assert payload["torch_in_sys_modules"] is False, "must not pull in torch without opt-in"

    assert payload["validate"] == [], f"registry.validate() reported problems: {payload['validate']}"
    assert payload["selfcheck_ok"] is True, f"bootstrap.selfcheck() failed: {payload['selfcheck_errors']}"

    registered = payload["registered"]
    assert registered["P60"]["kind"] == "WRAP-COERCE"
    assert registered["P61"]["kind"] == "WRAP"
    for patch_id in PATCH_IDS:
        assert registered[patch_id]["enabled"] is True
        assert registered[patch_id]["condition"] == "NANOTRON_DEVICE==npu"
        # Both are zero-copy wrappers -> not REPL -> must not carry (and do not need) a fingerprint.
        assert registered[patch_id]["fingerprint"] is None


@pytest.mark.cpu
def test_registry_and_selfcheck_healthy_without_activation():
    """In an unactivated process the registry / selfcheck are still healthy, and both ids
    are registered but **not applied**.
    """
    from nanotron.npu import bootstrap, registry

    assert registry.validate() == [], f"registry.validate() reported problems: {registry.validate()}"

    check = bootstrap.selfcheck()
    assert check.ok, f"bootstrap.selfcheck() failed: {check.errors}"
    assert check.installed is False, "this case is only meaningful in an unactivated process"

    for patch_id in PATCH_IDS:
        spec = registry.get(patch_id)
        assert spec is not None, f"{patch_id} is not registered"
        assert spec.enabled is True
        assert spec.condition == registry.CONDITION_NPU
        assert (
            registry.is_applied(patch_id) is False
        ), f"{patch_id} must not be marked applied in an unactivated process"

    from nanotron.npu.patches import APPLIER_MODULES

    assert APPLIER_MODULES["P60"] == "nanotron.npu.patches.data"
    assert APPLIER_MODULES["P61"] == "nanotron.npu.patches.trainer"
