"""P49 unit case — ``s3_checkpoints/s3_mover.py::S3Mover.distributed_wait_for_completion``.

Covered registry entry (``condition = NANOTRON_DEVICE==npu``)
----------------------------------------------------------
======================================  ==========  =============================================
Case                                    registry id  Assertion points
======================================  ==========  =============================================
``test_s3_mover_proxy``                 P49         applier installed; upstream symbol still comes from
                                                     ``nanotron.s3_checkpoints.s3_mover``; the proxy rewrites
                                                     the ``torch.device("cuda")`` value form to npu;
                                                     after the window exits, module.torch / engine are fully restored
``test_s3_mover_construct_npu``         P49         ``S3Mover`` constructs successfully in an NPU process (no raise),
                                                     dummy-mode state machine is usable; no boto3 dependency
``test_s3_registry_audit``              P49         entry registered / condition / applier / applied
======================================  ==========  =============================================

Runtime prerequisites
---------------------
* Requires an available NPU with the active backend set to NPU (``NANOTRON_DEVICE=npu``) — enforced by the
  ``require_npu`` fixture in ``conftest.py``.
* **Does not touch torch / torch_npu / nanotron at module import time**.
* This file **does not** perform real S3 interaction: ``S3Mover`` uploads via the external ``s5cmd`` binary;
  this file only uses ``dummy=True``.
"""

from __future__ import annotations

import pytest

PATCH_IDS = ("P49",)
APPLIER_MODULE = "nanotron.npu.patches.s3"


@pytest.mark.npu
def test_s3_mover_proxy(require_npu):
    """P49: ``distributed_wait_for_completion`` must be a W11 proxy wrapper."""
    import nanotron.s3_checkpoints.s3_mover as s3_mover
    import torch
    from nanotron.npu.patches import s3 as npu_s3
    from nanotron.npu.patches._torch_proxy import assert_restored, get_engine, torch_identity_baseline

    assert npu_s3.is_applied(), "P49 is not applied (bootstrap inactive?)"
    wrapper = s3_mover.S3Mover.distributed_wait_for_completion
    assert getattr(wrapper, "__nanotron_npu_patch__", None) == "P49"
    upstream = npu_s3.UPSTREAM_TARGETS["P49"]
    assert wrapper.__nanotron_npu_wrapped__ is upstream
    assert upstream.__module__ == "nanotron.s3_checkpoints.s3_mover"

    baseline = torch_identity_baseline()
    engine = get_engine()
    with engine.scope(s3_mover) as proxy:
        # Value forms at s3_mover.py:206 / :223.
        assert proxy.device("cuda") == torch.device("npu")
        assert s3_mover.torch is proxy
        # The same upstream expression resolves to npu inside the window.
        probe = proxy.tensor([1], device=torch.device("cuda"))
        assert probe.device.type == "npu", f"probe.device={probe.device}"
    evidence = assert_restored(s3_mover, baseline)
    assert evidence["module_torch_is_torch"] and evidence["engine_depth"] == 0


@pytest.mark.npu
def test_s3_mover_construct_npu(require_npu):
    """P49: the ``S3Mover`` construction path in an NPU process does not raise."""
    from nanotron.s3_checkpoints.s3_mover import S3Mover

    mover = S3Mover(
        local_path="/scratch/nanotron-npu-p49/",
        s3_path="s3://nanotron-npu-test/checkpoints",
        remove_after_upload=True,
        dummy=True,
    )
    assert mover.dummy is True
    assert mover.state == S3Mover.S3MoverState.IDLE
    assert mover.get_state_as_int() == 0
    assert mover.is_previous_save_finished() is True
    assert mover.local_path.endswith("/") and mover.s3_path.endswith("/")


@pytest.mark.npu
def test_s3_registry_audit(require_npu):
    """P49 is registered / condition / applier / applied."""
    from nanotron.npu import registry
    from nanotron.npu.patches import APPLIER_MODULES, applier_module_name

    for patch_id in PATCH_IDS:
        spec = registry.get(patch_id)
        assert spec is not None, f"{patch_id} is not registered"
        assert spec.condition == registry.CONDITION_NPU
        assert spec.kind == "WRAP-PROXY", f"{patch_id} kind={spec.kind}"
        assert spec.enabled is True
        assert applier_module_name(patch_id) == APPLIER_MODULE
        assert APPLIER_MODULES[patch_id] == APPLIER_MODULE
        assert registry.is_applied(patch_id), f"{patch_id} is not applied"

    assert registry.validate() == []
