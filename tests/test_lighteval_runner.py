from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from nanotron.config import LightEvalConfig
from nanotron.eval import LightEvalRunner


def _make_runner(step, eval_interval):
    config = SimpleNamespace(
        lighteval=LightEvalConfig(eval_interval=eval_interval),
        general=SimpleNamespace(step=step, run="run"),
    )
    return LightEvalRunner(config=config)


@pytest.mark.parametrize("eval_interval", [None, 10])
def test_eval_local_checkpoint(eval_interval):
    # Without S3 upload, `DistributedTrainer.post_save_checkpoint` passes the local checkpoint folder
    runner = _make_runner(step=10, eval_interval=eval_interval)
    with patch("nanotron.eval.one_job_runner.run_slurm_one_job", return_value=("1", "log")) as run_job:
        assert runner.eval_single_checkpoint(Path("checkpoints") / "10") == ("1", "log")

    assert run_job.call_args.kwargs["model_checkpoint_path"] == "checkpoints/10/"
    assert run_job.call_args.kwargs["current_step"] == 10


def test_eval_local_checkpoint_skipped_between_intervals():
    runner = _make_runner(step=10, eval_interval=20)
    with patch("nanotron.eval.one_job_runner.run_slurm_one_job") as run_job:
        runner.eval_single_checkpoint(Path("checkpoints") / "10")

    run_job.assert_not_called()


def test_eval_uploaded_checkpoint():
    runner = _make_runner(step=10, eval_interval=10)
    uploaded_files = [
        {"source": "checkpoints/10/model", "destination": "s3://bucket/run/10/model"},
        {"source": "checkpoints/10/config.yaml", "destination": "s3://bucket/run/10/config.yaml"},
    ]
    with patch("nanotron.eval.one_job_runner.run_slurm_one_job", return_value=("1", "log")) as run_job:
        assert runner.eval_single_checkpoint(uploaded_files) == ("1", "log")

    assert run_job.call_args.kwargs["model_checkpoint_path"] == "s3://bucket/run/10/"
