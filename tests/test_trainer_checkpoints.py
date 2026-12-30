from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from nanotron import trainer as trainer_module
from nanotron.config.config import CheckpointsArgs
from nanotron.trainer import DistributedTrainer


@pytest.mark.parametrize(
    "steps, initial, final, resume_step, expected",
    [
        (4, False, True, None, [2, 4, "barrier"]),
        (3, True, True, None, [0, 2, "barrier", 3]),
        (3, False, False, None, [2, "barrier"]),
        (4, False, False, None, [2, 4, "barrier"]),
        (1, False, True, None, ["barrier", 1]),
        (1, True, True, None, [0, "barrier", 1]),
        (0, False, True, None, ["barrier", 0]),
        (0, True, True, None, [0, "barrier"]),
        (4, True, True, 2, [4, "barrier"]),
        (3, False, True, 2, ["barrier", 3]),
    ],
)
def test_checkpoint_steps(tmp_path, monkeypatch, steps, initial, final, resume_step, expected):
    events = []
    monkeypatch.setattr(trainer_module.dist, "barrier", lambda: events.append("barrier"))
    monkeypatch.setattr(trainer_module, "nanotron_timer", Mock())

    checkpoints = CheckpointsArgs(
        checkpoints_path=tmp_path, checkpoint_interval=2, save_initial_state=initial, save_final_state=final
    )
    last_step = resume_step or 0
    trainer = SimpleNamespace(
        config=SimpleNamespace(
            checkpoints=checkpoints,
            profiler=None,
            parallelism=SimpleNamespace(pp_engine=SimpleNamespace()),
            tokens=SimpleNamespace(train_steps=steps),
            logging=SimpleNamespace(iteration_step_info_interval=1),
        ),
        init_checkpoint_path=tmp_path / str(resume_step) if resume_step is not None else None,
        iteration_step=last_step,
        metadata=SimpleNamespace(
            last_train_step=last_step,
            consumed_train_samples=last_step,
            consumed_tokens_total=last_step * 8,
            current_stage=SimpleNamespace(consumed_train_samples=last_step, sequence_length=8),
        ),
        n_micro_batches_per_batch=1,
        global_batch_size=1,
        sequence_length=8,
        current_base_dl=None,
        current_dataloader=None,
        model=SimpleNamespace(named_modules=lambda: []),
        pre_training=Mock(),
        _update_dataloader_based_on_training_stages=Mock(),
        training_step=Mock(return_value=(None, None, None, None)),
        train_step_logs=Mock(),
        save_checkpoint=lambda: events.append(trainer.iteration_step),
        post_training=lambda: events.append("post_training"),
    )

    DistributedTrainer.train(trainer, {})
    assert events == expected + ["post_training"]
