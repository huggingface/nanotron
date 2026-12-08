from types import SimpleNamespace

import pytest
import torch
from nanotron import helpers
from nanotron.config import LRSchedulerArgs
from nanotron.helpers import lr_scheduler_builder


def _learning_rates(lr_scheduler_args, group_lrs, total_training_steps, num_steps):
    """Learning rate of each param group at each step, as the optimizer sees it."""
    base_optimizer = torch.optim.SGD(
        [{"params": [torch.nn.Parameter(torch.zeros(1))], "lr": lr} for lr in group_lrs], lr=group_lrs[0]
    )
    lr_scheduler = lr_scheduler_builder(
        SimpleNamespace(get_base_optimizer=lambda: base_optimizer), lr_scheduler_args, total_training_steps
    )
    learning_rates = []
    for _ in range(num_steps):
        learning_rates.append([group["lr"] for group in base_optimizer.param_groups])
        base_optimizer.step()
        lr_scheduler.step()
    return learning_rates


@pytest.fixture(autouse=True)
def _no_log_rank(monkeypatch):
    # lr_scheduler_builder logs with log_rank, which needs a process group
    monkeypatch.setattr(helpers, "log_rank", lambda *args, **kwargs: None)


def test_constant_schedule_keeps_each_group_learning_rate():
    lr_scheduler_args = LRSchedulerArgs(
        learning_rate=3e-4, lr_warmup_steps=0, lr_warmup_style="linear", lr_decay_steps=0, lr_decay_style="linear"
    )
    # Two groups with their own learning rate, as with µTransfer
    learning_rates = _learning_rates(lr_scheduler_args, [3e-4, 1e-3], total_training_steps=10, num_steps=5)

    for step_learning_rates in learning_rates:
        assert step_learning_rates == pytest.approx([3e-4, 1e-3])


def test_warmup_then_linear_decay():
    lr_scheduler_args = LRSchedulerArgs(
        learning_rate=3e-4,
        lr_warmup_steps=2,
        lr_warmup_style="linear",
        lr_decay_steps=4,
        lr_decay_style="linear",
        min_decay_lr=0.0,
    )
    learning_rates = _learning_rates(lr_scheduler_args, [3e-4], total_training_steps=8, num_steps=8)

    assert [lr for (lr,) in learning_rates] == pytest.approx([0.0, 1.5e-4, 3e-4, 2.25e-4, 1.5e-4, 7.5e-5, 0.0, 0.0])
