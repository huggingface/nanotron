from types import SimpleNamespace

import pytest
import torch
from nanotron import helpers
from nanotron.config import LRSchedulerArgs
from nanotron.helpers import lr_scheduler_builder


@pytest.fixture(autouse=True)
def _no_log_rank(monkeypatch):
    # lr_scheduler_builder logs with log_rank, which needs a process group
    monkeypatch.setattr(helpers, "log_rank", lambda *args, **kwargs: None)


def _learning_rates(lr_scheduler_args, total_training_steps, num_steps):
    """Learning rate used by the optimizer at each step."""
    base_optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=lr_scheduler_args.learning_rate)
    lr_scheduler = lr_scheduler_builder(
        SimpleNamespace(get_base_optimizer=lambda: base_optimizer), lr_scheduler_args, total_training_steps
    )
    learning_rates = []
    for _ in range(num_steps):
        learning_rates.append(base_optimizer.param_groups[0]["lr"])
        base_optimizer.step()
        lr_scheduler.step()
    return learning_rates


@pytest.mark.parametrize("lr_decay_style", ["linear", "cosine", "1-sqrt"])
def test_no_warmup_starts_decay_at_learning_rate(lr_decay_style):
    lr_scheduler_args = LRSchedulerArgs(
        learning_rate=3e-4,
        lr_warmup_steps=0,
        lr_warmup_style="linear",
        lr_decay_steps=4,
        lr_decay_style=lr_decay_style,
        min_decay_lr=0.0,
    )
    learning_rates = _learning_rates(lr_scheduler_args, total_training_steps=4, num_steps=4)

    # Without warmup, the first step runs at learning_rate and the decay starts from there
    assert learning_rates[0] == pytest.approx(3e-4)
    assert all(a > b for a, b in zip(learning_rates, learning_rates[1:]))


def test_no_warmup_with_later_decay_start_stays_at_learning_rate():
    lr_scheduler_args = LRSchedulerArgs(
        learning_rate=3e-4,
        lr_warmup_steps=0,
        lr_warmup_style="linear",
        lr_decay_steps=2,
        lr_decay_starting_step=3,
        lr_decay_style="linear",
        min_decay_lr=0.0,
    )
    learning_rates = _learning_rates(lr_scheduler_args, total_training_steps=6, num_steps=6)

    assert learning_rates == pytest.approx([3e-4, 3e-4, 3e-4, 3e-4, 1.5e-4, 0.0])
