from types import SimpleNamespace

import pytest
import torch

from nanotron.config.config import Config, LRSchedulerArgs, OptimizerArgs, SGDOptimizerArgs, TokensArgs
from nanotron.helpers import lr_scheduler_builder


@pytest.mark.parametrize("style", ["linear", "cosine", "1-sqrt"])
@pytest.mark.parametrize(
    "start,duration,expected",
    [(None, None, 90), (10, None, 90), (60, None, 40), (60, 20, 20), (100, None, 90), (110, None, 90)],
)
def test_config_decay_duration(style, start, duration, expected, monkeypatch):
    monkeypatch.setattr("nanotron.helpers.log_rank", lambda *args, **kwargs: None)
    args = LRSchedulerArgs(
        learning_rate=0.01,
        lr_warmup_steps=10,
        lr_warmup_style="linear",
        lr_decay_style=style,
        lr_decay_starting_step=start,
        lr_decay_steps=duration,
        min_decay_lr=0.001,
    )
    config = Config(
        general=None,
        parallelism=SimpleNamespace(tp=1),
        model=SimpleNamespace(model_config=SimpleNamespace(num_attention_heads=2, num_key_value_heads=1)),
        tokens=TokensArgs(sequence_length=8, train_steps=100, micro_batch_size=1, batch_accumulation_per_replica=1),
        optimizer=OptimizerArgs(SGDOptimizerArgs(), 0, 0.0, None, False, args),
    )
    base = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=args.learning_rate)
    scheduler = lr_scheduler_builder(SimpleNamespace(get_base_optimizer=lambda: base), args, config.tokens.train_steps)
    rates = [scheduler.get_last_lr()[0]]
    for _ in range(config.tokens.train_steps):
        base.step()
        scheduler.step()
        rates.append(scheduler.get_last_lr()[0])
    begin = args.lr_warmup_steps if start is None else start
    assert args.lr_decay_steps == expected
    if begin >= config.tokens.train_steps:
        assert rates[-1] == pytest.approx(args.learning_rate)
        return
    assert rates[begin] == pytest.approx(args.learning_rate)
    assert rates[begin + expected - 1] > args.min_decay_lr
    assert rates[begin + expected] == pytest.approx(args.min_decay_lr)
