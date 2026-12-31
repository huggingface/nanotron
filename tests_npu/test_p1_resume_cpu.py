"""Pure-CPU regression tests for resume bitwise-equivalence fixes (NPU opt-in only).

Covers (with ``NANOTRON_DEVICE=npu``):
* ``load_lr_scheduler`` restores scheduler state without advancing ``last_epoch`` and syncs
  optimizer param-group ``lr`` to the loaded scheduler state.
* ``lr_scheduler_builder`` anchors lambdas on the configured ``initial_lr`` even when
  ``param_group["lr"]`` was overwritten by ``load_optimizer``.
* ``dummy_infinite_data_generator``'s ``consumed_train_samples`` offset preserves the RNG stream.
* ``run_train.py`` passes ``consumed_train_samples_stage`` to the dummy generator.

Also covers the non-NPU contrast (``NANOTRON_DEVICE`` unset / ``"cuda"``): upstream behaviour
is preserved -- ``lr_scheduler_builder`` anchors on ``param_group["lr"]``, ``load_optimizer``
does not inject ``initial_lr``, ``load_lr_scheduler`` calls ``lr_scheduler._initial_step()``,
and ``consumed_train_samples`` is ignored by the dummy generator.
"""

from __future__ import annotations

import ast
import importlib.util
import logging
import os
import socket
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

TOTAL_TRAINING_STEPS = 30
CHECKPOINT_STEP = 10


def _unavailable(*args, **kwargs):
    raise RuntimeError("import-only stub")


def _install_import_stubs(monkeypatch) -> None:
    """Install import-only flash_attn / grouped_gemm stubs when missing (CPU venv)."""
    if "flash_attn" not in sys.modules and importlib.util.find_spec("flash_attn") is None:

        def stub(name: str, **attrs: Any) -> types.ModuleType:
            module = types.ModuleType(name)
            for key, value in attrs.items():
                setattr(module, key, value)
            monkeypatch.setitem(sys.modules, name, module)
            return module

        stub("flash_attn", __version__="2.7.0", __path__=[])
        stub(
            "flash_attn.bert_padding",
            index_first_axis=_unavailable,
            unpad_input=_unavailable,
            pad_input=_unavailable,
        )
        stub(
            "flash_attn.flash_attn_interface",
            flash_attn_func=_unavailable,
            flash_attn_varlen_func=_unavailable,
            flash_attn_varlen_qkvpacked_func=_unavailable,
            flash_attn_varlen_kvpacked_func=_unavailable,
            flash_attn_with_kvcache=_unavailable,
            _flash_attn_varlen_forward=_unavailable,
            _flash_attn_varlen_backward=_unavailable,
        )
        stub("flash_attn.layers", __path__=[])
        stub("flash_attn.layers.rotary", RotaryEmbedding=object, apply_rotary_emb=_unavailable)
        stub("flash_attn.modules", __path__=[])
        stub("flash_attn.modules.mha", flash_attn_varlen_kvpacked_func=_unavailable)
        stub("flash_attn.ops", __path__=[])
        stub("flash_attn.ops.triton", __path__=[])
        stub("flash_attn.ops.triton.layer_norm", layer_norm_fn=_unavailable)

    if "grouped_gemm" not in sys.modules and importlib.util.find_spec("grouped_gemm") is None:
        grouped_gemm = types.ModuleType("grouped_gemm")
        grouped_gemm.__path__ = []
        grouped_gemm_ops = types.ModuleType("grouped_gemm.ops")
        grouped_gemm_ops.gmm = _unavailable
        grouped_gemm_ops.permute = _unavailable
        grouped_gemm_ops.unpermute = _unavailable
        grouped_gemm.ops = grouped_gemm_ops
        monkeypatch.setitem(sys.modules, "grouped_gemm", grouped_gemm)
        monkeypatch.setitem(sys.modules, "grouped_gemm.ops", grouped_gemm_ops)


@pytest.fixture
def cpu_env(monkeypatch):
    """Import torch / nanotron on CPU without activating the NPU bootstrap."""
    _install_import_stubs(monkeypatch)
    if "torch" not in sys.modules:
        monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    import torch

    return torch


@pytest.fixture
def gloo_process_group(cpu_env):
    """Single-rank gloo default group (``log_rank`` resolves the default group)."""
    import torch.distributed as torch_dist

    initialized_here = not torch_dist.is_initialized()
    if initialized_here:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = int(sock.getsockname()[1])
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", str(port))
        torch_dist.init_process_group(backend="gloo", rank=0, world_size=1)
    try:
        yield
    finally:
        if initialized_here and torch_dist.is_initialized():
            torch_dist.destroy_process_group()


class _FakeProcessGroup:
    def __init__(self, size: int = 1, rank: int = 0):
        self._size = size
        self._rank = rank

    def size(self) -> int:
        return self._size

    def rank(self) -> int:
        return self._rank


def _fake_parallel_context(
    *, dp_size: int = 1, pp_size: int = 1, pp_rank: int = 0, cp_size: int = 1
) -> SimpleNamespace:
    return SimpleNamespace(
        world_pg=_FakeProcessGroup(1, 0),
        dp_cp_pg=_FakeProcessGroup(1, 0),
        dp_pg=_FakeProcessGroup(dp_size, 0),
        pp_pg=_FakeProcessGroup(pp_size, pp_rank),
        tp_pg=_FakeProcessGroup(1, 0),
        ep_pg=_FakeProcessGroup(1, 0),
        cp_pg=_FakeProcessGroup(cp_size, 0),
        expert_parallel_size=1,
    )


def _patch_dist_get_rank(monkeypatch, dist_module) -> None:
    monkeypatch.setattr(dist_module, "get_rank", lambda group=None: getattr(group, "_rank", 0))


def _lr_args() -> SimpleNamespace:
    return SimpleNamespace(
        learning_rate=3e-4,
        lr_warmup_steps=2,
        lr_warmup_style="linear",
        lr_decay_steps=28,
        lr_decay_style="cosine",
        lr_decay_starting_step=None,
        min_decay_lr=1e-5,
    )


def _make_named_optimizer(torch, named_optimizer_cls, lrs: List[float]):
    params = [torch.nn.Parameter(torch.full((2, 2), 0.25 * (index + 1))) for index in range(len(lrs))]
    named_param_groups = [
        {"named_params": [(f"w{index}", param)], "lr": lr, "weight_decay": 0.0}
        for index, (param, lr) in enumerate(zip(params, lrs))
    ]

    def optimizer_builder(param_groups):
        return torch.optim.AdamW(
            param_groups,
            lr=lrs[0],
            weight_decay=0.0,
            eps=1e-8,
            betas=(0.9, 0.95),
            fused=False,
        )

    optimizer = named_optimizer_cls(named_params_or_groups=named_param_groups, optimizer_builder=optimizer_builder)
    return optimizer, params


def _set_deterministic_grads(torch, optimizer, iteration: int) -> None:
    for group in optimizer.get_base_optimizer().param_groups:
        for param in group["params"]:
            param.grad = torch.full_like(param, 0.01 * (iteration + 1))


def _param_group_lrs(optimizer) -> List[float]:
    return [group["lr"] for group in optimizer.get_base_optimizer().param_groups]


@pytest.mark.cpu
@pytest.mark.parametrize("strip_initial_lr", [False, True])
def test_load_lr_scheduler_restores_state_and_lr(cpu_env, gloo_process_group, tmp_path, monkeypatch, strip_initial_lr):
    torch = cpu_env
    monkeypatch.setenv("NANOTRON_DEVICE", "npu")
    import nanotron.helpers as helpers
    import nanotron.serialize.optimizer as serialize_optimizer
    from nanotron.optim.named_optimizer import NamedOptimizer

    _patch_dist_get_rank(monkeypatch, serialize_optimizer.dist)
    lrs = [3e-4, 1.5e-4]  # second group simulates custom µTransfer scaling
    lr_args = _lr_args()
    parallel_context = _fake_parallel_context()
    ckpt_dir = tmp_path / "ckpt"

    optimizer, params = _make_named_optimizer(torch, NamedOptimizer, lrs)
    lr_scheduler = helpers.lr_scheduler_builder(
        optimizer=optimizer, lr_scheduler_args=lr_args, total_training_steps=TOTAL_TRAINING_STEPS
    )
    lr_used = {}
    ckpt_params = None
    ckpt_snapshot = None
    for iteration in range(1, TOTAL_TRAINING_STEPS + 1):
        lr_used[iteration] = _param_group_lrs(optimizer)
        _set_deterministic_grads(torch, optimizer, iteration)
        optimizer.step()
        optimizer.zero_grad()
        lr_scheduler.step()
        if iteration == CHECKPOINT_STEP:
            serialize_optimizer.save_optimizer(optimizer, parallel_context, ckpt_dir)
            serialize_optimizer.save_lr_scheduler(
                lr_scheduler, is_zero=False, parallel_context=parallel_context, root_folder=ckpt_dir
            )
            ckpt_params = [param.detach().clone() for param in params]
            ckpt_snapshot = {
                "last_epoch": lr_scheduler.last_epoch,
                "_step_count": lr_scheduler._step_count,
                "_last_lr": list(lr_scheduler.get_last_lr()),
                "base_lrs": list(lr_scheduler.base_lrs),
            }

    base_state = optimizer.state_dict()
    if strip_initial_lr:
        optimizer_path = (
            ckpt_dir / "optimizer" / serialize_optimizer.optimizer_filename(parallel_context, is_zero=False)
        )
        saved_state = torch.load(optimizer_path, map_location="cpu")
        for param_group in saved_state["param_groups"]:
            param_group.pop("initial_lr", None)
        torch.save(saved_state, optimizer_path)

    resumed_optimizer, resumed_params = _make_named_optimizer(torch, NamedOptimizer, lrs)
    with torch.no_grad():
        for param, saved in zip(resumed_params, ckpt_params):
            param.copy_(saved)
    serialize_optimizer.load_optimizer(
        optimizer=resumed_optimizer,
        parallel_context=parallel_context,
        root_folder=ckpt_dir,
        map_location="cpu",
    )
    assert _param_group_lrs(resumed_optimizer) == ckpt_snapshot["_last_lr"]

    resumed_scheduler = helpers.lr_scheduler_builder(
        optimizer=resumed_optimizer, lr_scheduler_args=lr_args, total_training_steps=TOTAL_TRAINING_STEPS
    )
    serialize_optimizer.load_lr_scheduler(
        lr_scheduler=resumed_scheduler,
        is_zero=False,
        parallel_context=parallel_context,
        root_folder=ckpt_dir,
    )

    assert resumed_scheduler.last_epoch == ckpt_snapshot["last_epoch"] == CHECKPOINT_STEP
    assert resumed_scheduler._step_count == ckpt_snapshot["_step_count"] == CHECKPOINT_STEP + 1
    assert list(resumed_scheduler.get_last_lr()) == ckpt_snapshot["_last_lr"]
    assert _param_group_lrs(resumed_optimizer) == ckpt_snapshot["_last_lr"]
    assert list(resumed_scheduler.base_lrs) == ckpt_snapshot["base_lrs"] == lrs
    assert [fn.keywords["initial_lr"] for fn in resumed_scheduler.lr_lambdas] == lrs

    for iteration in range(CHECKPOINT_STEP + 1, TOTAL_TRAINING_STEPS + 1):
        assert _param_group_lrs(resumed_optimizer) == lr_used[iteration]
        _set_deterministic_grads(torch, resumed_optimizer, iteration)
        resumed_optimizer.step()
        resumed_optimizer.zero_grad()
        resumed_scheduler.step()

    for expected, actual in zip(params, resumed_params):
        assert torch.equal(expected, actual)
    assert resumed_scheduler.last_epoch == lr_scheduler.last_epoch
    assert resumed_scheduler._step_count == lr_scheduler._step_count
    assert list(resumed_scheduler.get_last_lr()) == list(lr_scheduler.get_last_lr())

    resumed_state = resumed_optimizer.state_dict()
    assert resumed_state["names"] == base_state["names"]
    for index, expected_state in base_state["state"].items():
        actual_state = resumed_state["state"][index]
        assert set(actual_state) == set(expected_state)
        for key, expected_value in expected_state.items():
            actual_value = actual_state[key]
            if torch.is_tensor(expected_value):
                assert torch.equal(expected_value, actual_value), f"state[{index}][{key}] differs"
            else:
                assert expected_value == actual_value


@pytest.mark.cpu
def test_lr_scheduler_builder_anchors_on_initial_lr(cpu_env, gloo_process_group, monkeypatch):
    monkeypatch.setenv("NANOTRON_DEVICE", "npu")
    import nanotron.helpers as helpers
    from nanotron.optim.named_optimizer import NamedOptimizer

    lrs = [3e-4, 1.5e-4]
    lr_args = _lr_args()

    reference_optimizer, _ = _make_named_optimizer(cpu_env, NamedOptimizer, lrs)
    reference_scheduler = helpers.lr_scheduler_builder(
        optimizer=reference_optimizer, lr_scheduler_args=lr_args, total_training_steps=TOTAL_TRAINING_STEPS
    )
    reference_trace = []
    for _ in range(TOTAL_TRAINING_STEPS):
        reference_trace.append(list(reference_scheduler.get_last_lr()))
        reference_optimizer.step()
        reference_scheduler.step()

    loaded_optimizer, _ = _make_named_optimizer(cpu_env, NamedOptimizer, lrs)
    for group, initial_lr in zip(loaded_optimizer.get_base_optimizer().param_groups, lrs):
        group["initial_lr"] = initial_lr
        group["lr"] = initial_lr * 0.37  # simulate checkpoint current lr restored by load_optimizer
    loaded_scheduler = helpers.lr_scheduler_builder(
        optimizer=loaded_optimizer, lr_scheduler_args=lr_args, total_training_steps=TOTAL_TRAINING_STEPS
    )
    loaded_trace = []
    for _ in range(TOTAL_TRAINING_STEPS):
        loaded_trace.append(list(loaded_scheduler.get_last_lr()))
        loaded_optimizer.step()
        loaded_scheduler.step()

    assert loaded_trace == reference_trace
    assert list(reference_scheduler.base_lrs) == lrs
    assert [fn.keywords["initial_lr"] for fn in loaded_scheduler.lr_lambdas] == lrs
    # The decay phase must depend on the configured lr, not the 0.37x current lr.
    assert loaded_trace[10] == reference_trace[10]
    assert loaded_trace[10] != [lr * 0.37 for lr in reference_trace[10]]


@pytest.mark.cpu
@pytest.mark.parametrize("device", [None, "cuda"])
def test_lr_scheduler_builder_non_npu_anchors_on_current_lr(cpu_env, gloo_process_group, monkeypatch, device):
    """Non-NPU processes keep upstream behavior: the lambda anchors the current
    ``param_group["lr"]`` (not ``initial_lr``).
    """
    if device is None:
        monkeypatch.delenv("NANOTRON_DEVICE", raising=False)
    else:
        monkeypatch.setenv("NANOTRON_DEVICE", device)

    import nanotron.helpers as helpers
    from nanotron.optim.named_optimizer import NamedOptimizer

    lrs = [3e-4, 1.5e-4]
    current_lrs = [lr * 0.37 for lr in lrs]
    lr_args = _lr_args()

    optimizer, _ = _make_named_optimizer(cpu_env, NamedOptimizer, lrs)
    for group, initial_lr, current_lr in zip(optimizer.get_base_optimizer().param_groups, lrs, current_lrs):
        group["initial_lr"] = initial_lr
        group["lr"] = current_lr

    scheduler = helpers.lr_scheduler_builder(
        optimizer=optimizer, lr_scheduler_args=lr_args, total_training_steps=TOTAL_TRAINING_STEPS
    )

    assert [fn.keywords["initial_lr"] for fn in scheduler.lr_lambdas] == current_lrs


@pytest.mark.cpu
def test_load_optimizer_and_lr_scheduler_non_npu_keep_upstream_behaviour(
    cpu_env, gloo_process_group, tmp_path, monkeypatch
):
    """Non-NPU process: ``load_optimizer`` does not inject ``initial_lr``, and
    ``load_lr_scheduler`` uses upstream ``_initial_step()``.
    """
    torch = cpu_env
    monkeypatch.delenv("NANOTRON_DEVICE", raising=False)
    import nanotron.helpers as helpers
    import nanotron.serialize.optimizer as serialize_optimizer
    from nanotron.optim.named_optimizer import NamedOptimizer

    _patch_dist_get_rank(monkeypatch, serialize_optimizer.dist)
    lrs = [3e-4, 1.5e-4]
    lr_args = _lr_args()
    parallel_context = _fake_parallel_context()
    ckpt_dir = tmp_path / "ckpt"

    optimizer, _ = _make_named_optimizer(torch, NamedOptimizer, lrs)
    lr_scheduler = helpers.lr_scheduler_builder(
        optimizer=optimizer, lr_scheduler_args=lr_args, total_training_steps=TOTAL_TRAINING_STEPS
    )
    for iteration in range(1, CHECKPOINT_STEP + 1):
        _set_deterministic_grads(torch, optimizer, iteration)
        optimizer.step()
        optimizer.zero_grad()
        lr_scheduler.step()
    serialize_optimizer.save_optimizer(optimizer, parallel_context, ckpt_dir)
    serialize_optimizer.save_lr_scheduler(
        lr_scheduler, is_zero=False, parallel_context=parallel_context, root_folder=ckpt_dir
    )

    # Simulate a checkpoint whose param_groups carry no ``initial_lr``.
    optimizer_path = ckpt_dir / "optimizer" / serialize_optimizer.optimizer_filename(parallel_context, is_zero=False)
    saved_state = torch.load(optimizer_path, map_location="cpu")
    for param_group in saved_state["param_groups"]:
        param_group.pop("initial_lr", None)
    torch.save(saved_state, optimizer_path)

    resumed_optimizer, _ = _make_named_optimizer(torch, NamedOptimizer, lrs)
    serialize_optimizer.load_optimizer(
        optimizer=resumed_optimizer,
        parallel_context=parallel_context,
        root_folder=ckpt_dir,
        map_location="cpu",
    )
    for group in resumed_optimizer.get_base_optimizer().param_groups:
        assert "initial_lr" not in group, "a non-NPU process must not have load_optimizer inject initial_lr"

    resumed_scheduler = helpers.lr_scheduler_builder(
        optimizer=resumed_optimizer, lr_scheduler_args=lr_args, total_training_steps=TOTAL_TRAINING_STEPS
    )
    initial_step_calls = []
    original_initial_step = resumed_scheduler._initial_step

    def _spy_initial_step():
        initial_step_calls.append("_initial_step")
        return original_initial_step()

    monkeypatch.setattr(resumed_scheduler, "_initial_step", _spy_initial_step)
    serialize_optimizer.load_lr_scheduler(
        lr_scheduler=resumed_scheduler,
        is_zero=False,
        parallel_context=parallel_context,
        root_folder=ckpt_dir,
    )

    assert initial_step_calls == [
        "_initial_step"
    ], "a non-NPU process must have load_lr_scheduler use upstream _initial_step()"
    assert resumed_scheduler.last_epoch == CHECKPOINT_STEP + 1
    assert resumed_scheduler._step_count == 1
    assert _param_group_lrs(resumed_optimizer) == list(resumed_scheduler.get_last_lr())


def _make_dummy_generator(
    dataloader_module,
    *,
    consumed_train_samples: int = 0,
    use_position_ids: bool = False,
    seed: int = 42,
    micro_batch_size: int = 2,
    sequence_length: int = 16,
    vocab_size: int = 100,
    output_pp_rank: int = 0,
    input_pp_rank: int = 0,
    dp_size: int = 1,
    pp_size: int = 1,
    pp_rank: int = 0,
    include_consumed_kwarg: bool = True,
):
    parallel_context = _fake_parallel_context(dp_size=dp_size, pp_size=pp_size, pp_rank=pp_rank)
    kwargs = {
        "micro_batch_size": micro_batch_size,
        "sequence_length": sequence_length,
        "input_pp_rank": input_pp_rank,
        "output_pp_rank": output_pp_rank,
        "vocab_size": vocab_size,
        "seed": seed,
        "parallel_context": parallel_context,
        "use_position_ids": use_position_ids,
        "cp_pg": parallel_context.cp_pg,
    }
    if include_consumed_kwarg:
        kwargs["consumed_train_samples"] = consumed_train_samples
    return dataloader_module.dummy_infinite_data_generator(**kwargs)()


class _CpuDeviceTorch:
    """Minimal torch proxy that maps the generator's hardcoded device='cuda' to CPU."""

    def __init__(self, torch_module):
        self._torch = torch_module

    def __getattr__(self, name):
        return getattr(self._torch, name)

    def Generator(self, *args, **kwargs):
        kwargs["device"] = "cpu"
        return self._torch.Generator(*args, **kwargs)

    def _call(self, name: str, *args, **kwargs):
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return getattr(self._torch, name)(*args, **kwargs)

    def randint(self, *args, **kwargs):
        return self._call("randint", *args, **kwargs)

    def ones(self, *args, **kwargs):
        return self._call("ones", *args, **kwargs)

    def full(self, *args, **kwargs):
        return self._call("full", *args, **kwargs)

    def arange(self, *args, **kwargs):
        return self._call("arange", *args, **kwargs)


@pytest.fixture
def cpu_dummy_env(cpu_env, monkeypatch):
    import nanotron.data.dataloader as dataloader_module

    _patch_dist_get_rank(monkeypatch, dataloader_module.dist)
    monkeypatch.setattr(dataloader_module, "torch", _CpuDeviceTorch(cpu_env), raising=True)
    return cpu_env, dataloader_module


def _assert_batches_equal(torch, actual: Dict[str, Any], expected: Dict[str, Any]) -> None:
    assert set(actual) == set(expected)
    for key in expected:
        left, right = actual[key], expected[key]
        if torch.is_tensor(right):
            assert torch.is_tensor(left), f"{key} is not a tensor"
            assert left.dtype == right.dtype, f"{key} dtype differs"
            assert left.shape == right.shape, f"{key} shape differs"
            assert torch.equal(left, right), f"{key} differs"
        else:
            assert left == right, f"{key} differs: {left!r} != {right!r}"


@pytest.mark.cpu
@pytest.mark.parametrize("use_position_ids", [False, True])
def test_dummy_generator_default_stream_unchanged(cpu_dummy_env, use_position_ids):
    torch, dataloader_module = cpu_dummy_env
    seed, micro_batch_size, sequence_length, vocab_size = 42, 2, 16, 100
    generator = _make_dummy_generator(
        dataloader_module,
        consumed_train_samples=0,
        use_position_ids=use_position_ids,
        seed=seed,
        micro_batch_size=micro_batch_size,
        sequence_length=sequence_length,
        vocab_size=vocab_size,
        include_consumed_kwarg=False,
    )
    explicit_zero = _make_dummy_generator(
        dataloader_module,
        consumed_train_samples=0,
        use_position_ids=use_position_ids,
        seed=seed,
        micro_batch_size=micro_batch_size,
        sequence_length=sequence_length,
        vocab_size=vocab_size,
    )
    reference = torch.Generator(device="cpu")
    reference.manual_seed(seed)

    for _ in range(5):
        batch = next(generator)
        _assert_batches_equal(torch, batch, next(explicit_zero))
        expected_input_ids = torch.randint(
            0, vocab_size, (micro_batch_size, sequence_length), dtype=torch.long, generator=reference
        )
        expected_label_ids = torch.randint(
            0, vocab_size, (micro_batch_size, sequence_length), dtype=torch.long, generator=reference
        )
        assert torch.equal(batch["input_ids"], expected_input_ids)
        assert torch.equal(batch["label_ids"], expected_label_ids)
        assert batch["label_mask"].dtype == torch.bool and bool(batch["label_mask"].all())
        if use_position_ids:
            assert batch["position_ids"].shape == (micro_batch_size, sequence_length)
            assert batch["position_ids"][0].tolist() == [0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5]
            assert batch["position_ids"][1].tolist() == list(range(sequence_length))
        else:
            assert batch["input_mask"].dtype == torch.bool and bool(batch["input_mask"].all())


@pytest.mark.cpu
@pytest.mark.parametrize("use_position_ids", [False, True])
@pytest.mark.parametrize("dp_size", [1, 2])
def test_dummy_generator_offset_matches_continuous_stream(cpu_dummy_env, monkeypatch, use_position_ids, dp_size):
    torch, dataloader_module = cpu_dummy_env
    monkeypatch.setenv("NANOTRON_DEVICE", "npu")
    seed, micro_batch_size, sequence_length, vocab_size = 7, 2, 16, 100
    skip_steps = 10
    common = {
        "use_position_ids": use_position_ids,
        "seed": seed,
        "micro_batch_size": micro_batch_size,
        "sequence_length": sequence_length,
        "vocab_size": vocab_size,
        "dp_size": dp_size,
    }
    baseline_generator = _make_dummy_generator(dataloader_module, consumed_train_samples=0, **common)
    baseline = [next(baseline_generator) for _ in range(skip_steps + 4)]

    resumed_generator = _make_dummy_generator(
        dataloader_module,
        consumed_train_samples=skip_steps * micro_batch_size * dp_size,
        **common,
    )
    for offset in range(4):
        _assert_batches_equal(torch, next(resumed_generator), baseline[skip_steps + offset])
    assert not torch.equal(baseline[0]["input_ids"], baseline[skip_steps]["input_ids"])


@pytest.mark.cpu
def test_dummy_generator_offset_with_partial_pp_rank(cpu_dummy_env, monkeypatch):
    torch, dataloader_module = cpu_dummy_env
    monkeypatch.setenv("NANOTRON_DEVICE", "npu")
    micro_batch_size, dp_size, skip_steps = 2, 1, 2
    common = {
        "seed": 11,
        "micro_batch_size": micro_batch_size,
        "sequence_length": 16,
        "vocab_size": 100,
        "input_pp_rank": 0,
        "output_pp_rank": 1,
        "pp_size": 2,
        "pp_rank": 1,
        "dp_size": dp_size,
    }
    baseline_generator = _make_dummy_generator(dataloader_module, consumed_train_samples=0, **common)
    baseline = [next(baseline_generator) for _ in range(skip_steps + 4)]
    resumed_generator = _make_dummy_generator(
        dataloader_module,
        consumed_train_samples=skip_steps * micro_batch_size * dp_size,
        **common,
    )
    for offset in range(4):
        batch = next(resumed_generator)
        _assert_batches_equal(torch, batch, baseline[skip_steps + offset])
        assert not torch.is_tensor(batch["input_ids"])
        assert torch.is_tensor(batch["label_ids"])


@pytest.mark.cpu
def test_dummy_generator_non_divisible_consumed_samples_warns(cpu_dummy_env, monkeypatch):
    """``consumed_train_samples % (micro_batch_size * dp_size) != 0`` warns and floors steps."""
    torch, dataloader_module = cpu_dummy_env
    monkeypatch.setenv("NANOTRON_DEVICE", "npu")
    micro_batch_size, dp_size, skip_steps = 2, 2, 3
    denom = micro_batch_size * dp_size
    common = {
        "seed": 7,
        "micro_batch_size": micro_batch_size,
        "sequence_length": 16,
        "vocab_size": 100,
        "dp_size": dp_size,
    }
    baseline_generator = _make_dummy_generator(dataloader_module, consumed_train_samples=0, **common)
    baseline = [next(baseline_generator) for _ in range(skip_steps + 1)]

    records = []

    class _Recorder(logging.Handler):
        def emit(self, record):
            records.append(record)

    handler = _Recorder(level=logging.WARNING)
    dataloader_module.logger.addHandler(handler)
    try:
        resumed_generator = _make_dummy_generator(
            dataloader_module,
            consumed_train_samples=skip_steps * denom + 1,
            **common,
        )
        batch = next(resumed_generator)
    finally:
        dataloader_module.logger.removeHandler(handler)

    _assert_batches_equal(torch, batch, baseline[skip_steps])
    warnings = [record.getMessage() for record in records if record.levelno >= logging.WARNING]
    assert warnings, "a non-divisible consumed_train_samples must log a WARNING"
    assert any("remainder 1" in message and str(denom) in message for message in warnings), warnings


@pytest.mark.cpu
@pytest.mark.parametrize("device", [None, "cuda"])
@pytest.mark.parametrize("use_position_ids", [False, True])
def test_dummy_generator_ignores_consumed_samples_when_non_npu(cpu_dummy_env, monkeypatch, device, use_position_ids):
    """Non-NPU processes keep upstream behavior: ``consumed_train_samples > 0`` is ignored
    (bit-for-bit same as consumed=0).
    """
    torch, dataloader_module = cpu_dummy_env
    if device is None:
        monkeypatch.delenv("NANOTRON_DEVICE", raising=False)
    else:
        monkeypatch.setenv("NANOTRON_DEVICE", device)

    seed, micro_batch_size, sequence_length, vocab_size = 7, 2, 16, 100
    common = {
        "use_position_ids": use_position_ids,
        "seed": seed,
        "micro_batch_size": micro_batch_size,
        "sequence_length": sequence_length,
        "vocab_size": vocab_size,
    }
    baseline_generator = _make_dummy_generator(dataloader_module, consumed_train_samples=0, **common)
    ignored_generator = _make_dummy_generator(
        dataloader_module,
        consumed_train_samples=10 * micro_batch_size,
        **common,
    )
    for _ in range(5):
        _assert_batches_equal(torch, next(ignored_generator), next(baseline_generator))


@pytest.mark.cpu
def test_run_train_dummy_call_passes_consumed_train_samples():
    source = (REPO_ROOT / "run_train.py").read_text(encoding="utf-8")
    tree = ast.parse(source, filename="run_train.py")
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "dummy_infinite_data_generator"
    ]
    assert len(calls) == 1, f"expected one dummy generator call, got {len(calls)}"
    keywords = {keyword.arg: keyword.value for keyword in calls[0].keywords}
    assert "consumed_train_samples" in keywords, sorted(keywords)
    value = keywords["consumed_train_samples"]
    assert isinstance(value, ast.Name) and value.id == "consumed_train_samples_stage", ast.dump(value)


@pytest.mark.cpu
@pytest.mark.parametrize(
    "env_value, expected",
    [
        (None, False),
        ("", False),
        ("cuda", False),
        ("npu2", False),
        ("npu", True),
        (" NPU ", True),
        ("Npu", True),
    ],
)
def test_is_npu_opt_in_normalizes_env(monkeypatch, env_value, expected):
    """P1-6: unified predicate normalization -- opt in only when strip+lower equals ``npu``."""
    from nanotron.npu.opt_in import is_npu_opt_in

    if env_value is None:
        monkeypatch.delenv("NANOTRON_DEVICE", raising=False)
    else:
        monkeypatch.setenv("NANOTRON_DEVICE", env_value)
    assert is_npu_opt_in() is expected


_OPT_IN_MIGRATED_FILES = (
    "src/nanotron/helpers.py",
    "src/nanotron/serialize/optimizer.py",
    "src/nanotron/data/dataloader.py",
)


@pytest.mark.cpu
@pytest.mark.parametrize("rel_path", _OPT_IN_MIGRATED_FILES)
def test_shared_files_use_unified_opt_in_predicate(rel_path):
    """P1-6 static check: the three shared files no longer contain inline env checks; all call ``is_npu_opt_in()``."""
    source = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
    assert (
        'os.environ.get("NANOTRON_DEVICE"' not in source
    ), f"{rel_path} still contains an inline NANOTRON_DEVICE check"
    tree = ast.parse(source, filename=rel_path)
    imported = any(
        isinstance(node, ast.ImportFrom)
        and node.module == "nanotron.npu.opt_in"
        and any(alias.name == "is_npu_opt_in" for alias in node.names)
        for node in ast.walk(tree)
    )
    assert imported, f"{rel_path} does not import is_npu_opt_in from nanotron.npu.opt_in"
    called = any(
        isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "is_npu_opt_in"
        for node in ast.walk(tree)
    )
    assert called, f"{rel_path} does not call is_npu_opt_in()"
