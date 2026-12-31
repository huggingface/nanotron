import gc
import weakref

import pytest
import torch

from nanotron.parallel.pipeline_parallel.state import PipelineEvalBatchState, PipelineTrainBatchState


@pytest.mark.parametrize("state_cls", [PipelineTrainBatchState, PipelineEvalBatchState])
@pytest.mark.parametrize(
    "name", ["activations_buffer", "microbatches_activations_to_send", "microbatches_activations_to_recv"]
)
def test_activation_queues_are_local(state_cls, name):
    first, second = state_cls(), state_cls()
    queue = getattr(first, name)
    queue.append(object())
    try:
        assert not getattr(second, name)
    finally:
        queue.pop()


@pytest.mark.parametrize("name", ["grads_buffer", "microbatches_grads_to_send", "microbatches_grads_to_recv"])
def test_gradient_queues_are_local(name):
    first, second = PipelineTrainBatchState(), PipelineTrainBatchState()
    queue = getattr(first, name)
    queue.append(object())
    try:
        assert not getattr(second, name)
    finally:
        queue.pop()


def test_interleaved_batches_pop_their_own_activations():
    first, second = PipelineTrainBatchState(), PipelineTrainBatchState()
    x, y = torch.tensor(1.0, requires_grad=True), torch.tensor(2.0, requires_grad=True)
    first.new_micro_batch_forward()
    first.register_activation_requiring_backward(x)
    second.new_micro_batch_forward()
    second.register_activation_requiring_backward(y)
    b = second.pop_last_activations_requiring_backward()
    a = first.pop_last_activations_requiring_backward()
    assert a[0] is x
    assert b[0] is y


def test_abandoned_batch_releases_saved_activation():
    state = PipelineTrainBatchState()
    state.new_micro_batch_forward()
    activation = torch.ones(4, requires_grad=True).square()
    ref = weakref.ref(activation)
    state.register_activation_requiring_backward(activation)
    del activation, state
    gc.collect()
    try:
        assert ref() is None
    finally:
        if ref() is not None:
            PipelineTrainBatchState().pop_last_activations_requiring_backward()
