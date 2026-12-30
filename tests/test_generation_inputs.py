from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from nanotron.generation.decode import _decode_prefix, _generation_forward
from nanotron.models.llama import LlamaModel
from nanotron.models.starcoder2 import GPTModel
from nanotron.parallel.pipeline_parallel.tensor_pointer import TensorPointer


@pytest.mark.parametrize("architecture", [LlamaModel, GPTModel])
def test_mask_and_sequence_first_logits(architecture):
    ids = torch.tensor([[0, 1, 2], [3, 4, 5]])
    mask = ids.ne(0)
    model = Mock(spec=architecture)
    model.return_value = torch.arange(24).reshape(3, 2, 4)
    logits = _generation_forward(model, ids, mask, None)
    model.assert_called_once()
    assert model.call_args.kwargs == {"input_ids": ids, "input_mask": mask}
    torch.testing.assert_close(logits, model.return_value.transpose(0, 1))


def test_position_ids_and_flat_logits():
    ids = torch.tensor([[0, 1, 2], [3, 4, 5]])
    model = Mock(return_value=torch.arange(24).reshape(6, 4))
    logits = _generation_forward(model, ids, ids.ne(0), SimpleNamespace(eos_token_id=0))
    positions = model.call_args.kwargs["position_ids"]
    torch.testing.assert_close(positions, torch.tensor([[0, 0, 1], [0, 1, 2]], dtype=torch.int32))
    torch.testing.assert_close(logits, model.return_value.reshape(2, 3, 4))


def test_uncached_step_keeps_prompt_and_mask():
    prompt = torch.tensor([[0, 1], [2, 3]])
    token = torch.tensor([[4], [5]])
    state = SimpleNamespace(
        new_input_ids=token,
        generation_ids=[prompt, token],
        generation_mask=[prompt.ne(0), token.ne(0)],
    )
    model = Mock(spec=LlamaModel, return_value=torch.zeros(3, 2, 4))
    _decode_prefix(model, state, None)
    args = model.call_args.kwargs
    torch.testing.assert_close(args["input_ids"], torch.tensor([[0, 1, 4], [2, 3, 5]]))
    torch.testing.assert_close(args["input_mask"], args["input_ids"].ne(0))


def test_pipeline_pointer_is_not_transposed():
    ids = TensorPointer(group_rank=0)
    mask = TensorPointer(group_rank=0)
    model = Mock(spec=LlamaModel, return_value=TensorPointer(group_rank=1))
    assert _generation_forward(model, ids, mask, None) is model.return_value
    model.assert_called_once()
    assert model.call_args.kwargs == {"input_ids": ids, "input_mask": mask}
