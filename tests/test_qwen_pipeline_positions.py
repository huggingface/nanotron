from types import SimpleNamespace
from unittest.mock import Mock

import torch

from nanotron.models.qwen import Qwen2Model
from nanotron.parallel.pipeline_parallel.tensor_pointer import TensorPointer


def _forward_to_decoder(positions, input_owner=None):
    decoder = Mock(return_value={"hidden_states": TensorPointer(2)})
    model = SimpleNamespace(
        config=SimpleNamespace(_attn_implementation="flash_attention_2"),
        token_position_embeddings=Mock(return_value={"input_embeds": TensorPointer(1), "position_ids": positions}),
        decoder=[decoder],
        final_layer_norm=Mock(return_value={"hidden_states": TensorPointer(2)}),
        lm_head=Mock(return_value={"logits": TensorPointer(2)}),
    )
    original = positions if input_owner is None else TensorPointer(input_owner)
    Qwen2Model.forward(model, input_ids=original, position_ids=original)
    return decoder.call_args.kwargs


def test_remote_packed_boundaries_follow_embedding_owner():
    inputs = _forward_to_decoder(TensorPointer(1))
    assert inputs["cu_seqlens"] == TensorPointer(1)
    assert inputs["position_ids"] == TensorPointer(1)


def test_local_packed_boundaries_include_all_rows():
    positions = torch.tensor([[0, 1, 0, 1], [0, 1, 2, 0]])
    inputs = _forward_to_decoder(positions)
    assert inputs["position_ids"] is positions
    torch.testing.assert_close(inputs["cu_seqlens"], torch.tensor([0, 2, 4, 7, 8], dtype=torch.int32))


def test_boundaries_follow_positions_after_embedding_transfer():
    inputs = _forward_to_decoder(TensorPointer(1), input_owner=0)
    assert inputs["cu_seqlens"] == inputs["position_ids"] == TensorPointer(1)
