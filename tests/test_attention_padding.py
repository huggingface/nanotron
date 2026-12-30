from unittest.mock import Mock

import torch

from nanotron.nn.attention import self_attention_with_padding


def test_padded_attention_preserves_sequence_boundaries():
    mask = torch.tensor([[False, True, True], [True, True, True]])
    query = torch.arange(12).reshape(6, 2, 1)
    key = query[:, :1] + 20
    value = key + 40
    attention = Mock(training=False, side_effect=lambda q, k, v, qm, km: q + k + v)
    output = self_attention_with_padding(attention, query, key, value, mask)
    for packed, original in zip(attention.call_args.args[:3], (query, key, value)):
        torch.testing.assert_close(packed, original[1:])
    assert output[0].count_nonzero() == 0
    torch.testing.assert_close(output[1:], (query + key + value)[1:])


def test_training_keeps_original_tensors():
    attention = Mock(training=True)
    mask = torch.ones(2, 3, dtype=torch.bool)
    states = torch.randn(6, 2, 4)
    self_attention_with_padding(attention, states, states, states, mask)
    attention.assert_called_once_with(states, states, states, mask, mask)
