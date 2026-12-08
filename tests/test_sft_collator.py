import torch
import torch.distributed as dist

from nanotron.data.clm_collator import DataCollatorForCLM, DataCollatorForCLMWithPositionIds
from nanotron.data.sft_processing import process_sft


class _Context:
    def __init__(self, group):
        self.pp_pg = group
        self.cp_pg = group
        self.context_parallel_size = 1


class _Tokenizer:
    eos_token = "<eos>"
    eos_token_id = 3
    pad_token_id = 0
    padding_side = "left"

    def _encode(self, text):
        # The eos marker is one token, the same way a real tokenizer treats eos_token.
        if text.endswith(self.eos_token):
            body = text[: -len(self.eos_token)]
            return [(ord(char) % 40) + 2 for char in body] + [3]
        return [(ord(char) % 40) + 2 for char in text]

    def __call__(self, texts, padding=False, truncation=False, max_length=None, return_tensors=None):
        sequences = [self._encode(text) for text in texts]
        if return_tensors is None:
            return {"input_ids": sequences}
        if truncation and max_length is not None:
            sequences = [seq[:max_length] for seq in sequences]
        width = max_length if padding == "max_length" else max(len(seq) for seq in sequences)
        rows, masks = [], []
        for seq in sequences:
            pad = width - len(seq)
            if self.padding_side == "left":
                rows.append([self.pad_token_id] * pad + seq)
                masks.append([0] * pad + [1] * len(seq))
            else:
                rows.append(seq + [self.pad_token_id] * pad)
                masks.append([1] * len(seq) + [0] * pad)
        return {"input_ids": torch.tensor(rows), "attention_mask": torch.tensor(masks)}


def _rows(processed):
    batch = processed["input_ids"].shape[0]
    rows = []
    for index in range(batch):
        rows.append(
            {
                "input_ids": processed["input_ids"][index].numpy(),
                "attention_mask": processed["attention_mask"][index].numpy(),
                "position_ids": processed["position_ids"][index].numpy(),
                "label_mask": processed["label_mask"][index].numpy(),
            }
        )
    return rows


def _cu_seqlens(position_ids):
    flat = torch.as_tensor(position_ids).reshape(-1)
    starts = torch.where(flat == 0)[0]
    return torch.cat([starts, torch.tensor([flat.numel()])]).to(torch.int32)


def test_sft_right_padding_keeps_loss_on_the_completion():
    if not dist.is_initialized():
        dist.init_process_group("gloo", rank=0, world_size=1, init_method="tcp://127.0.0.1:29631")
    tokenizer = _Tokenizer()
    sequence_length = 16
    processed = process_sft(
        {"prompt": ["hi", "hey"], "completion": ["yo", "there"]},
        tokenizer,
        sequence_length,
    )
    assert processed["input_ids"].shape == (2, sequence_length + 1)
    attention = processed["attention_mask"]
    positions = processed["position_ids"]
    labels = processed["label_mask"]
    pad_positions = positions[attention == 0]
    assert torch.equal(pad_positions, torch.full(pad_positions.shape, -1))
    assert labels[attention == 0].sum() == 0
    # Pads sit on the right, so each row's first position is 0.
    assert int(positions[0, 0]) == 0
    assert int(positions[1, 0]) == 0
    # "hi"/"yo" is 2 prompt tokens plus 2 completion tokens plus one eos token.
    assert int((positions[0] == -1).sum()) == 12
    assert torch.equal(positions[0, -12:], torch.full((12,), -1))
    assert int(labels[0].sum()) == 3
    # "hey"/"there" is 3 prompt tokens plus 5 completion tokens plus one eos token.
    assert int((positions[1] == -1).sum()) == 8
    assert torch.equal(positions[1, -8:], torch.full((8,), -1))
    assert int(labels[1].sum()) == 6
    assert torch.equal(_cu_seqlens(positions), torch.tensor([0, 17, 34], dtype=torch.int32))
    assert tokenizer.padding_side == "left"

    context = _Context(dist.group.WORLD)
    collator = DataCollatorForCLM(
        sequence_length=sequence_length, input_pp_rank=0, output_pp_rank=0, parallel_context=context
    )
    batch = collator(_rows(processed))
    assert batch["input_ids"].shape[-1] == sequence_length
    assert int(batch["label_mask"][0].sum()) == 3
    assert int(batch["label_mask"][1].sum()) == 6
    assert batch["input_mask"].shape == batch["label_mask"].shape

    positioned = DataCollatorForCLMWithPositionIds(
        sequence_length=sequence_length, input_pp_rank=0, output_pp_rank=0, parallel_context=context
    )
    positioned_batch = positioned(_rows(processed))
    assert positioned_batch["position_ids"].shape[-1] == sequence_length
    assert int(positioned_batch["position_ids"][0, 0]) == 0
    assert torch.equal(_cu_seqlens(positioned_batch["position_ids"]), torch.tensor([0, 16, 32], dtype=torch.int32))
    assert not positioned_batch["label_mask"].all()


class _NoPadTokenizer(_Tokenizer):
    pad_token = None
    pad_token_id = None

    def __call__(self, texts, padding=False, truncation=False, max_length=None, return_tensors=None):
        if padding == "max_length" and self.pad_token_id is None:
            raise ValueError("Asking to pad but the tokenizer does not have a padding token")
        return super().__call__(texts, padding, truncation, max_length, return_tensors)


def test_sft_uses_eos_when_the_tokenizer_has_no_pad_token():
    tokenizer = _NoPadTokenizer()
    processed = process_sft({"prompt": ["hi"], "completion": ["yo"]}, tokenizer, 16)
    assert tokenizer.pad_token_id == 3
    pads = processed["attention_mask"][0] == 0
    assert torch.equal(processed["input_ids"][0, pads], torch.full((int(pads.sum()),), 3))
    assert int(processed["position_ids"][0, 0]) == 0
