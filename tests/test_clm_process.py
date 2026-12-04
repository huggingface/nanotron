import pytest
from datasets import Dataset
from nanotron.data.processing import clm_process


class _IntTokenizer:
    """Tokenizes "3 4 5" as [3, 4, 5], so the expected chunks can be written by hand."""

    def batch_encode_plus(self, texts, **kwargs):
        return {"input_ids": [[int(token) for token in text.split()] for text in texts]}


@pytest.mark.parametrize(
    "num_tokens, sequence_length, expected",
    [
        # Chunks of sequence_length + 1 tokens that overlap by one token
        (9, 4, [[0, 1, 2, 3, 4], [4, 5, 6, 7, 8]]),
        # The remainder that doesn't fill a chunk is dropped
        (11, 4, [[0, 1, 2, 3, 4], [4, 5, 6, 7, 8]]),
        (5, 4, [[0, 1, 2, 3, 4]]),
        (4, 4, []),
    ],
)
def test_clm_process_keeps_every_full_chunk(num_tokens, sequence_length, expected):
    # Two documents, so the chunks also span the document boundary
    tokens = [str(i) for i in range(num_tokens)]
    raw_dataset = Dataset.from_dict({"text": [" ".join(tokens[:3]), " ".join(tokens[3:])]})

    train_dataset = clm_process(
        raw_dataset=raw_dataset,
        tokenizer=_IntTokenizer(),
        text_column_name="text",
        dataset_processing_num_proc_per_process=1,
        dataset_overwrite_cache=True,
        sequence_length=sequence_length,
    )

    assert train_dataset["input_ids"] == expected
