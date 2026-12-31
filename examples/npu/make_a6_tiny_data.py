"""Generate the tiny offline training data used by the A6 NPU sub-runs (P1 / W23).

Scope note (read before wiring this into a config)
--------------------------------------------------
In P1 the **SFT and CLM data paths are NOT restored**: they depend on the
non-restored changes to ``src/nanotron/data/processing.py`` /
``src/nanotron/data/clm_collator.py``, and ``transformers`` 5.12 (the version
installed here) has **removed** ``batch_encode_plus`` which
``nanotron/data/processing.py:65`` still calls.  Therefore:

* every ``examples/npu/*.yaml`` in P1 runs with ``data.dataset: null``
  (dummy infinite data generator) and a **cached** tokenizer (``gpt2``);
* this script is kept as the offline data builder for the moment the SFT / CLM
  paths are restored (or for any ad-hoc dataset experiment).  It writes **only
  outside the repository** and never touches an existing file.

What it writes (deterministic, no network)
------------------------------------------
``<out-dir>/clm/train.jsonl``  -- ``{"text": ...}`` rows for ``clm_process``
``<out-dir>/sft/train.jsonl``  -- ``{"prompt": ..., "completion": ...}`` rows
                                  for ``prepare_sft_dataset``
``<out-dir>/tokenizer/``       -- optional (``--with-tokenizer``) word-level
                                  ``PreTrainedTokenizerFast`` usable through
                                  ``AutoTokenizer.from_pretrained``

Every SFT row uses a **fixed** prompt / completion token count so that
``process_sft`` never has to pad (``run_train.py`` forces ``padding_side="left"``
and the completion mask is only aligned with the real tokens when a row is not
padded).  Rows are long enough to be truncated to ``sequence_length + 1`` so the
collator's ``expanded_input_length == sequence_length + 1`` contract holds.

Usage (from the nanotron repository root)::

    python examples/npu/make_a6_tiny_data.py                     # default out-dir
    python examples/npu/make_a6_tiny_data.py --out-dir /tmp/a6   # explicit
    python examples/npu/make_a6_tiny_data.py --with-tokenizer    # + local tokenizer
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile

#: Default output root -- deliberately OUTSIDE the repository (see README).
#: Overridable with ``NANOTRON_NPU_A6_DATA_DIR``; when unset a system temp directory is
#: used so the script never depends on (or writes into) any particular user's tree.
DEFAULT_OUT_DIR = os.environ.get("NANOTRON_NPU_A6_DATA_DIR") or os.path.join(
    tempfile.gettempdir(), "nanotron-npu-a6-data"
)

NUM_CLM_ROWS = 300
NUM_SFT_ROWS = 32
# Fixed token counts per SFT row (word-level tokenizer -> 1 whitespace word == 1 token).
SFT_PROMPT_TOKENS = 40
SFT_COMPLETION_TOKENS = 40
# Number of distinct word variants, kept small so the vocab stays far below the
# tiny model vocab_size.
SFT_VARIANTS = 5


def _clm_rows():
    return [
        {"text": f"[{i}] Hello! Im sample {i}! And this is my dummy text: CLM corpus!"} for i in range(NUM_CLM_ROWS)
    ]


def _sft_rows():
    rows = []
    for i in range(NUM_SFT_ROWS):
        variant = i % SFT_VARIANTS
        prompt = " ".join(f"p{variant}_{j}" for j in range(SFT_PROMPT_TOKENS)) + " "
        completion = " ".join(f"c{variant}_{j}" for j in range(SFT_COMPLETION_TOKENS))
        rows.append({"prompt": prompt, "completion": completion})
    return rows


def _write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def _build_tokenizer(out_dir, clm_rows, sft_rows):
    """Optional word-level tokenizer (only imported when explicitly requested)."""
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    corpus = [row["text"] for row in clm_rows]
    corpus += [row["prompt"] + row["completion"] for row in sft_rows]

    tokenizer_dir = os.path.join(out_dir, "tokenizer")
    os.makedirs(tokenizer_dir, exist_ok=True)
    tokenizer_file = os.path.join(tokenizer_dir, "tokenizer.json")

    tok = Tokenizer(models.WordLevel(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.train_from_iterator(
        corpus,
        trainer=trainers.WordLevelTrainer(vocab_size=8000, special_tokens=["<pad>", "<unk>", "<bos>", "<eos>"]),
    )
    tok.save(tokenizer_file)

    fast = PreTrainedTokenizerFast(
        tokenizer_file=tokenizer_file,
        unk_token="<unk>",
        pad_token="<pad>",
        bos_token="<bos>",
        eos_token="<eos>",
        model_max_length=1024,
    )
    fast.save_pretrained(tokenizer_dir)
    return fast


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help=f"output root (default: {DEFAULT_OUT_DIR})")
    parser.add_argument(
        "--with-tokenizer",
        action="store_true",
        help="also build <out-dir>/tokenizer (word-level PreTrainedTokenizerFast)",
    )
    args = parser.parse_args()

    out_dir = os.path.abspath(args.out_dir)
    clm_rows = _clm_rows()
    sft_rows = _sft_rows()
    _write_jsonl(os.path.join(out_dir, "clm", "train.jsonl"), clm_rows)
    _write_jsonl(os.path.join(out_dir, "sft", "train.jsonl"), sft_rows)

    message = f"A6_DATA_OK out_dir={out_dir} clm_rows={len(clm_rows)} sft_rows={len(sft_rows)}"
    if args.with_tokenizer:
        fast = _build_tokenizer(out_dir, clm_rows, sft_rows)
        prompt_tokens = len(fast(sft_rows[0]["prompt"], padding=False, truncation=False)["input_ids"])
        message += (
            f" tokenizer=1 vocab={len(fast)} eos_token_id={fast.eos_token_id}"
            f" sft_prompt_tokens={prompt_tokens} sft_completion_tokens={SFT_COMPLETION_TOKENS}"
        )
    else:
        message += " tokenizer=0 (pass --with-tokenizer to build one)"

    print(message)
    print(
        "NOTE: P1 examples/npu/*.yaml all use data.dataset=null (dummy data) -- the SFT / CLM "
        "data paths are not restored in P1 (transformers 5.12 removed batch_encode_plus)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
