#!/usr/bin/env python3
"""Deterministic, offline corpus builder for the real-model NPU runs (examples/npu).

Why this exists
---------------
Every other ``examples/npu/*.yaml`` runs with ``data.dataset: null`` (the dummy infinite data
generator).  ``r1_smollm2_real.yaml`` is the config that puts a **real** dataset behind the
model, so it needs a real corpus on disk.  This script builds one:

* **deterministic** -- a fixed seed and a fixed embedded vocabulary; two runs with the same
  arguments produce byte-identical output;
* **offline** -- no network, no HF hub, no downloads;
* **self-contained** -- the word list is embedded in this file, so the script depends on no
  other user's files (no absolute paths into somebody's home directory);
* **outside the repository** -- the output directory defaults to ``$NANOTRON_NPU_CORPUS_DIR``
  and falls back to a fresh system temp directory; writing inside the repo is refused.

Sizing (the part that actually matters)
--------------------------------------
``run_train.py`` guards the CLM path with::

    total_tokens_dataset      = len(dataloader.dataset) * sequence_length
    num_tokens_needed         = num_remaining_train_steps * global_batch_size * sequence_length
    assert num_tokens_needed <= total_tokens_dataset

``len(dataloader.dataset)`` is the number of *chunks* produced by
``nanotron.data.processing.clm_process``, whose ``group_texts`` yields
``((N - 1) // L) - 1`` chunks of ``L + 1`` tokens for ``N`` total tokens and
``L = sequence_length``.  So the hard requirement is::

    N >= (train_steps * global_batch_size + 1) * sequence_length + 1

which is strictly stronger than the round ``train_steps * global_batch_size *
sequence_length <= tokens_in_corpus`` rule; this script satisfies **both**, plus
``--headroom-sequences`` extra sequences (default 8) to absorb ``drop_last`` and sampler
rounding.

``train_steps`` / ``global_batch_size`` / ``sequence_length`` are read from ``--config``
(``tokens.train_steps``, ``tokens.micro_batch_size * tokens.batch_accumulation_per_replica *
parallelism.dp``, ``data_stages[0].sequence_length``) so the corpus can never silently drift
away from the config it feeds.

Token accounting
----------------
When a tokenizer directory is available (``--tokenizer``, or the ``tokenizer_name_or_path``
of ``--config``) the token count is **measured** with ``tokenizers`` (offline, via
``tokenizer.json``) and the corpus is grown until the assertion above really holds.  Without
a tokenizer only a conservative characters-per-token estimate is used, and the script says so
loudly instead of pretending the guarantee was verified.

Usage
-----
::

    # sized from the config, written to $NANOTRON_NPU_CORPUS_DIR
    python examples/npu/make_real_corpus.py --config examples/npu/r1_smollm2_real.yaml

    # explicit target + explicit dir
    python examples/npu/make_real_corpus.py --train-steps 200 --global-batch-size 8 \\
        --sequence-length 512 --out-dir /tmp/npu-corpus

The last stdout line is always ``NANOTRON_NPU_CORPUS_DIR=<abs path>`` so a launcher can
``eval`` it.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]

#: Fixed seed -- the corpus is a pure function of (seed, sizing arguments).
DEFAULT_SEED = 20261222

#: Extra sequences beyond the exact upstream minimum (drop_last / sampler rounding).
DEFAULT_HEADROOM_SEQUENCES = 8

#: Conservative characters-per-token used when no tokenizer is available for measurement.
#: BPE on lowercase English words is ~3.5-4.0 chars/token, so 3.0 over-generates.
CHARS_PER_TOKEN_ESTIMATE = 3.0

#: Embedded vocabulary -- deliberately small and lowercase so BPE merges are stable and no
#: external file is ever needed.
VOCAB: Tuple[str, ...] = (
    "the", "of", "and", "to", "in", "is", "that", "for", "it", "as", "was", "with", "be",
    "by", "on", "not", "he", "this", "are", "or", "his", "from", "at", "which", "but",
    "have", "an", "had", "they", "you", "were", "their", "one", "all", "we", "can", "her",
    "has", "there", "been", "if", "more", "when", "will", "would", "who", "so", "no", "she",
    "other", "its", "out", "up", "into", "than", "them", "could", "time", "only", "some",
    "what", "about", "over", "after", "most", "also", "made", "did", "many", "before",
    "must", "through", "back", "years", "where", "much", "your", "way", "well", "down",
    "should", "because", "each", "just", "those", "people", "how", "too", "little", "state",
    "good", "very", "make", "world", "still", "own", "see", "men", "work", "long", "get",
    "here", "between", "both", "life", "being", "under", "never", "day", "same", "another",
    "know", "while", "last", "might", "great", "old", "year", "off", "come", "since",
    "against", "go", "came", "right", "used", "take", "three", "himself", "few", "house",
    "use", "during", "without", "again", "place", "around", "however", "found", "thing",
    "say", "part", "once", "high", "upon", "every", "don", "does", "got", "nothing",
    "system", "data", "model", "token", "layer", "weight", "train", "loss", "batch",
    "gradient", "device", "kernel", "graph", "tensor", "shape", "step", "rate", "value",
)


def log(msg: str) -> None:
    print(f"[make_real_corpus] {msg}", flush=True)


def die(msg: str) -> "NoReturn":  # type: ignore[name-defined]
    print(f"[make_real_corpus] FATAL: {msg}", file=sys.stderr, flush=True)
    raise SystemExit(1)


# --------------------------------------------------------------------------- #
# sizing
# --------------------------------------------------------------------------- #
def read_sizing_from_config(config_path: Path) -> Tuple[int, int, int, Optional[str]]:
    """``(train_steps, global_batch_size, sequence_length, tokenizer_name_or_path)``."""
    try:
        import yaml  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover
        die(f"PyYAML is required to read --config {config_path}: {exc}")

    raw = yaml.load(config_path.read_text(encoding="utf-8"), Loader=yaml.SafeLoader)
    tokens = raw["tokens"]
    parallelism = raw["parallelism"]
    stages = raw.get("data_stages") or []
    if not stages:
        die(f"{config_path} has no data_stages; cannot size the corpus")

    train_steps = int(tokens["train_steps"])
    micro_batch_size = int(tokens["micro_batch_size"])
    grad_accum = int(tokens["batch_accumulation_per_replica"])
    dp = int(parallelism["dp"])
    global_batch_size = micro_batch_size * grad_accum * dp

    stage_seq_len = stages[0].get("sequence_length")
    sequence_length = int(stage_seq_len if stage_seq_len is not None else tokens["sequence_length"])

    tokenizer = (raw.get("tokenizer") or {}).get("tokenizer_name_or_path")
    return train_steps, global_batch_size, sequence_length, tokenizer


def required_tokens(train_steps: int, global_batch_size: int, sequence_length: int, headroom: int) -> int:
    """Total tokens ``clm_process`` needs so ``len(dataset) >= train_steps * gbs``.

    ``clm_process.group_texts`` yields ``((N - 1) // L) - 1`` chunks, so
    ``N >= (S + 1) * L + 1`` gives exactly ``S`` chunks.  ``headroom`` adds extra sequences.
    """
    sequences = train_steps * global_batch_size
    return (sequences + 1 + headroom) * sequence_length + 1


# --------------------------------------------------------------------------- #
# text generation
# --------------------------------------------------------------------------- #
def build_row(rng: random.Random, target_chars: int) -> str:
    words: List[str] = []
    length = 0
    while length < target_chars:
        word = rng.choice(VOCAB)
        words.append(word)
        length += len(word) + 1
    return " ".join(words)


def make_row_writer(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("w", encoding="utf-8")

    def write(text: str) -> None:
        handle.write(json.dumps({"text": text}, ensure_ascii=True) + "\n")

    return handle, write


# --------------------------------------------------------------------------- #
# tokenizer measurement (optional, offline)
# --------------------------------------------------------------------------- #
def load_tokenizer(tokenizer_path: Optional[str]):
    if not tokenizer_path:
        return None
    directory = Path(tokenizer_path)
    tokenizer_file = directory / "tokenizer.json" if directory.is_dir() else directory
    if not tokenizer_file.is_file():
        log(f"WARNING: no tokenizer.json under {tokenizer_path!r}; falling back to the char estimate")
        return None
    try:
        from tokenizers import Tokenizer  # noqa: PLC0415
    except ImportError as exc:
        log(f"WARNING: `tokenizers` is not importable ({exc}); falling back to the char estimate")
        return None
    try:
        return Tokenizer.from_file(str(tokenizer_file))
    except Exception as exc:  # pragma: no cover - defensive
        log(f"WARNING: could not load {tokenizer_file} ({exc}); falling back to the char estimate")
        return None


def count_tokens(tokenizer, text: str) -> int:
    # add_special_tokens=True mirrors `clm_process`'s `batch_encode_plus` default.
    return len(tokenizer.encode(text, add_special_tokens=True).ids)


# --------------------------------------------------------------------------- #
def resolve_out_dir(explicit: Optional[str]) -> Path:
    if explicit:
        return Path(explicit).expanduser().resolve()
    env = os.environ.get("NANOTRON_NPU_CORPUS_DIR")
    if env:
        return Path(env).expanduser().resolve()
    return Path(tempfile.mkdtemp(prefix="nanotron-npu-corpus-")).resolve()


def assert_outside_repo(out_dir: Path) -> None:
    try:
        out_dir.relative_to(REPO_ROOT)
    except ValueError:
        return
    die(f"refusing to write the corpus inside the repository: {out_dir} (repo root: {REPO_ROOT})")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", help="yaml config to size the corpus from")
    parser.add_argument("--train-steps", type=int)
    parser.add_argument("--global-batch-size", type=int)
    parser.add_argument("--sequence-length", type=int)
    parser.add_argument("--tokenizer", help="tokenizer dir (or tokenizer.json) used to MEASURE tokens")
    parser.add_argument("--out-dir", help="output dir (default: $NANOTRON_NPU_CORPUS_DIR, else a temp dir)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--headroom-sequences", type=int, default=DEFAULT_HEADROOM_SEQUENCES)
    parser.add_argument(
        "--chars-per-token",
        type=float,
        default=CHARS_PER_TOKEN_ESTIMATE,
        help="conservative estimate used when no tokenizer is available (default %(default)s)",
    )
    args = parser.parse_args()

    tokenizer_hint: Optional[str] = args.tokenizer
    if args.config:
        cfg = Path(args.config).resolve()
        if not cfg.is_file():
            die(f"--config not found: {cfg}")
        train_steps, gbs, seq_len, cfg_tokenizer = read_sizing_from_config(cfg)
        log(f"sizing from {cfg}: train_steps={train_steps} global_batch_size={gbs} sequence_length={seq_len}")
        if tokenizer_hint is None:
            tokenizer_hint = cfg_tokenizer
    else:
        missing = [
            name
            for name, value in (
                ("--train-steps", args.train_steps),
                ("--global-batch-size", args.global_batch_size),
                ("--sequence-length", args.sequence_length),
            )
            if value is None
        ]
        if missing:
            die("either --config, or all of " + ", ".join(missing) + ", must be given")
        train_steps, gbs, seq_len = int(args.train_steps), int(args.global_batch_size), int(args.sequence_length)

    if train_steps <= 0 or gbs <= 0 or seq_len <= 0:
        die(f"invalid sizing: train_steps={train_steps} gbs={gbs} sequence_length={seq_len}")

    sequences_needed = train_steps * gbs
    target_tokens = required_tokens(train_steps, gbs, seq_len, args.headroom_sequences)
    round_rule_tokens = sequences_needed * seq_len
    log(
        f"need >= {sequences_needed} sequences of {seq_len}+1 tokens "
        f"-> target_tokens={target_tokens} (round rule floor={round_rule_tokens})"
    )

    out_dir = resolve_out_dir(args.out_dir)
    assert_outside_repo(out_dir)
    train_jsonl = out_dir / "train.jsonl"
    log(f"writing {train_jsonl}")

    tokenizer = load_tokenizer(tokenizer_hint)
    measured = tokenizer is not None
    if not measured:
        log(
            "WARNING: token count is an ESTIMATE (no tokenizer). Pass --tokenizer "
            "<dir with tokenizer.json> (or --config) to have the upstream guard verified."
        )

    rng = random.Random(args.seed)
    row_chars = max(256, int(seq_len * args.chars_per_token))

    handle, write = make_row_writer(train_jsonl)
    rows = 0
    tokens = 0
    chars = 0
    try:
        # Pass 1: fill up to the char budget (deterministic, tokenizer-independent).
        char_budget = int(target_tokens * args.chars_per_token)
        while chars < char_budget:
            text = build_row(rng, row_chars)
            write(text)
            rows += 1
            chars += len(text) + 1
            tokens += count_tokens(tokenizer, text) if measured else int(len(text) / args.chars_per_token)

        # Pass 2: if the MEASURED token count is short, grow deterministically until it holds.
        if measured:
            rounds = 0
            while tokens < target_tokens:
                rounds += 1
                if rounds > 64:
                    die(
                        f"grew the corpus 64 times and still only reached {tokens} tokens "
                        f"(target {target_tokens}); the tokenizer and the text generator disagree"
                    )
                for _ in range(max(1, sequences_needed // 8)):
                    text = build_row(rng, row_chars)
                    write(text)
                    rows += 1
                    chars += len(text) + 1
                    tokens += count_tokens(tokenizer, text)
    finally:
        handle.close()

    chunks = (tokens - 1) // seq_len - 1 if tokens > seq_len + 1 else 0
    log(f"rows={rows} chars={chars} tokens={tokens} ({'measured' if measured else 'estimated'})")
    log(f"clm_process would yield ~{chunks} chunks of {seq_len}+1 tokens")
    log(f"upstream guard needs len(dataset) >= {sequences_needed}")

    if chunks < sequences_needed:
        die(
            f"corpus too small: {chunks} chunks < {sequences_needed} required "
            f"(tokens={tokens}, sequence_length={seq_len}). Increase --headroom-sequences."
        )
    if tokens < round_rule_tokens:
        die(f"corpus violates the round rule: {tokens} < {round_rule_tokens}")

    log(
        f"OK: {train_jsonl} satisfies train_steps*gbs*seq_len={round_rule_tokens} "
        f"<= tokens={tokens} and yields {chunks} >= {sequences_needed} chunks"
    )
    print(f"NANOTRON_NPU_CORPUS_DIR={out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
