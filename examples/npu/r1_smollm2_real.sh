#!/bin/bash
# examples/npu/r1_smollm2_real.sh -- R1: train the REAL SmolLM2-135M architecture on an
# on-disk corpus, on Ascend NPU.
#
# What is real here (and what is not): the model *architecture* and the *tokenizer* come from
# the local SmolLM2-135M directory; the weights are RANDOMLY INITIALISED (nanotron never loads
# the pretrained tensors) and the corpus is a DETERMINISTIC SYNTHETIC one built by
# examples/npu/make_real_corpus.py from an embedded word list.  This run validates the
# TRAINING PATH (CLM dataset path, optimizer, scheduler, serializer, coverage), not model
# quality.
#
# This is the launcher for examples/npu/r1_smollm2_real.yaml (the only config in this
# directory that is not a toy shape on dummy data).  It:
#   1. exports NANOTRON_DEVICE=npu (the entry point fail-fasts without it);
#   2. resolves / exports the three yaml placeholders
#        NANOTRON_NPU_CKPT_ROOT   -> checkpoint root (default: a fresh temp dir, OUTSIDE the repo)
#        NANOTRON_NPU_CORPUS_DIR  -> corpus dir      (default: a fresh temp dir, OUTSIDE the repo)
#        NANOTRON_NPU_WEIGHTS_DIR -> local weights dir (REQUIRED, no default; must exist)
#      and builds the corpus with examples/npu/make_real_corpus.py, sized from the yaml;
#   3. probes the first N usable NPU cards and a free TCP port;
#   4. fail-fasts when the CLM path is NOT patched (registry entry P59, see below);
#   5. launches
#        python -m torch.distributed.run --nproc_per_node=<N> --master-addr 127.0.0.1 \
#            --master-port <free> -m nanotron.npu.entry \
#            --config-file examples/npu/r1_smollm2_real.yaml
#      -- always the REPOSITORY yaml, never a /tmp copy: `nanotron.npu.entry` renders the
#      `${VAR}` placeholders into a temp file outside the repo itself (SafeLoader does no env
#      expansion, and entry fails fast when a variable is unset);
#   6. tees stdout to a log OUTSIDE the repository;
#   7. runs a post-run SEMANTIC gate on rc == 0 (loss really decreased, zero fused-kernel
#      fallbacks, no Traceback) -- exit code 0 alone is not a pass.
#
# ---------------------------------------------------------------------------
# KNOWN UPSTREAM BREAKAGE -- compensated NPU-side (P59 / P60 / P61), P59 verified by the
# preflight below.  See src/nanotron/npu/patches/data.py (P59/P60/P61) for the full list.
# ---------------------------------------------------------------------------
# Three upstream defects in PUBLIC files block the real-dataset path on EVERY backend; all
# three are compensated by NPU-side registry entries, so this launcher needs NO out-of-repo
# shim of any kind:
#   1. `nanotron.data.processing.clm_process` calls `tokenizer.batch_encode_plus(...)` at
#      `src/nanotron/data/processing.py:65`, and the pinned `transformers==5.12.0` has REMOVED
#      `batch_encode_plus` from `PreTrainedTokenizerBase`.  Compensated by the registry entry
#      **P59** (kind=REPL, target `data/processing.py::clm_process`, applier
#      `nanotron.npu.patches.data`), which replaces that single call with the equivalent
#      `tokenizer(...)` (same kwargs, same `{"input_ids": [[...]]}` shape) and pins the
#      upstream body with `upstream_fingerprint`.
#   2. `run_train.py:170` passes `consumed_train_samples_stage=` while
#      `src/nanotron/data/dataloader.py:276` declares `consumed_train_samples`  ->  **P60**
#      (WRAP-COERCE kwarg alias, chained on top of P37).
#   3. `src/nanotron/trainer.py:576` calls `dataset.get_consumption_stats()` without the
#      `hasattr` guard its neighbour at `:565` has, and only `BlendableDataset` implements it
#      ->  **P61** (WRAP on `_update_dataloader_based_on_training_stages`).
# The compensation is NPU-only on purpose: a CUDA/CPU process keeps the upstream bugs.
# The preflight therefore no longer checks "does the tokenizer still expose
# batch_encode_plus?" (that is now EXPECTED to be False); it checks the applier-level
# truth `nanotron.npu.patches.data.is_applied("P59")` after `bootstrap.install()`, in a
# throwaway process with the same env as the launch.
# Set `NANOTRON_NPU_SKIP_CLM_PREFLIGHT=1` to bypass the guard.
#
# Overrides (all optional):
#   NANOTRON_NPU_CKPT_ROOT        checkpoint root (must be OUTSIDE the repo)
#   NANOTRON_NPU_CORPUS_DIR       corpus dir      (must be OUTSIDE the repo)
#   NANOTRON_NPU_WEIGHTS_DIR      local weights dir holding SmolLM2-135M
#                                 (REQUIRED, no default; must exist)
#   NANOTRON_NPU_LOG_DIR          directory for the tee'd log (must be OUTSIDE the repo)
#   NANOTRON_NPU_DEVICES          pin the card list (skips the card probe)
#   MASTER_PORT                   pin the rendezvous port (skips the port probe)
#   NANOTRON_NPU_TOKENIZER        tokenizer path (default: the yaml's tokenizer_name_or_path)
#   NANOTRON_NPU_PYTHON           interpreter used to launch (default: python3)
#   NANOTRON_NPU_SKIP_SEMANTIC_CHECK=1   bypass the post-run semantic gate (diagnostics only)
#   NANOTRON_NPU_ALLOW_UNKNOWN_CHIP=1   chip-guard escape hatch of nanotron.npu.entry
#                                        (NOT set here -- a launcher must not widen a guard)

set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." >/dev/null 2>&1 && pwd -P)"
cd "$REPO_ROOT"

# shellcheck source=examples/npu/npu_probe.sh
. "$REPO_ROOT/examples/npu/npu_probe.sh"

CONFIG_FILE="examples/npu/r1_smollm2_real.yaml"
[ -f "$CONFIG_FILE" ] || { echo "[r1] FATAL: config not found: $CONFIG_FILE" >&2; exit 1; }

r1_die() { echo "[r1] FATAL: $*" >&2; exit 1; }
r1_log() { echo "[r1] $*" >&2; }

# Refuse any output location inside the repository: checkpoints, corpus and logs are all
# build artefacts and must never land in the working tree.
r1_assert_outside_repo() {
  local label="$1" path="$2"
  case "$path" in
    "$REPO_ROOT"|"$REPO_ROOT"/*)
      r1_die "$label must be OUTSIDE the repository, got $path (repo root: $REPO_ROOT)" ;;
  esac
}

# --------------------------------------------------------------------------- #
# 1. placeholders
# --------------------------------------------------------------------------- #
if [ -z "${NANOTRON_NPU_CKPT_ROOT:-}" ]; then
  NANOTRON_NPU_CKPT_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/nanotron-npu-ckpt-XXXXXX")"
  r1_log "no NANOTRON_NPU_CKPT_ROOT given -> fresh temp dir"
fi
r1_assert_outside_repo "NANOTRON_NPU_CKPT_ROOT" "$NANOTRON_NPU_CKPT_ROOT"
export NANOTRON_NPU_CKPT_ROOT

if [ -z "${NANOTRON_NPU_CORPUS_DIR:-}" ]; then
  NANOTRON_NPU_CORPUS_DIR="$(mktemp -d "${TMPDIR:-/tmp}/nanotron-npu-corpus-XXXXXX")"
  r1_log "no NANOTRON_NPU_CORPUS_DIR given -> fresh temp dir"
fi
r1_assert_outside_repo "NANOTRON_NPU_CORPUS_DIR" "$NANOTRON_NPU_CORPUS_DIR"
export NANOTRON_NPU_CORPUS_DIR

LOG_DIR="${NANOTRON_NPU_LOG_DIR:-$(mktemp -d "${TMPDIR:-/tmp}/nanotron-npu-logs-XXXXXX")}"
r1_assert_outside_repo "NANOTRON_NPU_LOG_DIR" "$LOG_DIR"
mkdir -p "$LOG_DIR"

# --------------------------------------------------------------------------- #
# 1b. local weights dir (the yaml's NANOTRON_NPU_WEIGHTS_DIR placeholder)
# --------------------------------------------------------------------------- #
# `r1_smollm2_real.yaml` spells NO host-absolute path: the weights directory is a
# `${NANOTRON_NPU_WEIGHTS_DIR}` placeholder that `nanotron.npu.entry` substitutes at render
# time.  The caller must name it explicitly (there is no default -- the directory holding
# SmolLM2-135M is a host-local prerequisite).
if [ -z "${NANOTRON_NPU_WEIGHTS_DIR:-}" ]; then
  r1_die "NANOTRON_NPU_WEIGHTS_DIR is not set; export NANOTRON_NPU_WEIGHTS_DIR=<smollm2-135m-dir> (directory holding SmolLM2-135M/)"
fi
export NANOTRON_NPU_WEIGHTS_DIR
[ -d "$NANOTRON_NPU_WEIGHTS_DIR" ] || r1_die \
  "NANOTRON_NPU_WEIGHTS_DIR does not exist: $NANOTRON_NPU_WEIGHTS_DIR (the yaml placeholder would render to a missing path)"
[ -d "$NANOTRON_NPU_WEIGHTS_DIR/SmolLM2-135M" ] || r1_die \
  "missing weights: $NANOTRON_NPU_WEIGHTS_DIR/SmolLM2-135M (the yaml's tokenizer_name_or_path)"

r1_log "NANOTRON_NPU_CKPT_ROOT=$NANOTRON_NPU_CKPT_ROOT"
r1_log "NANOTRON_NPU_CORPUS_DIR=$NANOTRON_NPU_CORPUS_DIR"
r1_log "NANOTRON_NPU_WEIGHTS_DIR=$NANOTRON_NPU_WEIGHTS_DIR"
r1_log "log dir=$LOG_DIR"

# --------------------------------------------------------------------------- #
# 2. tokenizer (from the yaml, so it can never drift from the config)
# --------------------------------------------------------------------------- #
TOKENIZER="${NANOTRON_NPU_TOKENIZER:-}"
if [ -z "$TOKENIZER" ]; then
  TOKENIZER="$("$NPU_PROBE_PYTHON" - "$CONFIG_FILE" <<'PY'
import os
import sys

import yaml

with open(sys.argv[1], encoding="utf-8") as fh:
    cfg = yaml.load(fh, Loader=yaml.SafeLoader)

# SafeLoader does NO environment expansion, and this yaml deliberately carries no
# host-absolute path -- expand the ${VAR} placeholder(s) the launcher just exported.
value = (cfg.get("tokenizer") or {}).get("tokenizer_name_or_path") or ""
print(os.path.expandvars(value))
PY
)" || TOKENIZER=""
fi
[ -n "$TOKENIZER" ] || r1_die "could not resolve tokenizer_name_or_path from $CONFIG_FILE"
case "$TOKENIZER" in
  *'${'*) r1_die "tokenizer_name_or_path still contains an unexpanded placeholder: $TOKENIZER (export NANOTRON_NPU_WEIGHTS_DIR)" ;;
esac
r1_log "tokenizer=$TOKENIZER"

# --------------------------------------------------------------------------- #
# 3. corpus (deterministic, offline, sized from the yaml)
# --------------------------------------------------------------------------- #
r1_log "building the corpus with examples/npu/make_real_corpus.py"
"$NPU_PROBE_PYTHON" examples/npu/make_real_corpus.py \
  --config "$CONFIG_FILE" \
  --tokenizer "$TOKENIZER" \
  --out-dir "$NANOTRON_NPU_CORPUS_DIR"

# --------------------------------------------------------------------------- #
# 4. cards / port / world size
# --------------------------------------------------------------------------- #
NPROC="$(npu_yaml_world_size "$CONFIG_FILE")"
r1_log "world size from $CONFIG_FILE = $NPROC"

DEVICES="${NANOTRON_NPU_DEVICES:-}"
if [ -z "$DEVICES" ]; then
  DEVICES="$(npu_probe_cards "$NPROC")"
  r1_log "probed $NPROC usable card(s): $DEVICES"
else
  r1_log "using NANOTRON_NPU_DEVICES=$DEVICES"
fi

MASTER_PORT="${MASTER_PORT:-}"
if [ -z "$MASTER_PORT" ]; then
  MASTER_PORT="$(npu_probe_port)"
  r1_log "probed free master port: $MASTER_PORT"
else
  r1_log "using MASTER_PORT=$MASTER_PORT"
fi

# --------------------------------------------------------------------------- #
# 5. preflight: the CLM path must be patched (P59) before a card is burned
# --------------------------------------------------------------------------- #
# `nanotron.data.processing.clm_process` calls `tokenizer.batch_encode_plus(...)` at
# `src/nanotron/data/processing.py:65`, and the pinned `transformers==5.12.0` has REMOVED
# `batch_encode_plus` from `PreTrainedTokenizerBase`.  The NPU package compensates that
# upstream breakage with the **registry entry P59** (kind=REPL on
# `data/processing.py::clm_process`, applier `nanotron.npu.patches.data`): it replaces the
# single `tokenizer.batch_encode_plus(...)` call with the equivalent `tokenizer(...)`.
# So the correct preflight is no longer "does the tokenizer still expose
# batch_encode_plus?" (that is now expected to be False) but "is P59 really live after
# `bootstrap.install()`?" -- an applier-level truth check, not a registry-level claim.
# The probe runs in a THROWAWAY process with the same env as the launch (device opt-in,
# card list), so it can never half-activate the run that follows.
# Set `NANOTRON_NPU_SKIP_CLM_PREFLIGHT=1` to bypass the guard.
if [ "${NANOTRON_NPU_SKIP_CLM_PREFLIGHT:-0}" = "1" ]; then
  r1_log "WARNING: NANOTRON_NPU_SKIP_CLM_PREFLIGHT=1 -- skipping the P59 preflight"
else
  r1_log "preflight: is P59 (clm_process REPL) live after bootstrap.install()?"
  if ! NANOTRON_DEVICE=npu ASCEND_RT_VISIBLE_DEVICES="$DEVICES" "$NPU_PROBE_PYTHON" - <<'PY'
import sys

from nanotron.npu import bootstrap
from nanotron.npu.patches import data as npu_data

bootstrap.require_explicit_opt_in()
bootstrap.install()

if not npu_data.is_applied("P59"):
    print(
        "[r1] FAIL: P59 (data/processing.py::clm_process REPL) is NOT applied after "
        "bootstrap.install().\n"
        "[r1]       transformers 5.12 removed `batch_encode_plus`, which "
        "src/nanotron/data/processing.py:65 still calls, so the real-dataset path raises "
        "AttributeError before the first optimizer step.\n"
        "[r1]       Check that `nanotron.npu.patches.data` is importable and that the "
        "bootstrap did not skip the applier (nanotron.npu.coverage reports it as "
        "L2 not-applied).\n"
        "[r1]       Set NANOTRON_NPU_SKIP_CLM_PREFLIGHT=1 to bypass this guard.",
        file=sys.stderr,
    )
    raise SystemExit(1)

print("[r1] preflight OK: P59 is applied (clm_process uses tokenizer(...) instead of batch_encode_plus)")
PY
  then
    r1_die "preflight failed -- refusing to start a run that cannot reach step 1"
  fi
fi

# --------------------------------------------------------------------------- #
# 6. launch (repository yaml, NPU entry point, log OUTSIDE the repo)
# --------------------------------------------------------------------------- #
export NANOTRON_DEVICE=npu
export PYTHONDONTWRITEBYTECODE=1
export ASCEND_RT_VISIBLE_DEVICES="$DEVICES"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

LOG_FILE="$LOG_DIR/r1_smollm2_real.$(date +%Y%m%d_%H%M%S).log"
r1_log "NANOTRON_DEVICE=$NANOTRON_DEVICE ASCEND_RT_VISIBLE_DEVICES=$ASCEND_RT_VISIBLE_DEVICES"
r1_log "config=$CONFIG_FILE nproc=$NPROC port=$MASTER_PORT"
r1_log "log=$LOG_FILE"

npu_build_launch_argv "$CONFIG_FILE" "$NPROC" "$DEVICES" "$MASTER_PORT"

set +e
"${NPU_LAUNCH_ARGV[@]}" 2>&1 | tee "$LOG_FILE"
rc=${PIPESTATUS[0]}
set -e

# --------------------------------------------------------------------------- #
# 7. semantic gate: exit code 0 alone is NOT a pass
# --------------------------------------------------------------------------- #
# A driver that records the run status from the process exit code would file a run that
# never trained (or that silently fell back to torch) as `pass`.  So on rc == 0 this
# launcher additionally asserts, from the tee'd log:
#   * the loss curve really decreased (first lm_loss > last lm_loss, >= 2 samples);
#   * zero fused-kernel fallbacks were taken (the `record_fallback` WARNING line), i.e. the
#     run stayed on the fused NPU kernels (strict mode already aborts, this catches a run
#     launched with NANOTRON_NPU_FUSED_FALLBACK=record);
#   * no Traceback was logged.
# Any violation exits non-zero, so a driver can never record it as pass.
# Set `NANOTRON_NPU_SKIP_SEMANTIC_CHECK=1` to bypass (diagnostics only).
if [ "$rc" -ne 0 ]; then
  r1_log "exit=$rc log=$LOG_FILE"
  exit "$rc"
fi

if [ "${NANOTRON_NPU_SKIP_SEMANTIC_CHECK:-0}" = "1" ]; then
  r1_log "WARNING: NANOTRON_NPU_SKIP_SEMANTIC_CHECK=1 -- skipping the post-run semantic gate"
else
  r1_log "semantic gate: loss decreased? zero fused-kernel fallbacks? no Traceback?"
  if ! "$NPU_PROBE_PYTHON" - "$LOG_FILE" <<'PY'
import re
import sys

path = sys.argv[1]
loss_re = re.compile(r"lm_loss:\s*([0-9]+(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?)")
FALLBACK_MARKER = "fused kernel not used, torch fallback taken"

losses = []
fallbacks = 0
tracebacks = 0
with open(path, encoding="utf-8", errors="replace") as fh:
    for line in fh:
        match = loss_re.search(line)
        if match:
            losses.append(float(match.group(1)))
        if FALLBACK_MARKER in line:
            fallbacks += 1
        if line.startswith("Traceback (most recent call last)"):
            tracebacks += 1

problems = []
if len(losses) < 2:
    problems.append("fewer than 2 lm_loss samples in the log (%d) -- the run did not train" % len(losses))
elif not losses[-1] < losses[0]:
    problems.append("lm_loss did NOT decrease: first=%s last=%s" % (losses[0], losses[-1]))
if fallbacks:
    problems.append("%d fused-kernel fallback(s) were taken (strict mode must have none)" % fallbacks)
if tracebacks:
    problems.append("%d Traceback(s) in the log" % tracebacks)

print("[r1] semantic gate: lm_loss samples=%d first=%s last=%s fallbacks=%d tracebacks=%d"
      % (len(losses), losses[0] if losses else None, losses[-1] if losses else None,
         fallbacks, tracebacks))
for problem in problems:
    print("[r1] FAIL: " + problem, file=sys.stderr)
raise SystemExit(1 if problems else 0)
PY
  then
    r1_die "post-run semantic gate failed -- exit code 0 is not a pass (log: $LOG_FILE)"
  fi
fi

r1_log "exit=0 log=$LOG_FILE"
exit 0
