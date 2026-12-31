#!/bin/bash
# examples/npu/c13_v4_qwen2_moe.sh -- 4-card Qwen2-MoE (EP=1).
#
# HISTORICAL / NOT A SUPPORTED PATH
#   Historical 4-card Qwen2-MoE sample (axis: 4 cards, unverified; EP>1
#   training is unverified).  Kept for reference only.
#
# Activation: the top-of-file hooks in `run_train.py` / `run_generate.py`
# activate on `NANOTRON_DEVICE=npu`; `-m nanotron.npu.entry` remains a
# compatible entry point (torch.distributed.run uses `-m`).
# `export NANOTRON_DEVICE=npu` is mandatory; a bare `import nanotron` does not
# activate NPU support.
#
# Historical criterion (not a supported path): same shape as c12_v3_llama_100.sh
#   (4 cards), with the config switched to v4_qwen2_moe.yaml and
#   **expert_parallel_size = 1** (EP>1 training is unverified).  This is a
#   historical description, not a supported success criterion.
# Run serially with c12_v3_llama_100.sh (each run probes cards on its own; for
# concurrent runs split cards explicitly with `NANOTRON_NPU_DEVICES`).
#
# Cards / ports are no longer hardcoded defaults:
#   * cards: `NANOTRON_NPU_DEVICES` overrides, otherwise probe the first 4 usable
#     cards on the host (Health must be OK and `npu-smi info -t proc-mem -i <i>`
#     must show no processes; a card in Alarm state is skipped).
#   * port: `MASTER_PORT` overrides, otherwise bind port 0 and read back a free port.
#   * nproc: parsed from the yaml `dp*tp*pp*cp*ep` and cross-checked against the 4
#     declared by this script; mismatch fails fast.

set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." >/dev/null 2>&1 && pwd -P)"
cd "$REPO_ROOT"

# shellcheck source=examples/npu/npu_probe.sh
. "$REPO_ROOT/examples/npu/npu_probe.sh"

CONFIG_FILE="examples/npu/v4_qwen2_moe.yaml"
EXPECTED_NPROC=4

YAML_WORLD_SIZE="$(npu_yaml_world_size "$CONFIG_FILE")"
if [ "$YAML_WORLD_SIZE" != "$EXPECTED_NPROC" ]; then
  echo "[npu] FATAL: c13 launcher expects world size $EXPECTED_NPROC but $CONFIG_FILE parses to $YAML_WORLD_SIZE" >&2
  exit 1
fi
NPROC="$YAML_WORLD_SIZE"

DEVICES="${NANOTRON_NPU_DEVICES:-}"
if [ -z "$DEVICES" ]; then
  DEVICES="$(npu_probe_cards "$NPROC")"
  echo "[npu] probed $NPROC usable card(s): $DEVICES"
else
  echo "[npu] using NANOTRON_NPU_DEVICES=$DEVICES"
fi

MASTER_PORT="${MASTER_PORT:-}"
if [ -z "$MASTER_PORT" ]; then
  MASTER_PORT="$(npu_probe_port)"
  echo "[npu] probed free master port: $MASTER_PORT"
else
  echo "[npu] using MASTER_PORT=$MASTER_PORT"
fi

# (1) Explicit opt-in is mandatory.
export NANOTRON_DEVICE=npu
export PYTHONDONTWRITEBYTECODE=1
export ASCEND_RT_VISIBLE_DEVICES="$DEVICES"

echo "[npu] NANOTRON_DEVICE=$NANOTRON_DEVICE ASCEND_RT_VISIBLE_DEVICES=$ASCEND_RT_VISIBLE_DEVICES"
echo "[npu] c13 config=$CONFIG_FILE nproc=$NPROC port=$MASTER_PORT (EP=1)"

npu_build_launch_argv "$CONFIG_FILE" "$NPROC" "$DEVICES" "$MASTER_PORT"

# (2) Must go through the NPU-specific entry point (-m nanotron.npu.entry).
exec "${NPU_LAUNCH_ARGV[@]}"
