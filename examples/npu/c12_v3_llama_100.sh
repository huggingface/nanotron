#!/bin/bash
# examples/npu/c12_v3_llama_100.sh -- 4-card minimal training (Llama).
#
# HISTORICAL / NOT A SUPPORTED PATH
#   This launcher is a historical sample kept for reference only.  Its config
#   (examples/npu/v3_llama_100.yaml) is known NOT RUNNABLE: fused AdamW + bf16
#   without accumulate_grad_in_fp32: true raises TypeError, and zero_stage: 1
#   + fp32 hits an upstream NotImplementedError on DDP.
#
# Activation: the top-of-file hooks in `run_train.py` / `run_generate.py`
# activate on `NANOTRON_DEVICE=npu`; `-m nanotron.npu.entry` remains a
# compatible entry point (torch.distributed.run uses `-m`).
# `export NANOTRON_DEVICE=npu` is mandatory; a bare `import nanotron` does not
# activate NPU support (missing `flash_attn` raises ModuleNotFoundError).
#
# Historical criterion (not a supported path):
#   NANOTRON_DEVICE=npu ASCEND_RT_VISIBLE_DEVICES=<4 free cards> \
#     python -m torch.distributed.run --nproc_per_node=4 --master-addr 127.0.0.1 \
#       --master-port <free port> -m nanotron.npu.entry --config-file examples/npu/v3_llama_100.yaml
#   -> expected exit code 0 with finite loss; this is no longer a valid success
#      criterion because the config is known NOT RUNNABLE (see above).
# Config world size = dp2 * tp2 * pp1 * cp1 * ep1 = 4.
# Run serially with c13_v4_qwen2_moe.sh: each run probes cards on its own;
# for concurrent runs split cards explicitly with `NANOTRON_NPU_DEVICES`.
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

CONFIG_FILE="examples/npu/v3_llama_100.yaml"
EXPECTED_NPROC=4

YAML_WORLD_SIZE="$(npu_yaml_world_size "$CONFIG_FILE")"
if [ "$YAML_WORLD_SIZE" != "$EXPECTED_NPROC" ]; then
  echo "[npu] FATAL: c12 launcher expects world size $EXPECTED_NPROC but $CONFIG_FILE parses to $YAML_WORLD_SIZE" >&2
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
echo "[npu] c12 config=$CONFIG_FILE nproc=$NPROC port=$MASTER_PORT"

npu_build_launch_argv "$CONFIG_FILE" "$NPROC" "$DEVICES" "$MASTER_PORT"

# (2) Must go through the NPU-specific entry point (-m nanotron.npu.entry).
exec "${NPU_LAUNCH_ARGV[@]}"
