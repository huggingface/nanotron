#!/bin/bash
# examples/npu/run_config.sh -- generic Ascend NPU training launcher.
#
# Hard rules (identical to docs/ascend_npu_training.md / examples/npu/README.md /
# tests_npu/conftest.py):
#   * Activation: the top-of-file hooks in `run_train.py` / `run_generate.py`
#     also activate on `NANOTRON_DEVICE=npu`; `-m nanotron.npu.entry` remains a
#     compatible entry point (torch.distributed.run uses `-m`).  A bare
#     `import nanotron` does not activate NPU support.
#   * `export NANOTRON_DEVICE=npu` is mandatory; when unset the entry fails fast (no
#     silent downgrade).
#   * The config is **always** a yaml inside the repository (never a /tmp copy):
#     placeholders such as `${NANOTRON_NPU_CKPT_ROOT}` are rendered by
#     `nanotron.npu.entry` itself into a temporary file **outside the repo**
#     (SafeLoader does no environment-variable expansion).
#
# Usage (from any directory):
#   bash examples/npu/run_config.sh <config.yaml> [nproc] [devices] [master_port]
# Examples:
#   bash examples/npu/run_config.sh examples/npu/v1_llama.yaml
#   bash examples/npu/run_config.sh examples/npu/v1_llama.yaml 1 <free card id> <free port>
#
# All three optional arguments are explicit overrides; when omitted they are probed
# on the spot:
#   nproc        omitted -> parsed from yaml `dp * tp * pp * context_parallel_size * expert_parallel_size`;
#                when given explicitly it must match the yaml or the script fails
#                fast (never silently mismatched).
#   devices      omitted -> `NANOTRON_NPU_DEVICES` -> probe the first N usable cards
#                on the host (Health must be OK and `npu-smi info -t proc-mem -i <i>`
#                must show no processes; a card in Alarm state is skipped).
#   master_port  omitted -> `MASTER_PORT` -> bind port 0 and read back a free port.
#
# `--master-addr 127.0.0.1` is always passed explicitly: some hosts cannot resolve
# their hostname and the default torchrun rendezvous would fail.
#
# Escape hatch: `NANOTRON_NPU_ALLOW_UNKNOWN_CHIP=1` is the chip-guard switch of
# `nanotron.npu.entry`; this script does **not** set it on the user's behalf.

set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." >/dev/null 2>&1 && pwd -P)"
cd "$REPO_ROOT"

# shellcheck source=examples/npu/npu_probe.sh
. "$REPO_ROOT/examples/npu/npu_probe.sh"

CONFIG_FILE="${1:?usage: run_config.sh <config.yaml> [nproc] [devices] [master_port]}"
[ -f "$CONFIG_FILE" ] || { echo "[npu] FATAL: config not found: $CONFIG_FILE" >&2; exit 1; }

# (1) world size comes from the yaml (single source of truth); an explicit nproc must equal it.
YAML_WORLD_SIZE="$(npu_yaml_world_size "$CONFIG_FILE")"
if [ -n "${2:-}" ]; then
  if [ "$2" != "$YAML_WORLD_SIZE" ]; then
    echo "[npu] FATAL: nproc=$2 does not match the yaml world size $YAML_WORLD_SIZE" >&2
    echo "[npu]        (dp*tp*pp*cp*ep parsed from $CONFIG_FILE)" >&2
    exit 1
  fi
fi
NPROC="$YAML_WORLD_SIZE"

# (2) cards: env override > positional argument > on-the-spot probing.
DEVICES="${NANOTRON_NPU_DEVICES:-${3:-}}"
if [ -z "$DEVICES" ]; then
  DEVICES="$(npu_probe_cards "$NPROC")"
  echo "[npu] probed $NPROC usable card(s): $DEVICES"
else
  echo "[npu] using explicitly provided cards: $DEVICES"
fi

# (3) port: env override > positional argument > on-the-spot probing.
MASTER_PORT="${MASTER_PORT:-${4:-}}"
if [ -z "$MASTER_PORT" ]; then
  MASTER_PORT="$(npu_probe_port)"
  echo "[npu] probed free master port: $MASTER_PORT"
else
  echo "[npu] using explicitly provided master port: $MASTER_PORT"
fi

# (4) explicit opt-in is mandatory (the entry re-checks it; exported explicitly here for auditability).
export NANOTRON_DEVICE=npu
export PYTHONDONTWRITEBYTECODE=1
export ASCEND_RT_VISIBLE_DEVICES="$DEVICES"

echo "[npu] NANOTRON_DEVICE=$NANOTRON_DEVICE ASCEND_RT_VISIBLE_DEVICES=$ASCEND_RT_VISIBLE_DEVICES"
echo "[npu] entry=python -m nanotron.npu.entry  config=$CONFIG_FILE  nproc=$NPROC  port=$MASTER_PORT"

npu_build_launch_argv "$CONFIG_FILE" "$NPROC" "$DEVICES" "$MASTER_PORT"

# (5) Must go through the NPU-specific entry point (-m nanotron.npu.entry); it delegates to run_train.py in-process.
exec "${NPU_LAUNCH_ARGV[@]}"
