#!/usr/bin/env bash
# examples/npu/npu_probe.sh -- runtime card / port / world-size probe shared by the NPU
# launchers in this directory.
#
# This file is SOURCED, never executed:
#
#     . "$(dirname -- "${BASH_SOURCE[0]}")/npu_probe.sh"
#
# Why a shared file: the probe is the part that must not drift.  Four launchers each carrying
# their own copy of "is this card free?" / "which port is free?" is exactly how a stale
# hardcoded default comes back.
#
# What it provides
# ----------------
#   npu_yaml_world_size <yaml>     -> prints dp*tp*pp*cp*ep parsed from the yaml, or fails
#   npu_probe_cards <n>            -> prints the first <n> USABLE card ids, comma separated
#   npu_probe_port                 -> prints a free TCP port (bind :0, read it back, close)
#   npu_build_launch_argv <yaml> <nproc> <devices> <port> [extra args...]
#                                   -> fills the NPU_LAUNCH_ARGV array with
#                                      python -m torch.distributed.run ... -m nanotron.npu.entry
#                                         --config-file <repo yaml>
#
# What "usable" means for a card
# ------------------------------
#   * its Health column in `npu-smi info` is exactly `OK` (a card in `Alarm` state is
#     skipped, never used);
#   * `npu-smi info -t proc-mem -i <id>` reports no process.  If that command fails or
#     produces no output the card is treated as BUSY (conservative: we would rather run out
#     of cards and fail fast than start a job on a card somebody else is using).
#
# Overrides
# ---------
#   NANOTRON_NPU_DEVICES   pin the card list (skips the card probe entirely)
#   MASTER_PORT            pin the rendezvous port (skips the port probe)
#   NANOTRON_NPU_PYTHON    interpreter used to launch (default: python3)
#
# Notes
# -----
#   * The config is ALWAYS the repository yaml -- never a /tmp copy.  `nanotron.npu.entry`
#     renders the `${VAR}` placeholders into a temp file outside the repo itself.
#   * `NANOTRON_NPU_ALLOW_UNKNOWN_CHIP=1` is the chip-guard escape hatch of
#     `nanotron.npu.entry`; it is NOT set here (a launcher must not silently widen a guard).

# shellcheck shell=bash

if [ -n "${_NANOTRON_NPU_PROBE_SH_LOADED:-}" ]; then
  return 0 2>/dev/null || true
fi
_NANOTRON_NPU_PROBE_SH_LOADED=1

NPU_PROBE_PYTHON="${NANOTRON_NPU_PYTHON:-python3}"

#: filled by npu_build_launch_argv
NPU_LAUNCH_ARGV=()

_npu_log() { printf '[npu] %s\n' "$*" >&2; }
_npu_die() { printf '[npu] FATAL: %s\n' "$*" >&2; return 1; }

# --------------------------------------------------------------------------- #
# world size from the yaml (dp * tp * pp * context_parallel_size * expert_parallel_size)
# --------------------------------------------------------------------------- #
npu_yaml_world_size() {
  local yaml="$1"
  [ -f "$yaml" ] || { _npu_die "config not found: $yaml"; return 1; }

  local ws=""
  ws="$(awk '
    BEGIN { inblk=0; dp=tp=pp=cp=ep=-1 }
    /^parallelism:[[:space:]]*$/ { inblk=1; next }
    inblk && /^[^[:space:]]/ { inblk=0 }
    inblk {
      line=$0
      sub(/^[[:space:]]+/, "", line)
      if (line == "" || line ~ /^#/) next
      key=line
      sub(/:.*$/, "", key)
      val=line
      sub(/^[^:]*:[[:space:]]*/, "", val)
      sub(/[[:space:]]*#.*$/, "", val)
      gsub(/[[:space:]]/, "", val)
      if (key == "dp") dp = val + 0
      else if (key == "tp") tp = val + 0
      else if (key == "pp") pp = val + 0
      else if (key == "context_parallel_size") cp = val + 0
      else if (key == "expert_parallel_size") ep = val + 0
    }
    END {
      if (dp < 0 || tp < 0 || pp < 0 || cp < 0 || ep < 0) { print "MISSING"; exit }
      printf "%d\n", dp * tp * pp * cp * ep
    }
  ' "$yaml")" || ws=""

  if [ -z "$ws" ] || [ "$ws" = "MISSING" ]; then
    _npu_die "could not read dp/tp/pp/context_parallel_size/expert_parallel_size from $yaml"
    return 1
  fi
  if [ "$ws" -le 0 ] 2>/dev/null; then
    _npu_die "world size parsed from $yaml is not positive: $ws"
    return 1
  fi
  printf '%s\n' "$ws"
}

# --------------------------------------------------------------------------- #
# usable cards
# --------------------------------------------------------------------------- #
_npu_card_health_rows() {
  # "<npu_id> <health>" for every card row of the `npu-smi info` main table.
  #
  # Table shape (fields split on '|'):
  #   | 0     910B3               | OK            | 95.2   32   0 / 0     |  <- card row
  #   | 0                         | 0000:C1:00.0  | 0      0 / 0  ...    |  <- continuation
  #   | NPU   Name                | Health        | Power(W) ...         |  <- header
  #
  # A card row is therefore: "$2 starts with the numeric card id" AND "$3 is a purely
  # alphabetic health word".  The continuation row fails the second test (its $3 is a
  # bus-id), the header rows fail the first (their $2 starts with a letter), and the
  # process table rows fail the second (their $3 is a pid).
  # `[[:space:]]` (not `[ \t]`) is used on purpose: this host's awk does not expand `\t`
  # inside a bracket expression.
  npu-smi info 2>/dev/null </dev/null | awk -F'|' '
    NF >= 4 {
      a=$2; b=$3;
      gsub(/^[[:space:]]+/, "", a); gsub(/[[:space:]]+$/, "", a);
      gsub(/^[[:space:]]+/, "", b); gsub(/[[:space:]]+$/, "", b);
      id = a; sub(/[^0-9].*$/, "", id);
      if (id != "" && b ~ /^[A-Za-z]+$/) print id, b;
    }'
}

_npu_card_has_process() {
  # 0 (true) when the card reports at least one process, or when we cannot tell.
  local id="$1" out rc=0
  out="$(npu-smi info -t proc-mem -i "$id" 2>/dev/null </dev/null)" || rc=$?
  if [ "$rc" -ne 0 ] || [ -z "$out" ]; then
    _npu_log "card $id: proc-mem probe failed (rc=$rc) -> treated as BUSY"
    return 0
  fi
  case "$out" in
    *"No process in device"*) return 1 ;;
    *) return 0 ;;
  esac
}

npu_probe_cards() {
  local need="$1"
  case "$need" in
    ''|*[!0-9]*) _npu_die "npu_probe_cards needs a positive integer, got '$need'"; return 1 ;;
  esac
  [ "$need" -gt 0 ] || { _npu_die "npu_probe_cards needs a positive integer, got '$need'"; return 1; }

  local rows=""
  rows="$(_npu_card_health_rows)" || rows=""
  if [ -z "$rows" ]; then
    _npu_die "npu-smi info produced no card rows -- is this an Ascend host with npu-smi on PATH?"
    return 1
  fi

  local picked="" id health count=0
  while read -r id health; do
    [ -n "$id" ] || continue
    if [ "$health" != "OK" ]; then
      _npu_log "card $id skipped: Health=$health (not OK)"
      continue
    fi
    if _npu_card_has_process "$id"; then
      _npu_log "card $id skipped: a process is already on it"
      continue
    fi
    if [ -z "$picked" ]; then picked="$id"; else picked="$picked,$id"; fi
    count=$((count + 1))
    if [ "$count" -ge "$need" ]; then break; fi
  done <<<"$rows"

  if [ "$count" -lt "$need" ]; then
    _npu_die "need $need usable NPU card(s) but only $count are free+healthy (override with NANOTRON_NPU_DEVICES)"
    return 1
  fi
  printf '%s\n' "$picked"
}

# --------------------------------------------------------------------------- #
# free TCP port
# --------------------------------------------------------------------------- #
npu_probe_port() {
  local port=""
  port="$("$NPU_PROBE_PYTHON" - <<'PY' 2>/dev/null
import socket

sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
try:
    sock.bind(("127.0.0.1", 0))
    print(sock.getsockname()[1])
finally:
    sock.close()
PY
)" || port=""
  if [ -z "$port" ]; then
    _npu_die "could not obtain a free TCP port via $NPU_PROBE_PYTHON (override with MASTER_PORT)"
    return 1
  fi
  printf '%s\n' "$port"
}

# --------------------------------------------------------------------------- #
# launch argv
# --------------------------------------------------------------------------- #
npu_build_launch_argv() {
  local config="$1" nproc="$2" devices="$3" port="$4"
  shift 4
  NPU_LAUNCH_ARGV=(
    "$NPU_PROBE_PYTHON" -m torch.distributed.run
    "--nproc_per_node=$nproc"
    --master-addr 127.0.0.1
    --master-port "$port"
    -m nanotron.npu.entry
    --config-file "$config"
  )
  if [ "$#" -gt 0 ]; then
    NPU_LAUNCH_ARGV+=("$@")
  fi
}
