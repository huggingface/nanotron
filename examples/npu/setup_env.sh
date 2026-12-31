#!/usr/bin/env bash
# examples/npu/setup_env.sh -- rebuild the Ascend NPU training venv, offline, in one pass.
#
# Properties (all load-bearing):
#   * FAIL-FAST    -- `VENV` must be exported (no default: the old default pointed at a deleted
#                    venv, and `python -m venv <missing path>` creates it silently), an existing
#                    non-empty target is refused unless explicitly authorised, and the whole
#                    closure must resolve OFFLINE (`pip install --dry-run`) BEFORE a single
#                    byte of venv is created.  Nothing half-built is ever left behind.
#   * SINGLE-PASS  -- one invocation goes precheck -> venv -> wheels -> closure ->
#                    triton_ascend -> editable nanotron -> selfcheck.  No interactive steps,
#                    no retries.
#   * OFFLINE      -- `PIP_NO_INDEX=1` + `--no-index` + `--find-links` only; nothing is ever
#                    fetched from PyPI.
#
# What this script deliberately does NOT do:
#   * it never installs `triton` (see requirements-npu.txt header 3);
#   * it never runs `pip uninstall` on `triton` / `triton_ascend` -- the two distributions
#     CO-OWN files under `site-packages/triton/`, so uninstalling one deletes files the
#     other still needs (and `pip` would happily do it);
#   * it never regenerates requirements-npu.txt from the venv (the pins are the source of
#     truth, not the other way round);
#   * it never touches the repository except `rm -rf src/nanotron.egg-info` (a build
#     artefact that the editable install regenerates) -- before AND after the install;
#   * it never guesses a venv path, and never writes into a venv it was not pointed at.
#
# Overridable by environment:
#   VENV                          venv to build   **REQUIRED, no default** (see section 0)
#   NANOTRON_NPU_ALLOW_EXISTING_VENV
#                                 set to `1` to allow installing on top of an existing,
#                                 non-empty VENV (see the risk note in section 0)
#   WH                            primary wheelhouse **REQUIRED, no default**; must ship
#                                 torch-2.14.0+cpu / torch_npu-2.14.0 / triton_ascend-3.2.1
#                                 (NANOTRON_NPU_WHEELHOUSE is accepted as an alias)
#   WH2                           secondary wheelhouse **OPTIONAL** (unset = not searched)
#   ASCEND_HOME_PATH              CANN toolkit install dir **REQUIRED, no default**;
#                                 the 4 PYTHONPATH entries and 4 LD_LIBRARY_PATH dirs are
#                                 derived from it
#   NANOTRON_NPU_CANN_PYTHONPATH  optional explicit override for the 4 PYTHONPATH entries
#                                 (colon-separated; used verbatim instead of derivation)
#   NANOTRON_NPU_LD_LIBRARY_PATH  optional explicit override for the 4 LD_LIBRARY_PATH dirs
#                                 (colon-separated; used verbatim instead of derivation)
#   ASCEND_DRIVER_HOME            driver install dir (optional; default: <parent of
#                                 ASCEND_HOME_PATH>/driver)
#   NANOTRON_NPU_BASE_PYTHON      interpreter used to CREATE the venv (default python3)
#   NANOTRON_NPU_ENV_FINGERPRINT_OUT
#                                 absolute path OUTSIDE the repo for a JSON env fingerprint
#                                 (forwarded to selfcheck_env.py)
#
# Usage (from anywhere):
#   export VENV=<a fresh, non-existent path>     # required -- the script refuses to guess
#   export WH=<wheelhouse>                       # required -- the script refuses to guess
#   export ASCEND_HOME_PATH=<cann-install-dir>   # required -- the script refuses to guess
#   bash examples/npu/setup_env.sh

set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." >/dev/null 2>&1 && pwd -P)"
cd "$REPO_ROOT"

# `VENV` and `WH` have NO default on purpose -- see section 0 (VENV) and the primary
# wheelhouse section below.
VENV="${VENV:-}"
WH="${WH:-${NANOTRON_NPU_WHEELHOUSE:-}}"
WH2="${WH2:-}"
BASE_PYTHON="${NANOTRON_NPU_BASE_PYTHON:-python3}"

log() { printf '[setup_env] %s\n' "$*"; }
die() { printf '[setup_env] FATAL: %s\n' "$*" >&2; exit 1; }

# die() with an actionable, multi-line explanation (one indented line per hint).
fatal() {
  printf '[setup_env] FATAL: %s\n' "$1" >&2
  shift
  local _hint
  for _hint in "$@"; do
    printf '[setup_env]   %s\n' "$_hint" >&2
  done
  exit 1
}

# --------------------------------------------------------------------------- #
# 0. pre-flight: VENV must be exported explicitly; an existing non-empty target is refused
# --------------------------------------------------------------------------- #
# WHY THERE IS NO DEFAULT ANY MORE
#   A hard-coded default venv path goes stale as soon as that directory is deleted, and
#   `python -m venv <missing path>` creates that path (missing parents included) without
#   complaining, exit code 0.  So an invocation that simply forgot `export VENV` did not fail:
#   it silently built a brand-new multi-GB venv on a stale path and installed the whole
#   closure (torch / torch_npu / requirements-npu.txt / triton_ascend / editable nanotron)
#   into it.  A recipe that writes gigabytes to a path nobody asked for is not reproducible,
#   so the default is gone and `VENV` is mandatory.
#
# WHY AN EXISTING, NON-EMPTY TARGET IS REFUSED
#   A populated venv may carry live NPU evidence.  Pointing `VENV` at it (or at any other
#   populated venv) and re-running would install on top of live evidence.  A non-empty target
#   is therefore a hard error; an EMPTY directory is fine (`python -m venv` fills it), and a
#   missing path is fine (that is the normal case).
#
# RISK OF `NANOTRON_NPU_ALLOW_EXISTING_VENV=1`
#   `python -m venv` does NOT wipe the target: every pip step below then runs against whatever
#   is already installed there.  The result can be a venv that MIXES two closures -- e.g. an
#   upstream `triton` distribution sitting next to `triton_ascend` -- and `selfcheck_env.py`
#   can still pass on it.  Only use it on a venv you are willing to mutate; a fresh path is
#   always the safer choice.
if [ -z "$VENV" ]; then
  fatal "VENV is not exported -- refusing to guess a venv path." \
    "This script used to default to a venv that has since been DELETED, and" \
    "'python -m venv <missing path>' creates it silently (parents included)." \
    "There is no default any more: a multi-GB closure must never land on a path" \
    "the caller did not name." \
    "" \
    "Export it explicitly, e.g.:" \
    "  export VENV=<venv>" \
    "  bash examples/npu/setup_env.sh"
fi
log "VENV=$VENV"

if [ -e "$VENV" ] && [ ! -d "$VENV" ]; then
  fatal "VENV exists but is not a directory: $VENV" \
    "Point VENV at a directory (or at a path that does not exist yet)."
fi

if [ -d "$VENV" ] && [ -n "$(ls -A -- "$VENV" 2>/dev/null)" ]; then
  if [ "${NANOTRON_NPU_ALLOW_EXISTING_VENV:-}" != "1" ]; then
    fatal "VENV already exists and is not empty: $VENV" \
      "Refusing to install on top of it -- it may be a live evidence venv." \
      "" \
      "Either point VENV at a fresh, non-existent path:" \
      "  export VENV=<venv>" \
      "or authorise reusing this one explicitly:" \
      "  export NANOTRON_NPU_ALLOW_EXISTING_VENV=1" \
      "" \
      "RISK of that switch: 'python -m venv' does NOT wipe the target, so every pip" \
      "step below runs against what is already installed; the result can mix two" \
      "closures (e.g. an upstream 'triton' distribution next to triton_ascend) and" \
      "selfcheck_env.py can still pass on it."
  fi
  log "WARNING: reusing the existing, non-empty venv $VENV (NANOTRON_NPU_ALLOW_EXISTING_VENV=1)"
fi

# --------------------------------------------------------------------------- #
# primary wheelhouse -- REQUIRED, no built-in default
# --------------------------------------------------------------------------- #
# The wheelhouse is an EXTERNAL prerequisite: it is not vendored and may live anywhere on
# the host (or be archived/moved out of band).  A hard-coded default path goes stale as soon
# as it moves, so the caller must name it explicitly in `WH` (or its alias
# NANOTRON_NPU_WHEELHOUSE).
#
# The given directory must really ship the three load-bearing wheels (torch +cpu, torch_npu,
# triton_ascend) -- a directory that merely exists but holds a different closure (e.g. a
# "minimal" wheelhouse whose versions do not satisfy requirements-npu.txt) is rejected
# instead of silently producing a venv that selfcheck_env.py would fail.
_wh_ships_load_bearing_wheels() {
  local dir="$1"
  [ -d "$dir" ] || return 1
  compgen -G "$dir/torch-2.14.0+cpu-*.whl"    >/dev/null || return 1
  compgen -G "$dir/torch_npu-2.14.0-*.whl"    >/dev/null || return 1
  compgen -G "$dir/triton_ascend-3.2.1-*.whl" >/dev/null || return 1
  return 0
}

if [ -z "$WH" ]; then
  fatal "WH is not set -- refusing to guess a primary wheelhouse path." \
    "Export WH (or NANOTRON_NPU_WHEELHOUSE) to a directory that ships the three" \
    "load-bearing wheels (torch-2.14.0+cpu-*.whl, torch_npu-2.14.0-*.whl," \
    "triton_ascend-3.2.1-*.whl), e.g.:" \
    "  export WH=<wheelhouse>" \
    "  bash examples/npu/setup_env.sh"
fi

[ -d "$WH" ] || fatal "primary wheelhouse not found: $WH" \
  "Point WH at an existing directory, e.g.:" \
  "  export WH=<wheelhouse>"

_wh_ships_load_bearing_wheels "$WH" || fatal "primary wheelhouse lacks the load-bearing wheels: $WH" \
  "Expected in WH (glob):" \
  "  torch-2.14.0+cpu-*.whl" \
  "  torch_npu-2.14.0-*.whl" \
  "  triton_ascend-3.2.1-*.whl" \
  "Point WH at a complete wheelhouse."
export WH
log "primary wheelhouse: $WH"

# --------------------------------------------------------------------------- #
# 0.5 offline / hermetic pip + no .pyc litter
# --------------------------------------------------------------------------- #
export PIP_NO_INDEX=1
export PIP_DISABLE_PIP_VERSION_CHECK=1
export PIP_NO_INPUT=1
export PYTHONDONTWRITEBYTECODE=1

# --------------------------------------------------------------------------- #
# 1. CANN environment -- derived from ASCEND_HOME_PATH, fail fast when absent
# --------------------------------------------------------------------------- #
# There is NO built-in CANN install path: the caller names the toolkit directory in
# ASCEND_HOME_PATH, e.g. `export ASCEND_HOME_PATH=<cann-install-dir>`.
#
# PYTHONPATH: 4 entries derived from ASCEND_HOME_PATH (parent = dirname(ASCEND_HOME_PATH)):
#   $ASCEND_HOME_PATH/python/site-packages
#   $ASCEND_HOME_PATH/opp/built-in/op_impl/ai_core/tbe
#   <parent>/ascend-toolkit/latest/python/site-packages
#   <parent>/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe
#
# LD_LIBRARY_PATH: these 4 directories are the LOAD-BEARING variable for `import torch_npu`
# (libascendcl / libhccl / the driver runtime).  A venv with a perfect pip closure still
# fails at `import torch_npu` when they are missing:
#   $ASCEND_HOME_PATH/lib64
#   $ASCEND_DRIVER_HOME/lib64
#   $ASCEND_DRIVER_HOME/lib64/common
#   $ASCEND_DRIVER_HOME/lib64/driver
# where ASCEND_DRIVER_HOME defaults to <parent>/driver.
#
# Explicit override: when NANOTRON_NPU_CANN_PYTHONPATH / NANOTRON_NPU_LD_LIBRARY_PATH are set
# (non-empty, colon-separated), those lists are used verbatim instead of the derivation
# (every entry is still checked to exist).
if [ -z "${ASCEND_HOME_PATH:-}" ]; then
  fatal "ASCEND_HOME_PATH is not set -- refusing to guess a CANN install path." \
    "Export it explicitly, e.g.:" \
    "  export ASCEND_HOME_PATH=<cann-install-dir>" \
    "  bash examples/npu/setup_env.sh"
fi
ASCEND_HOME_PATH="${ASCEND_HOME_PATH%/}"
[ -n "$ASCEND_HOME_PATH" ] || ASCEND_HOME_PATH="/"
[ -d "$ASCEND_HOME_PATH" ] || fatal "ASCEND_HOME_PATH does not exist: $ASCEND_HOME_PATH" \
  "Point ASCEND_HOME_PATH at the CANN toolkit install directory."
export ASCEND_HOME_PATH

_ascend_parent="$(dirname -- "$ASCEND_HOME_PATH")"
ASCEND_DRIVER_HOME="${ASCEND_DRIVER_HOME:-$_ascend_parent/driver}"
if [ "$ASCEND_DRIVER_HOME" != "/" ]; then
  ASCEND_DRIVER_HOME="${ASCEND_DRIVER_HOME%/}"
fi
export ASCEND_DRIVER_HOME

CANN_PYTHONPATH_ENTRIES=()
if [ -n "${NANOTRON_NPU_CANN_PYTHONPATH:-}" ]; then
  IFS=: read -r -a _raw_paths <<<"$NANOTRON_NPU_CANN_PYTHONPATH"
  for p in "${_raw_paths[@]}"; do
    if [ -n "$p" ]; then CANN_PYTHONPATH_ENTRIES+=("$p"); fi
  done
  unset _raw_paths
  [ "${#CANN_PYTHONPATH_ENTRIES[@]}" -gt 0 ] \
    || die "NANOTRON_NPU_CANN_PYTHONPATH is set but contains no non-empty path"
else
  CANN_PYTHONPATH_ENTRIES=(
    "$ASCEND_HOME_PATH/python/site-packages"
    "$ASCEND_HOME_PATH/opp/built-in/op_impl/ai_core/tbe"
    "$_ascend_parent/ascend-toolkit/latest/python/site-packages"
    "$_ascend_parent/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe"
  )
fi

CANN_LD_LIBRARY_DIRS=()
if [ -n "${NANOTRON_NPU_LD_LIBRARY_PATH:-}" ]; then
  IFS=: read -r -a _raw_paths <<<"$NANOTRON_NPU_LD_LIBRARY_PATH"
  for p in "${_raw_paths[@]}"; do
    if [ -n "$p" ]; then CANN_LD_LIBRARY_DIRS+=("$p"); fi
  done
  unset _raw_paths
  [ "${#CANN_LD_LIBRARY_DIRS[@]}" -gt 0 ] \
    || die "NANOTRON_NPU_LD_LIBRARY_PATH is set but contains no non-empty path"
else
  CANN_LD_LIBRARY_DIRS=(
    "$ASCEND_HOME_PATH/lib64"
    "$ASCEND_DRIVER_HOME/lib64"
    "$ASCEND_DRIVER_HOME/lib64/common"
    "$ASCEND_DRIVER_HOME/lib64/driver"
  )
fi

for p in "${CANN_PYTHONPATH_ENTRIES[@]}"; do
  [ -d "$p" ] || fatal "CANN PYTHONPATH entry does not exist on this host: $p" \
    "Derived from ASCEND_HOME_PATH=$ASCEND_HOME_PATH (override the list with NANOTRON_NPU_CANN_PYTHONPATH)."
done
for p in "${CANN_LD_LIBRARY_DIRS[@]}"; do
  [ -d "$p" ] || fatal "CANN LD_LIBRARY_PATH directory does not exist on this host: $p" \
    "Derived from ASCEND_HOME_PATH=$ASCEND_HOME_PATH / ASCEND_DRIVER_HOME=$ASCEND_DRIVER_HOME (override the list with NANOTRON_NPU_LD_LIBRARY_PATH)."
done

# PYTHONPATH is REPLACED (not appended): inheriting a polluted PYTHONPATH is exactly how a
# "clean" venv silently picks up another project's editable installs.
PYTHONPATH="$(IFS=:; printf '%s' "${CANN_PYTHONPATH_ENTRIES[*]}")"
export PYTHONPATH

# LD_LIBRARY_PATH is PREPENDED to whatever the host already exports, de-duplicated, so the
# 4 load-bearing dirs come first and nothing the driver needs is lost.
_ld_new=""
for p in "${CANN_LD_LIBRARY_DIRS[@]}"; do
  case ":${_ld_new}:" in
    *":${p}:"*) ;;
    *) _ld_new="${_ld_new:+${_ld_new}:}${p}" ;;
  esac
done
if [ -n "${LD_LIBRARY_PATH:-}" ]; then
  IFS=: read -r -a _ld_old <<<"$LD_LIBRARY_PATH"
  for p in "${_ld_old[@]}"; do
    [ -n "$p" ] || continue
    case ":${_ld_new}:" in
      *":${p}:"*) ;;
      *) _ld_new="${_ld_new}:${p}" ;;
    esac
  done
fi
LD_LIBRARY_PATH="$_ld_new"
export LD_LIBRARY_PATH

# Export the resolved expectations so selfcheck_env.py validates the exact same set.
NANOTRON_NPU_CANN_PYTHONPATH="$(IFS=:; printf '%s' "${CANN_PYTHONPATH_ENTRIES[*]}")"
export NANOTRON_NPU_CANN_PYTHONPATH
NANOTRON_NPU_LD_LIBRARY_PATH="$(IFS=:; printf '%s' "${CANN_LD_LIBRARY_DIRS[*]}")"
export NANOTRON_NPU_LD_LIBRARY_PATH

log "PYTHONPATH=$PYTHONPATH"
log "LD_LIBRARY_PATH=$LD_LIBRARY_PATH"
log "ASCEND_HOME_PATH=$ASCEND_HOME_PATH"
log "ASCEND_DRIVER_HOME=$ASCEND_DRIVER_HOME"

# --------------------------------------------------------------------------- #
# 2. wheelhouses
# --------------------------------------------------------------------------- #
if [ -n "$WH2" ]; then
  [ -d "$WH2" ] || fatal "secondary wheelhouse not found: $WH2" \
    "WH2 is OPTIONAL -- leave it unset if you do not need a second wheelhouse:" \
    "  unset WH2"
  log "WH2=$WH2"
else
  log "WH2 not set (optional -- only WH will be searched)"
fi

# --find-links list: WH is mandatory, WH2 is appended only when it is set.
_FIND_LINKS=(--find-links "$WH")
if [ -n "$WH2" ]; then
  _FIND_LINKS+=(--find-links "$WH2")
fi

_WH_DESC="$WH"
if [ -n "$WH2" ]; then
  _WH_DESC="$WH (+ $WH2)"
fi

# --------------------------------------------------------------------------- #
# 2.5 offline resolvability precheck -- BEFORE a single byte of venv is created
# --------------------------------------------------------------------------- #
# WHY: when the wheelhouse cannot satisfy the closure, `pip install` fails HALFWAY -- the venv
# already exists, torch / torch_npu may already be in it, and the caller is left holding a
# half-built multi-GB directory that looks like a venv but is not usable.  A `--dry-run`
# resolution against the very same `--no-index --find-links` inputs costs seconds, downloads
# nothing and mutates nothing, so it runs FIRST: if the closure cannot be resolved offline we
# die here, before `python -m venv` ever runs.  Both gates below must pass.
#
# GATE 1 -- the plain dry-run (the command the recipe documents):
#     pip install --dry-run --no-index --find-links "$WH" [--find-links "$WH2"] -r <requirements>
#   (the second --find-links is appended only when WH2 is set)
#   `--dry-run` needs pip >= 22.2 (both the system pip and a venv pip support it).  Note that
#   `torch==2.14.0+cpu` is a LOCAL version, so it can only be satisfied by a wheel that
#   `--find-links` actually sees.
#
# GATE 2 -- the same dry-run PLUS `--ignore-installed`:
#   Gate 1 runs against the BASE interpreter, and on this host that interpreter already has
#   every pinned package installed at exactly the pinned version -- so gate 1 answers
#   "Requirement already satisfied" for all of them and never touches the wheelhouse.  It is
#   therefore a *necessary* condition, not a sufficient one.  `--ignore-installed` forces pip to
#   resolve every pin FROM `--find-links`, which is what actually proves the wheelhouse can
#   build a from-scratch venv.  Gate 1 is kept because it is the documented command; gate 2 is
#   what makes the precheck a real gate.  Neither mutates anything.
command -v "$BASE_PYTHON" >/dev/null 2>&1 \
  || die "base interpreter not found: $BASE_PYTHON"
"$BASE_PYTHON" -m pip --version >/dev/null 2>&1 \
  || fatal "the base interpreter has no usable pip: $BASE_PYTHON -m pip --version" \
    "The offline resolvability precheck needs pip >= 22.2 (for --dry-run)." \
    "Point NANOTRON_NPU_BASE_PYTHON at a system interpreter that has it."

_precheck_args=(
  install --dry-run --no-index
  "${_FIND_LINKS[@]}"
  -r examples/npu/requirements-npu.txt
)

log "precheck 1/2: $BASE_PYTHON -m pip ${_precheck_args[*]}"
set +e
_precheck_out="$("$BASE_PYTHON" -m pip "${_precheck_args[@]}" 2>&1)"
_precheck_rc=$?
set -e
if [ "$_precheck_rc" -ne 0 ]; then
  printf '%s\n' "$_precheck_out" | tail -n 40 >&2
  _precheck_hints=(
    "The frozen closure in examples/npu/requirements-npu.txt cannot be resolved from"
    "  $WH"
  )
  if [ -n "$WH2" ]; then _precheck_hints+=("  $WH2"); fi
  _precheck_hints+=(
    "Refusing to create a venv: a half-built venv is worse than no venv."
    ""
    "Fix the wheelhouse (or point WH / WH2 at one that carries the missing wheels) and re-run."
  )
  fatal "offline resolvability precheck FAILED (pip --dry-run exit $_precheck_rc)." "${_precheck_hints[@]}"
fi
log "precheck 1/2 OK: pip --dry-run resolves the closure (exit 0)"

log "precheck 2/2: same dry-run with --ignore-installed (forces resolution from the wheelhouse)"
set +e
_precheck_out="$("$BASE_PYTHON" -m pip "${_precheck_args[@]}" --ignore-installed 2>&1)"
_precheck_rc=$?
set -e
if [ "$_precheck_rc" -ne 0 ]; then
  printf '%s\n' "$_precheck_out" | tail -n 40 >&2
  _precheck_hints=(
    "With the base interpreter's own site-packages ignored, the wheelhouse alone cannot"
    "satisfy examples/npu/requirements-npu.txt -- so a from-scratch venv would fail"
    "HALFWAY through the install."
    "Wheelhouses searched:"
    "  $WH"
  )
  if [ -n "$WH2" ]; then _precheck_hints+=("  $WH2"); fi
  _precheck_hints+=(
    "Refusing to create a venv: a half-built venv is worse than no venv."
    ""
    "Add the missing wheels to the wheelhouse (or point WH / WH2 at one that has them)."
  )
  fatal "offline resolvability precheck FAILED (pip --dry-run --ignore-installed exit $_precheck_rc)." "${_precheck_hints[@]}"
fi
_precheck_would="$(printf '%s\n' "$_precheck_out" | sed -n 's/^Would install //p' | tr ' ' '\n' | grep -c . || true)"
log "precheck 2/2 OK: $_precheck_would distributions would be installed from $_WH_DESC"
log "precheck OK: no venv created yet -- offline resolvability is proven"
unset _precheck_out _precheck_rc _precheck_would
unset _precheck_hints
unset _precheck_args

# --------------------------------------------------------------------------- #
# 3. venv -- WITHOUT --system-site-packages
# --------------------------------------------------------------------------- #
# Inheriting the system interpreter's site-packages is what contaminated the only
# interpreter that ever ran NPU training here (tokenspeed / axolotl editable installs).
command -v "$BASE_PYTHON" >/dev/null 2>&1 || die "base interpreter not found: $BASE_PYTHON"
_base_prefix="$("$BASE_PYTHON" -c 'import sys; print(sys.prefix)')"
_base_base="$("$BASE_PYTHON" -c 'import sys; print(sys.base_prefix)')"
[ "$_base_prefix" = "$_base_base" ] \
  || die "$BASE_PYTHON is itself inside a venv ($_base_prefix); point NANOTRON_NPU_BASE_PYTHON at a system interpreter"

log "creating venv (no --system-site-packages): $VENV"
"$BASE_PYTHON" -m venv "$VENV"

PY="$VENV/bin/python"
[ -x "$PY" ] || die "venv python missing after creation: $PY"

_cfg="$VENV/pyvenv.cfg"
[ -f "$_cfg" ] || die "pyvenv.cfg missing after venv creation: $_cfg"
if ! grep -Eq '^[[:space:]]*include-system-site-packages[[:space:]]*=[[:space:]]*false[[:space:]]*$' "$_cfg"; then
  die "$_cfg does not declare 'include-system-site-packages = false'"
fi

# --------------------------------------------------------------------------- #
# 4. torch / torch_npu -- path wheels, --no-deps (never a non-+cpu build)
# --------------------------------------------------------------------------- #
log "installing torch / torch_npu from $_WH_DESC with --no-deps"
"$PY" -m pip install --no-index --no-deps "${_FIND_LINKS[@]}" \
  "torch==2.14.0+cpu" \
  "torch_npu==2.14.0"

# --------------------------------------------------------------------------- #
# 5. frozen closure -- requirements-npu.txt is the source of truth
# --------------------------------------------------------------------------- #
log "installing the frozen pin closure from requirements-npu.txt"
"$PY" -m pip install --no-index "${_FIND_LINKS[@]}" \
  -r examples/npu/requirements-npu.txt

# --------------------------------------------------------------------------- #
# 6. triton_ascend -- and ONLY triton_ascend, with --no-deps
# --------------------------------------------------------------------------- #
# `triton_ascend` declares `Requires-Dist: triton==3.5.0`; --no-deps is what keeps upstream
# `triton` out of the venv.  It is installed AFTER the closure so that its own hard pins
# (attrs / numpy / scipy / decorator / psutil / pytest / pytest-xdist / pyyaml / pybind11 /
# pandas) are already present at exactly the pinned versions.
# NOTE: no `pip uninstall` anywhere -- triton and triton_ascend co-own
# `site-packages/triton/**`, so removing one would delete files the other needs.
log "installing triton_ascend==3.2.1 (--no-deps; upstream triton is NEVER installed)"
"$PY" -m pip install --no-index --no-deps "${_FIND_LINKS[@]}" "triton_ascend==3.2.1"

if "$PY" -m pip show triton >/dev/null 2>&1; then
  log "NOTE: an upstream 'triton' distribution is already present in $VENV."
  log "      It is left untouched on purpose (co-owned files; uninstalling it would break"
  log "      triton_ascend).  selfcheck_env.py accepts a dual-owner RECORD for"
  log "      triton/__init__.py as long as the on-disk bytes are triton_ascend's."
fi

# --------------------------------------------------------------------------- #
# 7. nanotron, editable, --no-deps
# --------------------------------------------------------------------------- #
# --no-deps bypasses the pyproject dependency resolution (the frozen closure already has
# every import-chain package, and pyproject must stay untouched); --no-build-isolation
# keeps the build offline by using the venv's own setuptools.
log "installing nanotron editable (--no-deps --no-build-isolation)"
# BEFORE: a stale egg-info is what once made `pip install -e .` demand `pyarrow>=24,<25`
# (historical: a stale egg-info once made pip demand pyarrow>=24,<25).  Removing it first forces the metadata to be regenerated
# from pyproject.toml.
rm -rf src/nanotron.egg-info
"$PY" -m pip install --no-deps --no-build-isolation -e .

# AFTER: remove the build artefact the editable install just (re)created, so the repository
# working tree is left exactly as it was found.
#
# Why this is SAFE:
#   * This is a PEP 660 editable install.  At runtime the venv is served by
#     `__editable__.nanotron-0.4.pth` (plus, for some setups, an `__editable___*_finder.py`)
#     together with `nanotron-0.4.dist-info` -- both INSIDE the venv.  Nothing at import time
#     reads `src/nanotron.egg-info`; `importlib.metadata` resolves `nanotron` from the venv's
#     own dist-info.
#   * It is a pure build artefact: the next `pip install -e .` regenerates it, which is exactly
#     why it is also removed BEFORE the install above.
#
# Why we bother (instead of leaning on git):
#   * `.gitignore` is an UPSTREAM file that must stay byte-identical in this branch, so this
#     script must not add an ignore rule for it -- the clean-tree property has to be guaranteed
#     by the script itself rather than by a file it is not allowed to edit.
#   * A leftover `src/nanotron.egg-info/` is precisely the stale metadata that turned a later
#     `pip install -e .` into a dependency conflict (see the BEFORE note above), so leaving it
#     behind would re-arm that trap for whoever runs next.
log "cleaning the editable build artefact (src/nanotron.egg-info)"
rm -rf src/nanotron.egg-info
[ ! -e src/nanotron.egg-info ] \
  || die "src/nanotron.egg-info is still present after cleanup -- the working tree is not clean"

# --------------------------------------------------------------------------- #
# 8. selfcheck -- non-zero exit on any failure
# --------------------------------------------------------------------------- #
log "running examples/npu/selfcheck_env.py"
set +e
"$PY" examples/npu/selfcheck_env.py
rc=$?
set -e
if [ "$rc" -ne 0 ]; then
  die "selfcheck_env.py failed (exit $rc) -- the venv is NOT usable"
fi

log "OK: $VENV is built and selfcheck_env.py passed"
