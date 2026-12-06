#!/bin/bash
# ---------------------------------------------------------------------------
# Start-up gate for the GPU deployment of the MPTRAC web runner.
#
# The container must not serve a single request unless the GPU is really
# going to be used and the numbers it produces match the reference.  Three
# checks run before gunicorn starts:
#
#   1. every shared library of the model binary resolves (a missing NVHPC
#      runtime library is the most common deployment mistake);
#   2. the binary is an OpenACC build, a CUDA device is visible, and the
#      device has enough memory for the compiled grid (gpucheck.py);
#   3. the deposition regression (tests/depo_test) runs with
#      NV_ACC_NOTIFY=1, must report device kernel launches, and is judged
#      against the CPU reference in tests/depo_test/data.ref.
#
# Set MPTRAC_VERIFY_ON_START=0 to skip step 3 (for example when restarting
# a container on a node that already passed the check).
# ---------------------------------------------------------------------------
set -euo pipefail

TRAC="${MPTRAC_TRAC_BIN:-/opt/mptrac/src/trac}"
ROOT="${MPTRAC_HOME:-/opt/mptrac}"

log() { printf '[entrypoint] %s\n' "$*"; }

# 1. Shared libraries -------------------------------------------------------
if command -v ldd >/dev/null 2>&1; then
  missing=$(ldd "$TRAC" 2>/dev/null | awk '/not found/ {print $1}' | sort -u | tr '\n' ' ')
  if [ -n "${missing// /}" ]; then
    log "FATAL: unresolved shared libraries for $TRAC: $missing"
    log "the image must provide the NVHPC runtime and libnetcdf.so.19"
    exit 1
  fi
fi

# 2. Backend probe ----------------------------------------------------------
if ! python3 "$ROOT/projects/web_runner/gpucheck.py" probe --trac "$TRAC" --quiet; then
  log "FATAL: the configured compute backend is not usable"
  log "start the container with a GPU (--gpus all or a device reservation)"
  exit 1
fi

# 3. Deposition regression on the device ------------------------------------
if [ "${MPTRAC_VERIFY_ON_START:-1}" = "1" ]; then
  work=$(mktemp -d /tmp/mptrac-verify.XXXXXX)
  trap 'rm -rf "$work"' EXIT

  mkdir -p "$work/tests"
  cp -r "$ROOT/tests/depo_test" "$work/tests/"
  cp -r "$ROOT/tests/data" "$work/tests/"
  ln -s "$ROOT/src" "$work/src"

  log "running the deposition regression on the device (this takes ~15 s)"
  ( cd "$work/tests/depo_test" && NV_ACC_NOTIFY=1 bash run.sh >"$work/run.log" 2>&1 || true )

  launches=$(grep -Ec 'launch CUDA kernel|kernel launched' "$work/run.log" || true)
  depo=$(grep -Ec 'function=module_(sedi|dry_depo|wet_depo|radio_depo)' "$work/run.log" || true)
  log "device kernel launches during verification: ${launches:-0} (deposition: ${depo:-0})"
  if [ "${launches:-0}" -lt 1 ]; then
    log "FATAL: the model did not launch any device kernel"
    tail -n 40 "$work/run.log" || true
    exit 1
  fi
  if [ "${depo:-0}" -lt 1 ]; then
    log "FATAL: no deposition kernel ran on the device"
    exit 1
  fi

  if ! python3 "$ROOT/tests/depo_gpu/judge.py" \
        --gpu "$work/tests/depo_test/data" \
        --ref "$work/tests/depo_test/data.ref"; then
    log "FATAL: the GPU deposition result disagrees with the reference"
    exit 1
  fi
  log "deposition regression passed"
fi

log "starting: $*"
exec "$@"
