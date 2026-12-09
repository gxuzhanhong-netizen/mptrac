#!/bin/bash
# ---------------------------------------------------------------------------
# run_case.sh - run one global-met stress case and record performance.
#
# Usage:
#   run_case.sh <workdir> <metbase> <hours> <npart> <dt_met> <dt_mod> \
#               <dt_out> <win_nx> <win_ny> <gpu> [image] [seed]
#
#   workdir   directory for the run (created)
#   metbase   meteo file base name as seen by trac
#   hours     simulation length in hours
#   npart     number of particles
#   dt_met    meteo time step [s]
#   dt_mod    model time step [s]
#   dt_out    output interval [s]
#   win_nx    MET_WINDOW_NX (0 disables the sliding window)
#   win_ny    MET_WINDOW_NY
#   gpu       0 = host binary, 1 = container with GPU
#   image     container image (default mptrac-web-gpu:local)
#   seed      particle layout variant (default 0)
#
# The script writes <workdir>/summary.txt with wall time, peak memory and
# the number of output files.
# ---------------------------------------------------------------------------
set -euo pipefail

WORK=$(realpath -m "$1")
METBASE=$2
HOURS=$3
NPART=$4
DT_MET=$5
DT_MOD=$6
DT_OUT=$7
WIN_NX=$8
WIN_NY=$9
GPU=${10}
IMAGE=${11:-mptrac-web-gpu:local}
SEED=${12:-0}
# The particle cloud is a compact cluster whenever win_nx > 0, while
# MET_WINDOW can still be forced on or off independently (useful to compare
# windowed and non-windowed runs on the same particle set).
FORCE_WINDOW=${FORCE_WINDOW:-}
if [ -z "$FORCE_WINDOW" ]; then
  FORCE_WINDOW=$([ "$WIN_NX" -gt 0 ] && echo 1 || echo 0)
fi

BIN_CPU=/tmp/cpubin
BIN_GPU=${BIN_GPU_DIR:-/media/corde/32/MPTRAC-C/bin_gpu}
REPO=/media/corde/32/MPTRAC-C
T0=$(date -d '2011-06-05 00:00:00 UTC' +%s)
# time2jsec counts from 2000-01-01
T_EPOCH=$(date -d '2000-01-01 00:00:00 UTC' +%s)
J0=$((T0 - T_EPOCH))
T1=$((J0 + HOURS * 3600))

rm -rf "$WORK"
mkdir -p "$WORK/data"

cat > "$WORK/data/trac.ctl" <<EOF
NQ = 2
QNT_NAME[0] = ps
QNT_NAME[1] = t
METBASE = $METBASE
DT_MET = $DT_MET
DT_MOD = $DT_MOD
T_STOP = $T1
ATM_DT_OUT = $DT_OUT
MET_WINDOW = $FORCE_WINDOW
MET_WINDOW_NX = $WIN_NX
MET_WINDOW_NY = $WIN_NY
EOF

python3 "$REPO/tests/global_met/make_atm.py" "$WORK/data/atm_init.tab" \
        "$J0" "$NPART" "$SEED" "$WIN_NX"
echo data > "$WORK/data/dirlist"

CMD="cd $WORK &&"
if [ "$GPU" = "1" ]; then
  docker run --rm --gpus all \
    -v "$WORK:$WORK" \
    -v /media/corde/32/mettest:/media/corde/32/mettest:ro \
    -v "$BIN_GPU/trac:/opt/mptrac/src/trac:ro" \
    -v "$BIN_GPU/time2jsec:/opt/mptrac/src/time2jsec:ro" \
    -v "$BIN_GPU/atm_init:/opt/mptrac/src/atm_init:ro" \
    --entrypoint bash "$IMAGE" -c "
      cd $WORK
      nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits \
        | head -1 > base.txt
      nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits \
        -lms 200 > vram.log 2>/dev/null &
      SMPID=\$!
      T0=\$(date +%s.%N)
      /opt/mptrac/src/trac data/dirlist trac.ctl atm_init.tab \
        ATM_BASENAME atm > trac.log 2>&1
      RC=\$?
      T1=\$(date +%s.%N)
      sleep 0.3
      kill \$SMPID 2>/dev/null || true
      wait \$SMPID 2>/dev/null || true
      echo \"\$T0 \$T1\" > time.log
      echo \$RC > rc.txt
    " || true
else
  ( cd "$WORK" && /usr/bin/time -f '%e %M' -o time.log \
      "$BIN_CPU/trac" data/dirlist trac.ctl atm_init.tab \
      ATM_BASENAME atm > trac.log 2>&1; echo $? > rc.txt ) || true
fi

RC=$(cat "$WORK/rc.txt")
if [ "$RC" != "0" ]; then
  echo "FAILED rc=$RC (see $WORK/trac.log)" >&2
  tail -5 "$WORK/trac.log" >&2
  exit 1
fi

if [ "$GPU" = "1" ]; then
  # time.log holds "<t_start> <t_end>" from the container clock.
  read -r TA TB < "$WORK/time.log"
  WALL=$(awk -v a="$TA" -v b="$TB" 'BEGIN{printf "%.2f", b-a}')
  RSS_MB="-"
else
  WALL=$(awk '{print $1}' "$WORK/time.log")
  RSS_MB=$(awk '{printf "%.0f", $2/1024}' "$WORK/time.log")
fi
NOUT=$(ls "$WORK"/data/atm_*.tab 2>/dev/null | wc -l)

if [ "$GPU" = "1" ]; then
  VRAM=$(sort -n "$WORK/vram.log" | tail -1)
  VBASE=$(cat "$WORK/base.txt" 2>/dev/null || echo 0)
  VNADD=$((VRAM - VBASE))
else
  VRAM="-"
  VBASE="-"
  VNADD="-"
fi

cat > "$WORK/summary.txt" <<EOF
workdir=$WORK
gpu=$GPU
particles=$NPART
hours=$HOURS
window=${WIN_NX}x${WIN_NY}
wall_s=$WALL
peak_rss_mb=$RSS_MB
peak_vram_mb=$VRAM
vram_base_mb=$VBASE
vram_delta_mb=$VNADD
outputs=$NOUT
moves=$(grep -c 'MET_WINDOW: moved' "$WORK/trac.log" 2>/dev/null || true)
window_log=$(grep -m1 'MET_WINDOW:' "$WORK/trac.log" 2>/dev/null || true)
EOF

cat "$WORK/summary.txt"
