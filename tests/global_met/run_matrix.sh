#!/bin/bash
# ---------------------------------------------------------------------------
# run_matrix.sh - run the full 8 GB / 0.25 deg / 0.5 deg test matrix.
#
# Every case is run on the host (CPU) and in the GPU container.  Results are
# written to <outdir>/<case>/<backend>/ with one summary.txt per run, and the
# performance numbers are collected in <outdir>/matrix.tsv.
#
# Usage:
#   run_matrix.sh <outdir> [cpu|gpu|both]
#
# The meteo data are expected below /media/corde/32/mettest:
#   met05/ifs_YYYY_MM_DD_HH.nc      720 x 361 x 140   0.5 deg
#   met025/ifs_YYYY_MM_DD_HH.nc    1440 x 721 x 140   0.25 deg
#   met025reg/reg_YYYY_MM_DD_HH.nc  400 x 300 x 140   subgrid of met025
# (see gen_global_met.c and subgrid.c)
#
# Cases: id | metbase | hours | win_nx | win_ny | MET_WINDOW | particles | seed
# ---------------------------------------------------------------------------
set -uo pipefail

OUT=${1:?usage: run_matrix.sh <outdir> [cpu|gpu|both]}
WHICH=${2:-both}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DATA=/media/corde/32/mettest
NPART=${NPART:-100000}

# id            metbase                  hours winx winy mw np seed
CASES=(
  "g05_48h       $DATA/met05/ifs           48   0    0    0  100000 0"
  "g05_nonw6     $DATA/met05/ifs            6 720  361    0  100000 1"
  "g05_full6     $DATA/met05/ifs            6 720  361    1  100000 1"
  "g05_wide6     $DATA/met05/ifs            6 200  120    1  100000 1"
  "g05_nonw18    $DATA/met05/ifs           18     720  361    0  100000 1"
  "g05_full18    $DATA/met05/ifs           18     720  361    1  100000 1"
  "g05_slide18   $DATA/met05/ifs           18      80   70    1  100000 1"
  "q025_400      $DATA/met025/ifs           6     400  300    1  100000 1"
  "q025_slide    $DATA/met025/ifs           6      80   70    1  100000 1"
  "q025_reg      $DATA/met025reg/reg        6     400  300    0  100000 1"
)

mkdir -p "$OUT"
printf 'case\tbackend\twall_s\tpeak_vram_mb\tvram_delta_mb\tpeak_rss_mb\toutputs\tmoves\n' \
  > "$OUT/matrix.tsv"

run_one() {
  local id=$1 metbase=$2 hours=$3 winx=$4 winy=$5 mw=$6 np=$7 seed=$8
  local backend=$9
  local gpu=0
  [ "$backend" = gpu ] && gpu=1
  local work="$OUT/$id/$backend"
  local o
  o=$(FORCE_WINDOW="$mw" "$REPO/tests/global_met/run_case.sh" \
        "$work" "$metbase" "$hours" "$np" 21600 300 3600 \
        "$winx" "$winy" "$gpu" "" "$seed" 2>&1)
  if ! grep -q '^wall_s=' <<<"$o"; then
    printf '%s\t%s\tFAILED\t-\t-\t-\t-\t-\n' "$id" "$backend" >> "$OUT/matrix.tsv"
    echo "  $id/$backend FAILED"
    return
  fi
  local w v d r n m
  w=$(sed -n 's/^wall_s=//p' <<<"$o")
  v=$(sed -n 's/^peak_vram_mb=//p' <<<"$o")
  d=$(sed -n 's/^vram_delta_mb=//p' <<<"$o")
  r=$(sed -n 's/^peak_rss_mb=//p' <<<"$o")
  n=$(sed -n 's/^outputs=//p' <<<"$o")
  m=$(sed -n 's/^moves=//p' <<<"$o")
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$id" "$backend" "$w" "$v" "$d" "$r" "$n" "$m" >> "$OUT/matrix.tsv"
  printf '  %-14s %-4s wall=%-8s vram=%-6s (+%s) rss=%-6s moves=%s\n' \
    "$id" "$backend" "$w" "$v" "$d" "$r" "$m"
}

for spec in "${CASES[@]}"; do
  # shellcheck disable=SC2086
  set -- $spec
  echo "=== $1 ==="
  if [ "$WHICH" != gpu ]; then run_one "$1" "$2" "$3" "$4" "$5" "$6" "$7" "$8" cpu; fi
  if [ "$WHICH" != cpu ]; then run_one "$1" "$2" "$3" "$4" "$5" "$6" "$7" "$8" gpu; fi
done

echo
echo "matrix written to $OUT/matrix.tsv"
