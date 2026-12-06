#!/bin/bash
# ---------------------------------------------------------------------------
# run.sh — run tests/depo_test on the GPU and judge the result.
#
# The GPU in this project is only reachable through Docker's nvidia CDI
# (the sandbox blocks mknod, so /dev/nvidia* does not exist on the host):
#   docker run --gpus all ...
# The image must provide glibc >= 2.38, which the nvc binaries require.
#
# The tree is copied to a local scratch directory before running, because
# MPTRAC writes its tabular output with mmap/utime in ways that are not
# reliable on FUSE/NTFS mounts.
#
# Usage:
#   ./tests/depo_gpu/run.sh [tree] [outdir]
#
# Environment:
#   NVHPC   host path of the HPC SDK root (the directory that contains
#           compilers/ and cuda/); mounted at the same path inside the
#           container so that the runtime paths stay valid
#   IMAGE   container image, default ros:jazzy (Ubuntu 24.04)
#   SYSLIB  host directory with the netCDF/HDF5 runtime libraries
#   WORK    scratch directory, default /tmp/mptrac-depo-gpu
# ---------------------------------------------------------------------------
set -euo pipefail

TREE="${1:-$(cd "$(dirname "$0")/../.." && pwd)}"
OUT="${2:-$(pwd)/depo_gpu_result}"

NVHPC="${NVHPC:-/opt/nvidia/hpc_sdk/Linux_x86_64/25.7}"
IMAGE="${IMAGE:-ros:jazzy}"
SYSLIB="${SYSLIB:-/usr/lib/x86_64-linux-gnu}"
WORK="${WORK:-/tmp/mptrac-depo-gpu}"

CUDA_LIB=$(ls -d "$NVHPC"/cuda/*/lib64 2>/dev/null | head -1)
[ -n "$CUDA_LIB" ] || { echo "error: no $NVHPC/cuda/*/lib64" >&2; exit 1; }

[ -x "$TREE/src/trac" ] || {
  echo "error: no GPU build in $TREE/src/trac, run scripts/build_gpu.sh first" >&2
  exit 1
}

echo "tree    : $TREE"
echo "work    : $WORK"
echo "image   : $IMAGE"
echo "nvhpc   : $NVHPC"
echo "out     : $OUT"
echo

rm -rf "$WORK"
mkdir -p "$WORK" "$OUT"
rsync -a --exclude '.git' --exclude 'tests/depo_gpu/result' "$TREE"/ "$WORK"/

docker run --rm --gpus all \
  --user "$(id -u)":"$(id -g)" \
  -v "$WORK":"$WORK" \
  -v "$NVHPC":"$NVHPC":ro \
  -v "$SYSLIB/libnetcdf.so.19":/extralib/libnetcdf.so.19:ro \
  -v "$SYSLIB/libhdf5_serial_hl.so.100":/extralib/libhdf5_serial_hl.so.100:ro \
  -v "$SYSLIB/libhdf5_serial.so.103":/extralib/libhdf5_serial.so.103:ro \
  -v "$SYSLIB/libsz.so.2":/extralib/libsz.so.2:ro \
  -v "$SYSLIB/libaec.so.0":/extralib/libaec.so.0:ro \
  -e LD_LIBRARY_PATH="$NVHPC/compilers/lib:$CUDA_LIB:/extralib" \
  -e ACC_DEVICE_TYPE=nvidia \
  -e OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" \
  -e NV_ACC_NOTIFY="${NV_ACC_NOTIFY:-0}" \
  -w "$WORK/tests/depo_test" \
  "$IMAGE" bash run.sh > "$OUT/depo_test.log" 2>&1 || true

# depo_test itself compares byte for byte, which a device build cannot
# satisfy: nvc and gcc evaluate the cloud-water interpolation in a different
# order. judge.py applies the criteria that actually matter.
rm -rf "$OUT/data"
cp -r "$WORK/tests/depo_test/data" "$OUT/data"
python3 "$(dirname "$0")/judge.py" \
  --gpu "$OUT/data" --ref "$TREE/tests/depo_test/data.ref"
