#!/bin/bash
# ---------------------------------------------------------------------------
# build_gpu.sh — build the OpenACC (GPU) version of MPTRAC with NVHPC nvc.
#
# Only nvc can build the GPU version of this tree: GCC's offload backend
# rejects several routines that are referenced from device code but not
# marked for offload (intpol_check_cartesian and friends). The Makefile
# therefore needs COMPILER=nvc plus a CUDA toolkit that the nvc driver
# recognises as $NVHPC/cuda/<X.Y>.
#
# Usage:
#   NVHPC=/opt/nvidia/hpc_sdk/Linux_x86_64/25.7 ./scripts/build_gpu.sh
#
# Environment:
#   NVHPC      root of the HPC SDK (must contain compilers/ and cuda/)
#   GPU_CC     target architecture, default cc86 (RTX 3070 / A10)
#   MPTRAC_DIMS  grid dimensions, default "-DEX=360 -DEY=181 -DEP=140"
#              (the shipped default 1444x724x140 needs 10.45 GB per met_t
#               and does not fit into an 8 GB card)
#   JOBS       parallel make jobs, default 4
# ---------------------------------------------------------------------------
set -euo pipefail

cd "$(dirname "$0")/.."
ROOT=$(pwd)

NVHPC="${NVHPC:-/opt/nvidia/hpc_sdk/Linux_x86_64/25.7}"
GPU_CC="${GPU_CC:-cc86}"
MPTRAC_DIMS="${MPTRAC_DIMS:--DEX=360 -DEY=181 -DEP=140}"
JOBS="${JOBS:-4}"

export PATH="$NVHPC/compilers/bin:$PATH"
export LD_LIBRARY_PATH="$NVHPC/compilers/lib:${LD_LIBRARY_PATH:-}"
CUDA_PATH="${CUDA_PATH_NVHPC:-$NVHPC/cuda/12.9}"
export CUDA_PATH

command -v nvc >/dev/null || {
  echo "error: nvc not found, set NVHPC to the HPC SDK root" >&2
  exit 1
}

echo "nvc       : $(nvc --version 2>&1 | tail -1)"
echo "CUDA_PATH : $CUDA_PATH"
echo "GPU_CC    : $GPU_CC"
echo "DIMS      : $MPTRAC_DIMS"

# GSL and netCDF headers/libraries. Override for a custom prefix.
INCDIR="${INCDIR:-}"
LIBDIR="${LIBDIR:-}"

cd src
make clean >/dev/null 2>&1 || true
make GPU=1 COMPILER=nvc GPU_CC="$GPU_CC" \
     DEFINES="$MPTRAC_DIMS" INCDIR="$INCDIR" LIBDIR="$LIBDIR" \
     CUDA_PATH="$CUDA_PATH" -j"$JOBS"

# The build is only meaningful if device code was actually emitted.
# cuobjdump needs to recognise the CUDA toolkit, which fails when the host
# exposes no /dev/nvidia* nodes; in that case fall back to looking for the
# fat binary section names inside the executable.
if cuobjdump --list-elf trac > /tmp/.mptrac_elf 2>/dev/null; then
  grep -q "sm_" /tmp/.mptrac_elf || {
    echo "error: no GPU ELF in src/trac, check GPU_CC" >&2
    exit 1
  }
  echo "GPU ELF embedded in src/trac:"
  sed 's/^/  /' /tmp/.mptrac_elf
  echo
  echo "deposition kernels in the fat binary:"
  cuobjdump -sass trac 2>/dev/null |
    grep -oE "Function : [a-zA-Z0-9_]+" | sed 's/Function : //' |
    sort -u | grep -E "module_(dry|wet|radio)_depo|module_sedi" | sed 's/^/  /' || true
else
  if strings trac | grep -q "pgcudafat" && strings trac | grep -qE "\.target sm_[0-9]+"; then
    echo "GPU fat binary present (cuobjdump unavailable on this host):"
    strings trac | grep -oE "\.target sm_[0-9]+" | sort -u | sed 's/^/  /'
  else
    echo "error: src/trac contains no GPU fat binary" >&2
    exit 1
  fi
fi
rm -f /tmp/.mptrac_elf

mkdir -p "$ROOT/bin_gpu"
# The web runner needs all three model tools: atm_init writes the initial
# particle state, trac does the transport, atm_conv converts the output.
cp trac time2jsec atm_init atm_conv "$ROOT/bin_gpu/"

# Record what was built.  The deployment reads this file to decide whether
# the binary is a GPU build and which meteorological grids it can accept
# (EX*EY must cover the input grid, see docs/GPU_DEPLOY.md).
python3 "$ROOT/scripts/build_meta.py" \
  --header "$ROOT/src/mptrac.h" \
  --bin "$ROOT/bin_gpu/trac" \
  --dims "$MPTRAC_DIMS" \
  --gpu-cc "$GPU_CC" \
  --compiler "$(nvc --version 2>&1 | tail -1)" \
  --extra "cuda_path=$CUDA_PATH" \
  --out "$ROOT/bin_gpu/build_meta.json"

echo
echo "installed: $ROOT/bin_gpu/{trac,time2jsec,build_meta.json}"
