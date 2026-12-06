#!/bin/bash
# ---------------------------------------------------------------------------
# stage_nvhpc_runtime.sh — collect the NVHPC runtime libraries that the
# OpenACC build of MPTRAC needs, so that the deployment image can be built
# from a plain CUDA runtime base image instead of the multi-gigabyte
# nvcr.io/nvidia/nvhpc image.
#
# The list is derived from `ldd` of the binary itself: every shared library
# that resolves inside the HPC SDK is copied, then the same is repeated for
# the copies until the closure is complete.  libcudart is deliberately left
# out — the CUDA base image provides a matching version.
#
# Usage:
#   ./scripts/stage_nvhpc_runtime.sh [trac] [outdir]
#
# Environment:
#   NVHPC  HPC SDK root (the directory that contains compilers/ and cuda/)
#
# The output directory is not committed (see .gitignore); it is build input
# for projects/containers/gpu/Dockerfile.gpu.
# ---------------------------------------------------------------------------
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
TRAC="${1:-$ROOT/bin_gpu/trac}"
OUT="${2:-$ROOT/projects/containers/gpu/nvhpc-runtime}"
NVHPC="${NVHPC:-/opt/nvidia/hpc_sdk/Linux_x86_64/25.7}"

[ -x "$TRAC" ] || { echo "error: no $TRAC, run scripts/build_gpu.sh first" >&2; exit 1; }
[ -d "$NVHPC" ] || { echo "error: NVHPC=$NVHPC not found" >&2; exit 1; }

LIBDIR="$OUT/lib"
rm -rf "$OUT"
mkdir -p "$LIBDIR"

# Queue of files whose dependencies still have to be resolved.
queue=("$TRAC")
declare -A seen=()
deps=$(mktemp "$OUT/.deps.XXXXXX")

while [ ${#queue[@]} -gt 0 ]; do
  current="${queue[0]}"
  queue=("${queue[@]:1}")
  ldd "$current" 2>/dev/null | awk '/=>/ && $3 ~ /^\// {print $3}' > "$deps"
  while IFS= read -r lib; do
    [ -n "$lib" ] || continue
    case "$lib" in
      "$NVHPC"/*libcudart*) continue ;;   # provided by the CUDA base image
      "$NVHPC"/*) ;;
      *) continue ;;
    esac
    base=$(basename "$lib")
    [ -n "${seen[$base]:-}" ] && continue
    seen[$base]=1
    cp -L "$lib" "$LIBDIR/$base"
    queue+=("$LIBDIR/$base")
  done < "$deps"
done
# The notify and profile runtimes are loaded with dlopen() at start-up when
# NV_ACC_NOTIFY / NV_ACC_TIME are set, so ldd does not list them.  The
# deployment uses NV_ACC_NOTIFY as its proof that a run executed on the
# device, so they have to be present.
for extra in libaccnotify.so libaccprof.so; do
  candidate=$(find "$NVHPC/compilers/lib" -maxdepth 1 -name "$extra" 2>/dev/null | head -1)
  if [ -n "$candidate" ]; then
    cp -L "$candidate" "$LIBDIR/$extra"
  fi
done
rm -f "$deps"

{
  echo "staged from: $NVHPC"
  echo "source binary: $TRAC"
  echo "date: $(date -Iseconds)"
  echo "libraries:"
  ls -1 "$LIBDIR" | sed 's/^/  /'
} > "$OUT/STAGED.txt"

du -sh "$OUT"
echo "staged $(ls -1 "$LIBDIR" | wc -l) libraries in $LIBDIR"
