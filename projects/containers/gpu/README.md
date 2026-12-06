# GPU deployment (web runner)

This directory deploys the MPTRAC web runner with the **OpenACC (GPU) build**
of the model. It is the deployment that answers a simple question honestly:
*does the calculation that a visitor triggers over HTTP really run on the
GPU, and does it give the same numbers as the CPU build?*

The CPU-only deployment lives in [`../docker/`](../docker/). The two share the
same `app.py`; what differs is the image, the binary it points at, and the
guarantees enforced at start-up.

## Why a separate image

The OpenACC executable is not a drop-in replacement for the CPU build:

| Requirement | Consequence |
|---|---|
| Links against the NVHPC runtime (`libacchost`, `libaccdevice`, `libnvomp`, `libnvhpcatm`, ...) | the Debian-based web image cannot run it at all |
| Needs glibc >= 2.38 | the binary was produced by nvc on Ubuntu 24.04 |
| Holds two meteorological states plus the particle arrays on the device | VRAM, not RAM, decides which grids can be served |
| Stores meteorological fields in compile-time arrays of `EX x EY` | a grid larger than that aborts the run inside `read_met()` |

The image starts from `nvidia/cuda:12.9.1-runtime-ubuntu24.04` and adds the
NVHPC runtime libraries the binary links against. Those libraries are taken
from the HPC SDK that produced the binary and staged by
`scripts/stage_nvhpc_runtime.sh` (21 MiB, the dependency closure of `ldd`),
which keeps the image small; the prebuilt
`nvcr.io/nvidia/nvhpc:25.7-runtime-cuda12.9-ubuntu24.04` image would work just
as well but is more than 15 GiB.

## Requirements

* NVIDIA driver with CUDA 12 support (the image was verified with 580.95.05).
* A container runtime that exposes GPUs to containers: `nvidia-container-toolkit`
  with CDI enabled, or Docker with `--gpus all` support.
* Enough device memory for the compiled grid — see the table below.
* The meteorological data mounted on the host.

## Build

```bash
# 1. Build the model with OpenACC (writes bin_gpu/ and its build_meta.json).
NVHPC=/opt/nvidia/hpc_sdk/Linux_x86_64/25.7 GPU_CC=cc86 \
    ./scripts/build_gpu.sh

# 2. Stage the NVHPC runtime libraries the binary links against.
NVHPC=/opt/nvidia/hpc_sdk/Linux_x86_64/25.7 \
    ./scripts/stage_nvhpc_runtime.sh

# 3. Build the image from the repository root.
docker build -f projects/containers/gpu/Dockerfile.gpu -t mptrac-web-gpu:local .
```

`scripts/build_gpu.sh` records the compiler, the GPU architecture and the
compile-time dimensions in `bin_gpu/build_meta.json`. The image copies that
file to `/opt/mptrac/src/build_meta.json`; the web runner reads it to decide
which meteorological sources it may offer.

## Run

```bash
cd projects/containers/gpu
cp .env.example .env
# edit .env: data path, port, image tag
docker compose up -d
docker compose logs -f
```

Without Compose:

```bash
docker run -d --name mptrac-web-gpu --gpus all -p 8080:80 \
  -e MET_ACCESS_PATH=/mnt/slmetdata_mnt/met_data/ \
  -v /mnt/slmetdata_mnt:/mnt/slmetdata_mnt:ro \
  mptrac-web-gpu:local
```

The web interface is then on `http://<server>:8080/`. Results include a
`compute.json` that records the backend, the binary checksum, the grid, the
wall time of `trac` and the number of device kernel launches of that run.

## What is verified at start-up

`entrypoint.sh` refuses to start gunicorn unless all three checks pass. A
container that cannot compute on the GPU fails loudly instead of quietly
serving CPU results.

1. **Libraries resolve.** `ldd src/trac` must not report `not found`.
2. **Backend probe** (`projects/web_runner/gpucheck.py`):
   * `src/trac` contains an OpenACC fat binary and the four deposition
     kernels (`module_sedi`, `module_dry_depo`, `module_wet_depo`,
     `module_radio_depo`);
   * at least one CUDA device is visible;
   * the free device memory covers the estimate for the compiled dimensions.
3. **Deposition regression on the device.** `tests/depo_test` is executed
   with `NV_ACC_NOTIFY=1`; at least one device kernel launch must be reported,
   and the output is judged against the CPU reference in
   `tests/depo_test/data.ref` by `tests/depo_gpu/judge.py`:
   * every `depo_*.tab` file byte-identical,
   * all mass/activity columns bit-identical,
   * cloud water columns within 1e-5 relative (1e-9 absolute),
   * the dry-deposition activity budget closed to 1e-5.

   Set `MPTRAC_VERIFY_ON_START=0` to skip this step (~15 s) on restarts.

`GET /healthz` returns the same facts as JSON (`backend`, `gpus`, `dims`,
`vram_estimate_mib`, `problems`) and HTTP 503 when the backend is not usable,
so a load balancer can take a broken node out of service.

## Which meteorological sources a build can serve

`EX x EY` is a capacity, not a resolution: the model reads the grid from the
file (`met->nx`, `met->ny`) and aborts when it does not fit. Build the image
for the largest grid you intend to offer and check the VRAM estimate.

| Build (`MPTRAC_DIMS`) | Covers | Estimated VRAM |
|---|---|---|
| `-DEX=360 -DEY=181 -DEP=140` | 1.0 deg (ERA5 1x1, NCEP 2.5 deg) | 3.6 GiB |
| `-DEX=480 -DEY=241 -DEP=140` | 0.75 deg (ERA-Interim) | 4.6 GiB |
| `-DEX=576 -DEY=361 -DEP=140` | 0.5 deg (MERRA-2) | 6.5 GiB |
| `-DEX=1444 -DEY=724 -DEP=140` | 0.25 deg (IFS/AIFS/GFS, ERA5) | 23.2 GiB |
| `-DEX=1444 -DEY=724 -DEP=140 -DNP=100000` | 0.25 deg, <= 100k particles | 21.3 GiB |

The estimate is dominated by the two meteorological states (`met0`, `met1`);
`NP` only matters for very large particle counts. `gpucheck.py` prints the
same number for any build:

```bash
python3 projects/web_runner/gpucheck.py probe --trac bin_gpu/trac
```

If a visitor selects a source whose grid exceeds the build, the run is
rejected before `trac` starts, with a message naming the required `-DEX/-DEY`.
For a global 0.25 deg deployment use a 24 GiB card (A10, L4, RTX 4090, A30)
and build with the last row of the table.

## Things the GPU build does not change

* Physics and numerics are the same code; only the execution target differs.
  The OpenACC build was accepted against the CPU reference above.
* Results are reproducible run to run on the same GPU. They are **not**
  bit-identical across different GPU architectures, because the deposition
  inventory uses atomic accumulation whose summation order is unspecified.
  Compare runs with a tolerance, not with checksums, when moving hardware.
* One container serves one GPU; `MPTRAC_GPU_SERIAL=1` serialises model runs
  with a file lock so that concurrent requests cannot exhaust the device.

## Troubleshooting

| Symptom | Cause |
|---|---|
| `FATAL: unresolved shared libraries` | image built from the wrong base; the NVHPC runtime is missing |
| `GPU required but ... is not an OpenACC build` | `bin_gpu/` holds a CPU build, or the mount shadows `/opt/mptrac/src` |
| `GPU required but no CUDA device is visible` | container started without a GPU reservation |
| `not enough free GPU memory` | another process (or a second run) holds the card |
| `cannot read ... (1440x721 grid)` | rebuild with larger `-DEX/-DEY`, or pick a coarser source |
| `no device kernel launch` | the driver rejected the kernel; check `nvidia-smi` and the container logs |
