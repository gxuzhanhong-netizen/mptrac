# GPU deployment

What it takes for the web deployment to compute on the GPU **and** to be
right, rather than merely to start.

Scope: `projects/web_runner` (the Flask service), `projects/containers/gpu`
(the image) and the checks they run. The deposition physics itself is
documented in [GPU_DEPO.md](GPU_DEPO.md).

---

## 1. Three ways a "GPU deployment" can be wrong

All three look like success from the outside: the service answers, a ZIP
with trajectory files comes back, and the log contains no error.

| failure | symptom | why it survives a smoke test |
|---|---|---|
| the container runs the CPU binary | correct numbers, no GPU load | results are right, only slow |
| the OpenACC binary runs without a device | dies at the first kernel, supervisor restarts it | a restart loop looks like "flaky" |
| the binary is a GPU build but was compiled for a smaller grid than the data | `read_met()` aborts mid-run | only shows up for the sources nobody tested |
| the run silently uses a truncated/degraded configuration | numbers that are close but not the reference | nobody diffs against a reference |

The deployment therefore refuses to start unless the backend is really the
GPU, and refuses to run a source whose grid does not fit the binary.

## 2. Start-up gates

`projects/containers/gpu/entrypoint.sh` runs before gunicorn:

| gate | check | failure mode |
|---|---|---|
| libraries | `ldd src/trac` has no `not found` | `FATAL: unresolved shared libraries` |
| backend | `src/trac` contains an OpenACC fat binary with the four deposition kernels; `cudaGetDeviceCount > 0`; free VRAM >= estimate | `GPU required but ... is not an OpenACC build` / `no CUDA device is visible` |
| numerics | `tests/depo_test` executed with `NV_ACC_NOTIFY=1`; device kernel launches counted; output judged against the CPU reference `tests/depo_test/data.ref` | `no deposition kernel ran on the device` / judge failure |

The gates are also available without the container:

```bash
python3 projects/web_runner/gpucheck.py probe --trac bin_gpu/trac --require-gpu
python3 projects/web_runner/gpucheck.py capacity --trac bin_gpu/trac --nx 1440 --ny 721
```

`gpucheck.py` reads `bin_gpu/build_meta.json`, which `scripts/build_gpu.sh`
writes at the end of every build (compiler, `GPU_CC`, `EX/EY/EP/NP`, md5 of
`trac`, list of kernels found in the binary).

## 3. Capacity is not resolution

MPTRAC stores the meteorological fields in arrays whose size is fixed at
compile time (`EX x EY x EP`), but reads the actual grid from the file
(`met->nx`, `met->ny`). A build with `EX=360` computes exactly the same
numbers as a build with `EX=1444` for a 1-degree file — and aborts for a
0.25-degree one:

```
mptrac.c:9989: if (met->nx < 2 || met->nx > EX) -> error "Number of longitudes exceeds EX"
```

The web runner knows the grid of every source it offers and rejects the run
before `trac` starts, naming the required `-DEX/-DEY`. The device memory is
dominated by the two meteorological states (`met0`, `met1`), both resident:

```
VRAM ~= 2 * EX*EY*EP*76.7 B  +  NP*(152 + 61) B  +  340 MiB
```

| build | sources it can serve | estimated VRAM |
|---|---|---|
| `-DEX=360 -DEY=181 -DEP=140` | ERA5 1x1, NCEP 2.5 deg | 3.7 GiB |
| `-DEX=480 -DEY=241 -DEP=140` | ERA-Interim 0.75 deg | 4.6 GiB |
| `-DEX=576 -DEY=361 -DEP=140` | MERRA-2 0.5 deg | 6.5 GiB |
| `-DEX=1444 -DEY=724 -DEP=140` | IFS/AIFS/GFS, ERA5 0.25 deg | 23.2 GiB |
| `-DEX=1444 -DEY=724 -DEP=140 -DNP=100000` | same, up to 100k particles | 21.3 GiB |

The coefficients come from the measured sizes of the cc86 build at
`EX*EY*EP = 360*181*140`, `NP = 1e7`: `atm_t` 1449.6 MiB, `cache_t` 581.7 MiB,
`met_t` 667.2 MiB.

## 4. Numerical acceptance

The GPU build is accepted against a CPU reference, not against itself.

**Deposition (every start-up).** `tests/depo_test` covers dry deposition in
both modes, wet scavenging in and below cloud, sedimentation, and the
radioactive decay coupling, on two meteorological data sets. Criteria
(`tests/depo_gpu/judge.py`):

* every `depo_*.tab` byte-identical to the reference;
* every mass/activity column bit-identical;
* `lwc`/`iwc`/`cl`/`rwc`/`swc` within 1e-5 relative or 1e-9 absolute
  (nvc and gcc evaluate the cloud-water interpolation in a different order);
* the dry-deposition activity budget closed to 1e-5.

Measured in the deployed container:

```
device kernel launches during verification: 174 (deposition: 23)
Pb210   ratio 0.999999     Be7    ratio 1.000002
Cs137   ratio 0.999999     I131   ratio 1.000002
PASS: deposition quantities are identical, cloud fields agree within
      tolerance, activity is conserved
```

**Transport and the other modules.** `tests/gpu_test` (3 days, 44 output
files, turbulence, convection, mixing, statistics, ensemble, VTK) compares
byte for byte against its reference: 44 of 44 files identical, exit status 0,
when run in the deployed image. Transport, mixing, convection and the output
layers are therefore bit-compatible with the CPU build as well; the only
tolerance in the acceptance is the cloud-water interpolation of the
deposition suite.

**Determinism.** Two runs of the same case on the same GPU produce
byte-identical output: two HTTP requests with identical form data yielded 122
of 122 identical output files. Across GPU architectures the deposition
inventory is not bitwise reproducible, because the ground-grid accumulation
uses `atomic update` and the summation order is unspecified; compare with a
tolerance when moving hardware.

## 5. One run at a time

A single `trac` process claims the whole card at deployment dimensions, so
two concurrent requests would exhaust the device. `MPTRAC_GPU_SERIAL=1`
(default) serialises runs with an `flock` on `/tmp/mptrac-gpu.lock`, which
works across the gunicorn workers because they are separate processes. Before
a run, the free memory is compared with the estimate and the request is
rejected with a clear message if it does not fit.

## 6. Per-run accounting

Every result ZIP carries `compute.json`:

```json
{
  "backend": "gpu",
  "backend_label": "GPU: NVIDIA GeForce RTX 3070",
  "trac_binary": "/opt/mptrac/src/trac",
  "binary_md5": "96e04dc6f27c19c62a0b1c30ceb4b4a5",
  "gpu_targets": ["sm_86"],
  "gpu_cc": "cc86",
  "dims": {"EX": 360, "EY": 181, "EP": 140, "NP": 10000000},
  "met_grid": [120, 61],
  "particles": 500,
  "trac_seconds": 0.833,
  "kernel_launches": 848,
  "acc_notify": true
}
```

`kernel_launches` is filled when `MPTRAC_ACC_NOTIFY=1` is set (848 for the
500-particle, 6-hour case above, of which 23 were deposition kernels); it is
`null` in production, because NVHPC prints one `launch CUDA kernel ...` line
per device operation and a 30-day run would drown the log. The start-up
verification always runs with notify enabled, so the device path is proven on
every start.

`GET /healthz` returns backend, device, dims, VRAM estimate and any problem as
JSON, with HTTP 503 when the backend is unusable, so a load balancer can drop
a node that lost its GPU.

## 7. Negative tests

Both were run against the deployed image:

```
# no device reserved
$ docker run --rm mptrac-web-gpu:local
error: GPU required but no CUDA device is visible (cudaGetDeviceCount returned 35)
[entrypoint] FATAL: the configured compute backend is not usable
exit code 1

# a CPU build mounted over the GPU binary
$ docker run --rm --gpus all -v <cpu-build>/trac:/opt/mptrac/cpu-trac:ro \
      --entrypoint python3 mptrac-web-gpu:local \
      /opt/mptrac/projects/web_runner/gpucheck.py probe --trac /opt/mptrac/cpu-trac --require-gpu
error: GPU required but /opt/mptrac/cpu-trac is not an OpenACC build (unknown)
```

The second case reports `unknown` rather than `cpu` on purpose: the binary is
not an OpenACC build while the build metadata next to the deployment says it
is, and the probe refuses to trust either.

```
# a 0.25-degree source against a build with EX=360
POST /run  met_source=ifs_6h
HTTP 400  The deployed model binary cannot read ECMWF IFS (1440x721 grid):
          meteorological grid has 1440 longitudes but this build can hold
          only 360 (EX=360). Rebuild it with larger -DEX/-DEY or select a
          coarser source.
```

## 8. Limits

* **8 GiB is enough for a 1-degree test bed, not for a global service.** The
  card in this deployment (RTX 3070, 8 GiB) runs the 360x181 build, which
  serves 1-degree sources only. A 0.25-degree service needs the 1444x724
  build on a 24 GiB card.
* **No multi-GPU, no MPS.** One container, one device, one run at a time.
  Multiple replicas on multiple GPUs are fine; two replicas on one GPU are
  not.
* **GPU changes speed, not physics.** The physical parameterisations,
  time stepping and output are the same code; the acceptance above is what
  makes the results interchangeable with the CPU build.
* **The verification costs ~15 s at start-up.** It is on by default because a
  node that cannot compute on the GPU is worse than a node that starts late.
  Set `MPTRAC_VERIFY_ON_START=0` on restarts.

## 9. Reproduce

```bash
NVHPC=<hpc-sdk-root> GPU_CC=cc86 ./scripts/build_gpu.sh
NVHPC=<hpc-sdk-root> ./scripts/stage_nvhpc_runtime.sh
docker build -f projects/containers/gpu/Dockerfile.gpu -t mptrac-web-gpu:local .
docker run --rm --gpus all -p 8080:80 mptrac-web-gpu:local      # serves real data
docker run --rm --gpus all -p 8080:80 -e MPTRAC_TEST_MODE=1 \
       mptrac-web-gpu:local                                      # bundled test data
curl -s localhost:8080/healthz | python3 -m json.tool
```
