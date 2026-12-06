# GPU deposition regression

Verifies that the deposition paths (`module_sedi`, `module_dry_depo`,
`module_wet_depo`, `module_radio_depo`) run on the GPU and produce the same
numbers as the reference implementation.

`tests/depo_test` is the only test case in the tree that exercises all four
paths: prescribed and aerodynamic dry deposition, gas and aerosol wet
scavenging in and below clouds, radioactive dry/wet deposition and the
coupled decay of already deposited activity, on both the `ei` and the
`era5ml` meteorology. `tests/gpu_test` does not cover deposition at all
(`DRY_DEPO_MODE = 0`, no `RADIO_DEPO`, no `DEPO_BASENAME`), which is why this
harness exists separately.

## Usage

```bash
# 1. build the device version (nvc, OpenACC)
NVHPC=/opt/nvidia/hpc_sdk/Linux_x86_64/25.7 ./scripts/build_gpu.sh

# 2. run the deposition test set on the GPU and judge the result
NVHPC=/opt/nvidia/hpc_sdk/Linux_x86_64/25.7 ./tests/depo_gpu/run.sh
```

The result lands in `./depo_gpu_result`:

| file | content |
|---|---|
| `depo_test.log` | full `trac` output, includes `TIMER_*` and (with `NV_ACC_NOTIFY=1`) every kernel launch |
| `data/` | all output files of the run |
| stdout | the judge table and the activity budget |

Exit code 0 means the deposition quantities are identical to the reference
and the activity budget closes.

## What is compared

`depo_test/run.sh` diffs byte for byte, which a device build cannot satisfy:
nvc and gcc evaluate the trilinear interpolation of `lwc`/`iwc` in a
different order, so those columns differ in the last bits. `judge.py`
therefore separates the two kinds of columns:

| column group | criterion |
|---|---|
| `depo_*.tab` (all of it) | **byte-identical** |
| `atm_*.tab`: activity, mass, `mloss_dry`, `mloss_wet`, `p`, `t`, `ps` | **bit-identical** |
| `atm_*.tab`: `lwc`, `iwc`, `cl`, `rwc`, `swc` | ≤ 1e-5 relative, or ≤ 1e-9 absolute |
| `budget_*.tab` | bit-identical (NaN == NaN) |
| activity budget of `radio_dry` | deposited / lost = 1 within 1e-5 |

The absolute floor for the cloud fields matters: in the dry cases `iwc` is
numerically zero, so the only thing that differs is round-off around
1e-11 kg/kg and the relative difference of that noise is meaningless.

## Expected result

On an RTX 3070 with NVHPC 25.7 and `-gpu=cc86`:

```
23 / 30 files byte-identical with the reference,
 7 / 30 differ only in lwc/iwc (≤ 1.4e-11 kg/kg),
 7 /  7 depo_*.tab byte-identical,
activity budget: 0.999999 … 1.000002
PASS
```

The seven files that are not byte-identical are exactly the ones whose
`atm_*.tab` output carries cloud water content. Every quantity that the
deposition code produces or consumes is identical.
