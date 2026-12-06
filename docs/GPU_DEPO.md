# GPU deposition path

Status of the deposition code in the OpenACC build, the evidence that it
runs on the device, and the limits that have to be respected when the
ground inventory is used as a scientific product.

Scope: `module_sedi`, `module_dry_depo`, `module_wet_depo`,
`module_radio_depo`, and the `depo_t` ground inventory.

---

## 1. Where the deposition state lives

`depo_t` holds four cumulative activity fields (`Apb210`, `Abe7`, `Acs137`,
`Ai131`), each `EX * EY` doubles. With `EX=360`, `EY=181` that is 1.99 MiB,
small enough to keep resident on the device for the whole run:

| stage | code | what happens |
|---|---|---|
| allocation | `mptrac_alloc` | host allocation, `acc enter data create(depoup[:1])` |
| every task | `mptrac_init(..., depo)` | `acc update device(depo[:1])` — 2 MiB |
| every step | `module_radio_depo` | particles accumulate into the grid with `acc atomic update`, entirely on device |
| output only | `mptrac_write_output` | `acc update host(depo[:1])` when `DEPO_DT_OUT` fires |

The accumulation loop is

```c
PARTICLE_LOOP(0, atm->np, 1,
              "acc data present(ctl,cache,met0,met1,atm,depo)") {
  ...
  #pragma acc atomic update
  depo->Apb210[ix * EY + iy] += ...
}
```

with four atomic updates, one per nuclide. No host round trip is involved
between two output times.

## 2. Particle transfer granularity

`atm_t` is sized for `NP = 10^7` parcels and `NQ = 15` quantities, so

```
sizeof(atm_t)   = 1449.58 MiB
sizeof(cache_t) =  581.74 MiB
sizeof(clim_t)  =   15.32 MiB
sizeof(depo_t)  =    1.99 MiB
sizeof(met_t)   =  667.16 MiB      (EX/EY/EP = 360/181/140)
```

`mptrac_update_host()` is called once per time step as soon as any output is
enabled, and `mptrac_update_device()` once per task. Transferring the whole
structure therefore moves 1.4 GiB per call although only `atm->np` entries
are live — at 10^4 parcels that is a factor of 1000 in useless PCIe traffic.

Both functions now copy the active prefix only:

```c
const int npatm = atm->np;
#pragma acc update device(atm->np, atm->time[0:npatm], atm->p[0:npatm],
                          atm->lon[0:npatm], atm->lat[0:npatm])
for (int iq = 0; iq < NQ; iq++)
  #pragma acc update device(atm->q[iq][0:npatm])
```

Measured on `tests/depo_test` (same test, same hardware, old binary built
before the change):

| timer | before | after |
|---|---|---|
| `UPDATE_DEVICE` (6 calls) | 0.498 s, mean 83 ms | 0.276 s, mean 46 ms |
| `UPDATE_HOST` (2 calls) | 0.811 s, mean 405 ms | 0.0003 s, mean 0.12 ms |

`cache_t` (582 MiB, transferred per task via `cache[:1]`) is the largest
remaining transfer in a deposition run. It is left untouched here because
`cache->iso_ps` and friends are indexed up to `iso_n`, which is not bounded
by `atm->np` when `ISOSURF=4`; slicing it needs a change of the isosurface
bookkeeping, not of this function.

## 3. Evidence that the kernels run on the device

Static: the fat binary contains the four kernels.

```
$ cuobjdump --list-elf src/trac
  pgcudafat...sm_86.cubin            (-gpu=cc86; default is cc80,cc90)

$ cuobjdump -sass src/trac | grep 'Function :'
  _8mptrac_c_module_dry_depo_..._gpu
  _8mptrac_c_module_wet_depo_..._gpu
  _8mptrac_c_module_radio_depo_..._gpu
  _8mptrac_c_module_sedi_..._gpu
```

Runtime with `NV_ACC_NOTIFY=1` on `tests/depo_test` (two model steps per
case):

```
module_wet_depo    8 launches
module_radio_depo  7 launches
module_sedi        4 launches
module_dry_depo    4 launches
```

No host fallback, and the `present` clauses only assert presence, they do not
move data, so a step adds no PCIe traffic beyond the output-time pull.

## 4. Numerical agreement with the reference

`tests/depo_gpu/run.sh` runs `tests/depo_test` on the GPU and judges it with
the criteria in `judge.py`.

| comparison | result |
|---|---|
| `depo_*.tab` vs `data.ref` | **7 / 7 byte-identical** |
| all files vs `data.ref` | 23 / 30 byte-identical |
| the other 7 | differ only in `lwc`/`iwc`, ≤ 1.4e-11 kg/kg |
| gcc CPU build vs `data.ref` | 30 / 30 byte-identical |

The seven remaining files are exactly those whose `atm_*.tab` carries cloud
water content. The difference is the last-bit ordering of the trilinear
interpolation in `intpol_met_space_3d`; `iwc` is numerically zero in the dry
cases (`-1.4e-11` in the reference too, i.e. the reference is negative as
well), so only round-off is being compared there.

## 5. First-principles checks

**(a) Activity budget.** In `radio_dry` two parcels sit inside the surface
layer and one above it, `RADIO_DECAY=0`. Everything that leaves the ensemble
must appear in the inventory:

| nuclide | particle loss [Bq] | deposited [Bq] | ratio |
|---|---|---|---|
| Pb-210 | 17.892431 | 17.892421 | 0.999999 |
| Be-7 | 8.973054 | 8.973075 | 1.000002 |
| Cs-137 | 17.892431 | 17.892421 | 0.999999 |
| I-131 | 4.493257 | 4.493266 | 1.000002 |

Residual 2.4e-6, i.e. the `%.6g` output precision.

**(b) Closed-form solution.** A single grid cell, all parcels inside the
surface layer, `vdep = 2e-3 m/s`, `dz = 30 m`, `dt = 180 s`. The inventory
then decays as `exp(-vdep/dz * t)`, so the deposited activity after one step
is `M0 * (1 - exp(-vdep/dz * dt))`:

| parcels | deposited [Bq] | analytic [Bq] | relative |
|---|---|---|---|
| 2 000 | 24.095022487 | 24.095020736 | 7.3e-8 |
| 200 000 | 4771.316294 | 4771.302927 | 2.8e-6 |

The 200 k case is limited by the `%.6g` format of `depo_*.tab`.

**(c) Reproducibility.** Two consecutive GPU runs give 44 / 44 identical
files, and the 200 k single-cell case gives the same md5 for GPU run 1, GPU
run 2 and the gcc CPU run (`8e2d201a…`). The `acc atomic update` order is
therefore reproducible on this device, and the GPU and CPU accumulate the
same bits.

## 6. Limits that matter for scientific use

1. **Sedimentation does not create a surface sink.** `module_sedi` only
   lowers `p`; `module_position` clamps parcels at `ps` and the mass is not
   removed. Running `SEDI=1` without `DRY_DEPO_MODE >= 1` lets aerosol pile
   up at the surface with no flux out of the atmosphere.
2. **The grid inventory knows four nuclides only.** `depo_t` and
   `module_radio_depo` hard-code Pb-210, Be-7, Cs-137, I-131. SO2, black
   carbon or volcanic ash get no deposition map — use `budget_*.tab` or the
   per-parcel `mloss_dry`/`mloss_wet` instead.
3. **Parcels outside the grid are dropped silently.** When `ingrid` is not
   satisfied nothing is accumulated, nothing is reported. With a regional
   `GRID_LON0..GRID_LAT1` window the inventory is biased low by an unknown
   amount.
4. **The inventory is cumulative since `t_start`**, not an interval
   increment. Summing adjacent output times double counts; subtract
   consecutive files to get a period flux.
5. **Not bit-reproducible across platforms.** Atomic accumulation order plus
   chaotic advection (4.7 % divergence after three days) means comparisons
   must use relative deviation and the budget residual, never `diff`.
6. **`RADIO_DEPO` and `DRY_DEPO_MODE`/wet scavenging are independent.**
   Nothing stops a configuration that treats the same mass as activity and as
   mass: it is removed twice and booked in two different places
   (`depo_*.tab` for the first, `mloss_dry`/`mloss_wet` for the second).

## 7. Cost

| case | `module_radio_depo` per call |
|---|---|
| 2 000 parcels | 0.12 ms |
| 200 000 parcels | 0.40 ms (max 0.62 ms) |

`tests/depo_test` end to end: 8.8 s on the GPU including container start-up,
3.3 s on the CPU. The GPU is slower at this size because the grid is far too
small to fill the card — that is expected and unrelated to deposition.
