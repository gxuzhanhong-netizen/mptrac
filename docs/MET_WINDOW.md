# Sliding meteo windows: global grids on an 8 GB GPU

How MPTRAC processes a global 0.25° or 0.5° grid on a GPU with 8 GB of
memory, what the window does to the numbers (nothing, as long as the
margins are respected), and what was measured to show that.

Scope: `src/mptrac.[ch]`, `src/trac.c`, `tests/global_met/`.

---

## 1. Why a window is needed

The meteo buffers are statically sized. Every field in `met_t` is
`float[N_METVAR][EX][EY][EP]`, so the cost of one buffer is

```
sizeof(met_t) = 10736 bytes per grid point   (EP = 140, N_METVAR = 13)
```

and two buffers (`met0`, `met1`) are resident on the device at all
times because the model interpolates linearly in time between them.

| grid | cells | one buffer | two buffers |
|---|---|---|---|
| 0.5°, 720 × 361 | 259 920 | 2 662 MiB | 5 324 MiB |
| 0.25°, 1440 × 721 | 1 038 240 | 10 630 MiB | 21 260 MiB |

The 0.5° grid fits into 8 GB; the 0.25° grid does not fit by a factor of
three, no matter how the particle array is sized. Raising `EX`/`EY` to
1442 × 722 to hold it would need 21 GiB for the two buffers alone.

So the 0.25° case has to be processed in **spatial windows**: the meteo
buffers hold a `win_nx × win_ny` sub-window of the global grid, the
window is moved when the particle cloud approaches its edge, and the
sub-window is re-read from the same netCDF files by hyperslab.

## 2. What the window changes

### 2.1 Data structure

`met_t` keeps the compile-time capacity (`EX`, `EY`, `EP`) and gains a
description of the window that currently occupies it:

| field | meaning |
|---|---|
| `win` | 1 if the buffer holds a window, 0 for a full global grid |
| `win_ix0`, `win_iy0` | origin of the window in the global grid |
| `win_nx`, `win_ny` | number of cells held in the buffer |
| `nx_glob`, `ny_glob` | dimensions of the global grid in the file |

`met->nx`/`met->ny` keep their usual meaning — the number of cells
*available* to the interpolation — and are set to `win_nx`/`win_ny`.
Everything downstream (`read_met_pv`, `intpol_met_*`, `module_*`) works
unchanged, because it only ever looks at `met->nx`, `met->ny`, `met->lon[]`
and `met->lat[]`.

### 2.2 Reading

`read_met_nc_2d()` / `read_met_nc_3d()` branch on `met->win` and call
`read_met_nc_win_2d()` / `read_met_nc_win_3d()`, which

* build `start[]`/`count[]` for `nc_get_vara_*` from the window origin,
  accepting any number of leading dimensions (so `(time,lat,lon)`,
  `(time,lev,lat,lon)` and `(time,lev,lat,lon)` with extra leading axes
  all work);
* read the window in **two pieces** when it crosses 0° longitude
  (`win_ix0 + win_nx > nx_glob`): the eastern piece up to the last
  column, then the western piece from column 0, so the window stays
  contiguous in the buffer;
* handle `short` packed variables and `_FillValue`/`missing_value` the
  same way as the non-window path;
* only ever allocate `win_nx × win_ny (× win_ny)` floats for the
  temporary buffer instead of `EX × EY × EP`.

Longitudes in the window are stored **continuous**, i.e. a window that
crosses the date line has `lon[]` running past 180° and beyond 360°.
`met_window_set()` enforces this with
`if (i > 0 && v < lon[i-1]) v += 360.`.

### 2.3 Moving the window

Two calls in `trac.c`:

```c
mptrac_met_window_init(ctl, clim, atm, met0, met1, ctl->t_start);   /* before the loop */
...
mptrac_get_met(...);
mptrac_met_window_check(ctl, clim, atm, &met0, &met1);             /* after every met update */
```

`mptrac_met_window_init()` reads the first meteo file to learn the global
grid, places the initial window around the particle cloud, and copies the
geometry into the second buffer.

`mptrac_met_window_check()` re-reads **both** buffers when the cloud gets
within a margin of the window edge. Re-reading both is what keeps the
linear interpolation in time valid: the window of `met0` and `met1` must
be the same region, or a particle near the edge would interpolate between
two different parts of the atmosphere. The meteo file names of the two
buffers are tracked (`met_window_file0/1`, swapped together with the
pointers in `mptrac_get_met`), and the model times are restored after the
re-read.

On the GPU the check has to see the *current* particle positions, so
`mptrac_met_window_check()` issues an `acc_update_host` of `lon`/`lat`
before evaluating the bounding box. Without it the window lags one output
interval behind the cloud (this was a real bug: it produced byte-different
results at every output step after the first move).

### 2.4 Margins: why 7 cells

`read_met_pv()` derives potential vorticity with a horizontal stencil
(`ix ± 1`, `iy ± 1`). The outermost ring of cells of a window therefore
has a different PV than the same cells of the global grid, and PV is used
for the vertical coordinate conversion and for diabatic heating. A window
that ends exactly at the cloud would feed wrong PV to the outermost
particles.

The implementation therefore requires

```
need_x = ceil(lon extent in cells) + 7
need_y = ceil(lat extent in cells)  + 7
```

and refuses to run (`ERRMSG`, not a warning) if `need + 6` does not fit
into the window. Refusing is deliberate: a silently too-small window
produces plausible-looking but wrong trajectories, which is the worst
possible failure mode for a transport model.

The margin around the cloud is `MET_WINDOW_MARGIN` (default 0.15) of the
window size, at least 3 cells, and never more than half of the slack.

### 2.5 The longitude frame

`module_position()` normalizes particle longitudes into `[-180, 180)`,
while a window that crosses the date line has `lon[]` outside that range.
`module_timesteps()` therefore converts the particle longitude into the
window frame before comparing it with the window edges:

```c
double lon = fmod(atm->lon[ip], 360.);
if (lon < met0->lon[0])            lon += 360.;
else if (lon > met0->lon[met0->nx - 1]) lon -= 360.;
```

Particles outside the window in the *local* decomposition sense are
frozen (`cache->dt[ip] = 0`) as before; with a window this only happens
if the cloud outgrows the window, which the margin check prevents.

## 3. Control parameters

| parameter | default | meaning |
|---|---|---|
| `MET_WINDOW` | `0` | `1` = read the meteo data in spatial windows |
| `MET_WINDOW_NX` | `0` | window width in cells; `0` = as large as `EX` allows |
| `MET_WINDOW_NY` | `0` | window height in cells; `0` = as large as `EY` allows |
| `MET_WINDOW_MARGIN` | `0.15` | margin around the cloud, as a fraction of the window |
| `MET_WINDOW_VERBOSE` | `1` | log every window placement |

`MET_WINDOW=1` is only allowed for netCDF input without domain
decomposition; the control-parameter check rejects other combinations.

Typical use, 0.25° global data on an 8 GB device with a binary compiled
for `EX=722, EY=361`:

```
MET_TYPE = 0
MET_WINDOW = 1
MET_WINDOW_NX = 720
MET_WINDOW_NY = 360
```

With `EX=402, EY=302` (a smaller, cheaper binary for regional work) the
same data can still be processed, with a 400 × 300 window.

## 4. Memory precheck

`mptrac_alloc()` adds up `sizeof()` of every structure that will be
placed in a device data region and compares it with
`acc_get_property(dev, acc_device_nvidia, acc_property_free_memory)`
(OpenACC 3.1):

```
Insufficient device memory: the model needs 5.68 GiB but only 5.12 GiB
are free. Reduce NP, EX, EY or DEP at compile time, or use MET_WINDOW
to process the grid in spatial windows.
```

This turns the previous failure mode — `CUDA_ERROR_OUT_OF_MEMORY` in the
middle of `acc_enter_data`, after the meteo files have been read — into a
diagnostic at startup.

Measured requirement of the build used for the tests
(`EX=722, EY=361, DEP=140, NP=1 000 000`):

| structure | size |
|---|---|
| `met0`, `met1` | 2 × 2 669 MiB |
| `atm_t` | 145 MiB |
| `cache_t` | 58 MiB |
| `clim_t` | 15 MiB |
| `depo_t` | 8 MiB |
| **total** | **5 564 MiB** |

## 5. Release validation

### 5.1 Test setup

Synthetic global fields with analytic structure (temperature, zonal wind
with a jet, wave-like vertical velocity, surface pressure, geopotential),
written as netCDF4 with `time, lev, lat, lon` layout:

| data set | grid | levels | files | step |
|---|---|---|---|---|
| 0.5° | 720 × 361 | 140 (1 … 1000 hPa) | 9 | 6 h |
| 0.25° | 1440 × 721 | 140 | 2 | 6 h |

100 000 particles, initialized as a compact cluster around 48°N, 10°W so
that the cloud drifts across the window edge and forces window moves.

Backends: the same source compiled with `gcc` (no OpenACC) and with
`nvhpc -acc`, both with `EX=722, EY=361, DEP=140, NP=1 000 000`, run on
an RTX 3070 (8 192 MiB total, 6 900 MiB free at start).

Tools: `tests/global_met/gen_global_met.c` (data),
`make_atm.py` (particles), `run_case.sh` (one case, CPU or GPU, records
wall time, peak RSS, peak device memory, window moves),
`run_matrix.sh` (the whole matrix), `compare.py` (byte/field-wise
comparison of two output directories), `subgrid.c` (extracts a window from
a global file to produce an independent reference).

### 5.2 Consistency

A windowed run must reproduce the unwindowed run. Compared outputs are
the full `atm_*.tab` files, byte for byte.

| reference | comparison | backend | files | identical | max abs dev |
|---|---|---|---|---|---|
| 0.5° global, no window | vs. `MET_WINDOW=1`, full 720 × 361 window | CPU | 8 | 8 | 0 |
| 0.5° global, no window | vs. 200 × 120 window | CPU | 8 | 8 | 0 |
| 0.5° global, 18 h | vs. full window | CPU | 20 | 20 | 0 |
| 0.5° global, 18 h | vs. 80 × 70 window, 2 moves | CPU | 20 | 20 | 0 |
| 0.25° global, 400 × 300 window | vs. 80 × 70 window, 2 moves | CPU | 8 | 8 | 0 |
| 0.25° global, 400 × 300 window | vs. 400 × 300 cut out of the global file | CPU | 8 | 8 | 0 |
| all six of the above | same, on GPU | GPU | 8…20 | all | 0 |

Additional 0.25° checks: a 720 × 361 window (the largest the binary
supports, i.e. a quarter of the global grid) gives byte-identical output
to the 400 × 300 window, and a binary compiled for `EX=402, EY=302`
gives byte-identical output to the `EX=722` binary for the same 400 × 300
window.

### 5.3 CPU / GPU agreement

| case | outputs | identical | max abs dev |
|---|---|---|---|
| 0.5° global, 48 h | 50 | 50 | 0 |
| 0.5° global, 6 h, no window | 8 | 8 | 0 |
| 0.5° global, 6 h, full window | 8 | 8 | 0 |
| 0.5° global, 6 h, 200 × 120 window | 8 | 8 | 0 |
| 0.5° global, 18 h, no window | 20 | 20 | 0 |
| 0.5° global, 18 h, full window | 20 | 20 | 0 |
| 0.5° global, 18 h, 80 × 70 window | 20 | 20 | 0 |
| 0.25° global, 400 × 300 window | 8 | 8 | 0 |
| 0.25° global, 80 × 70 window | 8 | 8 | 0 |
| 0.25° global, 400 × 300 sub-grid file | 8 | 8 | 0 |

The two compilers produce bit-identical trajectories here because all
arithmetic in the hot path is single precision and both builds use the
same expression order; `-ffast-math` is not enabled. The tolerance used
by `compare.py` is 1e-6, but the measured deviation is exactly zero.

### 5.4 Performance and device memory

RTX 3070, 100 000 particles. `vram` is the increase of
`nvidia-smi memory.used` over the idle value during the run.

| case | grid | window | moves | CPU wall | GPU wall | GPU vram |
|---|---|---|---|---|---|---|
| 48 h | 0.5° global | none | – | 124.1 s | **58.3 s** | 5 734 MiB |
| 6 h | 0.5° global | none | – | 12.0 s | 20.1 s | 5 736 MiB |
| 6 h | 0.5° global | 720 × 361 | – | 18.1 s | 19.1 s | 5 736 MiB |
| 6 h | 0.5° global | 200 × 120 | – | 9.3 s | **5.2 s** | 5 733 MiB |
| 18 h | 0.5° global | none | – | 19.2 s | 24.2 s | 5 736 MiB |
| 18 h | 0.5° global | 720 × 361 | – | 28.0 s | 38.4 s | 5 735 MiB |
| 18 h | 0.5° global | 80 × 70 | 2 | 26.1 s | **11.8 s** | 5 735 MiB |
| 6 h | 0.25° global | 400 × 300 | – | 7.8 s | 7.6 s | 5 734 MiB |
| 6 h | 0.25° global | 720 × 361 | – | 14.5 s | 17.8 s | 5 734 MiB |
| 6 h | 0.25° global | 80 × 70 | 2 | 14.6 s | 15.3 s | 5 733 MiB |
| 6 h | 0.25° sub-grid | 400 × 300 | – | 6.7 s | 8.3 s | 5 735 MiB |

Peak total device memory 6 141 MiB of 8 192 MiB, i.e. 2.0 GiB of headroom;
the model's own footprint is 5 734 MiB, the rest is the CUDA context.

Reading the table honestly: at 100 000 particles the short runs are
dominated by reading and uploading 5.3 GB of meteo fields, so the GPU is
*not* faster than the CPU for a 6 h run — it pays the same I/O and adds
the transfer. The GPU wins where the particle work dominates: 48 h on the
global grid (2.1×) and the small-window 18 h case (2.2×). The point of
the window is not speed in these tests but the ability to run the 0.25°
grid at all on an 8 GB device.

A binary compiled for `EX=402, EY=302` runs the same 0.25° 400 × 300 case
with a 2 877 MiB footprint instead of 5 734 MiB, at the same wall time
(7.1 s), and produces the same numbers.

### 5.5 Stability

Three consecutive GPU runs of the two moving-window cases (0.25° 80 × 70
and 0.5° 18 h 80 × 70) were compared pairwise: every output file is
byte-identical across repetitions, and the window-move sequence
(`MET_WINDOW: ... cells at (ix, iy)`) is identical as well. No run needed
more than a single attempt; no `CUDA_ERROR_OUT_OF_MEMORY`.

### 5.6 Verdict against the release criteria

| criterion | requirement | result |
|---|---|---|
| accuracy | windowed run == unwindowed run, tolerance 1e-6 | byte-identical, dev = 0 |
| accuracy | GPU == CPU, tolerance 1e-6 | byte-identical, dev = 0 |
| memory | fits 8 GB with headroom | 5 734 MiB model + context, 2.0 GiB free |
| performance | 0.25° and 0.5° both runnable | both run; 0.5° 48 h 58 s on GPU |
| stability | repeated runs identical, no OOM | 3/3 identical, no OOM |

## 6. Limitations

* The window requires a regular latitude/longitude grid with `lon` and
  `lat` coordinate variables. Gaussian, reduced or rotated grids are
  rejected with an error message.
* `MET_WINDOW=1` is incompatible with domain decomposition
  (`DD=1`), which already provides its own spatial decomposition.
* The window is chosen from the particle bounding box. A cloud that
  spreads over more cells than the window provides is an error, not a
  silent degradation; `EX`/`EY` or `MET_WINDOW_NX`/`NY` have to be raised.
* Vertical extent is not windowed: all `EP` levels of the window columns
  are always resident, which is why `sizeof(met_t)` is linear in `EP`.
  Reducing `DEP` is the lever for memory on levels, reducing the window
  for memory on columns.
* Moving the window re-reads the meteo files. With a slow filesystem and
  frequent moves this cost is visible; the margin (`MET_WINDOW_MARGIN`)
  is the knob that trades memory for move frequency.
