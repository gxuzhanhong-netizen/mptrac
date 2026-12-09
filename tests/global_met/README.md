# Global-grid tests for the sliding meteo window

Reproduces the validation described in [docs/MET_WINDOW.md](../../docs/MET_WINDOW.md):
a windowed run of a global grid has to give the same trajectories as an
unwindowed run, and the same trajectories on CPU and GPU.

The data are synthetic (analytic temperature, wind and pressure fields)
rather than a reanalysis, so no external download is needed and the test
can be run on any machine with netCDF and a compiler.

## Tools

| file | purpose |
|---|---|
| `gen_global_met.c` | writes synthetic global meteo files (`u, v, w, t, ps, z`) |
| `make_atm.py` | writes the initial particle file (`time z lon lat q…`) |
| `subgrid.c` | cuts a window out of a global file, for an independent reference |
| `run_case.sh` | runs one case on CPU or in a GPU container, records time and memory |
| `run_matrix.sh` | runs the whole matrix and writes `matrix.tsv` |
| `compare.py` | compares two output directories, byte-wise and field-wise |

## Build

```bash
gcc -O2 -o gen_global_met gen_global_met.c -lnetcdf
gcc -O2 -o subgrid       subgrid.c       -lnetcdf
```

The model itself has to be compiled with a capacity that holds the window
you want to test, e.g. the 0.5° global grid:

```bash
cd ../../src
make COMPILER=gcc DEFINES="-DEX=722 -DEY=361 -DEP=140 -DNP=1000000"
```

for the CPU reference, and `scripts/build_gpu.sh` with
`MPTRAC_DIMS="-DEX=722 -DEY=361 -DEP=140 -DNP=1000000"` for the GPU build.

## Data

```bash
# 0.5°: 720 x 361, 140 levels, 9 files of 6 h
./gen_global_met /data/met05/ifs_ 720 361 140 9 6 2011 6 5 0

# 0.25°: 1440 x 721, 140 levels, 2 files of 6 h
./gen_global_met /data/met025/ifs_ 1440 721 140 2 6 2011 6 5 0
```

File names become `ifs_2011_06_05_00.nc`, `…_06.nc`, … and are found by
the usual `METBASE`/`DT_MET` logic.

## Running one case

```bash
./run_case.sh <workdir> <metbase> <hours> <npart> <dt_met> <dt_mod> <dt_out> \
              <win_nx> <win_ny> <gpu> [image] [seed] [force_window]
```

`win_nx win_ny = 0 0` means no window. `gpu=1` runs the binary inside the
GPU container (needs `bin_gpu/`). `force_window=1` sets `MET_WINDOW=1`
even for a full-size window, which is the way to check that the window
path reproduces the plain path.

Each run writes `summary.txt` (`wall_s`, `peak_rss_mb`, `peak_vram_mb`,
`outputs`, `moves`, first window placement) next to `trac.log`.

## Running the matrix and checking it

```bash
./run_matrix.sh /data/matrix both      # cpu + gpu
```

then compare the pairs that must agree:

```bash
python3 compare.py /data/matrix/g05_nonw6/cpu/data /data/matrix/g05_full6/cpu/data
python3 compare.py /data/matrix/q025_400/cpu/data /data/matrix/q025_slide/cpu/data
python3 compare.py /data/matrix/q025_400/cpu/data /data/matrix/q025_400/gpu/data
```

`compare.py` prints the number of files, the number of byte-identical
files, the maximum absolute and relative deviation per column, and a
verdict against a tolerance (default `1e-6`).

## Independent reference

`subgrid.c` cuts the same window out of the global file and rewrites the
coordinates, so the model can read it as a stand-alone regional data set:

```bash
./subgrid ifs_2011_06_05_00.nc reg_2011_06_05_00.nc 1320 400 421 300
```

A windowed run on the global file and a plain run on that sub-grid file
must agree; this checks the hyperslab reading against a second, independent
implementation of the same cut.
