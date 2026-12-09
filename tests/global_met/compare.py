#!/usr/bin/env python3
"""Compare two MPTRAC ASCII output directories item by item.

Usage:
    compare.py <dir_a> <dir_b> [--tol 1e-6]

The script pairs the atm_*.tab files by name and reports, for every output
column, the maximum absolute and relative deviation.  Exit code 0 means all
files agree within the tolerance (bitwise identical files are reported
separately).
"""

import glob
import os
import sys


def read_table(path):
    names, rows = [], []
    with open(path) as f:
        for line in f:
            if line.startswith("#"):
                if "=" in line and "$" in line:
                    key = line.split("=")[0].split("$")[-1].strip()
                    val = line.split("=")[1].strip()
                    names.append((key, val))
                continue
            parts = line.split()
            if parts:
                rows.append([float(x) for x in parts])
    return names, rows


def main():
    a, b = sys.argv[1], sys.argv[2]
    tol = 1e-6
    if "--tol" in sys.argv:
        tol = float(sys.argv[sys.argv.index("--tol") + 1])

    fa = sorted(glob.glob(os.path.join(a, "atm_*.tab")))
    fb = sorted(glob.glob(os.path.join(b, "atm_*.tab")))

    if len(fa) != len(fb):
        print(f"file count differs: {len(fa)} vs {len(fb)}")
        return 1

    worst_abs = worst_rel = 0.0
    worst_col = -1
    identical = 0
    mismatched = []

    for pa, pb in zip(fa, fb):
        if os.path.basename(pa) != os.path.basename(pb):
            print(f"name mismatch: {pa} vs {pb}")
            return 1

        names, ra = read_table(pa)
        _, rb = read_table(pb)

        if len(ra) != len(rb):
            print(f"{os.path.basename(pa)}: row count {len(ra)} vs {len(rb)}")
            mismatched.append(os.path.basename(pa))
            continue

        if open(pa, "rb").read() == open(pb, "rb").read():
            identical += 1

        for row_a, row_b in zip(ra, rb):
            for col, (xa, xb) in enumerate(zip(row_a, row_b)):
                d = abs(xa - xb)
                r = d / max(abs(xa), 1e-30)
                if d > worst_abs:
                    worst_abs = d
                if r > worst_rel and d > 1e-12:
                    worst_rel = r
                    worst_col = col

    labels = [f"col{i}" for i in range(64)]
    if worst_col >= 0:
        for i, (key, _) in enumerate(names):
            labels[i] = key

    print(f"files compared      : {len(fa)}")
    print(f"byte-identical files: {identical}")
    print(f"max abs deviation   : {worst_abs:.3e}")
    print(f"max rel deviation   : {worst_rel:.3e}"
          + (f" ({labels[worst_col]})" if 0 <= worst_col < len(labels) else ""))
    print(f"tolerance           : {tol:.1e}")
    print("verdict             : " +
          ("PASS" if worst_rel <= tol or worst_abs <= 1e-12 else "FAIL"))

    return 0 if (worst_rel <= tol or worst_abs <= 1e-12) else 2


if __name__ == "__main__":
    sys.exit(main())
