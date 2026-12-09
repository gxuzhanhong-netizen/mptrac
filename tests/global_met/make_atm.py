#!/usr/bin/env python3
"""Create an initial particle file for the global stress cases.

The particles are placed either on a global grid (for the 0.5 degree global
case) or in a compact cluster (for the 0.25 degree window cases).

Usage:
    make_atm.py <file> <jsec> <npart> <seed> [win_nx]
"""

import math
import random
import sys


def main():
    path, jsec, npart, seed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    win_nx = int(sys.argv[5]) if len(sys.argv) > 5 else 0

    rng = random.Random(seed)

    if win_nx == 0:
        # Global grid of particles at 5 km altitude.  A regular grid keeps
        # the run reproducible and samples the whole globe.
        nx = int(math.sqrt(npart * 2.0))
        ny = max(1, npart // nx)
        lines = []
        for j in range(ny):
            lat = -80.0 + 160.0 * j / max(ny - 1, 1)
            for i in range(nx):
                lon = -180.0 + 360.0 * i / nx
                z = 5.0 + 2.0 * math.sin(3.0 * math.radians(lat))
                lines.append(f"{jsec:.0f} {z:.3f} {lon:.4f} {lat:.4f} 1 0\n")
    else:
        # Compact cluster that drifts with the mid-latitude jet.  The
        # spread is about 20 x 12 degrees, which keeps the cloud well
        # inside the 0.25 degree window for several hours.
        # A tight cluster (seed != 0) is used to test the window motion,
        # a wide cluster (seed == 0) fills a large part of the window.
        spread_lon, spread_lat = (10.0, 6.0) if seed == 0 else (5.0, 3.0)
        lines = []
        for _ in range(npart):
            lon = -10.0 + 2 * spread_lon * (rng.random() - 0.5)
            lat = 48.0 + 2 * spread_lat * (rng.random() - 0.5)
            z = 5.0 + 6.0 * rng.random()
            lines.append(f"{jsec:.0f} {z:.3f} {lon:.4f} {lat:.4f} 1 0\n")

    with open(path, "w") as f:
        f.writelines(lines)

    print(f"{path}: {len(lines)} particles")


if __name__ == "__main__":
    main()
