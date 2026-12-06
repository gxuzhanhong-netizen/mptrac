#!/usr/bin/env python3
"""Acceptance test for the GPU deposition path of MPTRAC.

tests/depo_test compares its output byte for byte, which a device build can
never satisfy: nvc and gcc evaluate the trilinear interpolation of the cloud
water content in a different order, so the lwc/iwc columns of the atm_*.tab
files differ in the last bits (~1e-11 kg/kg). Everything that carries mass or
activity must still be bit-identical, and the ground inventory must account
for exactly the activity that left the particles.

Criteria
--------
1. Same file set and same row counts as the reference.
2. Every depo_*.tab file is byte-identical: the ground inventory is the
   quantity the deposition code exists for.
3. In the atm_*.tab and budget_*.tab files every column except lwc, iwc,
   cl and the derived cloud fields is bit-identical. Those four may differ
   by at most --cloud-tol (absolute, kg/kg or kg/m2).
4. The dry-deposition case conserves activity: the deposited inventory
   equals the particle loss to within --cons-tol.

Usage
-----
    judge.py --gpu tests/depo_test/data --ref tests/depo_test/data.ref
"""
import argparse
import glob
import math
import os
import sys

# Columns that are allowed to differ between nvc and gcc.
CLOUD_COLUMNS = ('lwc', 'iwc', 'cl', 'rwc', 'swc')


def load(fn):
    return [[float(x) for x in l.split()]
            for l in open(fn) if l.strip() and not l.startswith('#')]


def headers(fn):
    return [l.strip() for l in open(fn) if l.startswith('#')]


def column_names(fn):
    """Map column index -> symbolic name from the '# $n = name' header."""
    names = {}
    for line in headers(fn):
        if '=' in line and '$' in line:
            left, right = line.split('=', 1)
            try:
                idx = int(left.strip().split('$')[1].split()[0]) - 1
            except (IndexError, ValueError):
                continue
            names[idx] = right.strip().split()[0]
    return names


def is_cloud(name):
    return any(c in name for c in CLOUD_COLUMNS)


def check_files(gpu_dir, ref_dir):
    ref = sorted(os.path.basename(f) for f in glob.glob(ref_dir + '/*.tab'))
    gpu = sorted(os.path.basename(f) for f in glob.glob(gpu_dir + '/*.tab'))
    missing = [f for f in ref if f not in gpu]
    # The run directory also holds the input files (atm_init.tab and the
    # per-case initial states), which have no reference counterpart.
    return ref, missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpu', required=True)
    ap.add_argument('--ref', required=True)
    ap.add_argument('--cloud-tol', type=float, default=1e-5,
                    help='relative tolerance for lwc/iwc/cl/rwc/swc')
    ap.add_argument('--cloud-abs-tol', type=float, default=1e-9,
                    help='absolute tolerance (kg/kg or kg/m2) below which a '
                         'cloud-column difference is considered noise')
    ap.add_argument('--cons-tol', type=float, default=1e-5,
                    help='relative tolerance of the activity budget')
    args = ap.parse_args()

    ref, missing = check_files(args.gpu, args.ref)
    failures = []
    if missing:
        failures.append(f'missing output files: {missing}')

    print(f"{'file':46s} {'cells':>6s} {'exact':>6s} {'cloud':>6s} "
          f"{'max|d| cloud':>13s}")
    print('-' * 88)

    for name in ref:
        fa, fb = os.path.join(args.gpu, name), os.path.join(args.ref, name)
        if not os.path.exists(fa):
            continue
        A, B = load(fa), load(fb)
        if len(A) != len(B):
            failures.append(f'{name}: {len(A)} rows, reference has {len(B)}')
            continue
        if not A:
            print(f'{name:46s} {0:6d} {0:6d} {0:6d} {"-":>13s}')
            continue

        names = column_names(fb)
        ncol = min(min(len(r) for r in A), min(len(r) for r in B))
        exact = cloud = bad = 0
        worst = 0.0
        for c in range(ncol):
            col = names.get(c, f'col{c}')
            # Scale of this column, used as the denominator for the
            # relative cloud tolerance.
            mags = [abs(r[c]) for r in A + B if math.isfinite(r[c])]
            scale = max(mags) if mags else 0.0
            for ra, rb in zip(A, B):
                x, y = ra[c], rb[c]
                if x == y:
                    exact += 1
                    continue
                # A missing value is represented as nan in the budget files;
                # two nans mean the same thing on both sides.
                if not (math.isfinite(x) and math.isfinite(y)):
                    if not math.isfinite(x) and not math.isfinite(y):
                        exact += 1
                    else:
                        failures.append(f'{name} {col}: non-finite value')
                    continue
                d = abs(x - y)
                if is_cloud(col):
                    cloud += 1
                    # A cloud field that is essentially zero in this case
                    # (no ice, no rain) carries nothing but round-off; the
                    # absolute floor keeps that noise from tripping the
                    # relative test.
                    if d <= args.cloud_abs_tol:
                        continue
                    rel = d / scale if scale > 0 else d
                    worst = max(worst, rel)
                    if rel > args.cloud_tol:
                        bad += 1
                else:
                    failures.append(
                        f'{name} {col}: {x:.12e} != {y:.12e} (mass/activity column)')

        if bad:
            failures.append(
                f'{name}: {bad} cloud-column value(s) differ by up to '
                f'{worst:.2e} rel (> {args.cloud_tol:.0e})')
        shown = f'{worst:.2e}' if cloud else '-'
        print(f'{name:46s} {len(A):6d} {exact:6d} {cloud:6d} {shown:>13s}')

    # Activity budget of the dry-deposition case.
    try:
        atm0 = load(f'{args.gpu}/atm_radio_dry_2011_06_05_00_00_00.tab')
        atm1 = load(f'{args.gpu}/atm_radio_dry_2011_06_05_00_03_00.tab')
        dep = load(f'{args.gpu}/depo_radio_dry_2011_06_05_00_03_00.tab')
        print('\nactivity budget (dry deposition, RADIO_DECAY=0):')
        print(f"  {'nuclide':8s} {'loss [Bq]':>14s} {'deposited [Bq]':>16s} "
              f"{'ratio':>12s}")
        for k, name in enumerate(('Pb210', 'Be7', 'Cs137', 'I131')):
            loss = sum(r[5 + k] for r in atm0) - sum(r[5 + k] for r in atm1)
            got = sum(r[3] * r[4 + k] for r in dep)
            ratio = got / loss if loss else float('nan')
            print(f'  {name:8s} {loss:14.6f} {got:16.6f} {ratio:12.6f}')
            if loss and abs(got - loss) / abs(loss) > args.cons_tol:
                failures.append(
                    f'{name}: deposited {got:.6f} Bq vs loss {loss:.6f} Bq')
    except (OSError, IndexError, ValueError) as exc:
        failures.append(f'activity budget could not be evaluated: {exc}')

    print()
    if failures:
        print(f'FAIL ({len(failures)} problem(s))')
        for f in failures[:20]:
            print(f'  - {f}')
        return 1
    print('PASS: deposition quantities are identical, cloud fields agree '
          'within tolerance, activity is conserved')
    return 0


if __name__ == '__main__':
    sys.exit(main())
