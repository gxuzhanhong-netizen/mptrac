#!/usr/bin/env python3
"""Runtime checks that keep the GPU deployment honest.

The web deployment must not be able to claim GPU acceleration while it is
really running the CPU build, and it must not accept a meteorological data
set whose grid is larger than the compile-time capacity of the binary.
Both failures are silent otherwise: the first only shows up as "the model
is slow", the second as a cryptic abort deep inside read_met().

This module is imported by ``app.py`` at start-up and is also usable as a
standalone probe in a container health check::

    gpucheck.py probe --trac /opt/mptrac/src/trac
    gpucheck.py capacity --trac /opt/mptrac/src/trac --nx 1440 --ny 721

Nothing here writes to the GPU: ``cudaGetDeviceCount`` initialises the
driver but does not create a context, so the probe does not hold VRAM
that the model needs later.  Free memory is read from nvidia-smi, which
runs in its own process.
"""
import argparse
import ctypes
import glob
import json
import os
import re
import shutil
import subprocess
import sys

SCHEMA = 1
DEPO_KERNELS = ('module_sedi', 'module_dry_depo', 'module_wet_depo',
                'module_radio_depo')

# Measured device-side footprints of the large MPTRAC structures, used to
# predict whether a run fits into a given GPU.  Values were taken from the
# cc86 build with EX*EY*EP = 360*181*140 and NP = 1e7:
#   atm_t   1449.58 MiB / 1e7 particles -> 152.0 B per particle
#   cache_t  581.74 MiB / 1e7 particles ->  61.0 B per particle
#   met_t    667.16 MiB / 9122400 cells ->  76.69 B per cell
BYTES_PER_PARTICLE_ATM = 152.0
BYTES_PER_PARTICLE_CACHE = 61.0
BYTES_PER_MET_CELL = 76.69
# trac keeps two meteorological states resident (met0 and met1).
MET_BUFFERS = 2
OTHER_MIB = 40.0      # clim_t, depo_t, lookup tables
CONTEXT_MIB = 300.0   # CUDA context + allocator overhead

DEFAULT_META_NAME = 'build_meta.json'
DEFAULT_CUDART = '/opt/nvhpc/cuda/lib64/libcudart.so.12'


def truthy(value):
    return str(value).strip().lower() in ('1', 'true', 'yes', 'on')


def default_meta_path(trac_bin):
    """build_meta.json sits next to the binary, when it was produced."""
    return os.path.join(os.path.dirname(os.path.abspath(trac_bin)),
                        DEFAULT_META_NAME)


def load_meta(path):
    try:
        with open(path) as fobj:
            return json.load(fobj)
    except (OSError, ValueError):
        return None


def binary_facts(path):
    """Is this executable an OpenACC build, and which kernels does it hold?"""
    facts = {'path': path, 'exists': False, 'size': 0, 'md5': None,
             'openacc_fatbin': False, 'gpu_targets': [],
             'deposition_kernels': []}
    try:
        with open(path, 'rb') as fobj:
            blob = fobj.read()
    except OSError:
        return facts
    import hashlib
    facts['exists'] = True
    facts['size'] = len(blob)
    facts['md5'] = hashlib.md5(blob).hexdigest()
    facts['openacc_fatbin'] = b'pgcudafat' in blob
    targets = set(re.findall(rb'\.target sm_(\d+)', blob))
    facts['gpu_targets'] = sorted('sm_' + t.decode() for t in targets)
    facts['deposition_kernels'] = [k for k in DEPO_KERNELS
                                   if k.encode() in blob]
    return facts


def backend_of(meta, facts):
    """Resolve the compute backend: 'gpu', 'cpu' or 'unknown'.

    A GPU build is identified by the fat binary inside the executable; the
    build metadata is only used to confirm it and to supply the compile-time
    dimensions.
    """
    if facts.get('openacc_fatbin'):
        return 'gpu'
    if meta and meta.get('backend') == 'gpu':
        # Metadata says GPU but the binary disagrees: do not trust either.
        return 'unknown'
    if facts.get('exists'):
        return 'cpu'
    return 'unknown'


def _parse_smi(text):
    gpus = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(',')]
        if len(parts) < 4:
            continue
        try:
            gpus.append({
                'index': int(parts[0]),
                'name': parts[1],
                'total_mib': float(parts[2]),
                'free_mib': float(parts[3]),
                'driver': parts[4] if len(parts) > 4 else None,
            })
        except ValueError:
            continue
    return gpus


def nvidia_smi():
    """Query the GPUs through nvidia-smi (injected by the container runtime)."""
    exe = shutil.which('nvidia-smi')
    if not exe:
        return None
    query = ('index,name,memory.total,memory.free,driver_version')
    try:
        out = subprocess.run([exe, '--query-gpu=' + query,
                              '--format=csv,noheader,nounits'],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             text=True, timeout=20)
    except (OSError, subprocess.SubprocessError) as exc:
        return {'ok': False, 'gpus': [], 'source': 'nvidia-smi',
                'error': str(exc)}
    if out.returncode != 0:
        return {'ok': False, 'gpus': [], 'source': 'nvidia-smi',
                'error': out.stderr.strip() or 'nvidia-smi failed'}
    gpus = _parse_smi(out.stdout)
    return {'ok': bool(gpus), 'gpus': gpus, 'source': 'nvidia-smi',
            'error': None if gpus else 'no GPU reported'}


def cudart_count(lib_path=None):
    """Count CUDA devices through libcudart (no context is created)."""
    candidates = [lib_path] if lib_path else []
    candidates += [os.environ.get('MPTRAC_CUDART') or '', DEFAULT_CUDART]
    candidates += sorted(glob.glob('/usr/local/cuda*/lib64/libcudart.so*'))
    for path in [c for c in candidates if c]:
        try:
            lib = ctypes.CDLL(path)
        except OSError:
            continue
        count = ctypes.c_int(-1)
        try:
            rc = lib.cudaGetDeviceCount(ctypes.byref(count))
        except AttributeError:
            continue
        if rc == 0:
            return {'ok': count.value > 0, 'count': count.value,
                    'source': 'cudart:' + path, 'error': None}
        return {'ok': False, 'count': 0, 'source': 'cudart:' + path,
                'error': 'cudaGetDeviceCount returned %d' % rc}
    return None


def devices():
    """Best-effort device inventory; never raises."""
    smi = nvidia_smi()
    if smi and smi.get('ok'):
        return smi
    cudart = cudart_count()
    if cudart and cudart.get('ok'):
        return {'ok': True, 'gpus': [{'index': i, 'name': 'CUDA device %d' % i,
                                      'total_mib': None, 'free_mib': None,
                                      'driver': None}
                                     for i in range(cudart['count'])],
                'source': cudart['source'], 'error': None}
    result = smi or cudart or {'source': 'none'}
    result.setdefault('gpus', [])
    result.setdefault('error', 'no CUDA device visible')
    return result


def vram_estimate(dims):
    """Predict the device memory of one trac run from the build dimensions."""
    ex = int(dims.get('EX', 0))
    ey = int(dims.get('EY', 0))
    ep = int(dims.get('EP', 0))
    np = int(dims.get('NP', 0))
    mib = 1024.0 * 1024.0
    met_mib = MET_BUFFERS * ex * ey * ep * BYTES_PER_MET_CELL / mib
    atm_mib = np * BYTES_PER_PARTICLE_ATM / mib
    cache_mib = np * BYTES_PER_PARTICLE_CACHE / mib
    total = met_mib + atm_mib + cache_mib + OTHER_MIB + CONTEXT_MIB
    return {'met_mib': round(met_mib, 1), 'met_buffers': MET_BUFFERS,
            'atm_mib': round(atm_mib, 1), 'cache_mib': round(cache_mib, 1),
            'other_mib': OTHER_MIB, 'context_mib': CONTEXT_MIB,
            'total_mib': round(total, 1)}


def capacity_check(meta, nx, ny, nparticles=None):
    """Can a binary built for EX*EY*EP accept this meteorological grid?"""
    dims = (meta or {}).get('dims') or {}
    if not dims:
        return True, 'compile-time dimensions unknown, capacity unchecked'
    ex, ey, ep = int(dims.get('EX', 0)), int(dims.get('EY', 0)), \
        int(dims.get('EP', 0))
    if nx and ex and nx > ex:
        return False, ('meteorological grid has %d longitudes but this build '
                       'can hold only %d (EX=%d)' % (nx, ex, ex))
    if ny and ey and ny > ey:
        return False, ('meteorological grid has %d latitudes but this build '
                       'can hold only %d (EY=%d)' % (ny, ey, ey))
    if ep and ep < 1:
        return False, 'invalid EP'
    np_ = int(dims.get('NP', 0))
    if nparticles and np_ and nparticles > np_:
        return False, ('%d particles requested, build capacity is %d'
                       % (nparticles, np_))
    return True, 'grid %dx%d fits EX=%d EY=%d EP=%d, NP=%d' % (
        nx or 0, ny or 0, ex, ey, ep, np_)


def probe(trac_bin, meta_path=None, require_gpu=False):
    """Collect everything needed to decide whether the deployment is valid."""
    meta_path = meta_path or default_meta_path(trac_bin)
    meta = load_meta(meta_path)
    facts = binary_facts(trac_bin)
    backend = backend_of(meta, facts)
    inventory = devices()

    problems = []
    if not facts['exists']:
        problems.append('trac binary not found: %s' % trac_bin)
    if require_gpu and backend != 'gpu':
        problems.append('GPU required but %s is not an OpenACC build (%s)'
                        % (trac_bin, backend))
    if require_gpu and not inventory.get('ok'):
        problems.append('GPU required but no CUDA device is visible (%s)'
                        % (inventory.get('error') or 'unknown'))
    if require_gpu:
        missing = [k for k in DEPO_KERNELS
                   if k not in facts['deposition_kernels']]
        if facts['exists'] and missing:
            problems.append('deposition kernels missing: ' + ', '.join(missing))

    vram = vram_estimate((meta or {}).get('dims') or {}) if meta else None
    if vram and inventory.get('gpus'):
        free = inventory['gpus'][0].get('free_mib')
        if free and vram['total_mib'] > free:
            problems.append('needs about %.0f MiB, GPU has %.0f MiB free'
                            % (vram['total_mib'], free))

    return {
        'schema': SCHEMA,
        'ok': not problems,
        'problems': problems,
        'backend': backend,
        'required': 'gpu' if require_gpu else 'any',
        'trac_bin': trac_bin,
        'meta_path': meta_path,
        'meta': meta,
        'binary': facts,
        'devices': inventory,
        'vram': vram,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('probe', help='check backend, devices and VRAM')
    p.add_argument('--trac', default=os.environ.get('MPTRAC_TRAC_BIN',
                                                    '../../src/trac'))
    p.add_argument('--meta', default=os.environ.get('MPTRAC_BUILD_META'))
    p.add_argument('--require-gpu', action='store_true',
                   default=truthy(os.environ.get('MPTRAC_REQUIRE_GPU', '')))
    p.add_argument('--quiet', action='store_true')
    c = sub.add_parser('capacity', help='check a meteorological grid size')
    c.add_argument('--trac', default=os.environ.get('MPTRAC_TRAC_BIN',
                                                    '../../src/trac'))
    c.add_argument('--meta', default=os.environ.get('MPTRAC_BUILD_META'))
    c.add_argument('--nx', type=int, required=True)
    c.add_argument('--ny', type=int, required=True)
    c.add_argument('--nparticles', type=int, default=None)
    args = ap.parse_args()

    if args.cmd == 'probe':
        result = probe(args.trac, args.meta, args.require_gpu)
        if not args.quiet:
            print(json.dumps(result, indent=2, sort_keys=True))
        if not result['ok']:
            for problem in result['problems']:
                print('error: ' + problem, file=sys.stderr)
            return 1
        print('backend=%s gpus=%d' % (result['backend'],
                                      len(result['devices'].get('gpus', []))),
              file=sys.stderr)
        return 0

    meta = load_meta(args.meta or default_meta_path(args.trac))
    ok, message = capacity_check(meta, args.nx, args.ny, args.nparticles)
    print(('ok: ' if ok else 'error: ') + message)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
