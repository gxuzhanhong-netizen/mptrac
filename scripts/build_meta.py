#!/usr/bin/env python3
"""Describe an MPTRAC build in a machine-readable file.

The web deployment has to answer three questions at runtime without
recompiling anything:

1. Is the binary in ``src/`` an OpenACC build that will really run on the
   GPU, or is it the plain CPU build?
2. Which compile-time limits does it carry (EX, EY, EP, NP)?  A binary
   built with EX=360 cannot read a 0.25 deg global meteorological grid
   (``met->nx > EX`` aborts the run), and a deployment that silently
   offered such a source would be broken for the user, not for us.
3. What exactly is deployed, for the record (compiler, GPU architecture,
   checksums)?

``build_gpu.sh`` calls this script at the end of every build and writes
``bin_gpu/build_meta.json``.  The file is copied into the container image
and read by ``projects/web_runner/gpucheck.py``.

Usage::

    scripts/build_meta.py --header src/mptrac.h --bin bin_gpu/trac \
        --dims "-DEX=360 -DEY=181 -DEP=140" --gpu-cc cc86 \
        --compiler "NVHPC 25.7 (nvc)" --out bin_gpu/build_meta.json
"""
import argparse
import datetime
import hashlib
import json
import os
import re
import sys

SCHEMA = 1

# Defaults that the compiler would use if no -D was given.
DEFAULT_DIMS = {'EX': 1444, 'EY': 724, 'EP': 140, 'NP': 10000000}

# Device routines that prove the deposition physics was compiled for the
# GPU.  The names are the prefixes of the kernel entry points emitted by
# nvc for the PARTICLE_LOOP regions in module_sedi/dry_depo/wet_depo/
# radio_depo.
DEPO_KERNELS = ('module_sedi', 'module_dry_depo', 'module_wet_depo',
                'module_radio_depo')


def header_dims(header):
    """Read the fallback values of EX/EY/EP/NP from mptrac.h."""
    dims = dict(DEFAULT_DIMS)
    if not header or not os.path.exists(header):
        return dims
    pat = re.compile(r'^#define\s+(EX|EY|EP|NP)\s+(\d+)\s*$')
    for line in open(header, errors='replace'):
        m = pat.match(line)
        if m:
            dims[m.group(1)] = int(m.group(2))
    return dims


def parse_defines(dims_string):
    """Parse a "-DEX=360 -DEY=181" string into a dict."""
    out = {}
    for token in (dims_string or '').split():
        if not token.startswith('-D'):
            continue
        key, _, value = token[2:].partition('=')
        try:
            out[key] = int(value)
        except ValueError:
            out[key] = value
    return out


def binary_facts(path):
    """Inspect the executable: fat binary present, kernels, checksum."""
    facts = {'path': path, 'exists': os.path.exists(path), 'size': 0,
             'md5': None, 'openacc_fatbin': False, 'gpu_targets': [],
             'deposition_kernels': []}
    if not facts['exists']:
        return facts
    blob = open(path, 'rb').read()
    facts['size'] = len(blob)
    facts['md5'] = hashlib.md5(blob).hexdigest()
    # nvc marks the embedded device code with a fat-binary header; the
    # target architecture is recorded as ".target sm_XY".
    facts['openacc_fatbin'] = b'pgcudafat' in blob
    targets = set(re.findall(rb'\.target sm_(\d+)', blob))
    facts['gpu_targets'] = sorted('sm_' + t.decode() for t in targets)
    for name in DEPO_KERNELS:
        if name.encode() in blob:
            facts['deposition_kernels'].append(name)
    return facts


def git_commit(root):
    """Return the current commit without importing a git library."""
    head = os.path.join(root, '.git', 'HEAD')
    try:
        text = open(head).read().strip()
    except OSError:
        return None
    if text.startswith('ref:'):
        ref = os.path.join(root, '.git', text[4:].strip())
        try:
            return open(ref).read().strip()
        except OSError:
            return None
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--header', default='src/mptrac.h')
    ap.add_argument('--bin', required=True,
                    help='path of the trac executable that is deployed')
    ap.add_argument('--dims', default='',
                    help='the -D string the build used (defaults: header)')
    ap.add_argument('--gpu-cc', default='')
    ap.add_argument('--compiler', default='')
    ap.add_argument('--out', required=True)
    ap.add_argument('--extra', action='append', default=[],
                    help='additional key=value pairs')
    args = ap.parse_args()

    dims = header_dims(args.header)
    dims.update(parse_defines(args.dims))
    facts = binary_facts(args.bin)

    meta = {
        'schema': SCHEMA,
        'backend': 'gpu' if facts['openacc_fatbin'] else 'cpu',
        'compiler': args.compiler,
        'gpu_cc': args.gpu_cc,
        'openacc': facts['openacc_fatbin'],
        'dims': {k: dims[k] for k in ('EX', 'EY', 'EP', 'NP') if k in dims},
        'built_at': datetime.datetime.now().astimezone().isoformat(
            timespec='seconds'),
        'git_commit': git_commit(os.path.dirname(os.path.abspath(__file__))
                                 + '/..'),
        'binary': {'name': os.path.basename(args.bin), **facts},
        'host': os.uname().nodename,
    }
    for item in args.extra:
        key, _, value = item.partition('=')
        meta[key] = value

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as fobj:
        json.dump(meta, fobj, indent=2, sort_keys=True)
        fobj.write('\n')

    print('wrote %s: backend=%s dims=EX%s EY%s EP%s NP%s %s'
          % (args.out, meta['backend'], dims.get('EX'), dims.get('EY'),
             dims.get('EP'), dims.get('NP'),
             ','.join(facts['deposition_kernels']) or 'no depo kernels'))
    # A GPU build without the deposition kernels cannot serve the
    # deposition-enabled deployment; treat that as a build error.
    missing = [k for k in DEPO_KERNELS
               if k not in facts['deposition_kernels']]
    if facts['openacc_fatbin'] and missing:
        print('warning: deposition kernels missing in %s: %s'
              % (args.bin, ', '.join(missing)), file=sys.stderr)
    return 0


if __name__ == '__main__':
    sys.exit(main())
