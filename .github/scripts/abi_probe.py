#!/usr/bin/env python3
"""ABI smoke test for the MPTRAC C/Fortran interface.

The Fortran wrapper mirrors ``ctl_t`` field by field as a BIND(C) derived
type.  Any insertion or deletion that is applied on only one side silently
shifts every following field, and the code keeps compiling.  This probe
catches that class of bug without needing netCDF, GSL or MPI:

  * the C side is compiled from the *verbatim* ``ctl_t`` declaration cut out
    of ``src/mptrac.h`` (no third-party headers are pulled in), and gcc
    reports ``sizeof`` and ``offsetof`` for every field;
  * the Fortran side is compiled from the real ``src/mptrac_fortran.f90``
    (which only needs ``-cpp``), and gfortran reports ``c_sizeof`` and
    ``loc(x%field) - loc(x)``;
  * the two tables must be identical.

Usage:
    python3 .github/scripts/abi_probe.py
    python3 .github/scripts/abi_probe.py --keep      # keep the temp tree
    python3 .github/scripts/abi_probe.py --cc gcc --fc gfortran

Exit code 0 = layouts agree, 1 = mismatch (or toolchain failure).
"""
from __future__ import annotations

import argparse
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

STRUCT_END = re.compile(r"\}\s*ctl_t\s*;")
NUMERIC_DEFINE = re.compile(
    r"(?m)^#define[ \t]+([A-Za-z_][A-Za-z_0-9]*)[ \t]+"
    r"([0-9][0-9A-Za-z_+\-*/(). \t]*)$"
)
FIELD_NAME = re.compile(r"([A-Za-z_][A-Za-z_0-9]*)\s*(?:\[|;)")


def _blank_comments(text: str) -> str:
    """Replace C comments with spaces, keeping newlines (and hence line numbers)."""
    def repl(m: re.Match) -> str:
        return "".join("\n" if c == "\n" else " " for c in m.group(0))

    text = re.sub(r"/\*.*?\*/", repl, text, flags=re.S)
    text = re.sub(r"//[^\n]*", lambda m: " " * len(m.group(0)), text)
    return text


def cut_ctl_struct(header: str) -> str:
    """Return the literal ``typedef struct { ... } ctl_t;`` declaration."""
    header = _blank_comments(header)
    m = STRUCT_END.search(header)
    if not m:
        raise SystemExit("abi_probe: '} ctl_t;' not found in mptrac.h")
    # Walk backwards to the opening 'typedef struct {' that matches this brace.
    idx = m.start() - 1
    depth = 1
    while idx >= 0:
        ch = header[idx]
        if ch == "}":
            depth += 1
        elif ch == "{":
            depth -= 1
            if depth == 0:
                break
        idx -= 1
    if idx < 0:
        raise SystemExit("abi_probe: could not locate the ctl_t opening brace")
    start = header.rfind("typedef", 0, idx)
    if start < 0:
        raise SystemExit("abi_probe: could not locate the ctl_t typedef keyword")
    return header[start:m.end()]


def struct_field_names(struct_text: str) -> list[str]:
    names: list[str] = []
    body = struct_text[struct_text.index("{") + 1: struct_text.rindex("}")]
    for line in body.splitlines():
        s = line.strip()
        if not s or s.startswith(("/*", "*", "//")):
            continue
        m = FIELD_NAME.search(s)
        if m:
            names.append(m.group(1))
    return names


def numeric_defines(header: str) -> list[tuple[str, str]]:
    return [(m.group(1), m.group(2).strip()) for m in NUMERIC_DEFINE.finditer(header)]


def run(cmd: list[str], cwd: pathlib.Path) -> str:
    try:
        proc = subprocess.run(
            cmd, cwd=str(cwd), capture_output=True, text=True, timeout=300,
        )
    except FileNotFoundError:
        raise SystemExit(f"abi_probe: command not found: {cmd[0]}")
    except subprocess.TimeoutExpired:
        raise SystemExit(f"abi_probe: timeout: {' '.join(cmd)}")
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        raise SystemExit(f"abi_probe: failed: {' '.join(cmd)}")
    return proc.stdout


def parse_probe(text: str) -> tuple[int | None, dict[str, int]]:
    """Parse ``size N`` / ``off NAME N`` lines emitted by both probes."""
    size: int | None = None
    off: dict[str, int] = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] == "size":
            size = int(parts[1])
        elif len(parts) == 3 and parts[0] == "off":
            off[parts[1]] = int(parts[2])
    return size, off


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=pathlib.Path,
                    default=pathlib.Path(__file__).resolve().parents[2])
    ap.add_argument("--cc", default="gcc")
    ap.add_argument("--fc", default="gfortran")
    ap.add_argument("--keep", action="store_true", help="keep the generated probe tree")
    args = ap.parse_args()

    repo = args.repo.resolve()
    src = repo / "src"
    header_path = src / "mptrac.h"
    f90_path = src / "mptrac_fortran.f90"
    for p in (header_path, f90_path):
        if not p.exists():
            raise SystemExit(f"abi_probe: missing {p}")

    header = header_path.read_text(encoding="utf-8", errors="replace")
    struct_text = cut_ctl_struct(header)
    names = struct_field_names(struct_text)
    defines = numeric_defines(header)
    if not names:
        raise SystemExit("abi_probe: no fields parsed out of ctl_t")

    work = pathlib.Path(tempfile.mkdtemp(prefix="mptrac_abi_"))
    mod_dir = work / "mod"
    mod_dir.mkdir()

    # ---- C probe: verbatim ctl_t, no netCDF / GSL / MPI headers ----
    c_lines = ["#include <stddef.h>", "#include <stdint.h>", "#include <stdio.h>"]
    c_lines += [f"#define {k} {v}" for k, v in defines]
    c_lines += ["", struct_text, "", "int main(void)", "{"]
    c_lines.append('  printf("size %zu\\n", sizeof(ctl_t));')
    for n in names:
        c_lines.append(f'  printf("off {n} %zu\\n", offsetof(ctl_t, {n}));')
    c_lines += ["  return 0;", "}", ""]
    (work / "probe_c.c").write_text("\n".join(c_lines), encoding="utf-8")

    # ---- Fortran probe: real BIND(C) mirror ----
    f_lines = [
        "program abi_probe",
        "  use, intrinsic :: iso_c_binding, only: c_size_t, c_sizeof",
        "  use mptrac_struct, only: ctl_t",
        "  implicit none",
        "  type(ctl_t), target :: x",
        '  print *, "size", c_sizeof(x)',
    ]
    for n in names:
        f_lines.append(f'  print *, "off {n}", loc(x%{n}) - loc(x)')
    f_lines += ["end program abi_probe", ""]
    (work / "probe_f.f90").write_text("\n".join(f_lines), encoding="utf-8")

    try:
        run([args.fc, "-cpp", "-J", str(mod_dir), "-c", str(f90_path),
             "-o", str(work / "mptrac_fortran.o")], cwd=work)
        run([args.cc, "-std=c99", "-I", str(src), str(work / "probe_c.c"),
             "-o", str(work / "probe_c")], cwd=work)
        run([args.fc, "-I", str(mod_dir), str(work / "probe_f.f90"),
             str(work / "mptrac_fortran.o"), "-o", str(work / "probe_f")], cwd=work)

        c_out = run([str(work / "probe_c")], cwd=work)
        f_out = run([str(work / "probe_f")], cwd=work)
    finally:
        if not args.keep:
            shutil.rmtree(work, ignore_errors=True)

    c_size, c_off = parse_probe(c_out)
    f_size, f_off = parse_probe(f_out)

    problems: list[str] = []
    if c_size != f_size:
        problems.append(f"sizeof(ctl_t): C={c_size} Fortran={f_size}")
    for n in names:
        if c_off.get(n) != f_off.get(n):
            problems.append(f"offsetof({n}): C={c_off.get(n)} Fortran={f_off.get(n)}")

    print(f"ctl_t fields: {len(names)}")
    print(f"sizeof(ctl_t): C={c_size} byte, Fortran={f_size} byte")
    print(f"offsets compared: {len(c_off)} (C) vs {len(f_off)} (Fortran)")
    if problems:
        for p in problems[:20]:
            print("FAIL:", p, file=sys.stderr)
        if len(problems) > 20:
            print(f"FAIL: ... and {len(problems) - 20} more", file=sys.stderr)
        return 1
    print("ABI smoke: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
