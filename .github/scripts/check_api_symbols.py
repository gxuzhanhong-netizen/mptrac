#!/usr/bin/env python3
"""API surface guard for MPTRAC.

Checks, in order:
  1. every prototype in src/mptrac.h has exactly one definition in src/mptrac.c;
  2. every non-static definition in src/mptrac.c has a prototype;
  3. the ctl_t field order matches the Fortran BIND(C) mirror in
     src/mptrac_fortran.f90 (any insertion or deletion must happen on both sides);
  4. with --object, the exported text symbols of mptrac.o match the prototypes
     (authoritative check; needs a build).
  5. with --self-test, the guard itself is exercised against synthetic
     repositories (one clean, four broken) - a smoke test that runs anywhere.

Usage:
    python3 .github/scripts/check_api_symbols.py
    python3 .github/scripts/check_api_symbols.py --object src/mptrac.o
    python3 .github/scripts/check_api_symbols.py --self-test

Exit code 0 = clean, 1 = problems found.
"""
from __future__ import annotations

import argparse
import fnmatch
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

KEYWORDS = {
    "if", "for", "while", "switch", "return", "sizeof", "typedef", "else", "do",
}
TYPE_START = re.compile(
    r"(?m)^[ \t]*(?P<static>static\s+)?"
    r"(?P<type>[A-Za-z_][A-Za-z_0-9 \t\*]*?)\b"
    r"(?P<name>[A-Za-z_][A-Za-z_0-9]*)\s*\("
)


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    text = re.sub(r"(?m)^[ \t]*#[^\n]*", "", text)
    return text


def scan_declarations(text: str) -> dict[str, dict]:
    """Return {name: {"static": bool, "definition": bool}} for file-scope functions."""
    text = strip_comments(text)
    found: dict[str, dict] = {}
    for m in TYPE_START.finditer(text):
        name = m.group("name")
        if name in KEYWORDS:
            continue
        depth = 0
        i = m.end() - 1
        while i < len(text):
            ch = text[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        if depth != 0:
            continue
        j = i + 1
        while j < len(text) and text[j] in " \t\r\n":
            j += 1
        tail = text[j:j + 1]
        entry = found.setdefault(name, {"static": False, "definition": False})
        if m.group("static"):
            entry["static"] = True
        if tail == "{":
            entry["definition"] = True
        elif tail == ";":
            entry["prototype"] = True
    return found


def ctl_fields(header_text: str) -> list[tuple[str, str]]:
    body = re.search(r"typedef struct \{(.*?)\} ctl_t;", header_text, re.S)
    if not body:
        raise SystemExit("ctl_t not found in mptrac.h")
    fields = []
    for line in body.group(1).splitlines():
        s = line.strip()
        if not s or s.startswith(("/*", "*", "//")):
            continue
        m = re.match(
            r"((?:const\s+)?(?:unsigned\s+)?(?:signed\s+)?[A-Za-z_][A-Za-z_0-9]*)[ \t\*]+"
            r"([A-Za-z_][A-Za-z_0-9]*)\s*(?:\[|;)",
            s,
        )
        if m:
            fields.append((m.group(2), c_kind(m.group(1))))
    return fields


def c_kind(token: str) -> str:
    token = token.replace("const", "").replace("unsigned", "").replace("signed", "").strip()
    if token == "char":
        return "char"
    if token in {"double", "float"}:
        return "real"
    if token in {"int", "short", "long", "size_t", "uint8_t"}:
        return "int"
    return token


def fortran_ctl_fields(f90_text: str) -> list[tuple[str, str]]:
    lines = f90_text.splitlines()
    start = None
    for idx, line in enumerate(lines):
        if re.search(r"::\s*ctl_t\b", line, re.I):
            start = idx
            break
    if start is None:
        raise SystemExit("ctl_t mirror type not found in mptrac_fortran.f90")
    fields = []
    for line in lines[start + 1:]:
        if re.match(r"\s*END\s*TYPE", line, re.I):
            break
        s = line.split("!")[0].strip()
        if not s:
            continue
        m = re.search(r"::\s+([A-Za-z_][A-Za-z_0-9]*)", s)
        if m:
            decl = s.split("::")[0]
            kind = "int" if "INTEGER" in decl else "real" if "REAL" in decl else \
                "char" if "CHARACTER" in decl else "other"
            fields.append((m.group(1).lower(), kind))
    return fields


def object_symbols(path: pathlib.Path, nm: str) -> set[str]:
    try:
        out = subprocess.run(
            [nm, "-g", "--defined-only", str(path)],
            check=True, capture_output=True, text=True,
        ).stdout
    except FileNotFoundError:
        raise SystemExit(f"'{nm}' not found; install binutils, pass --nm, or drop --object")
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"nm failed on {path}: {exc.stderr.strip()}")
    syms = set()
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[1] in {"T", "t"}:
            syms.add(parts[2])
    return syms


def check(repo: pathlib.Path, object_path: pathlib.Path | None, nm: str,
          allow_missing: tuple[str, ...] = ()) -> tuple[str, list[str]]:
    header = (repo / "src" / "mptrac.h").read_text(encoding="utf-8", errors="replace")
    source = (repo / "src" / "mptrac.c").read_text(encoding="utf-8", errors="replace")
    f90 = (repo / "src" / "mptrac_fortran.f90").read_text(encoding="utf-8", errors="replace")

    decls = scan_declarations(header)
    protos = {n for n, d in decls.items() if d.get("prototype")}
    defs = scan_declarations(source)
    impls = {n for n, d in defs.items() if d.get("definition")}
    public_impls = {n for n in impls if not defs[n]["static"]}

    problems: list[str] = []

    dangling = sorted(protos - impls)
    if dangling:
        problems.append("prototype(s) without definition: " + ", ".join(dangling))

    unprototyped = sorted(public_impls - protos)
    if unprototyped:
        problems.append("non-static definition(s) without prototype: " + ", ".join(unprototyped))

    c_fields = ctl_fields(header)
    f_fields = fortran_ctl_fields(f90)
    c_norm = [(n.lower(), k) for n, k in c_fields]
    if c_norm != f_fields:
        limit = min(len(c_norm), len(f_fields))
        idx = next((i for i in range(limit) if c_norm[i] != f_fields[i]), limit)
        detail = (
            f"ctl_t mirror mismatch at field #{idx + 1}: "
            f"c={c_norm[idx] if idx < len(c_norm) else '<end>'}, "
            f"fortran={f_fields[idx] if idx < len(f_fields) else '<end>'} "
            f"(c has {len(c_norm)} fields, fortran has {len(f_fields)})"
        )
        problems.append(detail)

    if object_path is not None:
        if not object_path.exists():
            problems.append(f"object not found: {object_path}")
        else:
            syms = object_symbols(object_path, nm)

            def optional(name: str) -> bool:
                return any(fnmatch.fnmatchcase(name, pat) for pat in allow_missing)

            missing_sym = sorted(s for s in protos - syms if not optional(s))
            extra_sym = sorted(syms - protos)
            if missing_sym:
                problems.append("prototype(s) missing symbol in object: " + ", ".join(missing_sym))
            if extra_sym:
                problems.append("exported symbol(s) without prototype: " + ", ".join(extra_sym))

    stats = (f"prototypes: {len(protos)}  definitions: {len(impls)}  "
             f"non-static definitions: {len(public_impls)}  ctl_t fields: {len(c_fields)}")
    return stats, problems


FIXTURE_HEADER = """typedef struct {{
  char name[8];
  double value;
}} ctl_t;

{extra}int f1(void);
"""

FIXTURE_SOURCE = """int f1(void)
{{
  return 0;
}}
{extra}"""

FIXTURE_F90 = """TYPE, bind(c) :: ctl_t
  CHARACTER(c_char), DIMENSION(8) :: name
  {value_type}(c_{value_kind}) :: value
END TYPE ctl_t
"""


def _write_fixture(root: pathlib.Path, *, extra_proto: str = "", extra_def: str = "",
                   value_type: str = "REAL", value_kind: str = "double") -> None:
    src = root / "src"
    src.mkdir(parents=True, exist_ok=True)
    (src / "mptrac.h").write_text(
        FIXTURE_HEADER.format(extra=extra_proto), encoding="utf-8")
    (src / "mptrac.c").write_text(
        FIXTURE_SOURCE.format(extra=extra_def), encoding="utf-8")
    (src / "mptrac_fortran.f90").write_text(
        FIXTURE_F90.format(value_type=value_type, value_kind=value_kind), encoding="utf-8")


def selftest() -> int:
    cases = [
        ("clean", dict(), 0, None),
        ("dangling prototype", dict(extra_proto="int ghost(void);\n"),
         1, "without definition: ghost"),
        ("unprototyped definition", dict(extra_def="int f2(void)\n{\n  return 1;\n}\n"),
         1, "without prototype: f2"),
        ("field type drift", dict(value_type="INTEGER", value_kind="int"),
         1, "ctl_t mirror mismatch at field #2"),
    ]
    failures = 0
    for name, kwargs, want_rc, want_msg in cases:
        root = pathlib.Path(tempfile.mkdtemp(prefix="mptrac_guard_"))
        try:
            _write_fixture(root, **kwargs)
            _stats, problems = check(root, None, "nm")
            rc = 1 if problems else 0
            ok = rc == want_rc and (want_msg is None or any(want_msg in p for p in problems))
            print(f"self-test [{name}]: {'PASS' if ok else 'FAIL'} (rc={rc})")
            if not ok:
                failures += 1
                for p in problems:
                    print("   unexpected:", p)
        finally:
            shutil.rmtree(root, ignore_errors=True)
    if failures:
        print(f"self-test: {failures} case(s) FAILED", file=sys.stderr)
        return 1
    print("self-test: OK")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--object", type=pathlib.Path, help="mptrac.o for symbol-level check")
    ap.add_argument("--repo", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parents[2])
    ap.add_argument("--nm", default="nm", help="nm executable (default: nm)")
    ap.add_argument(
        "--allow-missing",
        default="",
        help="comma-separated glob patterns of prototypes that may be absent "
             "from the object because the corresponding optional feature was "
             "compiled out (e.g. 'dd_*,module_dd')",
    )
    ap.add_argument("--self-test", action="store_true", help="run the guard's own smoke test")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return selftest()

    stats, problems = check(
        args.repo, args.object, args.nm,
        tuple(p for p in re.split(r"[,\s]+", args.allow_missing) if p))
    if not args.quiet:
        print(stats)
    if problems:
        for p in problems:
            print("FAIL:", p, file=sys.stderr)
        return 1
    if not args.quiet:
        print("API guard: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
