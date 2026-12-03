#!/usr/bin/env python3
"""The Zig callers key (step 6h of .context/MULTI_LANGUAGE_PLAN.md), from a Debug test
binary that the Zig compiler built with LLVM. The type checker of the other keys is the
compiler's own: after semantic analysis, a call or a function value in the code names
one function, and the debug info says where that function is declared.

- definitions: ml/zig/zigdefs (`std.zig.Ast`), every function with a body.
- uses: each direct `call` / `jmp` to a function's first address, each instruction
  operand that is a function's first address (`lea fn(%rip)`, `mov $fn`: the function
  as a value), at the line the line table gives the instruction; and each
  `DW_TAG_inlined_subroutine` (an `inline fn` is always inlined), at its `call_line`.
  The callee is the subprogram's `decl_file` / `decl_line`.
- A use line that does not name the function (a call's line is its statement's, and
  the name is on a line near it) moves to the nearest line within 4 that names it;
  else it is a `dynamic` use (don't-care).
- `code`: the lines the line table names. A line with no code is not compiled: a
  `comptime` value (`.decode = decode` in a struct of function values), a function no
  test reaches (Zig analyses only what is referenced). A scorer reads such a line as
  don't-care.
- `compiled`: the definitions with code (one subprogram per instantiation of a generic
  function, or an inlined copy). A function that runs only at compile time (`fn T()
  type`) has none.

Runs with pyelftools (`/scratch/cache/py-elf/bin/python`):

  zigkeys.py ZIGDEFS BIN TREE OUT.json FILE...   (FILE relative to TREE)
"""
from __future__ import annotations

import bisect
import collections
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from elftools.elf.elffile import ELFFile


def zig_defs(zigdefs: str, tree: Path, files: list[str]) -> dict[str, list[dict]]:
    """Each file's rows from ml/zig/zigdefs, with `in` (the container's name) on each
    function: the variable a container is the value of, or the function a container
    is returned by (`fn Foo(comptime T: type) type { return struct {...} }`)."""
    out = subprocess.run([zigdefs, str(tree), *files], capture_output=True, text=True, check=True).stdout
    by_file: dict[str, list[dict]] = collections.defaultdict(list)
    cur = None
    for l in out.splitlines():
        r = json.loads(l)
        if r["k"] == "file":
            cur = r["f"]
        r["f"] = cur
        by_file[cur].append(r)
    for f, rows in by_file.items():
        conts = [r for r in rows if r["k"] == "cont"]
        named = {}
        for r in rows:
            if r["k"] == "var":
                for c in conts:
                    if (c["start"], c["end"]) == (r["init_start"], r["init_end"]):
                        named[c["start"]] = r["name"]
        fns = [r for r in rows if r["k"] == "fn"]
        for c in conts:
            if c["start"] not in named:
                # The innermost function returning `type` around it.
                outer = [g for g in fns if g["ret"] == "type" and g["start"] < c["start"] and c["end"] <= g["end"]]
                if outer:
                    named[c["start"]] = max(outer, key=lambda g: g["start"])["name"]
        file_struct = next(r for r in rows if r["k"] == "file")["fields"] > 0
        stem = os.path.basename(f)[:-4]
        for g in fns:
            around = [c for c in conts if c["start"] < g["start"] and g["end"] <= c["end"] and c["start"] in named]
            g["in"] = (named[max(around, key=lambda c: c["start"])["start"]] if around
                       else stem if file_struct else "")
    return by_file


def line_table(dwarf) -> tuple[list[int], list[tuple[str, int] | None], dict[str, set[int]], dict]:
    """Every line-table row (sorted by address; None ends a sequence), the lines with
    code per file, and each CU's file-index -> path function."""
    rows = []
    code: dict[str, set[int]] = collections.defaultdict(set)
    names = {}
    for cu in dwarf.iter_CUs():
        lp = dwarf.line_program_for_CU(cu)
        v5 = lp.header.version >= 5
        fe, dirs = lp["file_entry"], lp["include_directory"]

        def path(i, fe=fe, dirs=dirs, v5=v5):
            if not v5:
                if i == 0:
                    return None
                i -= 1
            e = fe[i]
            d = e.dir_index if v5 else e.dir_index - 1
            dn = dirs[d].decode() if d >= 0 else ""
            return os.path.normpath(os.path.join(dn, e.name.decode()))
        names[cu.cu_offset] = path
        for ent in lp.get_entries():
            st = ent.state
            if st is None:
                continue
            if st.end_sequence:
                rows.append((st.address, None))
                continue
            p = path(st.file)
            rows.append((st.address, (p, st.line)))
            if st.line:
                code[p].add(st.line)
    rows.sort(key=lambda r: (r[0], r[1] is not None))
    return [r[0] for r in rows], [r[1] for r in rows], code, names


def subprograms(dwarf, names) -> tuple[dict[int, tuple[str, int, str]], list[tuple[str, int, str, int]]]:
    """Each function's first address -> (decl file, decl line, name); each inlined call
    -> (call file, call line, callee decl file, callee decl line)."""
    def decl(die, path):
        seen = 0
        while "DW_AT_decl_line" not in die.attributes and seen < 4:
            for a in ("DW_AT_abstract_origin", "DW_AT_specification"):
                if a in die.attributes:
                    die = die.get_DIE_from_attribute(a)
                    break
            else:
                return None
            seen += 1
        at = die.attributes
        if "DW_AT_decl_line" not in at or "DW_AT_decl_file" not in at:
            return None
        n = at.get("DW_AT_linkage_name") or at.get("DW_AT_name")
        return path(at["DW_AT_decl_file"].value), at["DW_AT_decl_line"].value, n.value.decode() if n else ""
    starts, inl = {}, []
    for cu in dwarf.iter_CUs():
        path = names[cu.cu_offset]
        for die in cu.iter_DIEs():
            at = die.attributes
            if die.tag == "DW_TAG_subprogram" and "DW_AT_low_pc" in at:
                d = decl(die, path)
                if d:
                    starts[at["DW_AT_low_pc"].value] = d
            elif die.tag == "DW_TAG_inlined_subroutine" and "DW_AT_call_line" in at:
                d = decl(die, path)
                if d:
                    inl.append((path(at["DW_AT_call_file"].value), at["DW_AT_call_line"].value, d[0], d[1]))
    return starts, inl


INSN = re.compile(r"^\s*([0-9a-f]+):\s+(\S+)\s+(.*)$")
HEX = re.compile(r"(?:\$0x|# |\b)([0-9a-f]{6,})\b")


def references(binary: str, starts: dict) -> list[tuple[int, int, bool]]:
    """(instruction address, callee first address, is a call) for each instruction that
    calls a function or names its first address."""
    out = []
    p = subprocess.Popen(["objdump", "-d", "--no-show-raw-insn", "-j", ".text", binary],
                         stdout=subprocess.PIPE, text=True, bufsize=1 << 20)
    for l in p.stdout:
        m = INSN.match(l)
        if not m:
            continue
        addr, op, rest = int(m.group(1), 16), m.group(2), m.group(3)
        for h in HEX.findall(rest):
            t = int(h, 16)
            if t in starts and t != addr:
                out.append((addr, t, op.startswith("call") or op.startswith("jmp")))
                break
    p.wait()
    return out


def main() -> None:
    zigdefs, binary, tree, out_path, *files = sys.argv[1:]
    tree = Path(tree)
    by_file = zig_defs(zigdefs, tree, files)
    elf = ELFFile(open(binary, "rb"))
    dwarf = elf.get_dwarf_info()
    addrs, locs, code, names = line_table(dwarf)
    starts, inl = subprograms(dwarf, names)
    defs = [g for rows in by_file.values() for g in rows if g["k"] == "fn"]
    by_line = {(g["f"], g["line"]): g for g in defs}
    lines_of = {f: (tree / f).read_text(errors="replace").split("\n") for f in by_file}

    def def_at(f, line):
        # A declaration line is the `fn` line (the name's line: zigdefs checks both).
        return by_line.get((f, line))

    def where_at(a):
        i = bisect.bisect_right(addrs, a) - 1
        return locs[i] if i >= 0 else None

    def site(f, line, name):
        """The line within 4 of `line` that names `name` (nearest first), else None."""
        text = lines_of.get(f)
        if text is None:
            return None
        word = re.compile(rf"(?<![\w@]){re.escape(name)}\b")
        for d in (0, 1, -1, 2, -2, 3, -3, 4, -4):
            n = line + d
            if 1 <= n <= len(text) and word.search(text[n - 1].split("//", 1)[0]):
                return n
        return None

    uses: dict[str, dict] = collections.defaultdict(dict)
    dynamic: dict[str, set] = collections.defaultdict(set)
    compiled = set()
    unmapped = collections.Counter()
    for d in starts.values():
        g = def_at(d[0], d[1])
        if g:
            compiled.add(f"{g['f']}:{g['line']}")
        elif d[0] in by_file:
            unmapped[f"{d[0]}:{d[1]}"] += 1
    raw = [(where_at(a), starts[t][:2], call) for a, t, call in references(binary, starts)]
    raw += [((cf, cl), (df, dl), True) for cf, cl, df, dl in inl]
    for at, (df, dl), call in raw:
        g = def_at(df, dl)
        if g is None or at is None or at[0] not in by_file or not at[1]:
            continue
        w = f"{g['f']}:{g['line']}"
        compiled.add(w)
        n = site(at[0], at[1], g["name"])
        if n is None:
            dynamic[w].add(f"{at[0]}:{at[1]}")
            continue
        key = f"{at[0]}:{n}"
        # A call wins over a value use on the same line.
        uses[w][key] = uses[w].get(key, False) or call
    json.dump({"defs": [{"name": g["name"], "file": g["f"], "line": g["line"], "where": f"{g['f']}:{g['line']}",
                         "recv": g["in"], "pub": g["pub"], "qual": g["qual"], "ret": g["ret"],
                         "callconv": g["callconv"], "params": g["params"], "body": g["body"],
                         "body_line": g["body_line"], "insert": g["insert"], "end_line": g["end_line"],
                         "start": g["start"], "end": g["end"]} for g in defs],
               "tests": [{"name": r["name"], "file": r["f"], "line": r["line"], "body": r["body"],
                          "end_line": r["end_line"]}
                         for rows in by_file.values() for r in rows if r["k"] == "test"],
               "uses": {w: [{"file": k.rsplit(":", 1)[0], "line": int(k.rsplit(":", 1)[1]), "call": c}
                            for k, c in sorted(us.items())] for w, us in uses.items()},
               "dynamic": {w: sorted(s) for w, s in dynamic.items()},
               "code": {f: sorted(ls) for f, ls in code.items() if f in by_file},
               "compiled": sorted(compiled), "unmapped": dict(unmapped.most_common())},
              open(out_path, "w"), indent=0)


if __name__ == "__main__":
    main()
