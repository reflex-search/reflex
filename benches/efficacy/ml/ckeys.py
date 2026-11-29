#!/usr/bin/env python3
"""C definitions and the uses clang resolves to each (step 6f of
.context/MULTI_LANGUAGE_PLAN.md), from `clang -Xclang -ast-dump=json` of every file in a
build's compile_commands.json.

A use is a DeclRefExpr naming a function: a call, or the function as a value (a
callback). It belongs to a definition by linkage: a name declared `static` in the file
being compiled is that file's own function (or a header's `static inline` one);
any other name is the one external definition. The site is the line where the name is
spelled (a call spelled in a macro's body is on the `#define` line), as a text search
sees it.

  ckeys.py BUILD TREE OUT [--exclude DIR ...]

OUT: {"defs": [{file, name, line, end, body, static, macro}], "uses": {"file:line":
[{file, line, caller, call}]}, "decls": {"file:line": ["file:line", ...]}}: `decls` are
the prototypes (a declaration with no body) of each definition. Paths relative to TREE; files outside it (system
headers, generated headers in BUILD) and under --exclude are left out.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys


def clang_args(e: dict) -> list[str]:
    a = shlex.split(e["command"]) if "command" in e else list(e["arguments"])
    out, skip = ["clang"], False
    for x in a[1:]:
        if skip:
            skip = False
            continue
        if x == "-o":
            skip = True
            continue
        # GCC-only flags (the probe build is GCC's: -finstrument-functions-exclude-file-list).
        if x == "-c" or x.startswith("-finstrument-functions"):
            continue
        out.append(x)
    return out + ["-fsyntax-only", "-Xclang", "-ast-dump=json", "-Wno-everything"]


class Tu:
    """One file's walk: clang writes a location's `file` and `line` only when they change
    from the location written before it, so locations are read in the dump's order."""

    def __init__(self) -> None:
        self.file = self.line = None
        self.fdecls: dict[str, dict] = {}  # id -> FunctionDecl
        self.defs: list[dict] = []
        self.refs: list[dict] = []
        self.protos: list[dict] = []

    def bare(self, b: dict) -> None:
        if "offset" not in b:
            return
        if "file" in b:
            self.file = b["file"]
        else:
            b["file"] = self.file
        if "line" in b:
            self.line = b["line"]
        else:
            b["line"] = self.line

    def loc(self, l: dict | None) -> None:
        if not l:
            return
        if "spellingLoc" in l or "expansionLoc" in l:
            self.bare(l.get("spellingLoc", {}))
            self.bare(l.get("expansionLoc", {}))
        else:
            self.bare(l)

    def fields(self, n: dict) -> None:
        for k, v in n.items():
            if k == "loc":
                self.loc(v)
            elif k == "range":
                self.loc(v.get("begin"))
                self.loc(v.get("end"))

    def walk(self, root: dict) -> None:
        # (node, enclosing function, its index, parent kind, parent's castKind,
        # grandparent kind, the parent's index)
        stack = [(root, None, 0, None, None, None, 0)]
        while stack:
            n, fn, idx, pk, pcast, gk, pidx = stack.pop()
            if not isinstance(n, dict):
                continue
            self.fields(n)
            kind = n.get("kind")
            inner = n.get("inner") or []
            if kind == "FunctionDecl":
                self.fdecls[n["id"]] = n
                body = next((c for c in inner if c.get("kind") == "CompoundStmt"), None)
                if body is not None:
                    self.defs.append({"node": n, "body": body})
                    fn = n.get("name")
                elif not n.get("isImplicit"):
                    self.protos.append(n)
            elif kind == "DeclRefExpr" and (n.get("referencedDecl") or {}).get("kind") == "FunctionDecl":
                # A call: CallExpr > ImplicitCastExpr (FunctionToPointerDecay) > DeclRefExpr,
                # the cast being the CallExpr's first child (the callee).
                call = (pk == "ImplicitCastExpr" and pcast == "FunctionToPointerDecay" and gk == "CallExpr"
                        and pidx == 0)
                self.refs.append({"node": n, "fn": fn, "call": call})
            for i in range(len(inner) - 1, -1, -1):
                stack.append((inner[i], fn, i, kind, n.get("castKind"), pk, idx))


def spelled(l: dict) -> dict:
    return l.get("spellingLoc") or l.get("expansionLoc") or l


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("build")
    ap.add_argument("tree")
    ap.add_argument("out")
    ap.add_argument("--exclude", nargs="*", default=[])
    a = ap.parse_args()
    tree = os.path.realpath(a.tree)

    def rel(f: str | None) -> str | None:
        if not f:
            return None
        p = os.path.realpath(f)
        if not p.startswith(tree + "/"):
            return None
        r = os.path.relpath(p, tree)
        return None if any(r == x or r.startswith(x.rstrip("/") + "/") for x in a.exclude) else r

    cc = json.load(open(os.path.join(a.build, "compile_commands.json")))
    defs: dict[tuple[str, str], dict] = {}  # (file, name) -> def
    external: dict[str, set] = {}  # name -> {(file, name)} of non-static definitions
    pending = []  # (ref row, key or name) resolved after every file is read
    for i, e in enumerate(sorted(cc, key=lambda e: e["file"])):
        if rel(e["file"]) is None:
            continue
        p = subprocess.run(clang_args(e), cwd=e["directory"], capture_output=True)
        if p.returncode:
            sys.exit(f"clang failed on {e['file']}:\n{p.stderr.decode(errors='replace')[-2000:]}")
        t = Tu()
        t.walk(json.loads(p.stdout))
        del p
        static = {d.get("name") for d in t.fdecls.values() if d.get("storageClass") == "static"}
        local = {}  # name -> (file, name) of this file's definition
        for d in t.defs:
            n, body = d["node"], d["body"]
            l = n["loc"]
            macro = "spellingLoc" in l
            at = l.get("expansionLoc", l)
            f = rel(at.get("file"))
            if f is None:
                continue
            k = (f, n["name"])
            local[n["name"]] = k
            if n.get("storageClass") != "static" and n["name"] not in static:
                external.setdefault(n["name"], set()).add(k)
            b = body["range"]["begin"]
            b = b.get("expansionLoc", b)
            defs.setdefault(k, {"file": f, "name": n["name"], "line": at["line"],
                                "end": n["range"]["end"].get("expansionLoc", n["range"]["end"])["line"],
                                "body": b["offset"] + 1, "static": n["name"] in static, "macro": macro})
        for r in t.refs:
            n = r["node"]
            s = spelled(n["range"]["begin"])  # a Stmt has no `loc`
            f = rel(s.get("file"))
            if f is None:
                continue
            name = n["referencedDecl"]["name"]
            row = {"file": f, "line": s["line"], "caller": r["fn"], "call": r["call"]}
            pending.append((row, local.get(name) if name in static else name))
        for n in t.protos:
            l = n["loc"]
            at = l.get("expansionLoc", l)
            f = rel(at.get("file"))
            if f is not None and "spellingLoc" not in l:
                name = n["name"]
                pending.append(({"decl": f"{f}:{at['line']}"}, local.get(name) if name in static else name))
        print(f"[{i + 1}/{len(cc)}] {rel(e['file'])}: {len(t.defs)} defs, {len(t.refs)} refs",
              file=sys.stderr, flush=True)
    uses: dict[str, list] = {}
    decls: dict[str, set] = {}
    for row, key in pending:
        if isinstance(key, str):
            ks = external.get(key, set())
            key = next(iter(ks)) if len(ks) == 1 else None
        if key is None or key not in defs:
            continue
        d = defs[key]
        if "decl" in row:
            decls.setdefault(f"{d['file']}:{d['line']}", set()).add(row["decl"])
            continue
        lst = uses.setdefault(f"{d['file']}:{d['line']}", [])
        if row not in lst:
            lst.append(row)
    for v in uses.values():
        v.sort(key=lambda r: (r["file"], r["line"]))
    out = {"defs": sorted(defs.values(), key=lambda d: (d["file"], d["line"])), "uses": uses,
           "decls": {w: sorted(v) for w, v in decls.items()}}
    with open(a.out, "w") as o:
        json.dump(out, o)
    print(f"{len(out['defs'])} defs, {sum(map(len, uses.values()))} uses -> {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
