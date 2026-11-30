#!/usr/bin/env python3
"""C++ definitions and the uses clang resolves to each (step 6g of
.context/MULTI_LANGUAGE_PLAN.md), from `clang++ -Xclang -ast-dump=json` of every C++ file
in a build's compile_commands.json.

A use is a DeclRefExpr (a call `f()`, `A::f()`, a function as a value) or a MemberExpr
(`x.f()`, `p->f()`) naming a function. It belongs to a definition by its mangled name:
the definition in the same file when the file has one (internal linkage, inline
functions, template instantiations: an instantiation sits at its template's line), else
the one external definition. The site is the line where the name is spelled (a use in
a macro's argument is on the macro's line; one in a macro's body on the `#define` line).

A use naming a virtual method that the key's method overrides (`it->Next()` on an
`Iterator*`, key `DBIter::Next`) may run it: a `dispatch` site (don't-care, as Java's
and C#'s). A name in a template that clang leaves unresolved (a dependent call) is
`dependent` (don't-care for every definition of that name). Declarations without a body
(a method in its class, a prototype) are `decls` (don't-care).

  cppkeys.py BUILD TREE OUT [--exclude DIR ...]

OUT: {"defs": [{file, name, line, end, body, internal, cls, sig, virtual, overrides,
kind, macro}], "uses": {"file:line": [{file, line, caller, call}]}, "dispatch":
{"file:line": [{file, line, caller}]}, "decls": {"file:line": ["file:line", ...]},
"dependent": {name: ["file:line", ...]}, "mangled": {mangled name: "file:line"}}.
Paths relative to TREE; files outside it and under --exclude are left out.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys

FN_KINDS = {"FunctionDecl", "CXXMethodDecl", "CXXConstructorDecl", "CXXDestructorDecl", "CXXConversionDecl"}
UNRESOLVED = {"UnresolvedLookupExpr", "UnresolvedMemberExpr", "CXXDependentScopeMemberExpr"}


def clang_args(e: dict) -> list[str]:
    a = shlex.split(e["command"]) if "command" in e else list(e["arguments"])
    out, skip = ["clang++"], False
    for x in a[1:]:
        if skip:
            skip = False
            continue
        if x == "-o":
            skip = True
            continue
        if x == "-c" or x.startswith("-finstrument-functions"):
            continue
        out.append(x)
    return out + ["-fsyntax-only", "-Xclang", "-ast-dump=json", "-Wno-everything"]


class Tu:
    """One file's walk. clang writes a location's `file` and `line` only when they change
    from the location written before it, so locations are read in the dump's order."""

    def __init__(self) -> None:
        self.file = self.line = None
        self.fns: dict[str, dict] = {}  # id -> function decl (with "_scope")
        self.defs: list[dict] = []  # {node, body, scope, caller}
        self.protos: list[dict] = []
        self.refs: list[dict] = []  # {node, decl id, fn, call, member}
        self.unresolved: list[dict] = []
        self.records: list[tuple[str, list[str]]] = []  # (qualified name, bases)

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
        # (node, enclosing function decl, scope names, parent kind, parent's castKind,
        # grandparent kind, index in parent, parent's index)
        stack = [(root, None, (), None, None, None, 0, 0, False)]
        while stack:
            n, fn, scope, pk, pcast, gk, idx, pidx, lam = stack.pop()
            if not isinstance(n, dict):
                continue
            self.fields(n)
            kind = n.get("kind")
            inner = n.get("inner") or []
            child_scope = scope
            if kind == "NamespaceDecl":
                child_scope = scope + (n.get("name") or "(anonymous namespace)",)
            elif kind in ("CXXRecordDecl", "ClassTemplateSpecializationDecl") and n.get("name"):
                child_scope = scope + (n["name"],)
                if n.get("completeDefinition") or kind == "ClassTemplateSpecializationDecl":
                    bases = [strip_type((b.get("type") or {}).get("desugaredQualType")
                                        or (b.get("type") or {}).get("qualType") or "") for b in n.get("bases") or []]
                    self.records.append(("::".join(child_scope), bases))
            if kind in FN_KINDS:
                n["_scope"] = scope
                self.fns[n["id"]] = n
                body = next((c for c in inner if c.get("kind") in ("CompoundStmt", "CXXTryStmt")), None)
                if body is not None and not n.get("isImplicit"):
                    self.defs.append({"node": n, "body": body, "caller": fn})
                    # A lambda's body is its enclosing function's (rfx's `in`).
                    if not (lam and n.get("name") == "operator()"):
                        fn = n
                    lam = False
                elif not n.get("isImplicit") and not n.get("explicitlyDefaulted") and not n.get("explicitlyDeleted"):
                    self.protos.append(n)
            elif kind == "DeclRefExpr" and (n.get("referencedDecl") or {}).get("kind") in FN_KINDS:
                call = (pk == "ImplicitCastExpr" and pcast == "FunctionToPointerDecay" and gk == "CallExpr"
                        and pidx == 0)
                self.refs.append({"node": n, "decl": n["referencedDecl"]["id"], "fn": fn, "call": call,
                                  "member": False})
            elif kind == "MemberExpr" and n.get("referencedMemberDecl"):
                call = pk in ("CXXMemberCallExpr", "CallExpr") and idx == 0
                self.refs.append({"node": n, "decl": n["referencedMemberDecl"], "fn": fn, "call": call,
                                  "member": True})
            elif kind in UNRESOLVED:
                self.unresolved.append({"node": n, "name": unresolved_name(n)})
            if kind == "LambdaExpr":
                lam = True
            for i in range(len(inner) - 1, -1, -1):
                stack.append((inner[i], fn, child_scope, kind, n.get("castKind"), pk, i, idx, lam))


def unresolved_name(n: dict) -> str | None:
    name = n.get("name") or n.get("member")
    if isinstance(name, str):
        return name.split("::")[-1].split("<")[0] or None
    return None


def strip_type(t: str) -> str:
    t = re.sub(r"^(class|struct|union)\s+", "", t.strip())
    return strip_args(t)


def strip_args(t: str) -> str:
    """`a::B<int>::C<x>` -> `a::B::C`."""
    out, depth = [], 0
    for ch in t:
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth -= 1
        elif depth == 0:
            out.append(ch)
    return "".join(out).strip()


def spelled(l: dict) -> dict:
    return l.get("spellingLoc") or l.get("expansionLoc") or l


def demangle(names: list[str]) -> dict[str, str]:
    if not names:
        return {}
    p = subprocess.run(["c++filt"], input="\n".join(names) + "\n", capture_output=True, text=True, check=True)
    return dict(zip(names, p.stdout.splitlines()))


def split_demangled(d: str) -> tuple[str, str, str]:
    """`leveldb::DBIter::Seek(leveldb::Slice const&) const` -> ("leveldb::DBIter", "Seek",
    "(leveldb::Slice const&) const"); template arguments dropped from the class."""
    depth, paren = 0, -1
    for i, ch in enumerate(d):
        if ch in "<":
            depth += 1
        elif ch == ">":
            depth -= 1
        elif ch == "(" and depth == 0:
            # `(anonymous namespace)` is a scope, not the parameter list.
            if d.startswith("(anonymous namespace)", i):
                continue
            paren = i
            break
    if paren < 0:
        return "", d, ""
    head, sig = d[:paren], d[paren:]
    head = strip_args(head)
    # A function template's name starts with its return type: `int ns::tw<int>(int)`.
    head = head.rsplit(" ", 1)[-1] if " " in head.replace("(anonymous namespace)", "") else head
    cls, _, name = head.rpartition("::")
    return cls, name, sig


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

    lines_of: dict[str, list[str]] = {}

    def text_line(f: str, line: int) -> str:
        if f not in lines_of:
            lines_of[f] = open(os.path.join(tree, f), errors="replace").read().split("\n")
        ls = lines_of[f]
        return ls[line - 1] if 0 < line <= len(ls) else ""

    def caller_name(fn: dict | None) -> str | None:
        """The function a use is in, as rfx names it: a gtest body (`TestBody` written by
        `TEST_F(A, B)`) as `A.B`, the name `--gtest_filter` takes."""
        if fn is None:
            return None
        if fn.get("name") == "TestBody":
            at = (fn.get("loc") or {}).get("expansionLoc", fn.get("loc") or {})
            f = rel(at.get("file"))
            if f:
                line = text_line(f, at["line"])
                m = re.match(r"\s*(?:TEST|TEST_F|TEST_P|TYPED_TEST|TYPED_TEST_P)\s*\(\s*(\w+)\s*,\s*(\w+)\s*\)", line)
                if m:
                    return f"{m.group(1)}.{m.group(2)}"
                m = re.match(r"\s*(\w+)\s*\(", line)
                if m:
                    return m.group(1)
        return fn.get("name")

    cc = json.load(open(os.path.join(a.build, "compile_commands.json")))
    cc = [e for e in cc if not e["file"].endswith(".c") and rel(e["file"]) is not None]
    defs: dict[tuple[str, int, str], dict] = {}  # (file, line, name) -> def
    mangled_at: dict[str, tuple] = {}  # mangled -> def key, external linkage only
    mangled_all: dict[str, tuple] = {}  # mangled -> def key (the probe's map)
    pending = []  # (row, ("key", key) | ("mangled", m))
    bases: dict[str, set] = {}
    dependent: dict[str, set] = {}
    virtual_mangled: set = set()  # every `virtual` declaration, pure ones too
    for i, e in enumerate(sorted(cc, key=lambda e: e["file"])):
        p = subprocess.run(clang_args(e), cwd=e["directory"], capture_output=True)
        if p.returncode:
            sys.exit(f"clang failed on {e['file']}:\n{p.stderr.decode(errors='replace')[-2000:]}")
        t = Tu()
        t.walk(json.loads(p.stdout))
        del p
        virtual_mangled.update(n["mangledName"] for n in t.fns.values() if n.get("virtual") and n.get("mangledName"))
        for q, bs in t.records:
            bases.setdefault(q, set()).update(b for b in bs if b)
        here: dict[str, tuple] = {}  # mangled -> key, this file's definitions
        for d in t.defs:
            n, body = d["node"], d["body"]
            l = n.get("loc")
            if not l:
                continue
            macro = "spellingLoc" in l
            at = l.get("expansionLoc", l)
            f = rel(at.get("file"))
            m = n.get("mangledName")
            if f is None or not m:
                continue
            k = (f, at["line"], n["name"])
            here[m] = k
            mangled_all.setdefault(m, k)
            internal = n.get("storageClass") == "static" and n["kind"] == "FunctionDecl" or \
                "(anonymous namespace)" in n["_scope"]
            if not internal:
                mangled_at.setdefault(m, k)
            if k in defs:
                continue
            b = body["range"]["begin"]
            b = b.get("expansionLoc", b)
            defs[k] = {"file": f, "name": n["name"], "line": at["line"],
                       "end": n["range"]["end"].get("expansionLoc", n["range"]["end"])["line"],
                       "body": b["offset"] + 1, "internal": internal, "kind": n["kind"], "macro": macro,
                       "virtual": bool(n.get("virtual")), "mangled": m, "pure": bool(n.get("pure"))}
        for r in t.refs:
            decl = t.fns.get(r["decl"])
            if decl is None or not decl.get("mangledName"):
                continue
            nd = r["node"]
            s = spelled(nd["range"]["end"])  # the name token: `p->f`, `A::f`
            f = rel(s.get("file"))
            if f is None:
                continue
            m = decl["mangledName"]
            row = {"file": f, "line": s["line"], "caller": caller_name(r["fn"]), "call": r["call"]}
            pending.append((row, ("key", here[m]) if m in here else ("mangled", m)))
        for n in t.protos:
            l = n.get("loc")
            if not l:
                continue
            at = l.get("expansionLoc", l)
            f = rel(at.get("file"))
            m = n.get("mangledName")
            if f is not None and m and "spellingLoc" not in l:
                pending.append(({"decl": f"{f}:{at['line']}"}, ("key", here[m]) if m in here else ("mangled", m)))
        for u in t.unresolved:
            s = spelled(u["node"]["range"]["end"])
            f = rel(s.get("file"))
            if f is not None and u["name"]:
                dependent.setdefault(u["name"], set()).add(f"{f}:{s['line']}")
        print(f"[{i + 1}/{len(cc)}] {rel(e['file'])}: {len(t.defs)} defs, {len(t.refs)} refs",
              file=sys.stderr, flush=True)

    # Classes, names and signatures from the mangled names; virtual and override by bases.
    dm = demangle(sorted({d["mangled"] for d in defs.values()} | {m for _, (w, m) in pending if w == "mangled"}
                         | set(mangled_all) | virtual_mangled))
    method = {}  # mangled -> (cls, name, sig)
    for m, d in dm.items():
        method[m] = split_demangled(d)

    def ancestors(c: str) -> set:
        out, todo = set(), [c]
        while todo:
            x = todo.pop()
            for b in bases.get(x, ()):
                if b not in out:
                    out.add(b)
                    todo.append(b)
        return out

    virtual_sig = {method[m] for m in virtual_mangled if m in method}  # (cls, name, sig)
    for d in defs.values():
        c, nm, sg = method.get(d["mangled"], ("", d["name"], ""))
        d["cls"], d["sig"] = c, sg
    for d in defs.values():
        anc = ancestors(d["cls"]) if d["cls"] else set()
        d["overrides"] = any((b, d["name"], d["sig"]) in virtual_sig for b in anc)

    def overridden_by(key_def: dict, m: str) -> bool:
        """Whether the method named by mangled `m` is a base method `key_def` overrides."""
        c, nm, sg = method.get(m, ("", "", ""))
        return (bool(c) and nm == key_def["name"] and sg == key_def["sig"] and c != key_def["cls"]
                and (c, nm, sg) in virtual_sig and c in ancestors(key_def["cls"]))

    # A definition's key: `file:line`, or `file:line:name` when its line has several.
    per_line: dict[tuple[str, int], int] = {}
    for d in defs.values():
        per_line[(d["file"], d["line"])] = per_line.get((d["file"], d["line"]), 0) + 1
    for d in defs.values():
        d["where"] = f"{d['file']}:{d['line']}" + (f":{d['name']}" if per_line[(d["file"], d["line"])] > 1 else "")
    uses: dict[str, list] = {}
    dispatch: dict[str, list] = {}
    decls: dict[str, set] = {}
    by_name: dict[str, list] = {}
    for d in defs.values():
        by_name.setdefault(d["name"], []).append(d)
    for row, (w, x) in pending:
        key = x if w == "key" else mangled_at.get(x)
        if key is None or key not in defs:
            # A call through a base method: a dispatch site of each override.
            if w == "mangled" and "decl" not in row:
                _, nm, _ = method.get(x, ("", "", ""))
                for d in by_name.get(nm, ()):
                    if overridden_by(d, x):
                        lst = dispatch.setdefault(d["where"], [])
                        r = {k: row[k] for k in ("file", "line", "caller")}
                        if r not in lst:
                            lst.append(r)
            continue
        d = defs[key]
        if "decl" in row:
            decls.setdefault(d["where"], set()).add(row["decl"])
            continue
        lst = uses.setdefault(d["where"], [])
        if row not in lst:
            lst.append(row)
        # A call to a base method with a body is a dispatch site of its overrides too.
        for o in by_name.get(d["name"], ()):
            if o is not d and overridden_by(o, d["mangled"]):
                lst2 = dispatch.setdefault(o["where"], [])
                r = {k: row[k] for k in ("file", "line", "caller")}
                if r not in lst2:
                    lst2.append(r)
    for v in list(uses.values()) + list(dispatch.values()):
        v.sort(key=lambda r: (r["file"], r["line"]))
    out = {"defs": sorted(defs.values(), key=lambda d: (d["file"], d["line"])), "uses": uses,
           "dispatch": dispatch, "decls": {w: sorted(v) for w, v in decls.items()},
           "dependent": {n: sorted(v) for n, v in dependent.items()},
           "mangled": {m: defs[k]["where"] for m, k in mangled_all.items()}}
    with open(a.out, "w") as o:
        json.dump(out, o)
    print(f"{len(out['defs'])} defs, {sum(map(len, uses.values()))} uses, "
          f"{sum(map(len, dispatch.values()))} dispatch -> {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
