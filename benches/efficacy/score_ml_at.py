#!/usr/bin/env python3
"""Offline score of `rfx refs X --at path:line` on the multi-language callers keys
(tasks/ml_callers_keys.json, `ml_keys.py`; Go and TypeScript from the type checker).

No agent runs. For every key, run `rfx refs NAME SCOPE --json` in the pinned corpus
with and without `--at`, and compare with the key's `sites` (the lines the checker
resolves to that one definition):

  plain    every code line plain `refs` returns, the definition line left out
  at       `--at` references (import lines left out)
  +poss    `--at` references plus its `possible` lines
  callers  `--at`: the `in` of each reference, against the key's `callers`

TypeScript `callers` counts library lines only (not `*.test.ts` / `*.spec.ts`): there
the key and `in` both name the function around the line.

Go: lines in files the default build ignores (`//go:build tcell`, `_windows.go`) are
don't-care: the checker never loaded them, so the key is silent there, and a key
defined in one is dropped (`go list`'s IgnoredGoFiles).

The keys are split in two halves by a hash of `where`: `tune` (rules are fitted on
it) and `held` (scored once, after the rules are fixed). `--half all` scores both.
Keys with 1-25 sites only (the rule of the Rust keys).

Python (click): the key is the runtime callers (a lower bound: only the lines the
tests run), so a true site no test reaches counts as an extra; `recall` is printed
too. Lines outside src/ and tests/ are don't-care. Java (jsoup,
tasks/ml_callers_keys_jsoup.json, from javac): a call javac resolves to a method the
key's method overrides (a call on a base type) may run it, so those `dispatch_sites`
are don't-care, as are the `java11` overlays. gin
(tasks/ml_callers_keys_gin.json) is a second Go corpus held out whole: `--half all`.

  score_ml_at.py [--rfx PATH] [--repos fzf] [--half tune|held|all] [-v]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCOPES = {"fzf": "src", "gin": ".", "hono": "src", "click": ".", "rich": ".", "jsoup": "src", "kotlinpoet": "kotlinpoet/src",
          "yamldotnet": ".", "commonmark": ".", "liquid": ".", "nghttp2": ".", "leveldb": ".",
          "zigimg": "."}
JAVA_CARE = ("src/main/java/", "src/test/java/")
# kotlinpoet: the JVM target's sources and Kotlin tests (the key's `count`); the JS and
# Wasm sources, the Java tests and the interop modules are don't-care.
KT_CARE = ("kotlinpoet/src/commonMain/", "kotlinpoet/src/jvmMain/", "kotlinpoet/src/jvmTest/kotlin/")
# click: 179 of the 305 key sites are in tests/, so the scope is the whole tree; no test
# runs docs/ or examples/, so the runtime key is silent there (don't-care). rich keeps
# its code in rich/.
PY_CARE = ("src/", "rich/", "tests/")
# yamldotnet: the library and its xUnit tests (the key's `count`); the samples,
# benchmarks, analyzers and the F# and AoT test projects are don't-care.
CS_CARE = ("YamlDotNet/", "YamlDotNet.Test/")
# commonmark: the library and its unit and functional tests (the key's `count`); the
# PHPStan fixtures, benchmarks and pathological tests are don't-care.
PHP_CARE = ("src/", "tests/unit/", "tests/functional/")
# liquid: the library and its tests (the key's `count`); the benchmarks and examples
# are don't-care (no test runs them: the runtime key is silent there).
RB_CARE = ("lib/", "test/")
# nghttp2: the library and its munit tests (the key's `count`, from clang); the C++
# apps in src/, the examples and the bindings are don't-care (not in the key's build).
C_CARE = ("lib/", "tests/")
# leveldb: what its build compiles (the key's clang ASTs) and the headers that reads.
# Upstream comments five tests out of CMakeLists.txt (fault_injection, env, issues/);
# the benchmarks, the Windows port and port_example.h are not built: don't-care.
CPP_UNBUILT = ("benchmarks/", "issues/", "db/fault_injection_test.cc", "util/env_test.cc", "util/env_windows",
               "util/windows_logger.h", "util/histogram.", "port/port_example.h", "port/port_config.h.in")
# zigimg: the library, its tests and the root file (the key's `count`); build.zig is not
# in the test binary: don't-care. A line with no code in the binary is don't-care too
# (the key's `decl_sites`: a `comptime` value, a function no test build references).
ZIG_CARE = ("src/", "tests/", "zigimg.zig")
TS_TEST = re.compile(r"\.(test|spec)\.[cm]?[jt]sx?$")


def f1(got: set, want: set) -> float:
    if not got and not want:
        return 1.0
    tp = len(got & want)
    return 0.0 if tp == 0 else 2 * tp / (len(got) + len(want))


def half(where: str) -> str:
    return "tune" if hashlib.sha1(where.encode()).digest()[0] % 2 == 0 else "held"


def go_ignored(tree: Path) -> set[str]:
    out = subprocess.run(["go", "list", "-f", "{{$d:=.Dir}}{{range .IgnoredGoFiles}}{{$d}}/{{.}}\n{{end}}",
                          "./..."], cwd=tree, capture_output=True, text=True).stdout
    return {str(Path(l).relative_to(tree.resolve())) for l in out.split() if l}


def refs(rfx: str, tree: Path, name: str, scope: str, at: str | None) -> dict:
    cmd = [rfx, "refs", name, scope, "--json", "--limit", "500"]
    if at:
        cmd += ["--at", at]
    p = subprocess.run(cmd, cwd=tree, capture_output=True, text=True)
    if p.returncode != 0:
        return {"error": (p.stderr.strip().splitlines() or ["failed"])[-1]}
    return json.loads(p.stdout)


def loc(r: dict) -> str:
    return f"{r['path']}:{r['line']}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rfx", default="/scratch/cache/target/release/rfx")
    ap.add_argument("--repos", nargs="+", default=["fzf"])
    ap.add_argument("--half", default="tune", choices=["tune", "held", "all"])
    ap.add_argument("--keys", default=str(HERE / "tasks" / "ml_callers_keys.json"))
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    keys = json.loads(Path(args.keys).read_text())["keys"]
    rows, ignored = [], {}
    for k in keys:
        if k["repo"] not in args.repos or "skip" in k or not 1 <= len(k["sites"]) <= 25:
            continue
        if args.half != "all" and half(k["where"]) != args.half:
            continue
        tree = HERE / "corpus" / k["repo"]
        scope = SCOPES[k["repo"]]
        if k["lang"] == "go" and k["repo"] not in ignored:
            ignored[k["repo"]] = go_ignored(tree)
        ign = ignored.get(k["repo"], set())
        if k["where"].rsplit(":", 1)[0] in ign:
            continue
        care = {"python": lambda f: f.startswith(PY_CARE),
                "java": lambda f: f.startswith(JAVA_CARE),
                "kotlin": lambda f: f.startswith(KT_CARE),
                "csharp": lambda f: f.startswith(CS_CARE),
                "php": lambda f: f.startswith(PHP_CARE),
                "ruby": lambda f: f.startswith(RB_CARE),
                "c": lambda f: f.startswith(C_CARE),
                "cpp": lambda f: not f.startswith(CPP_UNBUILT),
                "zig": lambda f: f.startswith(ZIG_CARE)}.get(k["lang"], lambda f: True)
        # A runtime site that does not name the function (`f.send(m)`, a bare `super`)
        # is a real call: found or not, it is don't-care, like a dispatch site.
        # C: a prototype (`decl_sites`) is a line a signature change touches but no use:
        # don't-care too.
        dispatch = (set(k.get("dispatch_sites", [])) | set(k.get("dynamic_sites", []))
                    | set(k.get("decl_sites", [])))
        dc = lambda xs: {x for x in xs if x.rsplit(":", 1)[0] not in ign and care(x) and x not in dispatch}
        want = dc(k["sites"])
        plain = refs(args.rfx, tree, k["name"], scope, None)
        plain_sites = dc({loc(r) for r in plain.get("references", [])}) - {k["where"]}
        at = refs(args.rfx, tree, k["name"], scope, k["where"])
        if "error" in at:
            row = dict(k=k, error=at["error"], plain=f1(plain_sites, want), at=0.0, poss=0.0,
                       callers=0.0, got=set(), pos=set(), recall=0.0)
        else:
            got = dc({loc(r) for r in at.get("references", []) if not r.get("import")}) - {k["where"]}
            pos = dc({loc(r) for r in at.get("possible", [])})
            if k["lang"] == "ts":
                # Library lines only: the key names an `it(…)` callback by nothing and a
                # component defined in a test by its own name; `in` names both by the test.
                lib = lambda s: not TS_TEST.search(s.rsplit(":", 1)[0])
                callers = {r["in"] for r in at.get("references", []) if r.get("in") and lib(loc(r))}
                want_callers = {c for s, c in k.get("site_callers", {}).items() if c and lib(s)}
            else:
                # C++: the key's callers come from the files the build compiles.
                callers = {r["in"] for r in at.get("references", [])
                           if r.get("in") and (k["lang"] != "cpp" or care(loc(r)))}
                want_callers = set(k["callers"])
            row = dict(k=k, plain=f1(plain_sites, want), at=f1(got, want), poss=f1(got | pos, want),
                       callers=f1(callers, want_callers), got=got, pos=pos,
                       recall=len(got & want) / len(want) if want else 1.0)
        rows.append(row)
        if args.verbose and (row["at"] < 1.0 or "error" in row):
            extra = sorted(row["got"] - want)[:5]
            missed = sorted(want - row["got"])[:5]
            print(f"  {k['repo']} {k['name']} ({k['recv'] or 'func'}) {k['where']}: at {row['at']:.2f} "
                  f"plain {row['plain']:.2f} extra {extra} missed {missed} poss {len(row['pos'])}"
                  + (f" ERROR {row['error']}" if "error" in row else ""), flush=True)
    for repo in args.repos:
        rs = [r for r in rows if r["k"]["repo"] == repo]
        if not rs:
            continue
        m = lambda f: statistics.mean(r[f] for r in rs)
        errs = sum(1 for r in rs if "error" in r)
        print(f"{repo} ({args.half}): {len(rs)} keys; site F1 plain {m('plain'):.3f}, at {m('at'):.3f}, "
              f"+poss {m('poss'):.3f}; at recall {m('recall'):.3f}; callers {m('callers'):.3f}; errors {errs}; "
              f"possible lines {sum(len(r['pos']) for r in rs)}", flush=True)


if __name__ == "__main__":
    main()
