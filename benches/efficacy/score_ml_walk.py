#!/usr/bin/env python3
"""Offline score of the tests walk (`rfx refs X --at path:line --tests`) on the
multi-language tests keys (tasks/ml_tests_keys.json, `ml_keys.py tests`).

No agent runs. For every probe with tests, run the walk in the pinned corpus and
compare the tests it lists (`tests`, `{path: [[line, name, calls, calls_at]]}`) with
the key's `tests` (every test that ran the function, from a marker in its body).

  recall   key tests the walk lists / key tests
  F1       of the listed tests against the key
  likely   F1 of `likely` when the walk marks some (else of `tests`): the list an
           agent reads first past 20 tests

Go: lines in files the default build ignores are don't-care, as in score_ml_at.py.
The probes are split by a hash of `where` (`tune` / `held`, score_ml_at.half).

  score_ml_walk.py [--rfx PATH] [--repos fzf] [--half tune|held|all] [--keys …] [-v]
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path

from score_ml_at import CPP_UNBUILT, HERE, SCOPES, f1, go_ignored, half


def walk(rfx: str, tree: Path, name: str, scope: str, at: str) -> dict:
    p = subprocess.run([rfx, "refs", name, scope, "--at", at, "--tests", "--json"],
                       cwd=tree, capture_output=True, text=True)
    if p.returncode != 0:
        return {"error": (p.stderr.strip().splitlines() or ["failed"])[-1]}
    return json.loads(p.stdout)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rfx", default="/scratch/cache/target/release/rfx")
    ap.add_argument("--repos", nargs="+", default=["fzf"])
    ap.add_argument("--half", default="tune", choices=["tune", "held", "all"])
    ap.add_argument("--keys", default=str(HERE / "tasks" / "ml_tests_keys.json"))
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--max-tests", type=int, default=0,
                    help="also print the scores of the probes with at most this many key tests")
    args = ap.parse_args()
    probes = json.loads(Path(args.keys).read_text())["probes"]
    rows, ignored = [], {}
    for k in probes:
        if k["repo"] not in args.repos or not k.get("tests"):
            continue
        if args.half != "all" and half(k["where"]) != args.half:
            continue
        tree = HERE / "corpus" / k["repo"]
        if k["lang"] == "go" and k["repo"] not in ignored:
            ignored[k["repo"]] = go_ignored(tree)
        ign = ignored.get(k["repo"], set())
        if k["where"].rsplit(":", 1)[0] in ign:
            continue
        want = set(k["tests"])
        t0 = time.monotonic()
        d = walk(args.rfx, tree, k["name"], SCOPES[k["repo"]], k["where"])
        secs = time.monotonic() - t0
        got = {f"{p}:{r[0]}" for p, rs in d.get("tests", {}).items() for r in rs}
        got = {g for g in got if g.rsplit(":", 1)[0] not in ign}
        if k["lang"] == "cpp":
            got = {g for g in got if not g.startswith(CPP_UNBUILT)}
        lk = {f"{p}:{l}" for p, ls in d.get("likely", {}).items() for l in ls} or got
        row = dict(k=k, recall=len(got & want) / len(want), f1=f1(got, want), likely=f1(lk, want),
                   got=got, want=want, secs=secs, error=d.get("error"))
        rows.append(row)
        if args.verbose and (row["recall"] < 1.0 or row["error"] or row["f1"] < 0.6):
            print(f"  {k['repo']} {k['name']} ({k.get('recv') or 'func'}) {k['where']}: want {len(want)} "
                  f"got {len(got)} recall {row['recall']:.2f} F1 {row['f1']:.2f} missed "
                  f"{sorted(want - got)[:4]} fns {len(d.get('functions', []))} "
                  f"poss {d.get('possible_count')} {secs:.1f}s"
                  + (f" ERROR {row['error']}" if row["error"] else ""), flush=True)
    for repo in args.repos:
        rs = [r for r in rows if r["k"]["repo"] == repo]
        if not rs:
            continue
        m = lambda f: statistics.mean(r[f] for r in rs)
        errs = sum(1 for r in rs if r["error"])
        print(f"{repo} ({args.half}): {len(rs)} probes; recall {m('recall'):.3f}, F1 {m('f1'):.3f}, "
              f"likely-first F1 {m('likely'):.3f}; errors {errs}; max {max(r['secs'] for r in rs):.1f}s",
              flush=True)
        small = [r for r in rs if args.max_tests and len(r["want"]) <= args.max_tests]
        if small:
            m = lambda f: statistics.mean(r[f] for r in small)
            print(f"{repo} ({args.half}, <= {args.max_tests} tests): {len(small)} probes; recall "
                  f"{m('recall'):.3f}, F1 {m('f1'):.3f}, likely-first F1 {m('likely'):.3f}", flush=True)


if __name__ == "__main__":
    main()
