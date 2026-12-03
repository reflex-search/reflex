#!/usr/bin/env python3
"""Offline score of L1 (`rfx refs X --tests`: the uses inside test functions) on the
multi-language tests keys (tasks/ml_tests_keys.json, `ml_keys.py`).

No agent runs. For every question, run `rfx refs NAME --tests --json` in the pinned
corpus and take the test of each row (`path:in_line`). Compare with the key:

  precision  rows' tests that are key tests (a test that calls X directly runs X)
  direct     key tests whose body names X (text: the test's lines, by indentation for
             Python and by braces for Go and TypeScript), and the share of them found

  score_l1.py [--rfx PATH] [--repos fzf hono click] [-v]
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def body_lines(lines: list[str], start: int, lang: str) -> list[str]:
    """The lines of the test that starts on line `start` (1-based)."""
    first = lines[start - 1]
    if lang == "python":
        ind = len(first) - len(first.lstrip())
        out = [first]
        for l in lines[start:]:
            if l.strip() and len(l) - len(l.lstrip()) <= ind and not l.lstrip().startswith((")", "]")):
                break
            out.append(l)
        return out
    depth, opened, out = 0, False, []
    for l in lines[start - 1:]:
        out.append(l)
        depth += l.count("{") - l.count("}")
        opened = opened or "{" in l
        if opened and depth <= 0:
            break
    return out


def code_only(lines: list[str]) -> list[str]:
    """The lines with their comments and docstrings dropped (`#`, `//`, triple quotes)."""
    out, doc = [], False
    for l in lines:
        t = l.strip()
        q = t.count('"""') + t.count("'''")
        if doc or (q and t.startswith(('"""', "'''"))):
            if q % 2 == 1:
                doc = not doc
            continue
        out.append(re.split(r"\s(#|//)\s", " " + l, maxsplit=1)[0])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rfx", default="/scratch/cache/target/release/rfx")
    ap.add_argument("--repos", nargs="*", default=["fzf", "hono", "click"])
    ap.add_argument("--keys", default=str(HERE / "tasks" / "ml_tests_keys.json"))
    ap.add_argument("-v", action="store_true")
    args = ap.parse_args()
    keys = json.loads(Path(args.keys).read_text())
    tot = {}
    for s in keys["sessions"]:
        if s["repo"] not in args.repos:
            continue
        tree = HERE / "corpus" / s["repo"]
        P = H = D = F = 0
        n = 0
        for st in s["steps"]:
            k = st["key"]
            want = set(k["tests"])
            out = subprocess.run([args.rfx, "refs", k["name"], "--tests", "--json"], cwd=tree,
                                 capture_output=True, text=True).stdout
            d = json.loads(out) if out.strip() else {}
            got = {f"{r['path']}:{r['in_line']}" for r in d.get("references", []) if r.get("in_test")}
            word = re.compile(rf"\b{re.escape(k['name'])}\b")
            direct = set()
            for t in want:
                p, l = t.rsplit(":", 1)
                src = (tree / p).read_text().split("\n")
                if any(word.search(x) for x in code_only(body_lines(src, int(l), k["lang"])[1:])):
                    direct.add(t)
            n += 1
            P += len(got)
            H += len(got & want)
            D += len(direct)
            F += len(got & direct)
            if args.v and (got - want or direct - got):
                print(f"  {s['repo']} {k['name']}: extra {sorted(got - want)[:4]} missed {sorted(direct - got)[:4]}")
        tot[s["repo"]] = (n, P, H, D, F)
        print(f"{s['repo']}: {n} questions; rows' tests {P}, in the key {H} "
              f"(precision {H / max(P, 1):.3f}); direct key tests {D}, found {F} (recall {F / max(D, 1):.3f})",
              flush=True)


if __name__ == "__main__":
    main()
