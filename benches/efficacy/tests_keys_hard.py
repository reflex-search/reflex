#!/usr/bin/env python3
"""Harder `tests` questions (session `ripgrep-session-tests-hard`, held-out sets):
functions that the tests reach only through other functions.

The round 2 set (tests_keys.py) was easy: 6 of 8 had 1-3 tests, most calling the
function directly, and every arm scored 1.000. Here every rule is tool-independent:
- candidates: non-test `fn`s under the repo's scope (not in a trait impl, not `const`), with at
  least one caller outside tests and at most 2 mentions in test code (plain text);
- keys: the test run (`tests_keys.probe`), not any arm's tool;
- pick: 5-40 key tests, one question per name, the first 8 in sha1 order of `path:line`.

  tests_keys_hard.py probe --out tasks/tests_hard_probes.json [--max-probes 150] [--repo tokio]
  tests_keys_hard.py pick --out tasks/tests_hard_probes.json [--set 2]  # writes the session into tasks/tests_keys.json
  tests_keys_hard.py pick --out PROBES --repo R --holdout OUT --count 30 --exclude USED.json ...
      # a held-out set: the first 30 picks whose name no USED file has (tests_keys.json
      # sessions or a flat held-out list), as a flat list [{repo, name, where, tests, test_names}]
"""
import argparse, hashlib, json, os, re, signal, sys
from pathlib import Path

import compiler_keys as ck
import rust_code
import tests_keys as tk
from score_at import SCOPES

REPO = "ripgrep"
TREE = ck.KEYS_WORK / REPO
FN = re.compile(r"^(\s*)(?:pub(?:\([^)]*\))?\s+)?(?:const\s+)?(?:async\s+)?(?:unsafe\s+)?fn\s+(\w+)")


def scan():
    """Per file: lines, code mask starts, test fn spans, test-module start line."""
    files = {}
    for f in sorted((TREE / SCOPES[REPO]).rglob("*.rs")):
        rel = os.path.relpath(f, TREE)
        src = f.read_text(errors="replace")
        lines = src.split("\n")
        mask = rust_code.code_mask(src)
        starts, off = [], 0
        for l in lines:
            starts.append(off)
            off += len(l) + 1
        test_mod = len(lines) + 1
        for i, l in enumerate(lines):
            if re.match(r"\s*#\[cfg\((?:all\()?test\b", l) and i + 1 < len(lines) and re.match(r"\s*(pub\s+)?mod\s+\w+", lines[i + 1]):
                test_mod = min(test_mod, i + 1)
        spans = []  # (start, end) 1-based of test fns
        for i, l in enumerate(lines):
            m = FN.match(l)
            if m and tk.is_test_fn(lines, i):
                ind = m.group(1)
                end = next((j for j in range(i + 1, len(lines)) if lines[j] == ind + "}"), i)
                spans.append((i + 1, end + 1))
        files[rel] = dict(lines=lines, mask=mask, starts=starts, test_mod=test_mod, spans=spans,
                          test_file=rel.endswith(("testutil.rs", "tests.rs")) or "/tests/" in rel)
    return files


def in_test(info, n):
    return info["test_file"] or n >= info["test_mod"] or any(a <= n <= b for a, b in info["spans"])


def uses(files, name):
    """(path, line, in_test) of whole-word code uses of name."""
    w = re.compile(rf"\b{re.escape(name)}\b")
    out = []
    for rel, info in files.items():
        for i, l in enumerate(info["lines"]):
            for m in w.finditer(l):
                if info["mask"][info["starts"][i] + m.start()]:
                    out.append((rel, i + 1, in_test(info, i + 1)))
                    break
    return out


def body_names(files, loc, name):
    path, line = loc.rsplit(":", 1)
    info, n = files[path], int(line)
    span = next(((a, b) for a, b in info["spans"] if a == n), (n, n))
    w = re.compile(rf"\b{re.escape(name)}\b")
    return any(w.search(info["lines"][k - 1]) for k in range(span[0] + 1, span[1] + 1))


def used_names(paths: list[str]) -> set[tuple[str, str]]:
    """(repo, name) of every question in these files: tests_keys.json-style sessions or
    flat held-out lists."""
    out = set()
    for p in paths:
        d = json.loads(Path(p).read_text())
        if isinstance(d, dict):
            out |= {(s["repo"], st["key"]["name"]) for s in d["sessions"] for st in s["steps"]}
        else:
            out |= {(x["repo"], x["name"]) for x in d}
    return out


def ordered(work: Path) -> list[dict]:
    done = [x for x in json.loads(work.read_text()) if x.get("tests") and 5 <= len(x["tests"]) <= 40]
    done.sort(key=lambda x: hashlib.sha1(x["where"].encode()).hexdigest())
    return done


def pick_holdout(work: Path, out: Path, count: int, exclude: list[str]) -> None:
    used, seen, picks = used_names(exclude), set(), []
    for x in ordered(work):
        if (REPO, x["name"]) in used or x["name"] in seen:
            continue
        seen.add(x["name"])
        picks.append({"repo": REPO, **{k: x[k] for k in ("name", "where", "tests", "test_names")}})
        if len(picks) == count:
            break
    out.write_text(json.dumps(picks, indent=1) + "\n")
    print(f"{REPO}: {len(picks)} questions -> {out}")


def pick(work: Path, n: int) -> None:
    """Question set `n`: picks 8(n-1)+1 .. 8n. Set 2 is a holdout for set 1."""
    done = ordered(work)
    seen, steps = set(), []
    for x in done:
        if x["name"] in seen:
            continue
        seen.add(x["name"])
        key = {k: x[k] for k in ("name", "where", "tests", "test_names")}
        steps.append({"kind": "tests", "key": key, "expected": x["tests"]})
        if len(steps) == 8 * n:
            break
    steps = steps[8 * (n - 1):]
    out = Path(__file__).parent / "tasks" / "tests_keys.json"
    data = json.loads(out.read_text())
    sid = f"{REPO}-session-tests-hard" + ("" if n == 1 else str(n))
    data["sessions"] = [s for s in data["sessions"] if s["id"] != sid] + [
        {"id": sid, "repo": REPO, "kind": "tests", "steps": steps}]
    out.write_text(json.dumps(data, indent=1) + "\n")
    print(f"{sid}: {', '.join(st['key']['name'] for st in steps)} -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["probe", "pick"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-probes", type=int, default=150)
    ap.add_argument("--set", type=int, default=1, help="pick: question set (2 = holdout)")
    ap.add_argument("--repo", default="ripgrep", choices=sorted(tk.TEST_ARGS))
    ap.add_argument("--holdout", help="pick: write a flat held-out list here")
    ap.add_argument("--count", type=int, default=30, help="pick --holdout: questions")
    ap.add_argument("--exclude", nargs="*", default=[], help="pick --holdout: files of used questions")
    args = ap.parse_args()
    global REPO, TREE
    REPO, TREE = args.repo, ck.KEYS_WORK / args.repo
    if args.cmd == "pick" and args.holdout:
        return pick_holdout(Path(args.out), Path(args.holdout), args.count, args.exclude)
    if args.cmd == "pick":
        return pick(Path(args.out), args.set)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    files = scan()
    defs = {}
    for rel, info in files.items():
        for i, l in enumerate(info["lines"]):
            m = FN.match(l)
            if not m or in_test(info, i + 1) or not info["mask"][info["starts"][i] + l.index("fn")]:
                continue
            if "const fn" in l or len(m.group(2)) < 4 or m.group(2) in ("new", "default", "fmt", "drop", "from"):
                continue
            defs.setdefault(m.group(2), []).append(f"{rel}:{i + 1}")
    cands = []
    for name, where in defs.items():
        for loc in where:
            path, line = loc.rsplit(":", 1)
            if ck.in_trait_impl("\n".join(files[path]["lines"]), int(line)):
                continue
            u = [x for x in uses(files, name) if f"{x[0]}:{x[1]}" != loc]
            callers = [x for x in u if not x[2]]
            in_tests = [x for x in u if x[2]]
            # Reached through other code: at least one non-test caller, few test mentions.
            if callers and len(in_tests) <= 2:
                cands.append((hashlib.sha1(loc.encode()).hexdigest(), name, loc, len(callers), len(in_tests), len(where)))
    cands.sort()
    print(f"{len(cands)} candidates", flush=True)
    out_path = Path(args.out)
    done = json.loads(out_path.read_text()) if out_path.exists() else []
    tried = {d["where"] for d in done}
    probes = 0
    for _, name, loc, nc, nt, ndef in cands:
        if probes >= args.max_probes:
            break
        if loc in tried:
            continue
        probes += 1
        k = tk.probe(REPO, TREE, name, loc)
        rec = {"name": name, "where": loc, "callers": nc, "test_mentions": nt, "same_name_defs": ndef}
        if k and "tests" in k:
            rec.update(tests=k["tests"], test_names=k["test_names"],
                       direct=sum(body_names(files, t, name) for t in k["tests"]))
        elif k:
            rec["unlocated"] = k.get("unlocated")
        done.append(rec)
        out_path.write_text(json.dumps(done, indent=1) + "\n")
        print(name, loc, "->", len(rec.get("tests", [])), "tests,", rec.get("direct", "-"), "direct", flush=True)


if __name__ == "__main__":
    main()
