#!/usr/bin/env python3
"""Answer keys for the `trace` questions: "when test T runs, which functions are on the
call path to B?", from the stack a real test run records.

B gets a backtrace print at the start of its body in a scratch copy (the tests_keys.py
marker trick), T runs alone, and the key is every function of the project between T
and B on the first recorded stack. No benchmarked tool writes any part of it.

B comes from the functions of tasks/tests_keys.json and then the corpus candidates in
hash order; T is the first of B's tests whose own frame is on the stack (a worker
thread's stack does not reach back to the test). A chain shorter than --min is skipped.

  trace_keys.py --repo tokio --n 6      adds `<repo>-session-trace` to tasks/sessions.json
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess

import compiler_keys as ck
import session_bench as sb
import tests_keys as tk

MARK = "@@TRACE@@"
FRAME = re.compile(r"^\s*\d+: (.+)$")
# `./x` is relative to the package being tested; other project files are absolute.
AT = re.compile(r"^\s*at (.+?):(\d+):\d+$")


def fn_name(symbol: str) -> str:
    """`<tokio::a::Foo<T>>::bar::{closure#0}` -> `bar`."""
    symbol = re.sub(r"::h[0-9a-f]{16}$", "", symbol).replace("->", "")
    while True:  # drop generics and `<T as Trait>` wrappers, innermost first
        new = re.sub(r"<([^<>]*)>", lambda m: m.group(1).split(" as ")[0] if " as " in m.group(1) else "", symbol)
        if new == symbol:
            break
        symbol = new
    parts = [p for p in symbol.split("::") if p and not p.startswith("{")]
    return parts[-1] if parts else ""


def frames(output: str, scope: str, tree: str = "") -> list[tuple[str, str, int]]:
    """(function, path, line) of the first recorded stack's frames under `scope`,
    innermost first."""
    out, symbol, seen = [], None, False
    package = scope.rsplit("/", 1)[0] + "/" if "/" in scope else ""
    for line in output.splitlines():
        if MARK in line:
            if seen:
                break
            seen = True
            continue
        if not seen:
            continue
        m = AT.match(line)
        if m and symbol:
            path = m.group(1)
            path = package + path[2:] if path.startswith("./") else path.removeprefix(f"{tree}/")
            if path.startswith(scope + "/"):
                out.append((fn_name(symbol), path, int(m.group(2))))
            symbol = None
            continue
        m = FRAME.match(line)
        if m:
            symbol = m.group(1)
    return out


def chain(stack: list[tuple[str, str, int]], target: str, test: str) -> list[str] | None:
    """The distinct function names strictly between `test` and `target`, from the test
    inwards; None when the test's frame is not on the stack."""
    names = [f[0] for f in stack]
    if test not in names or target not in names:
        return None
    lo, hi = names.index(target), len(names) - 1 - names[::-1].index(test)
    return list(dict.fromkeys(n for n in reversed(names[lo + 1:hi]) if n and n not in (target, test)))


def trace(repo: str, tree, name: str, where: str, test_names: list[str]) -> tuple[str, list[str]] | None:
    path, line = where.rsplit(":", 1)
    f = tree / path
    src = f.read_text()
    parts = ck.fn_parts(src, int(line), name)
    if not parts or re.search(r"\bconst\s+(?:unsafe\s+)?fn\b", src.split("\n")[int(line) - 1]):
        return None
    b = parts["b_open"] + 1
    f.write_text(src[:b] + f' ::std::eprintln!("{MARK}\\n{{}}\\n{MARK}", '
                 '::std::backtrace::Backtrace::force_capture());' + src[b:])
    try:
        for t in test_names[:3]:
            p = subprocess.run(["cargo", "test", *tk.TEST_ARGS[repo], t, "--", "--exact", "--nocapture"],
                               cwd=tree, env=ck.cargo_env(repo), stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, timeout=1200)
            got = chain(frames(p.stdout, sb.SCOPES[repo], str(tree)), name, t.split("::")[-1])
            if got is not None:
                return t, got
    finally:
        f.write_text(src)
    return None


def prompt(name: str, where: str, test: str, test_name: str, scope: str) -> str:
    return (f"When the unit test `{test_name}` (at `{test}`) runs, it reaches the function "
            f"`{name}` defined at `{where}`. Which functions defined under `{scope}/` are on the "
            f"call path between the test and `{name}`, the first time it is reached? List them "
            f"from the test inwards, leaving out the test and `{name}`. Do not run the tests, "
            'edit files or build the project. End your answer with a JSON code block '
            '{"answer": ["name", ...]} with bare function names.')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="tokio")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--min", type=int, default=2, help="fewest functions between T and B")
    ap.add_argument("--max", type=int, default=15)
    args = ap.parse_args()
    repo, scope = args.repo, sb.SCOPES[args.repo]
    tree = ck.scratch_copy(repo, sb.runner.CORPUS_REPOS[repo])
    keyed = json.loads((sb.HERE / "tasks" / "tests_keys.json").read_text())["sessions"]
    known = [st["key"] for s in keyed if s["repo"] == repo for st in s["steps"]]
    todo = [(k["name"], k["where"], k) for k in known]
    seen = {k["name"] for k in known}
    todo += [(c[0], c[3], None) for c in sb.candidates(repo) if c[0] not in seen]
    steps = []
    for name, where, key in todo:
        if len(steps) >= args.n:
            break
        path, line = where.rsplit(":", 1)
        src = (tree / path).read_text()
        if f"fn {name}" not in src.split("\n")[int(line) - 1] or (key is None and ck.in_trait_impl(src, int(line))):
            continue
        key = key or tk.probe(repo, tree, name, where)
        if not key or not key.get("tests"):
            continue
        got = trace(repo, tree, name, where, key["test_names"])
        if not got or not args.min <= len(got[1]) <= args.max:
            print(name, "-> skip", got, flush=True)
            continue
        test_name, names = got
        short = test_name.split("::")[-1]
        cands = tk.test_fns(tree, f"{scope}").get(short, [])
        loc = tk.locate(test_name, cands, scope)
        if not loc:
            continue
        print(name, "<-", test_name, names, flush=True)
        steps.append({"kind": "trace", "prompt": prompt(name, where, f"{loc[0]}:{loc[1]}", short, scope),
                      "expected": names, "key": {"name": name, "where": where, "test": test_name}})
    data = json.loads(sb.SESSIONS_JSON.read_text())
    sid = f"{repo}-session-trace"
    data["sessions"] = [s for s in data["sessions"] if s["id"] != sid] + [
        {"id": sid, "repo": repo, "kind": "trace", "steps": steps}]
    sb.SESSIONS_JSON.write_text(json.dumps(data, indent=1) + "\n")
    print(f"{repo}: {len(steps)} trace questions -> {sb.SESSIONS_JSON}")


if __name__ == "__main__":
    main()
