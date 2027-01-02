#!/usr/bin/env python3
"""Long-session benchmark: many questions (and edits) in ONE agent session.

The REF-222 tasks are one search each (2-3 turns), so they measure the fixed cost of
bringing Reflex into a session. A coding session asks dozens of questions; this
harness measures that. Each session is a list of user messages sent one after
another into one `claude --print --input-format stream-json` process (one context,
one MCP server), and every answer is graded against ripgrep on the tree as it is
at the end of the trial.

  session_bench.py generate                 write tasks/sessions.json from the pinned corpora
  session_bench.py run --arms A B Beager --n 4 --model claude-sonnet-5 [--jobs 24]
  session_bench.py generate-compiled        add the explain and impact sessions (runs cargo check)
  session_bench.py generate-impact-wide     add the impact-wide sessions (impact_keys.py)
  session_bench.py score [--results DIR]    per-arm totals and ratios vs arm A

Session kinds (one of each per corpus):
  investigate  12 questions: find every occurrence (8), where is it defined (2),
               how many files mention it (2)
  edit         two renames across the corpus's source tree, each followed by
               lookups of the new name, the old name and unrelated identifiers;
               graded on the edited tree (auto-update must show the edits)
  aware        12 questions grep answers badly: every use of a name in code, with
               the lines where it is only in a comment or a string left out (10),
               and how many such lines there are (2). Names are picked where at
               least 30 % of grep's lines are comments or strings. Answer key:
               rust_code.py (a Rust lexer written apart from Reflex)
  aware-large  `aware` on names with 100-400 grep lines, where grep over-fetches:
               6 lists, 6 counts
  explain      8 questions "what does fn X do, what does it call, what calls it?",
               graded on the two name lists (mean F1). Callers key: the compiler
               (compiler_keys.py: add a parameter to X, the fn around each error);
               callees key: the calls in X's body text. `generate-compiled` builds it
  impact       8 questions "I will add a required parameter to fn X: which lines must
               change?", graded by F1 on path:line. Key: the compiler's error lines
               (compiler_keys.py). Nothing is edited or built in the trial.
               Biased: only pub names defined once, with 5-30 grep hits
  impact-wide  `impact` on any fn (hash order, 3-25 use sites; 71 % of tokio's fn
               names are shared). Key: impact_keys.py (a #[deprecated] probe).
               Lines no build compiles are don't-care: dropped from both sides
  regex        12 questions that give a regular expression: every matching line
               (8, 3-80 lines each) and how many lines match (4, 10-400). Half
               the pool has no brackets, so a search without regex:true runs as
               literal text. Answer key: ripgrep (the same Rust regex engine)

Every trial runs in its own copy of the corpus (a fresh git repository, so
.gitignore applies); Reflex arms index it before the trial, outside the token
count. Arms and the claude command line come from runner.py (A = Grep/Glob,
B = Reflex deferred, Beager = Reflex with alwaysLoad).
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import runner
import rust_code

HERE = Path(__file__).resolve().parent
SESSIONS_JSON = HERE / "tasks" / "sessions.json"
WORK = Path(os.environ.get("SESSION_BENCH_WORK", "/scratch/cache/session-bench"))
SCOPES = {"reflex": "src", "ripgrep": "crates", "tokio": "tokio/src", "fzf": "src", "gin": ".",
          "hono": "src", "click": ".", "rich": ".", "jsoup": "src", "kotlinpoet": "kotlinpoet/src",
          "yamldotnet": ".", "commonmark": ".", "liquid": ".",
          # C (step 6f): the tests questions name tests/ (src/ holds the C++ apps' tests).
          "nghttp2": "tests",
          # C++ (step 6g): gtest files sit next to the code (db/db_test.cc).
          "leveldb": ".",
          # Zig (step 6h): `test` blocks sit in src/ and tests/.
          "zigimg": "."}
# A TypeScript test: an `it(…)` / `test(…)` call (`it.each(t)("x", fn)`, `test.skip(…)`).
TS_TEST_START = re.compile(r"^\s*(it|test|specify)\b[\w.]*\s*[(`]")
# Where `run` writes transcripts; set SESSION_BENCH_RESULTS to run two waves at once.
RESULTS = Path(os.environ.get("SESSION_BENCH_RESULTS", runner.RESULTS_DIR / "sessions"))

FORMAT_LIST = (
    'End your answer with a JSON code block {"answer": ["path:line", ...]} listing every '
    "match as a path relative to the repository root and a 1-based line number "
    '(an empty list if there is none).'
)
FORMAT_ONE = 'End your answer with a JSON code block {"answer": ["path:line"]}.'
FORMAT_NUMBER = 'End your answer with a JSON code block {"answer": <number>}.'
FORMAT_DONE = 'End your answer with a JSON code block {"answer": "done"}.'
FORMAT_EXPLAIN = (
    'End your answer with a JSON code block {"answer": {"calls": ["name", ...], '
    '"callers": ["name", ...]}} with bare function and method names.'
)


def rg(repo_dir: Path, *args: str) -> list[str]:
    out = subprocess.run(
        ["rg", "--no-heading", "-n", *args], cwd=repo_dir, capture_output=True, text=True
    ).stdout
    return sorted(l.split(":", 2)[0] + ":" + l.split(":", 2)[1] for l in out.splitlines())


# ---------------------------------------------------------------------------
# generate
# ---------------------------------------------------------------------------


def candidates(repo: str) -> list[tuple[str, int, int, str]]:
    """Public items defined once, with 5-30 whole-word occurrences in >= 2 files,
    in a stable (hash) order: (name, matches, files, definition path:line)."""
    repo_dir = runner.CORPUS_REPOS[repo]
    scope = SCOPES[repo]
    pat = r"^\s*pub(\(crate\))? (struct|enum|trait|fn|type) ([A-Za-z_][A-Za-z0-9_]{5,})"
    defs = rg(repo_dir, pat, scope)
    raw = subprocess.run(
        ["rg", "--no-heading", "-n", "-o", pat, scope], cwd=repo_dir, capture_output=True, text=True
    ).stdout.splitlines()
    names: dict[str, list[str]] = collections.defaultdict(list)
    for line in raw:
        m = re.search(r"pub(?:\(crate\))? (?:struct|enum|trait|fn|type) ([A-Za-z_][A-Za-z0-9_]+)", line)
        if m:
            f, ln = line.split(":", 2)[:2]
            names[m.group(1)].append(f"{f}:{ln}")
    del defs
    out = []
    for name, where in names.items():
        if len(where) != 1:
            continue
        hits = rg(repo_dir, "-w", name, scope)
        files = {h.split(":")[0] for h in hits}
        if 5 <= len(hits) <= 30 and len(files) >= 2:
            out.append((hashlib.sha1(name.encode()).hexdigest(), name, len(hits), len(files), where[0]))
    out.sort()
    return [o[1:] for o in out]


def generate() -> None:
    sessions = []
    for repo, scope in SCOPES.items():
        c = candidates(repo)
        # Investigation: 8 find-all, 2 locate, 2 count-files.
        steps = []
        for name, *_ in c[:8]:
            steps.append({
                "kind": "list",
                "prompt": f"List every place the identifier `{name}` occurs under `{scope}/` "
                          f"(whole identifier). {FORMAT_LIST}",
                "oracle": ["-w", name, scope],
            })
        for name, _, _, where in c[8:10]:
            steps.append({
                "kind": "locate",
                "prompt": f"Where is `{name}` defined? Give the file and line of its definition. {FORMAT_ONE}",
                "expected": [where],
            })
        for name, _, files, _ in c[10:12]:
            steps.append({
                "kind": "count_files",
                "prompt": f"How many files under `{scope}/` mention `{name}` as a whole identifier? {FORMAT_NUMBER}",
                "oracle": ["-w", "-l", name, scope],
            })
        sessions.append({"id": f"{repo}-session-investigate", "repo": repo, "kind": "investigate", "steps": steps})

        # Edit: two renames with lookups before and after.
        long_names = [x for x in c[12:] if len(x[0]) >= 8]
        (n1, *_), (n2, *_) = long_names[0], long_names[1]
        others = [x[0] for x in c[12:] if x[0] not in (n1, n2)][:3]
        r1, r2 = f"{n1}_renamed", f"{n2}_renamed"

        def rename(old, new):
            return {
                "kind": "rename",
                "prompt": f"Rename the identifier `{old}` to `{new}` everywhere under `{scope}/`: the "
                          f"definition, every use, and every mention in comments, docs and strings. "
                          f"Do not build the project or run tests. {FORMAT_DONE}",
                "old": old, "new": new,
            }

        def lookup(name, before_rename=False):
            step = {
                "kind": "list",
                "prompt": f"List every place the identifier `{name}` occurs under `{scope}/` "
                          f"(whole identifier). {FORMAT_LIST}",
                "oracle": ["-w", name, scope],
            }
            if before_rename:
                # Asked before this name is renamed: graded against the start tree.
                step["expected"] = rg(runner.CORPUS_REPOS[repo], "-w", name, scope)
            return step

        steps = [
            lookup(n1, before_rename=True),
            rename(n1, r1),
            lookup(r1),
            lookup(others[0]),
            lookup(n1),
            lookup(n2, before_rename=True),
            rename(n2, r2),
            lookup(r2),
            lookup(others[1]),
            {
                "kind": "files",
                "prompt": f"List every file under `{scope}/` that now contains `{r1}` or `{r2}`. "
                          'End your answer with a JSON code block {"answer": ["path", ...]}.',
                "oracle": ["-w", "-l", "-e", r1, "-e", r2, scope],
            },
            lookup(others[2]),
            lookup(r1),
        ]
        sessions.append({"id": f"{repo}-session-edit", "repo": repo, "kind": "edit", "steps": steps})

    sessions += [long_session(repo, scope, candidates(repo)) for repo, scope in SCOPES.items()]
    sessions += [aware_session(repo, scope, candidates(repo)) for repo, scope in SCOPES.items()]
    sessions += [aware_large_session(repo, scope) for repo, scope in SCOPES.items()]
    sessions += [regex_session(repo, scope) for repo, scope in SCOPES.items()]
    SESSIONS_JSON.write_text(json.dumps(
        {"generated_by": "session_bench.py generate (pinned corpora); do not edit by hand",
         "sessions": sessions}, indent=1) + "\n")
    print(f"wrote {SESSIONS_JSON}: {len(sessions)} sessions")


def long_session(repo: str, scope: str, c: list) -> dict:
    """50 questions in one session: 34 lookups, 4 definitions, 3 file counts, and two
    renames, each with a lookup before and after it and of the old name."""
    names = [x[0] for x in c]
    used: set[str] = set()

    def take(pred=lambda n: True):
        for n in names:
            if n not in used and pred(n):
                used.add(n)
                return n
        raise SystemExit(f"{repo}: not enough identifiers for a long session")

    def lookup(name, before=False):
        step = {"kind": "list",
                "prompt": f"List every place the identifier `{name}` occurs under `{scope}/` "
                          f"(whole identifier). {FORMAT_LIST}",
                "oracle": ["-w", name, scope]}
        if before:
            step["expected"] = rg(runner.CORPUS_REPOS[repo], "-w", name, scope)
        return step

    where = {x[0]: x[3] for x in c}
    n1, n2 = take(lambda n: len(n) >= 8), take(lambda n: len(n) >= 8)
    r1, r2 = f"{n1}_renamed", f"{n2}_renamed"

    def rename_block(old, new):
        return [
            lookup(old, before=True),
            {"kind": "rename",
             "prompt": f"Rename the identifier `{old}` to `{new}` everywhere under `{scope}/`: the "
                       f"definition, every use, and every mention in comments, docs and strings. "
                       f"Do not build the project or run tests. {FORMAT_DONE}",
             "old": old, "new": new},
            lookup(new),
            lookup(old),
        ]

    plain = [lookup(take()) for _ in range(34)]
    locates = []
    for _ in range(4):
        n = take()
        locates.append({"kind": "locate",
                        "prompt": f"Where is `{n}` defined? Give the file and line of its definition. {FORMAT_ONE}",
                        "expected": [where[n]]})
    counts = []
    for _ in range(3):
        n = take()
        counts.append({"kind": "count_files",
                       "prompt": f"How many files under `{scope}/` mention `{n}` as a whole identifier? {FORMAT_NUMBER}",
                       "oracle": ["-w", "-l", n, scope]})
    files = {"kind": "files",
             "prompt": f"List every file under `{scope}/` that now contains `{r1}` or `{r2}`. "
                       'End your answer with a JSON code block {"answer": ["path", ...]}.',
             "oracle": ["-w", "-l", "-e", r1, "-e", r2, scope]}
    # Interleave: questions, a rename, more questions, a rename, more, then a check.
    steps = (plain[:10] + locates[:2] + rename_block(n1, r1) + plain[10:20] + counts[:2]
             + rename_block(n2, r2) + plain[20:30] + locates[2:] + counts[2:] + plain[30:] + [files])
    assert len(steps) == 50, len(steps)
    return {"id": f"{repo}-session-long", "repo": repo, "kind": "long", "steps": steps}


def code_refs(tree: Path, name: str, scope: str) -> list[str]:
    """`path:line` of every line of a `.rs` file under `scope` that uses `name` in code."""
    files = sorted({h.split(":")[0] for h in rg(tree, "-w", "-g", "*.rs", name, scope)})
    return sorted(f"{f}:{n}" for f in files
                  for n in rust_code.code_lines((tree / f).read_text(errors="replace"), name))


def aware_session(repo: str, scope: str, c: list) -> dict:
    """12 questions on names grep over-reports: uses in code only (10), and a count (2)."""
    repo_dir = runner.CORPUS_REPOS[repo]
    picked = []
    for name, *_ in c:
        lines = rg(repo_dir, "-w", "-g", "*.rs", name, scope)
        code = code_refs(repo_dir, name, scope)
        noise = len(lines) - len(code)
        if noise >= 2 and noise >= 0.3 * len(lines) and len(code) >= 3:
            picked.append(name)
        if len(picked) == 12:
            break
    else:
        raise SystemExit(f"{repo}: not enough names for an aware session")
    return {"id": f"{repo}-session-aware", "repo": repo, "kind": "aware",
            "steps": aware_steps(scope, picked[:10], picked[10:])}


def aware_steps(scope: str, lists: list[str], counts: list[str]) -> list[dict]:
    steps = [{
        "kind": "refs",
        "prompt": f"List every line of the `.rs` files under `{scope}/` where the identifier `{n}` is "
                  f"used in code, its definition included. Leave out lines where it appears only in "
                  f"comments (doc comments too) or inside string literals. {FORMAT_LIST}",
        "name": n,
    } for n in lists]
    steps += [{
        "kind": "refs_count",
        "prompt": f"How many lines of the `.rs` files under `{scope}/` use the identifier `{n}` in code, "
                  f"not only in comments or string literals? {FORMAT_NUMBER}",
        "name": n,
    } for n in counts]
    return steps


RUST_KEYWORDS = set("""as async await break const continue crate dyn else enum extern false fn for
    if impl in let loop match mod move mut pub ref return self Self static struct super trait true
    type unsafe use where while""".split())


def large_names(repo: str, scope: str) -> list[str]:
    """Identifiers (6+ chars, not keywords) on 100-400 lines of the `.rs` files under
    `scope`, in a stable (hash) order. A first filter only: `aware_large_session`
    re-counts each pick with ripgrep."""
    root = runner.CORPUS_REPOS[repo]
    lines: collections.Counter = collections.Counter()
    files = subprocess.run(["rg", "--files", "-g", "*.rs", scope], cwd=root,
                           capture_output=True, text=True).stdout.split()
    for f in files:
        for line in (root / f).read_text(errors="replace").splitlines():
            lines.update(set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]{5,}\b", line)))
    names = [n for n, k in lines.items() if 100 <= k <= 400 and n not in RUST_KEYWORDS]
    return sorted(names, key=lambda n: hashlib.sha1(n.encode()).hexdigest())


def aware_large_session(repo: str, scope: str) -> dict:
    """`aware` on names grep returns 100-400 lines for: the agent must read every line
    to drop comments and strings. 6 list questions, 6 counts."""
    repo_dir = runner.CORPUS_REPOS[repo]
    picked = []
    for name in large_names(repo, scope):
        lines = rg(repo_dir, "-w", "-g", "*.rs", name, scope)
        if not 100 <= len(lines) <= 400:
            continue
        code = code_refs(repo_dir, name, scope)
        if len(lines) - len(code) >= 0.3 * len(lines) and len(code) >= 3:
            picked.append(name)
        if len(picked) == 12:
            break
    else:
        raise SystemExit(f"{repo}: not enough names for an aware-large session")
    return {"id": f"{repo}-session-aware-large", "repo": repo, "kind": "aware",
            "steps": aware_steps(scope, picked[:6], picked[6:])}


# Regexes for `regex_session`, in pick order. Generic Rust shapes; the ones with no
# bracket (`impl\s+\w+\s+for\s+\w+`, `\bas\s+usize\b`, ...) run as literal text
# without regex:true, where a bracket pattern is rewritten to an escaped regex.
REGEX_POOL = [
    r"impl\s+\w+\s+for\s+\w+",
    r"fn\s+(get|set)_\w+",
    r"\bmatch\s+self\b",
    r"#\[cfg\(test\)\]",
    r"fn\s+is_\w+\(",
    r"\bas\s+usize\b",
    r"Box<dyn\s+\w+",
    r"fn\s+new\(",
    r"\bconst\s+[A-Z_]+:",
    r"&mut\s+self\)",
    r"\bwhere\s*$",
    r"\bpanic!\(",
    r"Result<\(\),",
    r"loop\s*\{",
    r"pub\s+enum\s+\w+",
    r"fn\s+\w+<",
    r"#\[derive\([^)]*Debug",
    r"->\s*io::Result<",
    r"#\[inline\]",
    r"^\s*use\s+std::",
    r"impl<\w+",
    r"pub\(crate\)\s+fn",
    # Rarer shapes, for tokio's larger tree.
    r"impl\s+Drop\s+for",
    r"\bPhantomData<",
    r"#\[doc\(hidden\)\]",
    r"impl\s+fmt::Display\s+for",
    r"\bu(8|16|32|64)::MAX\b",
    r"#\[must_use\]",
    r"todo!\(|unimplemented!\(",
    r"Arc<Mutex<",
]


def regex_session(repo: str, scope: str) -> dict:
    """12 questions that hand the agent a regular expression: 8 lists (3-80 lines),
    4 counts (10-400 lines). Tests whether Reflex agents pass regex:true."""
    repo_dir = runner.CORPUS_REPOS[repo]
    lists, counts = [], []
    for rx in REGEX_POOL:
        n = len(rg(repo_dir, "-g", "*.rs", "-e", rx, scope))
        if len(lists) < 8 and 3 <= n <= 80:
            lists.append(rx)
        elif len(counts) < 4 and 10 <= n <= 400:
            counts.append(rx)
    if len(lists) < 8 or len(counts) < 4:
        raise SystemExit(f"{repo}: not enough regexes for a regex session")
    steps = [{
        "kind": "list",
        "prompt": f"List every line of the `.rs` files under `{scope}/` that matches the regular "
                  f"expression `{rx}` (Rust regex syntax). {FORMAT_LIST}",
        "oracle": ["-g", "*.rs", "-e", rx, scope],
    } for rx in lists]
    steps += [{
        "kind": "count_lines",
        "prompt": f"How many lines of the `.rs` files under `{scope}/` match the regular expression "
                  f"`{rx}` (Rust regex syntax)? {FORMAT_NUMBER}",
        "oracle": ["-g", "*.rs", "-e", rx, scope],
    } for rx in counts]
    return {"id": f"{repo}-session-regex", "repo": repo, "kind": "regex", "steps": steps}


def compiled_sessions(repo: str, scope: str, per_kind: int = 8) -> list[dict]:
    """The `explain` and `impact` sessions of one corpus, keyed by the compiler."""
    import compiler_keys as ck
    tree = ck.scratch_copy(repo, runner.CORPUS_REPOS[repo])
    if ck.cargo_errors(repo, tree):
        raise SystemExit(f"{repo}: the unchanged corpus does not build; no compiler keys")
    compiled = ck.compiled_files(repo, tree)
    print(f"  {repo}: {len(compiled)} source files compiled", flush=True)
    explain, impact = [], []
    for name, _, _, where in candidates(repo):
        if len(explain) >= per_kind and len(impact) >= per_kind:
            break
        path, line = where.rsplit(":", 1)
        if f"fn {name}" not in (tree / path).read_text().split("\n")[int(line) - 1]:
            continue
        k = ck.probe(repo, tree, scope, name, where, compiled)
        if not k or not k["sites"]:
            continue
        print(f"  {repo} {name}: {len(k['sites'])} sites, callers {k['callers']}, "
              f"{len(k['calls'])} calls, codes {k['codes']}", flush=True)
        if len(impact) < per_kind and 3 <= len(k["sites"]) <= 25:
            impact.append({
                "kind": "impact",
                "prompt": impact_prompt(name, where, scope),
                "expected": k["sites"], "key": k,
            })
        elif len(explain) < per_kind and 2 <= len(k["calls"]) <= 12 and 1 <= len(k["callers"]) <= 8:
            explain.append({
                "kind": "explain",
                "prompt": f"Explain the function `{name}` defined at `{where}`: what it does (two sentences), "
                          f"every function and method its body calls directly, by name, standard-library ones "
                          f"too (such as `map`, `collect` or `new`; leave out macros and constructors such "
                          f"as `Some`), and which functions under "
                          f"`{scope}/` call it directly (tests included). Do not edit files or build the "
                          f"project. {FORMAT_EXPLAIN}",
                "calls": k["calls"], "callers": k["callers"], "key": k,
            })
    if len(explain) < per_kind or len(impact) < per_kind:
        raise SystemExit(f"{repo}: only {len(explain)} explain and {len(impact)} impact questions")
    return [{"id": f"{repo}-session-explain", "repo": repo, "kind": "explain", "steps": explain},
            {"id": f"{repo}-session-impact", "repo": repo, "kind": "impact", "steps": impact}]


def impact_prompt(name: str, where: str, scope: str) -> str:
    return (f"I plan to add a new required parameter to the function `{name}` defined at "
            f"`{where}`. Without editing any file or building the project, list every line "
            f"under `{scope}/` that will then fail to compile and must change: each call of "
            f"this function, and each place it is used as a value. Leave out its definition. "
            f"{FORMAT_LIST}")


def generate_impact_wide(repos: list[str], n: int, skip: int, keys: list[str]) -> None:
    """Add (or replace) `<repo>-session-impact-wide`: `n` questions after `skip`, from
    a saved impact_keys.py file (`--keys`) or built now (runs cargo check)."""
    import compiler_keys as ck
    import impact_keys as ik
    saved = {}
    for path in keys:
        qs = json.loads(Path(path).read_text())
        saved.setdefault(qs[0]["repo"], []).extend(qs)
    data = json.loads(SESSIONS_JSON.read_text())
    new = []
    for repo in repos:
        scope = SCOPES[repo]
        if repo in saved:
            qs = saved[repo][skip : skip + n]
        else:
            tree = ck.scratch_copy(repo, runner.CORPUS_REPOS[repo])
            if ck.cargo_errors(repo, tree):  # also writes the dep-info `candidates` reads
                raise SystemExit(f"{repo}: the corpus does not build; no compiler keys")
            qs = ik.questions(repo, tree, scope, n, skip)
        steps = [{"kind": "impact-wide", "prompt": impact_prompt(q["name"], q["where"], scope),
                  "expected": q["sites"], "dontcare": q["dontcare"], "key": q} for q in qs]
        new.append({"id": f"{repo}-session-impact-wide", "repo": repo, "kind": "impact-wide",
                    "steps": steps})
    ids = {x["id"] for x in new}
    data["sessions"] = [x for x in data["sessions"] if x["id"] not in ids] + new
    SESSIONS_JSON.write_text(json.dumps(data, indent=1) + "\n")
    print(f"wrote {SESSIONS_JSON}: {', '.join(f'{x['id']} ({len(x['steps'])})' for x in new)}")


def tests_prompt(key: dict, scope: str) -> str:
    where = "the repository" if scope == "." else f"`{scope}/`"
    kinds = {
        "rust": "(`#[test]`, `#[tokio::test]` and the like) by the line of its `fn`",
        "go": "(`func TestX(t *testing.T)`; a subtest counts as its `TestX`) by the line of its `func`",
        "ts": "(an `it(…)` or `test(…)` call; an `it.each(…)` counts once) by the line of that call",
        "python": ("(a `def test_…` function, or a `test_…` method of a `Test…` class; a "
                   "parametrized test counts once) by the line of its `def`"),
        "java": ("(a `@Test` method, or `@ParameterizedTest` and the like; one in a `@Nested` "
                 "class too) by the line of its name"),
        "kotlin": ("(a `@Test` function, or `@ParameterizedTest` and the like; one in a nested "
                   "class too) by the line of its `fun`"),
        "csharp": ("(a `[Fact]` or `[Theory]` method; a theory counts once) by the line of its "
                   "name"),
        "php": ("(a PHPUnit `test…` method or one marked `#[Test]`; a test with a data provider "
                "counts once; a test a base class defines counts once, at its line there) by the "
                "line of its name"),
        "ruby": ("(a minitest `def test_…` method; a test a base class or module defines counts "
                 "once, at its line there) by the line of its `def`"),
        "c": "(a `void test_…(void)` function that a munit suite lists) by the line of its name",
        "cpp": ("(a googletest `TEST`, `TEST_F` or `TEST_P` macro; a parameterized test counts "
                "once) by the line of that macro"),
        "zig": "(a `test \"…\" { … }` block, or an unnamed `test { … }`) by the line of its `test`",
    }[key.get("lang", "rust")]
    return (f"I plan to change the function `{key['name']}` defined at `{key['where']}`. Which "
            f"unit tests under {where} run it, directly or through other functions? List each "
            f"test function {kinds}. Do not run the tests, edit files or build the project. "
            f"{FORMAT_LIST}")


def generate_tests(keys: list[str] | None = None, per: int = 8, half: str = "all",
                   repos: list[str] | None = None, max_tests: int = 0, sessions: int = 1) -> None:
    """Add (or replace) the `tests` sessions ("find the tests for a change") from
    tasks/tests_keys.json (tests_keys.py: a test run, not any arm's tool), or from the
    multi-language keys (`--keys tasks/ml_tests_keys.json`, ml_keys.py): the first `per`
    probes of each repo with tests, of one `half` (score_ml_at.half). `repos` limits the
    repos; `max_tests` > 0 drops probes with more key tests (an agent cannot list 784
    tests: hono's `dispatch`); `sessions` > 1 adds `-2`, `-3` … with the next probes."""
    data = json.loads(SESSIONS_JSON.read_text())
    new = []
    if not keys:
        keyed = json.loads((HERE / "tasks" / "tests_keys.json").read_text())["sessions"]
        for s in keyed:
            scope = SCOPES[s["repo"]]
            steps = [{"kind": "tests", "prompt": tests_prompt(st["key"], scope),
                      "expected": st["key"]["tests"], "key": st["key"]} for st in s["steps"]]
            new.append({"id": s["id"], "repo": s["repo"], "kind": "tests", "steps": steps})
    for path in keys or []:
        from score_ml_at import half as half_of
        by_repo: dict[str, list[dict]] = collections.defaultdict(list)
        for k in json.loads(Path(path).read_text())["probes"]:
            if (k.get("tests") and k["repo"] in SCOPES and (half == "all" or half_of(k["where"]) == half)
                    and (not repos or k["repo"] in repos)
                    and (max_tests <= 0 or len(k["tests"]) <= max_tests)):
                by_repo[k["repo"]].append(k)
        for repo, ks in by_repo.items():
            for i in range(sessions):
                part = ks[i * per:(i + 1) * per]
                if not part:
                    break
                steps = [{"kind": "tests", "prompt": tests_prompt(k, SCOPES[repo]),
                          "expected": k["tests"], "key": k} for k in part]
                sid = f"{repo}-session-tests" + (f"-{i + 1}" if i else "")
                new.append({"id": sid, "repo": repo, "kind": "tests", "steps": steps})
    ids = {s["id"] for s in new}
    data["sessions"] = [s for s in data["sessions"] if s["id"] not in ids] + new
    SESSIONS_JSON.write_text(json.dumps(data, indent=1) + "\n")
    print(f"wrote {SESSIONS_JSON}: {len(new)} tests sessions")


def grade_tests(step: dict, ans, tree: Path, repo: str) -> float:
    """F1 of the tests answered against the test-run key. An answer line on a test's
    attributes counts as its `fn` line. Tests in files the key's test build never
    compiled (`cfg(loom)`, Windows) never run, so they count neither way."""
    import compiler_keys as ck
    want = set(step["expected"])
    go = step.get("key", {}).get("lang") == "go"
    if step.get("key", {}).get("lang") == "ts":
        return grade_ts_tests(want, ans, tree)
    if step.get("key", {}).get("lang") == "python":
        return grade_py_tests(want, ans, tree)
    if step.get("key", {}).get("lang") == "ruby":
        return grade_py_tests(want, ans, tree, RB_DEF)
    if step.get("key", {}).get("lang") == "c":
        return grade_py_tests(want, ans, tree, C_DEF)
    if step.get("key", {}).get("lang") == "cpp":
        return grade_cpp_tests(want, ans, tree)
    if step.get("key", {}).get("lang") == "zig":
        return grade_cpp_tests(want, ans, tree, ZIG_TEST, ())
    if step.get("key", {}).get("lang") == "java":
        return grade_java_tests(want, ans, tree)
    if step.get("key", {}).get("lang") == "kotlin":
        return grade_java_tests(want, ans, tree, KOTLIN_FUN, KOTLIN_CLASS)
    if step.get("key", {}).get("lang") == "csharp":
        return grade_java_tests(want, ans, tree, CS_METHOD, CS_CLASS, "[")
    if step.get("key", {}).get("lang") == "php":
        return grade_java_tests(want, ans, tree, PHP_METHOD, PHP_CLASS, "#[")
    if go:
        # Files the default Go build ignores (`//go:build tcell`) never run.
        from score_ml_at import go_ignored
        ignored = go_ignored(runner.CORPUS_REPOS[repo])
        compiled = {p for p in (a.rsplit(":", 1)[0] for a in (ans if isinstance(ans, list) else []))
                    if p not in ignored} | {w.rsplit(":", 1)[0] for w in want}
    else:
        compiled = ck.compiled_files(repo, ck.KEYS_WORK / repo)
        if not compiled:  # every answer would be dropped and score 0
            raise SystemExit(f"{repo}: no build under {ck.KEYS_WORK}; compiler_keys.cargo_errors first")
    test_def = re.compile(r"^func\s+Test\w*\s*\(" if go else r"\bfn\s+\w+")
    got = set()
    for a in ans if isinstance(ans, list) else []:
        loc = norm_loc(a)
        if ":" not in loc:
            continue
        path, line = loc.rsplit(":", 1)
        if path not in compiled:
            continue
        try:
            lines = (tree / path).read_text(errors="replace").split("\n")
        except OSError:
            got.add(loc)
            continue
        n = int(line)
        # The `fn` at or within 6 lines below an attribute line; in Go, a line inside
        # a test counts as its `func TestX` (a subtest is its top-level test).
        if go:
            top = next((k for k in range(min(n, len(lines)), 0, -1) if lines[k - 1].startswith("func ")), None)
            if top and test_def.search(lines[top - 1]):
                n = top
        for k in range(n, min(n + 7, len(lines) + 1)):
            if test_def.search(lines[k - 1]):
                n = k
                break
        got.add(f"{path}:{n}")
    if not want and not got:
        return 1.0
    tp = len(want & got)
    return 0.0 if tp == 0 else 2 * tp / (len(got) + len(want))


PY_DEF = re.compile(r"^(\s*)(?:async\s+)?def\s+(\w+)")
# Ruby: `def test_x`, `def self.x`; minitest has no decorators (an `@` line is an ivar).
RB_DEF = re.compile(r"^(\s*)def\s+(?:self\.)?([\w?!]+)")
# A C test: `void test_x(void) {` at column 0; its body is indented.
C_DEF = re.compile(r"^(\s*)(?:static\s+)?void\s+(test_\w+)\s*\(")


CPP_TEST = re.compile(r"^(TEST|TEST_F|TEST_P|TYPED_TEST|TYPED_TEST_P)\s*\(")
# A Zig test: `test "name" {` or `test {` (zig fmt puts a top-level one at column 0).
ZIG_TEST = re.compile(r"^\s*test\b\s*(\"|\{|\w)")


def grade_cpp_tests(want: set[str], ans, tree: Path, test_re: re.Pattern = CPP_TEST,
                    unbuilt: tuple | None = None) -> float:
    """F1 for a C++ tests question. A test is its gtest macro line (`TEST_F(DBTest, Get)
    {`, the line `TestInfo::line()` names). A line inside a test's body counts as that
    test. Files the key's build does not compile (`CPP_UNBUILT`: `issues/`,
    `fault_injection_test.cc` …) never run, so they count neither way. Zig (`test_re`
    ZIG_TEST, no unbuilt files) is read the same way: a test is its `test` line."""
    from score_ml_at import CPP_UNBUILT
    if unbuilt is None:
        unbuilt = CPP_UNBUILT
    files: dict[str, list[str]] = {}
    got = set()
    for a in ans if isinstance(ans, list) else []:
        loc = norm_loc(a)
        if ":" not in loc:
            continue
        path, line = loc.rsplit(":", 1)
        if unbuilt and path.startswith(unbuilt):
            continue
        if path not in files:
            try:
                files[path] = (tree / path).read_text(errors="replace").split("\n")
            except OSError:
                files[path] = []
        lines, n = files[path], int(line)
        if f"{path}:{n}" in want or not lines or not 0 < n <= len(lines):
            got.add(f"{path}:{n}")
            continue
        # Up to the macro; a `}` in column 0 above the line closes another body first.
        for k in range(n, 0, -1):
            t = lines[k - 1]
            if test_re.match(t):
                n = k
                break
            if k < n and t.startswith("}"):
                break
        got.add(f"{path}:{n}")
    if not want and not got:
        return 1.0
    tp = len(want & got)
    return 0.0 if tp == 0 else 2 * tp / (len(got) + len(want))


def grade_py_tests(want: set[str], ans, tree: Path, def_re: re.Pattern = PY_DEF) -> float:
    """F1 for a Python tests question. A test is its `def test_…` line (a method of a
    `Test…` class too). An answered decorator line counts as the `def` below it; a line
    inside a test (in a function nested in it too) counts as that test. Ruby (`def_re`
    RB_DEF) is read the same way: its code is indented by block."""
    files: dict[str, list[str]] = {}
    got = set()
    indent = lambda s: len(s) - len(s.lstrip())
    for a in ans if isinstance(ans, list) else []:
        loc = norm_loc(a)
        if ":" not in loc:
            continue
        path, line = loc.rsplit(":", 1)
        if path not in files:
            try:
                files[path] = (tree / path).read_text(errors="replace").split("\n")
            except OSError:
                files[path] = []
        lines, n = files[path], int(line)
        if f"{path}:{n}" in want or not lines or not 0 < n <= len(lines):
            got.add(f"{path}:{n}")
            continue
        if def_re is PY_DEF and lines[n - 1].lstrip().startswith("@"):
            n = next((k for k in range(n, min(n + 12, len(lines) + 1)) if PY_DEF.match(lines[k - 1])), n)
        # The outermost enclosing `def test…`: up through defs of smaller indent (a
        # function nested in a test is part of it, `def test_callback` too).
        found, lim = None, indent(lines[n - 1]) + 1
        # A Ruby `end` closes the block at its own indent: start the walk above it.
        top = n - 1 if def_re is RB_DEF and lines[n - 1].strip() == "end" else n
        for k in range(top, 0, -1):
            t = lines[k - 1]
            if not t.strip():
                continue
            ind = indent(t)
            if ind >= lim:
                continue
            m = def_re.match(t)
            if m and m.group(2).startswith("test"):
                found = k
            lim = ind
            if ind == 0:
                break
        got.add(f"{path}:{found or n}")
    if not want and not got:
        return 1.0
    tp = len(want & got)
    return 0.0 if tp == 0 else 2 * tp / (len(got) + len(want))


# A Java method header: annotations, modifiers, type parameters, a return type, the name.
JAVA_METHOD = re.compile(
    r"^\s*(?:@[\w.]+(?:\([^)]*\))?\s+)*(?:(?:public|protected|private|static|final|synchronized|"
    r"abstract|default)\s+)*(?:<[^>]+>\s+)?[\w<>\[\],.?]+(?:<[^>]*>)?(?:\[\])*\s+(\w+)\s*\(")
JAVA_NOT_TYPE = re.compile(r"^\s*(return|new|else|throw|case|yield)\b")
JAVA_CLASS = re.compile(r"^\s*(?:[\w@]+\s+)*(?:class|interface|enum|record)\s")
# Kotlin: a `fun` line (annotations, modifiers, type parameters, a receiver, a
# backticked name); a class, object or interface header.
KOTLIN_FUN = re.compile(
    r"^\s*(?:@[\w.]+(?:\([^)]*\))?\s+)*(?:(?:public|protected|private|internal|override|open|"
    r"suspend|inline|final|abstract)\s+)*fun\s+(?:<[^>]+>\s+)?(?:[\w.<>?]+\.)?(?:\w+|`[^`]+`)\s*\(")
KOTLIN_CLASS = re.compile(
    r"^\s*(?:[\w@]+\s+)*(?:class|interface|object)\s|^\s*companion\s+object\b")


# C#: a method header (attributes, modifiers, a return type, the name, type parameters);
# a class, struct, interface or record header. `await f(` is a statement, not a header.
CS_METHOD = re.compile(
    r"^\s*(?:\[[^\]]*\]\s*)*(?:(?:public|protected|private|internal|static|async|virtual|override|"
    r"sealed|unsafe|new|extern|partial)\s+)*[\w<>\[\],.?]+\s+(\w+)\s*(?:<[^>]*>)?\s*\(")
CS_NOT_TYPE = re.compile(r"^\s*(return|new|else|throw|case|yield|await|using|var|foreach|if|while|lock)\b")
CS_CLASS = re.compile(r"^\s*(?:\[[^\]]*\]\s*)*(?:[\w]+\s+)*(?:class|interface|struct|record)\s")
# PHP: a named `function` (attributes, modifiers); a class, interface, trait or enum
# header. A closure (`function (`, `fn (`) is not a header.
PHP_METHOD = re.compile(
    r"^\s*(?:#\[[^\]]*\]\s*)*(?:(?:public|protected|private|static|final|abstract)\s+)*function\s+&?(\w+)\s*\(")
PHP_CLASS = re.compile(r"^\s*(?:(?:final|abstract|readonly)\s+)*(?:class|interface|trait|enum)\s")


def grade_java_tests(want: set[str], ans, tree: Path, method: re.Pattern = JAVA_METHOD,
                     cls: re.Pattern = JAVA_CLASS, anno: str = "@") -> float:
    """F1 for a Java (or, with Kotlin's `method` and `cls`, Kotlin; with C#'s and `[`,
    C#; with PHP's and `#[`, PHP) tests question. A test is the line of its method's name. An answered annotation
    (attribute) line counts as the method below it; a line inside a method (in a lambda
    or a local class in it too) counts as the outermost method around it."""
    files: dict[str, list[str]] = {}
    got = set()
    indent = lambda s: len(s.expandtabs(4)) - len(s.expandtabs(4).lstrip())
    header = lambda t: bool(method.match(t)) and not JAVA_NOT_TYPE.match(t) and not (
        anno == "[" and CS_NOT_TYPE.match(t))
    for a in ans if isinstance(ans, list) else []:
        loc = norm_loc(a)
        if ":" not in loc:
            continue
        path, line = loc.rsplit(":", 1)
        if path not in files:
            try:
                files[path] = (tree / path).read_text(errors="replace").split("\n")
            except OSError:
                files[path] = []
        lines, n = files[path], int(line)
        if f"{path}:{n}" in want or not lines or not 0 < n <= len(lines):
            got.add(f"{path}:{n}")
            continue
        t = lines[n - 1]
        if t.lstrip().startswith(anno) and not header(t):
            n = next((k for k in range(n + 1, min(n + 8, len(lines) + 1)) if header(lines[k - 1])), n)
        elif not header(t):
            # The outermost method header above at a smaller indent, below the class.
            found, lim = None, indent(t)
            for k in range(n - 1, 0, -1):
                u = lines[k - 1]
                if not u.strip() or indent(u) >= lim:
                    continue
                lim = indent(u)
                if header(u):
                    found = k
                if cls.match(u):
                    break
            n = found or n
        got.add(f"{path}:{n}")
    if not want and not got:
        return 1.0
    tp = len(want & got)
    return 0.0 if tp == 0 else 2 * tp / (len(got) + len(want))


def grade_ts_tests(want: set[str], ans, tree: Path) -> float:
    """F1 for a TypeScript tests question. A test is its `it(…)` / `test(…)` call, at
    the line where its last call's arguments open (vitest's line: `it.each(t)` is on
    its `)("x", fn)` line). An answered line inside a test, or on the first line of its
    call, counts as that test."""
    files: dict[str, list[str]] = {}
    got = set()
    for a in ans if isinstance(ans, list) else []:
        loc = norm_loc(a)
        if ":" not in loc:
            continue
        path, line = loc.rsplit(":", 1)
        if path not in files:
            try:
                files[path] = (tree / path).read_text(errors="replace").split("\n")
            except OSError:
                files[path] = []
        lines, n = files[path], int(line)
        if f"{path}:{n}" in want or not lines:
            got.add(f"{path}:{n}")
            continue
        # The test call at or above the line (tests do not nest).
        k = next((k for k in range(min(n, len(lines)), max(0, n - 400), -1)
                  if TS_TEST_START.match(lines[k - 1])), None)
        if k is None:
            got.add(f"{path}:{n}")
            continue
        # Its key line: the first key line from the call's start, before the next test.
        hit = next((j for j in range(k, min(k + 16, len(lines) + 1))
                    if f"{path}:{j}" in want and not (j > k and TS_TEST_START.match(lines[j - 1]))), None)
        got.add(f"{path}:{hit or k}")
    if not want and not got:
        return 1.0
    tp = len(want & got)
    return 0.0 if tp == 0 else 2 * tp / (len(got) + len(want))


def generate_compiled(repos: list[str]) -> None:
    """Add (or replace) the explain and impact sessions in tasks/sessions.json."""
    data = json.loads(SESSIONS_JSON.read_text())
    new = [s for repo in repos for s in compiled_sessions(repo, SCOPES[repo])]
    ids = {s["id"] for s in new}
    data["sessions"] = [s for s in data["sessions"] if s["id"] not in ids] + new
    SESSIONS_JSON.write_text(json.dumps(data, indent=1) + "\n")
    print(f"wrote {SESSIONS_JSON}: {len(new)} compiled sessions")


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------


def load_sessions() -> list[dict]:
    return json.loads(SESSIONS_JSON.read_text())["sessions"]


def fresh_copy(repo: str, dest: Path) -> None:
    """A copy of the pinned corpus as a new git repository (no history)."""
    src = runner.CORPUS_REPOS[repo]
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(src, dest, symlinks=True, ignore=shutil.ignore_patterns(".git", ".reflex"))
    git = ["git", "-C", str(dest), "-c", "user.email=b@example.com", "-c", "user.name=bench"]
    subprocess.run(git + ["init", "-q"], check=True)
    subprocess.run(git + ["add", "-A"], check=True)
    subprocess.run(git + ["commit", "-qm", "corpus"], check=True)


def trial_dir(arm: str, sid: str, trial: int) -> Path:
    return WORK / f"{RESULTS.name}-{arm}-{sid}-{trial:02d}"


def run_one(arm: str, session: dict, trial: int, model: str, rfx: Path | None, tmp: Path,
            warm_tree: bool = False) -> str:
    out = RESULTS / arm / session["id"] / f"trial_{trial:02d}.ndjson"
    if out.exists() and sum(1 for l in out.open() if '"type":"result"' in l.replace(" ", "")) >= len(session["steps"]):
        return f"skip {out}"
    tree = trial_dir(arm, session["id"], trial)
    fresh_copy(session["repo"], tree)
    cfg = runner.ARMS[arm]
    rfx_bin = rfx if cfg["mcp_command"] == "TARGET_RELEASE_RFX" else None
    if rfx_bin or cfg.get("cli_rfx"):
        subprocess.run([str(rfx), "index", "--quiet"], cwd=tree, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    mcp_cfg = runner.make_mcp_config(
        rfx_bin, tmp, f"{arm}-{session['id']}-{trial}",
        mcp_env=cfg.get("mcp_env"), always_load=cfg.get("mcp_always_load", False),
    )
    cmd = session_cmd(arm, cfg, mcp_cfg, model)
    warm = None
    if warm_tree:
        # The system prompt holds the working directory, and every trial has its own
        # tree path: text after it (arm S: the skill listing and the hook, ~3K tokens)
        # missed the per-arm warm-up and was written again in every trial (checked
        # 2026-11-12: S read 11,208 / wrote 5,998 in a new directory, read 17,206 /
        # wrote 0 in the same one; A 16,848 / 2,915). One uncounted call in the trial's
        # own tree models a developer who used Claude Code in this repo recently.
        warm = warm_call(cmd, tree, cfg, rfx)
    out.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with out.open("w") as f:
        f.write(json.dumps({
            "type": "harness_metadata", "arm": arm, "task_id": session["id"], "trial": trial,
            "model": model, "tree": str(tree), "steps": len(session["steps"]),
            "warm_tree": warm,
        }) + "\n")
        f.flush()
        # One message at a time: a message queued while the agent is still working
        # is merged into the running turn, so the next one is sent only after the
        # previous answer's result event.
        proc = subprocess.Popen(cmd, cwd=tree, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, text=True, bufsize=1,
                                env=arm_env(cfg, rfx))
        for step in session["steps"]:
            proc.stdin.write(user_message(step["prompt"]))
            proc.stdin.flush()
            for line in proc.stdout:
                f.write(line)
                try:
                    if json.loads(line).get("type") == "result":
                        break
                except ValueError:
                    pass
            else:
                break  # the process ended early
            f.flush()
        proc.stdin.close()
        for line in proc.stdout:
            f.write(line)
        proc.wait(timeout=120)
    return f"{arm}/{session['id']}/{trial:02d} exit={proc.returncode} {time.monotonic() - start:.0f}s"


def warm_up(arm: str, model: str, rfx: Path, tmp: Path) -> str:
    """One short call with the arm's tools and model, so that the arm's first trials read
    the shared prompt prefix (tool schemas, system prompt) from the cache like the rest.
    Without it the arms started cold in different numbers of sessions, and a cold start
    (~20K tokens at the cache-write price) swamped the cost ratio (2026-10-28,
    .context/GREP_PARITY_RESEARCH.md)."""
    cfg = runner.ARMS[arm]
    rfx_bin = rfx if cfg["mcp_command"] == "TARGET_RELEASE_RFX" else None
    tree = tmp / f"warm-{arm}"
    tree.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=tree, check=True)
    mcp_cfg = runner.make_mcp_config(
        rfx_bin, tmp, f"warm-{arm}",
        mcp_env=cfg.get("mcp_env"), always_load=cfg.get("mcp_always_load", False),
    )
    return f"warm-up {arm} " + warm_call(session_cmd(arm, cfg, mcp_cfg, model), tree, cfg, rfx)


def warm_call(cmd: list[str], tree: Path, cfg: dict, rfx: Path) -> str:
    """One "Reply OK" call with a trial's command line, in `tree`; its usage line."""
    proc = subprocess.run(cmd, cwd=tree, text=True, env=arm_env(cfg, rfx),
                          input=user_message("Reply with the word OK and nothing else."),
                          capture_output=True, timeout=300)
    usage = {}
    for line in proc.stdout.splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if e.get("type") == "result":
            usage = e.get("usage") or {}
    return (f"exit={proc.returncode} cache write={usage.get('cache_creation_input_tokens')}"
            f" read={usage.get('cache_read_input_tokens')}")


def arm_env(cfg: dict, rfx: Path) -> dict:
    """The agent's environment. A CLI arm (S) gets the target rfx first on PATH, so
    its Bash calls run the build under test, not an installed release."""
    env = dict(os.environ)
    for d in cfg.get("path_prepend", []):
        env["PATH"] = f"{d}{os.pathsep}{env.get('PATH', '')}"
    if cfg.get("cli_rfx"):
        env["PATH"] = f"{rfx.parent}{os.pathsep}{env.get('PATH', '')}"
    return env


def session_cmd(arm: str, cfg: dict, mcp_cfg, model: str) -> list[str]:
    """The claude command line of a trial, which reads user messages as stream-json on
    stdin. The warm-up must use the same one: a `--print -- PROMPT` call (text input)
    sends a different prompt prefix, and its cache entry is never read by a trial
    (2026-10-29: a text warm-up left the next trial at 0 cache reads; a stream-json
    one at 19,602)."""
    cmd = runner.build_claude_cmd(arm, cfg, "PLACEHOLDER", mcp_cfg, model)
    assert cmd[-2:] == ["--", "PLACEHOLDER"], cmd[-3:]
    return cmd[:-2] + ["--input-format", "stream-json", "--verbose"]


def user_message(text: str) -> str:
    return json.dumps({"type": "user", "message": {"role": "user", "content": text}}) + "\n"


def run(args) -> None:
    rfx = Path(os.environ.get("CARGO_TARGET_DIR", runner.REPO_ROOT / "target")) / "release" / "rfx"
    sessions = [s for s in load_sessions() if not args.sessions or s["id"] in args.sessions]
    if args.plan:
        # e.g. tokio-session-long:2 ripgrep-session-long:2 reflex-session-long:1
        by_id = {s["id"]: s for s in load_sessions()}
        jobs = [(a, by_id[sid], t) for item in args.plan for sid, n in [item.split(":")]
                for t in range(1, int(n) + 1) for a in args.arms]
    else:
        jobs = [(a, s, t) for t in range(1, args.n + 1) for s in sessions for a in args.arms]
    print(f"{len(jobs)} sessions on {args.jobs} workers, model {args.model}, rfx {rfx}")
    # REF-212: a binary that ignores an arm's env toggle would silently run the
    # other arm. Probe each MCP arm once, before any trial is paid for.
    for arm in args.arms:
        cfg = runner.ARMS[arm]
        if cfg["mcp_command"] == "TARGET_RELEASE_RFX":
            runner.verify_mcp_arm_flags(arm, rfx, cfg.get("mcp_env"))
    with tempfile.TemporaryDirectory() as tmp, cf.ThreadPoolExecutor(args.jobs) as pool:
        if not args.no_warm_up:
            for line in pool.map(lambda a: warm_up(a, args.model, rfx, Path(tmp)), args.arms):
                print(line, flush=True)
        futs = [pool.submit(run_one, a, s, t, args.model, rfx, Path(tmp), args.warm_tree)
                for a, s, t in jobs]
        for fut in cf.as_completed(futs):
            try:
                print(fut.result(), flush=True)
            except Exception as e:  # noqa: BLE001 - report and continue
                print(f"FAILED: {e}", flush=True)


# ---------------------------------------------------------------------------
# score
# ---------------------------------------------------------------------------


# A Bash call that runs rfx (arm S) counts as a Reflex call; one that runs grep,
# rg, find or ls counts on the grep side.
RFX_CMD = re.compile(r"(^|[;&|(]\s*|\s)(\S*/)?rfx\s")
GREP_CMD = re.compile(r"(^|[;&|(]\s*)(\S*/)?(grep|rg|egrep|find|ls)\s")


def answer_of(text: str):
    """The last {"answer": ...} object in the reply, fenced or bare."""
    text = text or ""
    blocks = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    blocks += [text[i:] for i in [m.start() for m in re.finditer(r'\{\s*"answer"', text)]]
    for b in reversed(blocks):
        try:
            obj, _ = json.JSONDecoder().raw_decode(b.strip())
            return obj.get("answer")
        except (ValueError, AttributeError):
            continue
    return None


def norm_loc(x: str) -> str:
    x = str(x).strip().lstrip("./")
    m = re.match(r"(.+?):(\d+)", x)
    return f"{m.group(1)}:{m.group(2)}" if m else x


def rg_files(tree: Path, args: list[str]) -> set[str]:
    out = subprocess.run(["rg", *args], cwd=tree, capture_output=True, text=True).stdout
    return set(out.split())


def bare_name(x) -> str:
    """`Foo::bar()`, `self.bar`, `bar()` -> `bar`."""
    x = re.sub(r"\(.*$", "", str(x).strip().strip("`"))
    return re.split(r"::|\.", x)[-1].strip()


def name_f1(got, want: list[str]) -> float:
    got = {bare_name(g) for g in got} if isinstance(got, list) else set()
    want = set(want)
    if not want and not got:
        return 1.0
    tp = len(want & got)
    return 0.0 if tp == 0 else 2 * tp / (len(got) + len(want))


def grade(step: dict, ans, tree: Path, scope: str) -> float:
    """1.0 = exact; lists are scored by F1 against the oracle on the final tree."""
    kind = step["kind"]
    if kind == "rename":
        return 1.0 if not rg(tree, "-w", step["old"], scope) else 0.0
    if kind == "locate":
        # Any definition of the name counts (a trait method and its impl are both one).
        name = re.search(r"`([^`]+)`", step["prompt"]).group(1)
        defs = set(rg(tree, rf"\b(fn|struct|enum|trait|type|const|static)\s+{name}\b", scope))
        defs.add(step["expected"][0])
        return 1.0 if isinstance(ans, list) and ans and norm_loc(ans[0]) in defs else 0.0
    if kind == "count_files":
        return 1.0 if ans == len(rg_files(tree, step["oracle"])) else 0.0
    if kind == "count_lines":
        return 1.0 if ans == len(rg(tree, *step["oracle"])) else 0.0
    if kind == "refs_count":
        return 1.0 if ans == len(code_refs(tree, step["name"], scope)) else 0.0
    if kind == "trace":
        return name_f1(ans, step["expected"])
    if kind == "tests":
        repo = next(r for r, sc in SCOPES.items() if sc == scope)
        return grade_tests(step, ans, tree, repo)
    if kind == "explain":
        if not isinstance(ans, dict):
            return 0.0
        return (name_f1(ans.get("calls"), step["calls"]) + name_f1(ans.get("callers"), step["callers"])) / 2
    if kind == "files":
        want = rg_files(tree, step["oracle"])
        got = {str(a).strip().lstrip("./") for a in ans} if isinstance(ans, list) else set()
    elif kind == "refs":
        want = set(code_refs(tree, step["name"], scope))
        got = {norm_loc(a) for a in ans} if isinstance(ans, list) else set()
    else:
        want = set(step["expected"]) if "expected" in step else set(rg(tree, *step["oracle"]))
        got = {norm_loc(a) for a in ans} if isinstance(ans, list) else set()
        # Lines no build compiled: the key cannot say, so neither side counts them.
        dc = set(step.get("dontcare", []))
        want, got = want - dc, got - dc
    if not want and not got:
        return 1.0
    tp = len(want & got)
    if tp == 0:
        return 0.0
    p, r = tp / len(got), tp / len(want)
    return 2 * p * r / (p + r)


def score(args) -> None:
    sessions = {s["id"]: s for s in load_sessions()}
    root = Path(args.results)
    if (root / "sessions").is_dir():
        root = root / "sessions"
    rows = []
    for path in sorted(root.glob("*/*/trial_*.ndjson")):
        meta, results, calls = None, [], collections.Counter()
        for line in path.open():
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if e.get("type") == "harness_metadata":
                meta = e
            elif e.get("type") == "result":
                results.append(e)
            elif e.get("type") == "assistant":
                for c in e["message"].get("content", []):
                    if c.get("type") == "tool_use":
                        calls[c["name"]] += 1
                        cmd = str((c.get("input") or {}).get("command", "")) if c["name"] == "Bash" else ""
                        if RFX_CMD.search(cmd):
                            calls["Bash:rfx"] += 1
                        elif GREP_CMD.search(cmd):
                            calls["Bash:grep"] += 1
        s = sessions[meta["task_id"]]
        tree = Path(meta["tree"])
        u = collections.Counter()
        for r in results:
            for k, v in (r.get("usage") or {}).items():
                if isinstance(v, (int, float)):
                    u[k] += v
        raw = sum(u[k] for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))
        weighted = (u["input_tokens"] + u["output_tokens"] + 0.1 * u["cache_read_input_tokens"]
                    + 1.25 * u["cache_creation_input_tokens"])
        cost = results[-1].get("total_cost_usd", 0) if results else 0
        scores = [grade(st, answer_of(r.get("result")), tree, SCOPES[s["repo"]])
                  for st, r in zip(s["steps"], results)]
        scores += [0.0] * (len(s["steps"]) - len(results))
        rows.append({
            "arm": meta["arm"], "session": s["id"], "trial": meta["trial"],
            "complete": len(results) >= len(s["steps"]), "turns": sum(r.get("num_turns", 0) for r in results),
            "tool_calls": sum(v for k, v in calls.items() if ":" not in k), "reflex_calls": sum(v for k, v in calls.items() if "reflex" in k) + calls["Bash:rfx"],
            "grep_calls": calls["Grep"] + calls["Glob"] + calls["Bash:grep"],
            "lsp_calls": calls["LSP"],
            "toolsearch": calls["ToolSearch"], "raw": raw, "weighted": weighted, "cost": cost,
            "accuracy": statistics.mean(scores),
            "seconds": round(sum(r.get("duration_ms", 0) for r in results) / 1000),
        })
    if not rows:
        sys.exit(f"no transcripts under {root}")
    out_csv = root / "sessions_metrics.csv"
    with out_csv.open("w") as f:
        f.write(",".join(rows[0]) + "\n")
        for r in rows:
            f.write(",".join(str(v) for v in r.values()) + "\n")

    arms = sorted({r["arm"] for r in rows}, key=lambda a: (a != "A", a))
    by = collections.defaultdict(list)
    for r in rows:
        by[(r["arm"], r["session"])].append(r)
    print(f"{len(rows)} sessions ({sum(not r['complete'] for r in rows)} incomplete) -> {out_csv}\n")
    print(f"{'arm':<8}{'sessions':>9}{'turns':>7}{'calls':>7}{'reflex':>7}{'grep':>6}{'lsp':>5}{'raw tok':>10}{'weighted':>10}{'cost $':>8}{'acc':>6}{'sec':>6}")
    for arm in arms:
        rs = [r for r in rows if r["arm"] == arm]
        med = lambda k: statistics.median(r[k] for r in rs)  # noqa: E731
        print(f"{arm:<8}{len(rs):>9}{med('turns'):>7.0f}{med('tool_calls'):>7.0f}{med('reflex_calls'):>7.0f}{med('grep_calls'):>6.0f}{med('lsp_calls'):>5.0f}"
              f"{med('raw'):>10.0f}{med('weighted'):>10.0f}{med('cost'):>8.3f}{statistics.mean(r['accuracy'] for r in rs):>6.3f}{med('seconds'):>6.0f}")
    print("\nratio vs A (median over sessions of per-session medians):")
    for arm in arms[1:]:
        line = [arm]
        for k in ("raw", "weighted", "cost", "turns"):
            ratios = []
            for sid in sessions:
                a, t = by.get(("A", sid)), by.get((arm, sid))
                if a and t:
                    ratios.append(statistics.median(x[k] for x in t) / statistics.median(x[k] for x in a))
            line.append(f"{k} {statistics.median(ratios):.2f}x" if ratios else f"{k} n/a")
        print("  " + "   ".join(line))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("generate")
    g = sub.add_parser("generate-compiled")
    g.add_argument("--repos", nargs="+", default=list(SCOPES))
    gt = sub.add_parser("generate-tests")
    gt.add_argument("--keys", nargs="*", help="multi-language keys (ml_keys.py tests)")
    gt.add_argument("--per", type=int, default=8)
    gt.add_argument("--half", default="all", choices=["tune", "held", "all"])
    gt.add_argument("--repos", nargs="*", default=[])
    gt.add_argument("--max-tests", type=int, default=0)
    gt.add_argument("--sessions", type=int, default=1)
    w = sub.add_parser("generate-impact-wide")
    w.add_argument("--repos", nargs="+", default=list(SCOPES))
    w.add_argument("--n", type=int, default=8)
    w.add_argument("--skip", type=int, default=0)
    w.add_argument("--keys", nargs="*", default=[], help="saved impact_keys.py outputs")
    r = sub.add_parser("run")
    r.add_argument("--arms", nargs="+", default=["A", "B", "Beager"])
    r.add_argument("--sessions", nargs="*")
    r.add_argument("--n", type=int, default=4)
    r.add_argument("--plan", nargs="*", help="session:trials pairs instead of --sessions/--n")
    r.add_argument("--model", default="claude-sonnet-5")
    r.add_argument("--jobs", type=int, default=24)
    r.add_argument("--no-warm-up", action="store_true", help="skip the per-arm cache warm-up call")
    r.add_argument("--warm-tree", action="store_true",
                   help="one uncounted warm-up call in each trial's own tree (the cwd is in the prompt)")
    s = sub.add_parser("score")
    s.add_argument("--results", default=str(runner.RESULTS_DIR))
    args = p.parse_args()
    {"generate": lambda: generate(), "generate-compiled": lambda: generate_compiled(args.repos), "generate-tests": lambda: generate_tests(args.keys, args.per, args.half, args.repos or None, args.max_tests, args.sessions),
     "generate-impact-wide": lambda: generate_impact_wide(args.repos, args.n, args.skip, args.keys), "run": lambda: run(args), "score": lambda: score(args)}[args.cmd]()


if __name__ == "__main__":
    main()
