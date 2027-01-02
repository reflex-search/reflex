#!/usr/bin/env python3
"""Tool comparison: plain Claude Code, rfx, CodeGraph, codebase-memory-mcp, Graphify.

Each setup is the tool's documented Claude Code install, with default settings, in a
home folder of its own, so one tool's hooks, skills and MCP server never reach
another's sessions. Sessions, answer keys and scoring are session_bench.py's; the
transcripts have its layout:

  tools_bench.py setup                 install the pinned versions and run each installer
  tools_bench.py run [--budget 25]     every arm x session once (arms side by side)
  tools_bench.py score                 session_bench's table (arm A = plain Claude Code)
  tools_bench.py usage                 which sessions called their tool, and build times

The runs bill an API key, read from BENCH_ANTHROPIC_API_KEY and given to `claude`
alone as ANTHROPIC_API_KEY. A session that reports another key source is killed.

The benchmarked tools are third-party code and inherit the agent's environment, key
included. Use a key with a low spend limit and delete it afterwards.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import runner
import session_bench as sb

HERE = Path(__file__).resolve().parent
WORK = Path(os.environ.get("TOOLS_BENCH_WORK", Path.home() / ".cache" / "tools-bench"))
RESULTS = HERE / "results" / "tools"
MODEL = "claude-sonnet-5-6"
VERSIONS = {"@anthropic-ai/claude-code": "2.1.358", "@colbymchenry/codegraph": "1.6.7",
            "codebase-memory-mcp": "0.13.0", "graphifyy": "0.9.140"}
SESSIONS = ["tokio-session-investigate", "tokio-session-trace", "tokio-session-impact-wide",
            "tokio-session-tests", "click-session-tests"]
ARMS = ["A", "rfx", "codegraph", "cbm", "graphify"]
# What counts as using the arm's tool: its MCP tools, its skill, or its CLI in Bash.
USES = {"rfx": r"rfx|reflex", "codegraph": r"codegraph", "cbm": r"codebase-memory",
        "graphify": r"graphify"}
# The agent sees these variables of the caller and no others (no tokens, no host auth).
KEEP_ENV = re.compile(r"^(PATH|LANG|LC_ALL|TERM|CARGO_HOME|RUSTUP_HOME|SSL_CERT_\w+|\w+_CA_BUNDLE|"
                      r"NODE_EXTRA_CA_CERTS|(HTTPS?|NO|ALL)_PROXY|(https?|no|all)_proxy)$")


def home(arm: str) -> Path:
    return WORK / "home" / arm


def env_for(arm: str) -> dict:
    """The environment of an arm's installers, indexers and (plus the key) agent."""
    env = {k: v for k, v in os.environ.items() if KEEP_ENV.match(k)}
    env.setdefault("CARGO_HOME", str(Path.home() / ".cargo"))
    env.setdefault("RUSTUP_HOME", str(Path.home() / ".rustup"))
    bins = [WORK / "npm" / "bin", WORK / "uvbin"]
    if arm == "rfx":
        bins.insert(0, Path(os.environ.get("CARGO_TARGET_DIR", runner.REPO_ROOT / "target")) / "release")
    env["PATH"] = os.pathsep.join([*map(str, bins), env["PATH"]])
    env.update(HOME=str(home(arm)), DISABLE_AUTOUPDATER="1", CODEGRAPH_TELEMETRY="0",
               GRAPHIFY_BACKEND="none", IS_SANDBOX="1")
    return env


def sh(arm: str, cmd: list[str], cwd: Path) -> None:
    p = subprocess.run(cmd, cwd=cwd, env=env_for(arm), capture_output=True, text=True)
    if p.returncode:
        sys.exit(f"{arm}: {' '.join(cmd)} failed\n{p.stdout[-2000:]}{p.stderr[-2000:]}")


def setup() -> None:
    npm = [p for p in VERSIONS if p != "graphifyy"]
    subprocess.run(["npm", "install", "-g", "--silent", "--prefix", str(WORK / "npm"),
                    *[f"{p}@{VERSIONS[p]}" for p in npm]], check=True)
    subprocess.run(["uv", "tool", "install", "-q", "--force", f"graphifyy=={VERSIONS['graphifyy']}"],
                   env=dict(os.environ, UV_TOOL_DIR=str(WORK / "uv"), UV_TOOL_BIN_DIR=str(WORK / "uvbin")),
                   check=True)
    for arm in ARMS:
        shutil.rmtree(home(arm), ignore_errors=True)
        home(arm).mkdir(parents=True)
    sh("rfx", ["claude", "plugin", "marketplace", "add", str(runner.REPO_ROOT)], WORK)
    sh("rfx", ["claude", "plugin", "install", "reflex@reflex"], WORK)
    sh("codegraph", ["codegraph", "install", "--yes", "--target", "claude"], WORK)
    sh("cbm", ["codebase-memory-mcp", "install", "-y"], home("cbm"))
    sh("graphify", ["graphify", "install"], home("graphify"))
    print(f"installed under {WORK}")


def index(arm: str, tree: Path) -> None:
    """The tool's own index of a trial tree, built before the agent starts."""
    if arm == "rfx":
        sh(arm, ["rfx", "index", "--quiet"], tree)
    elif arm == "codegraph":
        sh(arm, ["codegraph", "init"], tree)
    elif arm == "cbm":
        sh(arm, [str(home(arm) / ".local" / "bin" / "codebase-memory-mcp"), "cli", "index_repository",
                 "--repo-path", str(tree)], tree)
    elif arm == "graphify":
        sh(arm, ["graphify", "extract", ".", "--code-only"], tree)
        sh(arm, ["graphify", "claude", "install"], tree)  # its README's "always use the graph"


def command() -> list[str]:
    # The same line for every arm: what differs is the home folder and the tree.
    # --allowedTools only makes `claude --print` keep Grep and Glob (runner.py).
    return ["claude", "--print", "--model", MODEL, "--input-format", "stream-json",
            "--output-format", "stream-json", "--verbose", "--setting-sources", "user,project",
            "--dangerously-skip-permissions", "--max-budget-usd", "5",
            "--allowedTools", ",".join(runner.BUILTIN_TOOLS_MCP_ARMS + ["Skill"])]


def transcript(arm: str, sid: str) -> Path:
    return RESULTS / arm / sid / "trial_01.ndjson"


def spent() -> float:
    """Dollars billed so far: each transcript's last (cumulative) total."""
    total = 0.0
    for path in RESULTS.glob("*/*/trial_*.ndjson"):
        costs = re.findall(r'"total_cost_usd":\s*([0-9.]+)', path.read_text(errors="replace"))
        total += float(costs[-1]) if costs else 0.0
    return total


def run_one(arm: str, session: dict, key: str, budget: float, stop: threading.Event) -> str:
    out = transcript(arm, session["id"])
    label = f"{arm}/{session['id']}"
    if out.exists():
        return f"skip {label} (ran already; delete {out} to run it again)"
    # 5 is the per-session cap, so a session never starts with less headroom than it may use.
    if stop.is_set() or spent() + 5 > budget:
        return f"NOT RUN {label}: ${spent():.2f} spent of ${budget:.0f}"
    tree = WORK / "trees" / f"{arm}-{session['id']}"
    sb.fresh_copy(session["repo"], tree)
    start = time.monotonic()
    index(arm, tree)
    built = time.monotonic() - start
    out.parent.mkdir(parents=True, exist_ok=True)
    env = dict(env_for(arm), ANTHROPIC_API_KEY=key)
    with out.open("w") as f:
        f.write(json.dumps({"type": "harness_metadata", "arm": arm, "task_id": session["id"],
                            "trial": 1, "model": MODEL, "tree": str(tree), "versions": VERSIONS,
                            "index_seconds": round(built, 1), "steps": len(session["steps"])}) + "\n")
        proc = subprocess.Popen(command(), cwd=tree, env=env, stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        watchdog = threading.Timer(45 * 60, proc.kill)
        watchdog.start()
        try:
            # An MCP server still starting would be missing from the first question
            # (codebase-memory: "pending"); a person takes this long to type it.
            time.sleep(10)
            for step in session["steps"]:
                proc.stdin.write(sb.user_message(step["prompt"]))
                proc.stdin.flush()
                for line in proc.stdout:
                    f.write(line)
                    f.flush()
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue
                    if event.get("subtype") == "init" and event.get("apiKeySource") != "ANTHROPIC_API_KEY":
                        proc.kill()
                        stop.set()
                        return f"ABORT {label}: key source is {event.get('apiKeySource')}, not the benchmark key"
                    if event.get("type") == "result":
                        if event.get("is_error"):
                            print(f"{label}: error result: {str(event.get('result'))[:200]}", flush=True)
                            if not event.get("total_cost_usd"):  # bad key, no credit: nothing ran
                                stop.set()
                                out.unlink()
                                return f"ABORT {label}: the API refused the request"
                        break
                else:
                    break
                if stop.is_set() or spent() >= budget:
                    break
            proc.stdin.close()
            f.write(proc.stdout.read())
            proc.wait(timeout=120)
        finally:
            watchdog.cancel()
            proc.kill()
    return f"{label} exit={proc.returncode} index {built:.0f}s, ${spent():.2f} spent in all"


def run(args) -> None:
    key = os.environ.get("BENCH_ANTHROPIC_API_KEY")
    if not key:
        sys.exit("BENCH_ANTHROPIC_API_KEY is not set")
    by_id = {s["id"]: s for s in sb.load_sessions()}
    sessions = [by_id[s] for s in args.sessions or SESSIONS]
    stop = threading.Event()

    def arm_runs(arm: str) -> None:
        for session in sessions:
            print(run_one(arm, session, key, args.budget, stop), flush=True)

    with cf.ThreadPoolExecutor(len(args.arms)) as pool:
        for fut in [pool.submit(arm_runs, a) for a in args.arms]:
            fut.result()
    print(f"spent ${spent():.2f}")


def score(_args) -> None:
    """session_bench's table. Its Rust tests grader reads which files the test build
    compiled, so build that first."""
    import compiler_keys as ck
    if not ck.compiled_files("tokio", ck.KEYS_WORK / "tokio"):
        tree = ck.scratch_copy("tokio", runner.CORPUS_REPOS["tokio"])
        if ck.cargo_errors("tokio", tree):
            sys.exit("tokio does not build; the tests answers cannot be graded")
    sb.score(argparse.Namespace(results=str(RESULTS)))


def usage(_args) -> None:
    for path in sorted(RESULTS.glob("*/*/trial_*.ndjson")):
        arm, calls, meta = path.parts[-3], collections.Counter(), {}
        for line in path.open():
            e = json.loads(line) if line.startswith("{") else {}
            if e.get("type") == "harness_metadata":
                meta = e
            if e.get("type") != "assistant":
                continue
            for c in e["message"].get("content", []):
                if c.get("type") == "tool_use":
                    what = c["name"]
                    if what in ("Bash", "Skill"):
                        what += " " + str((c.get("input") or {}).get("command") or (c.get("input") or {}).get("skill", ""))
                    if arm in USES and re.search(USES[arm], what if what.startswith(("mcp__", "Skill"))
                                                 else what.replace(meta.get("tree", "\0"), "")):
                        calls["tool"] += 1
                    calls["all"] += 1
        print(f"{arm:<10} {path.parts[-2]:<28} tool calls {calls['tool']:>3} of {calls['all']:>3}"
              f"   index {meta.get('index_seconds')}s")
    print(f"spent ${spent():.2f}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("setup")
    r = sub.add_parser("run")
    r.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS)
    r.add_argument("--sessions", nargs="*")
    r.add_argument("--budget", type=float, default=25.0)
    sub.add_parser("score")
    sub.add_parser("usage")
    args = p.parse_args()
    {"setup": lambda _: setup(), "run": run, "score": score, "usage": usage}[args.cmd](args)


if __name__ == "__main__":
    main()
