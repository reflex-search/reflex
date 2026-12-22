#!/usr/bin/env python3
"""Is a pull request's CI done? The condition for `scripts/wait-for.sh`.

    scripts/wait-for.sh 60m --every 60 -- scripts/ci-done.py PR HEAD_SHA

Exit 0 and one line on stdout when there is an answer:
  GREEN                  every required job passed, and the PR is mergeable
  FAILED <job> (<why>)   a job ended other than success (a CANCELLED job with
                         no steps had no runner: `gh run rerun RUN --failed`)
  CONFLICTING            the PR conflicts with its base: GitHub runs no CI on it
  ERROR <why>            no later run can answer: a wrong PR or commit id, a closed PR,
                         no `gh` or no access. Never merge on it.
Exit 1 while there is none yet; stderr says why.

Each rule is a mistake made once (.context/ORGANIC_ARCHITECTURE_RESEARCH.md, G):
  - the head must be HEAD_SHA: right after a push, GitHub still shows the old
    head's green checks;
  - every required job must be listed by name (`Test (os)` for each os in
    .github/workflows/ci.yml): a rerun job leaves the check list for a while,
    and #122 merged with macOS still queued;
  - a conflicting PR gets no runs (#103, #132), so a wait for runs waits on
    nothing;
  - an error ends the wait: "not yet" on each of them ran to the deadline. It reads
    the REST API because a Claude Code cloud session refuses GraphQL (`gh pr view`).

`--required` prints the required job names and exits.
"""

import json
import pathlib
import re
import subprocess
import sys

CI = pathlib.Path(__file__).resolve().parent.parent / ".github" / "workflows" / "ci.yml"
# What `gh api` says of a failure that can pass: a lost connection, a rate limit, a
# server error.
CAN_PASS = re.compile(r'HTTP (5\d\d|408|429)|rate limit|error connecting|Get "https://')


def required_jobs():
    """`Test (os)` for each os of the test job's matrix: `os: [a, b]` and each
    `- os: c` under `include`."""
    text = CI.read_text(encoding="utf-8")
    names = []
    for m in re.finditer(r"^\s*os:\s*\[([^\]]*)\]", text, re.M):
        names += [o.strip() for o in m.group(1).split(",") if o.strip()]
    names += re.findall(r"^\s*-\s*os:\s*(\S+)", text, re.M)
    if not names:
        raise RuntimeError(f"no matrix os in {CI}")
    return [f"Test ({o})" for o in names]


def not_yet(why):
    print(f"ci-done: not yet: {why}", file=sys.stderr)
    sys.exit(1)


def api(path):
    """The JSON of one REST request. A failure is "not yet" only when it can pass."""
    out = subprocess.run(
        ["gh", "api", "repos/{owner}/{repo}/" + path], capture_output=True, text=True
    )
    if out.returncode == 0:
        return json.loads(out.stdout)
    why = f"gh api {path}: {out.stderr.strip()}"
    if CAN_PASS.search(why):
        not_yet(why)
    raise RuntimeError(why)


def answer(pr, sha):
    if not re.fullmatch(r"[0-9a-f]{7,40}", sha):
        raise ValueError(f"{sha!r} is no commit id of 7 or more hex digits")
    pull = api(f"pulls/{pr}")
    head = pull["head"]["sha"]
    if pull["state"] != "open":
        raise RuntimeError(f"the pull request is {'merged' if pull['merged'] else 'closed'}")
    if not head.startswith(sha):
        not_yet(f"the head is {head[:12]}, not {sha}")
    if pull["mergeable"] is False:
        return "CONFLICTING"

    runs = api(f"commits/{head}/check-runs?per_page=100")
    if runs["total_count"] > 100:
        # shortcut: one page, read more when CI has over 100 jobs (now 8)
        raise RuntimeError(f"{runs['total_count']} check runs, and only 100 are read")
    checks = {}
    for c in runs["check_runs"]:
        done = c["conclusion"] if c["status"] == "completed" else None
        checks.setdefault(c["name"], []).append(done)
    for c in api(f"commits/{head}/status?per_page=100")["statuses"]:
        done = None if c["state"] == "pending" else c["state"]
        checks.setdefault(c["context"], []).append(done)

    missing = [n for n in required_jobs() if n not in checks]
    if missing:
        not_yet(f"not listed: {', '.join(missing)}")
    running = sorted(n for n, ends in checks.items() if None in ends)
    if running:
        not_yet(f"running: {', '.join(running)}")
    failed = sorted(
        f"{n} ({end.upper()})"
        for n, ends in checks.items()
        for end in ends
        if end not in ("success", "skipped", "neutral")
    )
    if failed:
        return "FAILED " + ", ".join(failed)
    if not pull["mergeable"]:
        not_yet("GitHub has not said yet whether it is mergeable")
    return "GREEN"


def main(args):
    if args == ["--required"]:
        print("\n".join(required_jobs()))
        return
    try:
        if len(args) != 2:
            raise ValueError("usage: scripts/ci-done.py PR HEAD_SHA")
        print(answer(*args))
    except Exception as e:  # any error at all: a later run gives the same one
        print(f"ERROR {type(e).__name__}: {e}")


if __name__ == "__main__":
    main(sys.argv[1:])
