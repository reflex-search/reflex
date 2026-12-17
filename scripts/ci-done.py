#!/usr/bin/env python3
"""Is a pull request's CI done? The condition for `scripts/wait-for.sh`.

    scripts/wait-for.sh 60m --every 60 -- scripts/ci-done.py PR HEAD_SHA

Exit 0 and one line on stdout when there is an answer:
  GREEN                  every required job passed, and the PR is mergeable
  FAILED <job> (<why>)   a job ended other than success (a CANCELLED job with
                         no steps had no runner: `gh run rerun RUN --failed`)
  CONFLICTING            the PR conflicts with its base: GitHub runs no CI on it
Exit 1 while there is none yet; stderr says why.

Each rule is a mistake made once (.context/ORGANIC_ARCHITECTURE_RESEARCH.md, G):
  - the head must be HEAD_SHA: right after a push, GitHub still shows the old
    head's green checks;
  - every required job must be listed by name (`Test (os)` for each os in
    .github/workflows/ci.yml): a rerun job leaves the check list for a while,
    and #122 merged with macOS still queued;
  - a conflicting PR gets no runs (#103, #132), so a wait for runs waits on
    nothing.

`--from FILE` reads the `gh pr view --json` answer from FILE (tests).
`--required` prints the required job names and exits.
"""

import json
import pathlib
import re
import subprocess
import sys

CI = pathlib.Path(__file__).resolve().parent.parent / ".github" / "workflows" / "ci.yml"
FIELDS = "headRefOid,mergeable,statusCheckRollup"


def required_jobs():
    """`Test (os)` for each os of the test job's matrix: `os: [a, b]` and each
    `- os: c` under `include`."""
    text = CI.read_text(encoding="utf-8")
    names = []
    for m in re.finditer(r"^\s*os:\s*\[([^\]]*)\]", text, re.M):
        names += [o.strip() for o in m.group(1).split(",") if o.strip()]
    names += re.findall(r"^\s*-\s*os:\s*(\S+)", text, re.M)
    if not names:
        sys.exit(f"ci-done: no matrix os in {CI}")
    return [f"Test ({o})" for o in names]


def not_yet(why):
    print(f"ci-done: not yet: {why}", file=sys.stderr)
    sys.exit(1)


def main(argv):
    if argv[1:] == ["--required"]:
        print("\n".join(required_jobs()))
        return 0
    args = list(argv[1:])
    source = None
    if "--from" in args:
        i = args.index("--from")
        source = args[i + 1]
        del args[i : i + 2]
    if len(args) != 2:
        sys.exit("usage: scripts/ci-done.py PR HEAD_SHA [--from FILE]")
    pr, sha = args
    if source is None:
        out = subprocess.run(
            ["gh", "pr", "view", pr, "--json", FIELDS], capture_output=True, text=True
        )
        if out.returncode != 0:
            not_yet(f"gh pr view failed: {out.stderr.strip()}")
        raw = out.stdout
    else:
        raw = pathlib.Path(source).read_text(encoding="utf-8")
    pr_state = json.loads(raw)

    head = pr_state.get("headRefOid") or ""
    if len(sha) < 7 or not head.startswith(sha):
        not_yet(f"the head is {head[:12] or 'unknown'}, not {sha}")
    if pr_state.get("mergeable") == "CONFLICTING":
        print("CONFLICTING")
        return 0

    # A check run has `name`, `status`, `conclusion`; a commit status has
    # `context` and `state`. Read both the same way.
    checks = [
        {
            "name": c.get("name") or c.get("context"),
            "status": "COMPLETED" if c.get("state") not in ("PENDING", "EXPECTED") else "PENDING",
            "conclusion": {"FAILURE": "FAILURE", "ERROR": "ERROR"}.get(c.get("state"), "SUCCESS"),
        }
        if "state" in c
        else c
        for c in pr_state.get("statusCheckRollup") or []
    ]
    by_name = {}
    for c in checks:
        by_name.setdefault(c.get("name"), []).append(c)
    missing = [n for n in required_jobs() if n not in by_name]
    if missing:
        not_yet(f"not listed: {', '.join(missing)}")
    pending = sorted(
        c.get("name") or "?" for c in checks if (c.get("status") or "COMPLETED") != "COMPLETED"
    )
    if pending:
        not_yet(f"running: {', '.join(pending)}")
    failed = sorted(
        f"{c.get('name')} ({c.get('conclusion')})"
        for c in checks
        if c.get("conclusion") not in ("SUCCESS", "SKIPPED", "NEUTRAL", None)
    )
    if failed:
        print("FAILED " + ", ".join(failed))
        return 0
    if pr_state.get("mergeable") != "MERGEABLE":
        not_yet(f"mergeable is {pr_state.get('mergeable')}")
    print("GREEN")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
