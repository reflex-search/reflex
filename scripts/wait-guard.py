#!/usr/bin/env python3
"""Refuse waits that can hang: a Claude Code PreToolUse hook on Bash and Monitor
(.claude/settings.json).

Background waits in this repo's sessions hung for hours, twice for the same two
reasons (transcripts 2026-10-25 to 2026-12-09: 46 background wait loops, 4 with
a deadline):
- 2026-11-27: `until grep -q ALLDONE gates.log; do sleep 20; done`, and 8 loops
  each waiting for the one before, ran about 16 hours: the word never came.
- 2026-10-28, 2026-11-30: `while pgrep -f "session_bench.py run"; do sleep 10;
  done` never ended. Claude Code runs a command as `zsh -c '... eval <command>'`,
  so a `pgrep -f` pattern always matches the command's own shell. In the same
  transcripts, 67 more `pgrep -f` / `pkill -f` calls had the same flaw: `pgrep`
  always says "running", `pkill` also kills its own shell.

Rules:
1. A shell poll loop (`while` / `until` ... `do` ... `sleep`) that runs in the
   background (`run_in_background`, or detached with `&`) needs a deadline:
   `timeout` / `gtimeout` / `scripts/wait-for.sh` around it, or `$SECONDS` in it.
   A foreground command already has one (the Bash tool's timeout); Monitor has
   `timeout_ms`.
2. A `pgrep -f`, `pkill -f` or `ps ... | grep` pattern that matches the command's
   own text is refused. `[s]ession_bench.py` finds `session_bench.py` but does
   not match its own text.

A refusal exits 2 with the reason on stderr; Claude Code shows it to the agent.
Anything else, input it cannot read included, exits 0. REFLEX_WAIT_GUARD=0
turns it off. Tests: tests/agent_hooks.rs.
"""
import json
import os
import re
import sys

STOP = "|;&)`<>\n"


def words(text, i):
    """The shell words of text[i:] up to an unquoted | ; & ) ` < > or newline.

    Returns (words, index where it stopped). Quotes are removed; enough of the
    shell for option and pattern arguments, not for $(...) or globbing."""
    out, cur, have, n = [], [], False, len(text)
    while i < n:
        c = text[i]
        if c in " \t":
            if have:
                out.append("".join(cur))
                cur, have = [], False
            i += 1
        elif c in STOP:
            break
        elif c == "\\" and i + 1 < n:
            if text[i + 1] != "\n":
                cur.append(text[i + 1])
                have = True
            i += 2
        elif c == "'":
            j = text.find("'", i + 1)
            j = n if j < 0 else j
            cur.append(text[i + 1 : j])
            have, i = True, j + 1
        elif c == '"':
            j, buf = i + 1, []
            while j < n and text[j] != '"':
                if text[j] == "\\" and j + 1 < n and text[j + 1] in '"\\$`':
                    buf.append(text[j + 1])
                    j += 2
                else:
                    buf.append(text[j])
                    j += 1
            cur.append("".join(buf))
            have, i = True, j + 1
        else:
            cur.append(c)
            have, i = True, i + 1
    if have:
        out.append("".join(cur))
    return out, i


def command_words(text, name):
    """Each place `name` is run as a command: (words after it, stop index)."""
    rx = re.compile(r"(?:^|(?<=[\s;&|(`{!]))(?:command\s+)?" + name + r"(?=[\s]|$)")
    for m in rx.finditer(text):
        yield words(text, m.end())


def bre_to_ere(p):
    """grep's default (basic) regex syntax to Python's: `\\|` alternates, `|` is text."""
    out, i = [], 0
    while i < len(p):
        c = p[i]
        if c == "\\" and i + 1 < len(p):
            d = p[i + 1]
            out.append(d if d in "|(){}+?" else c + d)
            i += 2
            continue
        out.append("\\" + c if c in "|(){}+?" else c)
        i += 1
    return "".join(out)


def matches_itself(pattern, command, kind="ere", icase=False):
    """Does the pattern find the text of the command it runs in? Claude Code puts
    the command in `eval '...'` with each ' written as '"'"'; both forms count."""
    texts = (command, command.replace("'", "'\"'\"'"))
    if kind == "fixed":
        if icase:
            return any(pattern.lower() in t.lower() for t in texts)
        return any(pattern in t for t in texts)
    try:
        rx = re.compile(bre_to_ere(pattern) if kind == "bre" else pattern, re.I if icase else 0)
    except re.error:
        return any(pattern in t for t in texts)
    return any(rx.search(t) for t in texts)


def bracketed(pattern):
    """`session_bench.py` → `[s]ession_bench.py`: the same processes, not itself."""
    m = re.search(r"[A-Za-z0-9]", pattern)
    if not m:
        return None
    i = m.start()
    return pattern[:i] + "[" + pattern[i] + "]" + pattern[i + 1 :]


# pgrep / pkill (procps and BSD): short options that take a value.
PGREP_VALUE = set("dgGPstuUF")
PGREP_LONG_VALUE = {
    "--delimiter", "--group", "--parent", "--session", "--terminal", "--euid",
    "--uid", "--pidfile", "--signal", "--ns", "--nslist", "--runstates", "--cgroup",
}


def pgrep_full_patterns(command):
    """Each `pgrep -f` / `pkill -f`: (name, pattern, index where its words stop)."""
    for name in ("pgrep", "pkill"):
        for ws, stop in command_words(command, name):
            full, i = False, 0
            while i < len(ws):
                w = ws[i]
                if w == "--":
                    i += 1
                    break
                if w.startswith("--"):
                    full |= w == "--full"
                    i += 2 if (w in PGREP_LONG_VALUE) else 1
                    continue
                if w.startswith("-") and len(w) > 1:
                    body = w[1:]
                    if name == "pkill" and (body.isdigit() or body.isupper()):
                        i += 1  # a signal: -9, -INT
                        continue
                    full |= "f" in body
                    i += 2 if body[-1] in PGREP_VALUE else 1
                    continue
                break
            if full and i < len(ws):
                yield name, ws[i], stop


# grep / rg: short options that take a value.
GREP_VALUE = set("efmABCdDgtTM")


def grep_args(ws):
    """(pattern, kind, icase, invert) of a grep or rg command's words."""
    pattern, kind, icase, invert, i = None, "bre", False, False, 0
    while i < len(ws):
        w = ws[i]
        if w == "--":
            i += 1
            break
        if w.startswith("--"):
            if w.startswith("--regexp="):
                pattern = w.split("=", 1)[1]
            elif w == "--regexp" and i + 1 < len(ws):
                pattern = ws[i + 1]
                i += 1
            elif w in ("--fixed-strings",):
                kind = "fixed"
            elif w in ("--extended-regexp",):
                kind = "ere"
            elif w == "--ignore-case":
                icase = True
            elif w == "--invert-match":
                invert = True
            i += 1
            continue
        if w.startswith("-") and len(w) > 1:
            body = w[1:]
            for k, ch in enumerate(body):
                if ch == "F":
                    kind = "fixed"
                elif ch in "EP":
                    kind = "ere"
                elif ch == "i":
                    icase = True
                elif ch == "v":
                    invert = True
                if ch in GREP_VALUE:
                    value = body[k + 1 :]
                    if not value and i + 1 < len(ws):
                        value = ws[i + 1]
                        i += 1
                    if ch == "e":
                        pattern = value
                    break
            i += 1
            continue
        break
    if pattern is None and i < len(ws):
        pattern = ws[i]
    return pattern, kind, icase, invert


GREPS = {"grep": "bre", "egrep": "ere", "fgrep": "fixed", "rg": "ere"}


def pipeline_greps(command, stop):
    """The grep / rg stages after index `stop` in the same pipeline:
    (pattern, kind, icase, invert, index where its words stop)."""
    while command[stop : stop + 1] == "|" and command[stop : stop + 2] != "||":
        m = re.match(r"\|\s*(?:command\s+)?(\S+)", command[stop:])
        if not m:
            return
        tool = os.path.basename(m.group(1))
        ws, end = words(command, stop + m.end())
        if tool in GREPS:
            pattern, kind, icase, invert = grep_args(ws)
            if kind == "bre":  # no -E / -F / -P: the tool's own default
                kind = GREPS[tool]
            yield pattern, kind, icase, invert, end
        stop = end


def own_line_dropped(command, stop):
    """A later `grep -v PATTERN` that matches the command itself drops the shell's
    own line (`pgrep -af X | grep -v pgrep`)."""
    return any(
        invert and pattern is not None and matches_itself(pattern, command, kind, icase)
        for pattern, kind, icase, invert, _ in pipeline_greps(command, stop)
    )


def ps_grep_patterns(command):
    """Each `ps ... | grep PATTERN`: (pattern, kind, icase, index where it stops)."""
    for _, stop in command_words(command, "ps"):
        for pattern, kind, icase, invert, end in pipeline_greps(command, stop):
            if pattern is not None and not invert:
                yield pattern, kind, icase, end
            break


POLL = re.compile(r"(?<![\w-])(while|until)\s.*?(?<![\w-])do(?![\w-])", re.S)
WRAPPER = re.compile(
    r"(?<![\w-])(?:g?timeout\s+(?:-\S+\s+)*\S+|wait-for\.sh\s+(?:-\S+\s+)*\S+(?:\s+--every\s+\S+)?\s+--)"
    r"\s+(?:\S*/)?(?:ba|z|da)?sh\s+(?:-\w+\s+)*-\w*c\b"
)


BACKGROUND = re.compile(r"\s*&(?![&>])")


def detached(command, start):
    """Does the loop at `start` run detached: `done &`, inside `( ... ) &` or
    `{ ...; } &`, or under nohup / setsid / disown? (Quotes are not parsed.)"""
    if re.search(r"(?<![\w-])(nohup|setsid|disown)(?![\w-])", command):
        return True
    if re.search(r"(?<![\w-])done" + BACKGROUND.pattern, command[start:]):
        return True
    groups = []
    for i, c in enumerate(command[:start]):
        if c in "({" and not (i and command[i - 1] == "$"):  # not $( ) or ${ }
            groups.append(i)
        elif c in ")}" and groups:
            groups.pop()
    for i in groups:
        open_, close, depth, j = command[i], ")" if command[i] == "(" else "}", 1, start
        while j < len(command) and depth:
            depth += {open_: 1, close: -1}.get(command[j], 0)
            j += 1
        if depth == 0 and BACKGROUND.match(command, j):
            return True
    return False


def deadline_problem(command, background):
    loop = POLL.search(command)
    if not loop or not re.search(r"(?<![\w-])sleep\s", command[loop.start() :]):
        return None
    if not (background or detached(command, loop.start())):
        return None
    if WRAPPER.search(command[: loop.start()]) or re.search(r"\$\{?SECONDS\b", command):
        return None
    msg = [
        "Refused by scripts/wait-guard.py: this background wait has no deadline. If its",
        "condition never comes true, it runs forever (2026-11-27: 9 loops like this hung",
        "about 16 hours). Give it a deadline:",
        "  scripts/wait-for.sh 30m -- grep -q '^done' run.log",
        "  scripts/wait-for.sh 2h --pid 12345              # a process you started",
        "  scripts/wait-for.sh 1h --gone 'session_bench.py run'",
        "  timeout 30m bash -c 'until ...; do sleep 10; done'",
        "Include the failure in the condition too (grep -qE '^done|Traceback|FAILED').",
    ]
    if re.search(r"/tasks/\w+\.output", command):
        msg.append(
            "To wait for a background task you started, wait for nothing: Claude Code"
        )
        msg.append("tells you when it exits.")
    return "\n".join(msg)


def self_match_problems(command):
    for name, pattern, stop in pgrep_full_patterns(command):
        if matches_itself(pattern, command) and not own_line_dropped(command, stop):
            yield name + " -f", pattern
    for pattern, kind, icase, stop in ps_grep_patterns(command):
        if matches_itself(pattern, command, kind, icase) and not own_line_dropped(command, stop):
            yield "ps | grep", pattern


def self_match_message(found):
    what, pattern = found[0]
    fix = bracketed(pattern)
    msg = [
        f"Refused by scripts/wait-guard.py: the {what} pattern {pattern!r} matches this",
        "command's own shell (Claude Code runs it as `zsh -c '... <command>'`), so it",
        "always finds a process; pkill would kill that shell too.",
    ]
    if fix:
        msg.append(f"Bracket one character: {fix!r} finds the same processes, not itself.")
    msg.append("Or wait on a PID (scripts/wait-for.sh 1h --pid PID), or use")
    msg.append("scripts/wait-for.sh 1h --gone 'PATTERN', which leaves out its own shell.")
    return "\n".join(msg)


def main():
    if os.environ.get("REFLEX_WAIT_GUARD") == "0":
        return 0
    try:
        event = json.load(sys.stdin)
        tool = event.get("tool_name")
        inp = event.get("tool_input") or {}
        command = inp.get("command")
    except (ValueError, AttributeError):
        return 0
    if tool not in ("Bash", "Monitor") or not isinstance(command, str):
        return 0
    problems = []
    found = list(self_match_problems(command))
    if found:
        problems.append(self_match_message(found))
    if tool == "Bash":
        p = deadline_problem(command, bool(inp.get("run_in_background")))
        if p:
            problems.append(p)
    if not problems:
        return 0
    print("\n\n".join(problems), file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
