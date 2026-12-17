#!/usr/bin/env bash
# Wait for a condition, with a deadline. scripts/wait-guard.py refuses background
# waits without one: 9 loops with no deadline hung about 16 hours (2026-11-27).
#
#   scripts/wait-for.sh DEADLINE [--every N] -- COMMAND [ARG...]   until COMMAND succeeds
#   scripts/wait-for.sh DEADLINE [--every N] --pid PID             until process PID ends
#   scripts/wait-for.sh DEADLINE [--every N] --gone PATTERN        until no process matches
#
# DEADLINE and N: seconds, or a number with s, m or h (90, 90s, 20m, 2h). N defaults
# to 10 s. COMMAND runs with its output hidden, but the stdout of the run that
# succeeds is printed before the done line (scripts/ci-done.py says GREEN or
# FAILED there). For a shell condition, pass `sh -c '...'`. Put the failure in the condition too, or a crash waits until the
# deadline: -- grep -qE '^(done|FAILED)|Traceback' run.log
#
# --gone runs `pgrep -f PATTERN` and leaves out this script and the shells that
# started it: their command lines hold PATTERN too (Claude Code runs a command as
# `zsh -c '... <command>'`), and a plain `pgrep -f` loop never ends.
#
# Exit 0 when the condition holds, 124 at the deadline (as timeout(1) does), 2 for
# a usage error. The last line says which, and after how long.
set -u

usage() {
    sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//' >&2
    exit 2
}

seconds() {
    [[ $1 =~ ^([0-9]+)([smh]?)$ ]] || return 1
    local n=$((10#${BASH_REMATCH[1]}))
    case ${BASH_REMATCH[2]} in
    m) echo $((n * 60)) ;;
    h) echo $((n * 3600)) ;;
    *) echo "$n" ;;
    esac
}

[ $# -ge 2 ] || usage
deadline=$1
limit=$(seconds "$deadline") || usage
shift
every=10
if [ "$1" = --every ]; then
    [ $# -ge 2 ] || usage
    every=$(seconds "$2") || usage
    [ "$every" -gt 0 ] || usage
    shift 2
fi

mode=$1
case $mode in
--)
    shift
    [ $# -ge 1 ] || usage
    what="$*"
    found=$(mktemp "${TMPDIR:-/tmp}/wait-for.XXXXXX") || exit 2
    trap 'rm -f "$found"' EXIT
    ;;
--pid)
    [ $# -eq 2 ] || usage
    pid=$2
    case $pid in *[!0-9]* | '') usage ;; esac
    what="process $pid to end"
    ;;
--gone)
    [ $# -eq 2 ] || usage
    pattern=$2
    what="no process matching '$pattern'"
    # This script and every process above it: their command lines can hold PATTERN.
    mine=" $$ "
    p=$$
    while [ "${p:-1}" -gt 1 ]; do
        p=$(ps -o ppid= -p "$p" 2>/dev/null | tr -d ' ')
        [ -n "$p" ] && mine="$mine$p "
    done
    found=$(mktemp "${TMPDIR:-/tmp}/wait-for.XXXXXX") || exit 2
    trap 'rm -f "$found"' EXIT
    ;;
*) usage ;;
esac

holds() {
    case $mode in
    --) "$@" >"$found" 2>/dev/null ;;
    --pid)
        # Gone, or a zombie (it ended; its parent has not read its status yet).
        local stat
        stat=$(ps -o stat= -p "$pid" 2>/dev/null) || return 0
        case $stat in Z*) return 0 ;; esac
        return 1
        ;;
    --gone)
        # Into a file, not $(...): a subshell is a copy of this script, PATTERN and all.
        pgrep -f -- "$pattern" >"$found"
        local p
        while read -r p; do
            case $mine in *" $p "*) ;; *) return 1 ;; esac
        done <"$found"
        return 0
        ;;
    esac
}

# $SECONDS counts whole seconds of the clock, so SECONDS - start can be 1 when a few
# milliseconds have passed (start late in one second, check early in the next). Bash
# 3.2 (macOS) has no finer clock. Count 1 s less: the wait gives up after the full
# deadline, up to 1 s late, never early.
start=$SECONDS
while :; do
    if holds "$@"; then
        [ "$mode" = -- ] && cat "$found"
        echo "wait-for: done after $((SECONDS - start)) s: $what"
        exit 0
    fi
    left=$((limit - (SECONDS - start) + 1))
    if [ "$left" -le 0 ]; then
        echo "wait-for: gave up at the deadline ($deadline): $what"
        exit 124
    fi
    sleep $((every < left ? every : left))
done
