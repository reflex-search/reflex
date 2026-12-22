#!/usr/bin/env bash
# Clippy and tests inside the agent's loop: a Claude Code Stop / SubagentStop hook
# (.claude/settings.json).
#
# 9532a02 fixed 27 clippy errors in 7 binders that an agent wrote and nobody
# checked until CI. Here, when an agent ends its turn with uncommitted changes,
# this runs
#   cargo clippy --all-targets -- -D warnings   (the CI step; ~5 s after a lib edit)
#   cargo test --lib                            (~35 s to build after a lib edit, 6 s to run)
#   cargo test --test X                         (each changed tests/X.rs)
# and on a failure exits 2: Claude Code sends stderr to the agent and the agent
# keeps working. The full suite (~4 min) stays in CI.
#
# It runs once per set of changes: the fingerprint of each run is kept in the
# worktree's git directory, and the same changes are not checked twice. So an
# agent told of a failure may stop if it changes nothing more (it may be asking
# the user for help); any further change is checked again.
#
# Exit 0 is not always a pass, so each exit 0 prints one line that says what it is
# (class I: silence on a failure already reported was read as a pass). The failure is
# a JSON `systemMessage`, which Claude Code shows the user.
#
# Changes under .context/, .claude/ and benches/efficacy/ (notes and Python) do
# not count. Not a git repository, or no change → exit 0 at once.
# Skip it for one session: REFLEX_AGENT_CHECK=0.
set -uo pipefail

not_checked() {
    echo "agent check: not run: $1"
    exit 0
}

[ "${REFLEX_AGENT_CHECK:-1}" = 0 ] && not_checked "REFLEX_AGENT_CHECK=0"

input=$(cat)

# The session's directory, from the hook input when it says.
cwd=$(printf '%s' "$input" | sed -n 's/.*"cwd"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p')
[ -n "$cwd" ] && [ -d "$cwd" ] && cd "$cwd"
root=$(git rev-parse --show-toplevel 2>/dev/null) || not_checked "not a git repository"
cd "$root" || not_checked "cannot enter $root"

scope=(-- . ':(exclude).context' ':(exclude).claude' ':(exclude)benches/efficacy')

changed=$(git status --porcelain=v1 --untracked-files=all "${scope[@]}")
[ -z "$changed" ] && not_checked "no uncommitted change to check"

state=$(git rev-parse --git-path reflex-agent-check)
mkdir -p "$state" || not_checked "cannot write $state"

fingerprint=$(
    {
        git rev-parse HEAD 2>/dev/null
        git diff HEAD --binary "${scope[@]}"
        git ls-files --others --exclude-standard -z "${scope[@]}" |
            while IFS= read -r -d '' f; do
                printf '%s %s\n' "$f" "$(git hash-object -- "$f")"
            done
    } | git hash-object --stdin
)

if [ "$(cat "$state/pass" 2>/dev/null)" = "$fingerprint" ]; then
    echo "agent check: passed before on these same changes"
    exit 0
fi
# This failure was already reported: let the agent stop. No loop, and no repeat on
# later turns when the user chose to leave it. `fail` holds the fingerprint, then the
# command that failed.
if [ "$(sed -n 1p "$state/fail" 2>/dev/null)" = "$fingerprint" ]; then
    printf '{"systemMessage": "Agent check: NOT passed. Already reported on these same changes: %s"}\n' \
        "$(sed -n 2p "$state/fail")"
    exit 0
fi

log="$state/log"
fail() {
    printf '%s\n' "$fingerprint" "$1" >"$state/fail"
    {
        echo "Agent check failed: $1"
        echo
        if grep -q '^failures:$' "$log"; then
            # A test run: the panics and the names of the failed tests.
            sed -n '/^failures:$/,$p' "$log" | head -n 80
        elif grep -q '^error' "$log"; then
            # Compiler and clippy errors, without the warnings around them.
            awk '/^error/ {p = 1} /^warning/ {p = 0} p {print} /^$/ {p = 0}' "$log" | head -n 80
        else
            tail -n 80 "$log"
        fi
        echo
        echo "Fix it before you finish. (scripts/agent-check.sh, a Stop hook in .claude/settings.json; full log: $log)"
    } >&2
    exit 2
}

cargo clippy --all-targets --quiet -- -D warnings >"$log" 2>&1 ||
    fail "cargo clippy --all-targets -- -D warnings"
cargo test --lib --quiet >"$log" 2>&1 || fail "cargo test --lib"

# Integration test files changed or added: tests/X.rs → cargo test --test X.
for t in $(printf '%s\n' "$changed" | sed -n 's|^.. \(.* -> \)\{0,1\}tests/\([^/]*\)\.rs$|\2|p' | sort -u); do
    [ -f "tests/$t.rs" ] || continue
    cargo test --quiet --test "$t" >"$log" 2>&1 || fail "cargo test --test $t"
done

echo "$fingerprint" >"$state/pass"
rm -f "$state/fail"
echo "agent check: passed"
