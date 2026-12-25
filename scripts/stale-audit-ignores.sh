#!/usr/bin/env bash
# Fails when .cargo/audit.toml ignores an advisory that `cargo audit` no longer reports.
set -euo pipefail
cd "$(dirname "$0")/.."

ignored=$(grep -vE '^\s*#' .cargo/audit.toml | grep -oE 'RUSTSEC-[0-9]{4}-[0-9]{4}' || true)
[ -n "$ignored" ] || exit 0

# cargo-audit reads .cargo/audit.toml from the working directory; elsewhere it ignores
# nothing. It exits 1 when it finds something.
lock=$PWD/Cargo.lock
found=$(cd "$(mktemp -d)" && cargo audit --json --file "$lock") || true
grep -q '"vulnerabilities"' <<<"$found" || { echo "cargo audit gave no report" >&2; exit 1; }

stale=0
for id in $ignored; do
    if ! grep -q "$id" <<<"$found"; then
        echo "::error file=.cargo/audit.toml::$id is ignored, and Cargo.lock no longer has it"
        stale=1
    fi
done
exit $stale
