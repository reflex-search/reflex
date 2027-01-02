#!/bin/sh
# Is the `rfx` on PATH a working install? (.github/workflows/install.yml)
#
#   scripts/check-install.sh [version]
#
# Checks the version, then indexes a two-line project: a text search, a symbol
# search (tree-sitter) and `refs`.
set -eu
want="${1:-}"

got="$(rfx --version)"
echo "$got ($(command -v rfx))"
if [ -n "$want" ] && [ "$got" != "rfx $want" ]; then
    echo "FAIL: expected rfx $want" >&2
    exit 1
fi

dir="$(mktemp -d)"
cd "$dir"
printf 'def greet():\n    return 1\n\ngreet()\n' > app.py
rfx query greet --count
rfx query greet --symbols | grep -q app.py || { echo "FAIL: no symbol result" >&2; exit 1; }
rfx refs greet --count
rfx refs greet | grep -q app.py || { echo "FAIL: no references" >&2; exit 1; }
echo OK
