#!/usr/bin/env bash
# Puts Reflex 2.0.3 at target/rfx-2.0.3 for tests/incremental_cross_version.rs (x86_64 Linux).
set -euo pipefail
cd "$(dirname "$0")/.."
out=target/rfx-2.0.3
mkdir -p target
curl -fsSL --retry 3 -o "$out" \
    https://github.com/reflex-search/reflex/releases/download/v2.0.3/rfx-search-x86_64-unknown-linux-gnu
echo "75a42a6252593e7635a777cf38f47a68483178c31d254d55043d25950876edd3  $out" | sha256sum --check --quiet
chmod +x "$out"
"$out" --version
