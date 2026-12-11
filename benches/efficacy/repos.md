# Efficacy Corpus — Pinned Repositories

The efficacy experiment ([REF-176](/REF/issues/REF-176)) runs every task against a
repository **pinned at a fixed commit SHA** so ground truth is stable across all
replicate trials and all arms. This file is the authoritative pin list and the fetch
recipe. Every `repo_sha` in `tasks/*.yaml` MUST match a SHA below.

> **Corpus scope (CEO-locked).** The [REF-176 plan](/REF/issues/REF-176#document-plan)
> locks the corpus to three Rust repositories: the Reflex repo (thin-slice backbone),
> plus `BurntSushi/ripgrep` and `tokio-rs/tokio` for the full run. This supersedes the
> original REF-178 "4–6 polyglot repos" wording. A polyglot/large-monorepo expansion
> (for a genuine cross-*language* category) remains a possible follow-up but is not in
> the locked scope.
>
> **Multi-language keys (2026-11-23).** `fzf` (Go), `hono` (TypeScript) and `click`
> (Python) are added for `.context/MULTI_LANGUAGE_PLAN.md`: offline keys for the binder
> and the tests walk in those languages. The Rust sessions are unchanged.

## Pinned repositories

| id        | Repository              | Pin (tag)      | Commit SHA                                 | Size / character |
|-----------|-------------------------|----------------|--------------------------------------------|------------------|
| `reflex`  | this repository         | `main`@bump    | `d2935f48f5abea2a76b479040a23478155be9bb0` | Rust, mid-size; the codebase we own — ground truth manually verifiable. Thin-slice repo. |
| `ripgrep` | `BurntSushi/ripgrep`    | `14.1.1`       | `4649aa9700619f94cf9c66876e9549d83420e16c` | Rust, small/medium, well-understood multi-crate workspace; trigram-friendly. |
| `tokio`   | `tokio-rs/tokio`        | `tokio-1.46.1` | `ab3ff69cf2258a8c696b2dca89a2cef4ff114c1c` | Rust, medium, async; non-trivial symbol graph — stresses dependency/symbol resolution. |
| `delta`   | `dandavison/delta`      | `0.21.2`       | `c3962afd01ec627fdadff6422a46e88c72b9f3b4` | Rust, small (35k lines, 551 unit tests), config-driven. Held-out corpus for the `--tests` walk only (2026-11-22): no rule was tuned on it. |
| `fzf`     | `junegunn/fzf`          | `v0.75.0`      | `c7bf2b8eea25952dd257a466c0afa72faae206fb` | Go, 27k lines, 294 unit tests (3.7 s), option-driven like delta. Multi-language keys (`ml_keys.py`, 2026-11-23). |
| `hono`    | `honojs/hono`           | `v4.13.21`     | `9075031ea46533ae3b6e5b6c11f8333d67a7d6c2` | TypeScript, 27k lines, 5,137 vitest tests (11 s; `src/`). Multi-language keys. |
| `click`   | `pallets/click`         | `8.5.1`        | `cf19179e8e2fd54c601378cec9e0d21bb12b6fb1` | Python, 12.7k lines, 2,434 pytest tests (4.8 s; `tests/`). Multi-language keys. |
| `rich`    | `Textualize/rich`       | `v15.0.0`      | `6ac483cbea39cab124dfd3483bba70ffafb71050` | Python, 38.5k lines in `rich/` (data tables included), 956 pytest tests (4.0 s; `tests/`). Second Python corpus (2026-12-08): held out from every Python rule tuned on click. The keys' venv pins pygments 2.19.2 and markdown-it-py 3.0.0 (`poetry.lock`); newer ones fail 8 rendering tests. |
| `jsoup`   | `jhy/jsoup`             | `jsoup-1.24.1` | `5e3c2843106967cba8ac1b12e6f821518fb2f5d2` | Java, 65.8k lines, ~2,000 JUnit 5 tests (`src/test/java`). Multi-language keys, step 6 (2026-11-25). |
| `kotlinpoet` | `square/kotlinpoet` | `2.4.0` | `97e504bbcece8100b653c5d7d7cd1bba0a55b0b3` | Kotlin Multiplatform (JVM target), 9.0k lines of main code, 1,006 JUnit 4 tests (`kotlinpoet/src/jvmTest`). Multi-language keys, step 6b (2026-11-26). |
| `yamldotnet` | `aaubry/YamlDotNet` | `v18.1.0` | `748334a8fa7c227740018b284b71ad95cc6b7fc7` | C#, 30.4k lines of main code (`YamlDotNet/`), 969 xUnit 2.9 tests (`YamlDotNet.Test`; the 2 `ConformsWithYamlSpec` theories need the `yaml-test-suite` submodule and are don't-care). Multi-language keys, step 6c (2026-11-26). |
| `commonmark` | `thephpleague/commonmark` | `2.10.10` | `3e956235b26ea34ea721a302e27eae9a32cb9ef0` | PHP, 21.5k lines of main code (`src/`), 4,712 PHPUnit 13 tests with data sets (`tests/unit`, `tests/functional`; `tests/phpstan`, `tests/benchmark`, `tests/pathological` are don't-care). Multi-language keys, step 6d (2026-11-27). |
| `liquid` | `Shopify/liquid` | `v5.14.0` | `4e39ae4cc3da73921923c0669e0fc84a66b2f696` | Ruby, 7.1k lines of main code (`lib/`), 1,062 minitest 5.25.4 tests (0.5 s; `test/integration`, `test/unit`). Multi-language keys, step 6e (2026-11-28). |
| `nghttp2` | `nghttp2/nghttp2` | `v1.71.0` | `80dcb8140af050fac91a7e6af4fc6dd013404bd1` | C, 34.9k lines of library code (`lib/`), 202 munit tests (0.04 s; `tests/`, two binaries; munit is a submodule, not in the corpus). Multi-language keys, step 6f (2026-11-29). |
| `leveldb` | `google/leveldb` | `1.23-94-g2946558` | `29465588d3dfdc80fba5e198037582b8fdb5dd60` | C++, 20.1k lines of library code (`db/`, `table/`, `util/`, `helpers/`, `include/`, `port/`), gtest tests (one `leveldb_tests` binary and `env_posix_test`; googletest is a submodule, not in the corpus). Multi-language keys, step 6g (2026-11-29). |
| `zigimg` | `zigimg/zigimg` | `zigimg_zig_0.17.0-32-g319e40d` | `319e40dffb06d2873f68072dd8a8170f34654f7f` | Zig 0.17, 38.7k lines (`src/` 1,005 functions), 526 `test` blocks in `src/` and `tests/` (523 pass, 3 skip; fixtures from `zigimg/test-suite`, not in the corpus). Multi-language keys, step 6h (2026-11-29). |
| `gin`     | `gin-gonic/gin`         | `v1.12.0`      | `73726dc606796a025971fe451f0aa6f1b9b847f6` | Go, 23.7k lines with tests, one module. Second Go corpus for step 3 (2026-11-24): `--at` keys blind, tests keys scored once blind, then tuned on. |

### Notes on the `reflex` pin

- The pinned SHA `d2935f4` is the tip of `main` (`chore: bump version`). The efficacy
  branch (`feature/mcp-efficacy-tests`) adds only files under `benches/efficacy/` and
  `.context/` on top of it, so **`src/`, `tests/`, `Cargo.toml`, and `Cargo.lock` are
  byte-identical** between `main@d2935f4` and the working branch. Ground truth authored
  against the working tree is therefore valid for the pinned SHA. Verified with:
  `git diff --stat d2935f48f5abea2a76b479040a23478155be9bb0 HEAD -- src tests Cargo.toml Cargo.lock` (empty).

## Fetch instructions

External repos are cloned on demand into `benches/efficacy/corpus/<id>` (gitignored —
never committed). The validator ([`validate.py`](./validate.py)) fetches automatically,
but you can prepare them manually:

```bash
cd benches/efficacy
mkdir -p corpus

# ripgrep @ 14.1.1
git clone --filter=blob:none https://github.com/BurntSushi/ripgrep.git corpus/ripgrep
git -C corpus/ripgrep checkout 4649aa9700619f94cf9c66876e9549d83420e16c

# tokio @ 1.46.1
git clone --filter=blob:none https://github.com/tokio-rs/tokio.git corpus/tokio
git -C corpus/tokio checkout ab3ff69cf2258a8c696b2dca89a2cef4ff114c1c

# delta @ 0.21.2 (tests walk held-out only). Its libgit2 build needs zlib headers:
# on NixOS export C_INCLUDE_PATH / LIBRARY_PATH from `nix build nixpkgs#zlib.dev nixpkgs#zlib`.
git clone --filter=blob:none https://github.com/dandavison/delta.git corpus/delta
git -C corpus/delta checkout c3962afd01ec627fdadff6422a46e88c72b9f3b4

# Multi-language keys (.context/MULTI_LANGUAGE_PLAN.md step 0). The key work copies in
# $COMPILER_KEYS_WORK need the dependencies: `pnpm install --frozen-lockfile` (hono),
# `uv venv .venv && uv pip install -p .venv -e . pytest` (click).
git clone --filter=blob:none https://github.com/junegunn/fzf.git corpus/fzf
git -C corpus/fzf checkout c7bf2b8eea25952dd257a466c0afa72faae206fb
git clone --filter=blob:none https://github.com/honojs/hono.git corpus/hono
git -C corpus/hono checkout 9075031ea46533ae3b6e5b6c11f8333d67a7d6c2
git clone --filter=blob:none https://github.com/pallets/click.git corpus/click
git -C corpus/click checkout cf19179e8e2fd54c601378cec9e0d21bb12b6fb1
git clone --filter=blob:none https://github.com/gin-gonic/gin.git corpus/gin
git -C corpus/gin checkout 73726dc606796a025971fe451f0aa6f1b9b847f6
# Java (step 6): JDK 21 at /scratch/cache/jdk21 and Maven at /scratch/cache/maven; the
# keys run `mvn -o test` with -Dmaven.repo.local=/scratch/cache/m2 (fill it once online).
# Arm L: JDT.LS 1.63.0 from download.eclipse.org/jdtls/milestones/1.63.0 in
# /scratch/cache/jdtls, run by plugins/lsp-java/bin/jdtls on JDK 25 (1.63 needs 25).
git clone --filter=blob:none https://github.com/jhy/jsoup.git corpus/jsoup
git -C corpus/jsoup checkout 5e3c2843106967cba8ac1b12e6f821518fb2f5d2

# kotlinpoet @ 2.4.0 (step 6b). Keys need JDK 21 and the Gradle wrapper (9.7.1), run once
# online to fill GRADLE_USER_HOME=/scratch/cache/gradle (ml_keys.py runs it --offline).
git clone --filter=blob:none https://github.com/square/kotlinpoet.git corpus/kotlinpoet
git -C corpus/kotlinpoet checkout 97e504bbcece8100b653c5d7d7cd1bba0a55b0b3

# yamldotnet @ v18.1.0 (step 6c). Keys need the .NET 10 SDK (10.0.403; on NixOS
# `nix build nixpkgs#dotnet-sdk_10`, with DOTNET_ROOT set to its share/dotnet); the
# first build restores the NuGet packages online.
git clone --filter=blob:none https://github.com/aaubry/YamlDotNet.git corpus/yamldotnet
git -C corpus/yamldotnet checkout 748334a8fa7c227740018b284b71ad95cc6b7fc7
# Arm L's csharp-ls (plugins/lsp-csharp/bin/csharp-ls runs it on that SDK). 0.29.0's
# package has no DotnetToolSettings.xml and does not install. The server needs the
# restored obj/ of a first build (ml_keys.py tests makes one); a trial's copy keeps it.
dotnet tool install csharp-ls --version 0.28.0 --tool-path /scratch/cache/csharp-ls

# commonmark @ 2.10.10 (step 6d). Keys need PHP 8.5 (8.5.12) and Composer (2.11.1):
# `composer install` in the work copy (COMPILER_KEYS_WORK/commonmark) fetches the dev
# packages online (PHPStan 2.3.7, PHPUnit 13.4.8, nikic/php-parser 5.9.0). The trial
# corpus has no vendor/. ml_keys.py writes rfx-bootstrap.php and phpunit.rfx.xml there.
git clone --filter=blob:none https://github.com/thephpleague/commonmark.git corpus/commonmark
git -C corpus/commonmark checkout 3e956235b26ea34ea721a302e27eae9a32cb9ef0
# Arm L's intelephense (plugins/lsp-php; runner.py puts PHP_LSP_BIN on PATH).
npm install -g --prefix /scratch/cache/npm-php intelephense@1.18.5

# liquid @ v5.14.0 (step 6e). Keys need Ruby 3.4.12 and the gems lru_redux and stackprof
# in GEM_HOME=/scratch/cache/ruby-gems (ml_keys.py runs one traced minitest run with
# ml/rb/rfx_probe.rb; ml/rbkeys.rb reads the defs with Prism 1.5.3).
git clone --filter=blob:none https://github.com/Shopify/liquid.git corpus/liquid
git -C corpus/liquid checkout 4e39ae4cc3da73921923c0669e0fc84a66b2f696
nix build nixpkgs#ruby_3_4 -o /scratch/cache/ruby
# Arm L's ruby-lsp 0.26.3 (plugins/lsp-ruby/bin/ruby-lsp runs it with an empty Gemfile:
# liquid has no Gemfile.lock, and without one the server stops).
nix build nixpkgs#ruby-lsp -o /scratch/cache/ruby-lsp

# nghttp2 @ v1.71.0 (step 6f). The corpus has no submodules. The key work copy has the
# munit submodule (tests/munit); ml_keys.py builds it with GCC 16.2 (-finstrument-functions
# and ml/c/rfx_probe.c) in /scratch/cache/compiler-keys/nghttp2-build, and ml/ckeys.py
# reads clang 21.1.8's JSON AST of every file in that build's compile_commands.json.
git clone --filter=blob:none https://github.com/nghttp2/nghttp2.git corpus/nghttp2
git -C corpus/nghttp2 checkout 80dcb8140af050fac91a7e6af4fc6dd013404bd1
git clone corpus/nghttp2 /scratch/cache/compiler-keys/nghttp2
git -C /scratch/cache/compiler-keys/nghttp2 checkout 80dcb8140af050fac91a7e6af4fc6dd013404bd1
git -C /scratch/cache/compiler-keys/nghttp2 -c protocol.file.allow=always submodule update --init tests/munit
# Arm L's clangd 21.1.8 (plugins/lsp-c/bin/clangd writes a compile database for the
# trial's tree). It reads the headers the build generates and munit from one directory.
nix build nixpkgs#clang-tools -o /scratch/cache/clang-tools
mkdir -p /scratch/cache/lsp-c/include/nghttp2 /scratch/cache/lsp-c/include/munit
cp /scratch/cache/compiler-keys/nghttp2-build/config.h /scratch/cache/lsp-c/include/
cp /scratch/cache/compiler-keys/nghttp2-build/lib/includes/nghttp2/nghttp2ver.h /scratch/cache/lsp-c/include/nghttp2/
cp /scratch/cache/compiler-keys/nghttp2/tests/munit/munit*.h /scratch/cache/lsp-c/include/munit/

# leveldb @ 2946558 (step 6g). The corpus has no submodules. The key work copy has
# googletest (third_party/googletest @ a35bc7693c117a048152beeb34f6aac354b9423f);
# ml_keys.py builds leveldb_tests and env_posix_test with GCC 16.2 (-O0
# -finstrument-functions, linked with ml/cpp/rfx_probe.cc, a gtest listener) in
# /scratch/cache/compiler-keys/leveldb-build, and ml/cppkeys.py reads clang 21.1.8's JSON
# AST of every C++ file in that build's compile_commands.json.
git clone --filter=blob:none https://github.com/google/leveldb.git corpus/leveldb
git -C corpus/leveldb checkout 29465588d3dfdc80fba5e198037582b8fdb5dd60
git clone corpus/leveldb /scratch/cache/compiler-keys/leveldb
git -C /scratch/cache/compiler-keys/leveldb checkout 29465588d3dfdc80fba5e198037582b8fdb5dd60
git -C /scratch/cache/compiler-keys/leveldb -c protocol.file.allow=always submodule update --init third_party/googletest
# Arm L's clangd reads the generated port/port_config.h and the googletest / googlemock
# headers from here (plugins/lsp-c/bin/clangd, C++ mode).
mkdir -p /scratch/cache/lsp-c/include-leveldb/port
cp /scratch/cache/compiler-keys/leveldb-build/include/port/port_config.h /scratch/cache/lsp-c/include-leveldb/port/
cp -r /scratch/cache/compiler-keys/leveldb/third_party/googletest/googletest/include/gtest /scratch/cache/lsp-c/include-leveldb/
cp -r /scratch/cache/compiler-keys/leveldb/third_party/googletest/googlemock/include/gmock /scratch/cache/lsp-c/include-leveldb/

# zigimg @ 319e40d (step 6h). The tests read their fixtures from ../test-suite
# (zigimg/test-suite @ 997649be83577df3320cd4a6e7031b81fa2241c7, beside the key work
# copy). ml_keys.py builds ml/zig/zigdefs and the tests with Zig 0.17.1 in
# /scratch/cache/compiler-keys/zigimg-build (`plain/`: the callers key's Debug binary;
# `probe/`: the probed copy with ml/zig/rfx_runner.zig); ml/zigkeys.py reads the DWARF
# with pyelftools 0.33.
nix build nixpkgs#zig -o /scratch/cache/zig-0.17   # zig 0.17.1; arm L: nixpkgs#zls -o /scratch/cache/zls-0.17 (ZLS 0.17.0)
python3 -m venv /scratch/cache/py-elf && /scratch/cache/py-elf/bin/pip install pyelftools==0.33
git clone --filter=blob:none https://github.com/zigimg/zigimg.git corpus/zigimg
git -C corpus/zigimg checkout 319e40dffb06d2873f68072dd8a8170f34654f7f
git clone corpus/zigimg /scratch/cache/compiler-keys/zigimg
git -C /scratch/cache/compiler-keys/zigimg checkout 319e40dffb06d2873f68072dd8a8170f34654f7f
git clone https://github.com/zigimg/test-suite.git /scratch/cache/compiler-keys/test-suite
git -C /scratch/cache/compiler-keys/test-suite checkout 997649be83577df3320cd4a6e7031b81fa2241c7
```

For the `reflex` repo, the corpus checkout is this repository itself at `d2935f4`; the
validator resolves it via a `git worktree` at the pinned SHA (falling back to the
current checkout when `src/` is confirmed identical). See `validate.py --help`.

### Verifying a pin

```bash
git -C corpus/ripgrep rev-parse HEAD   # -> 4649aa9700619f94cf9c66876e9549d83420e16c
git -C corpus/tokio   rev-parse HEAD   # -> ab3ff69cf2258a8c696b2dca89a2cef4ff114c1c
```

## Why these SHAs

- **Tagged releases**, not arbitrary commits — reproducible and easy to audit.
- ripgrep `14.1.1` and tokio `1.46.1` are the latest stable releases at corpus-freeze
  time (2026-07-02), so the code is representative of what an agent would search today.
- Annotated-tag SHAs are the **dereferenced commit** (`^{}`) objects, i.e. the actual
  tree a `checkout` lands on.
