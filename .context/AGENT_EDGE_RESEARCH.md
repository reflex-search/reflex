# Agent edge research

Measurements for `.context/AGENT_EDGE_PLAN.md`. Every number carries the date and the
Reflex version. The baselines of task 0.6 go here too.

## Install smoke test (task 1.5, 2026-11-10, reflex-search 2.3.1 from npm)

Script: `scripts/install-smoke.sh [image] [npm-spec]` (`PLUGINS=1` adds the Claude Code
plugins). The repository is mounted read-only and cloned twice (451 tracked files) as
the corpus. Host: x86_64, Docker 29.9.2.

### `node:24-bookworm` (Debian 12, Node 24.22.2, npm 11.19.1)

| Step | Time |
| --- | --- |
| `npm install -g reflex-search` (downloads the binary in `postinstall`) | 5.88 s |
| First CLI query `rfx query update_if_stale --count` (builds the index) | 1.08 s (engine 783 ms) |
| Second CLI query (fresh index) | 0.29 s (engine 29 ms) |
| First MCP call on a clone with no index (`initialize` + `search_code` count) | 1.02 s |
| Second MCP call (fresh index, new `rfx mcp` process) | 0.37 s |
| `npm install -g @anthropic-ai/claude-code` (2.1.322) | 11.99 s |
| `claude plugin marketplace add /src` + `install reflex@reflex` + `install reflex-mcp@reflex` | 2.08 s |

Manual steps: none beyond the commands. No `rfx index`: the first query and the first
MCP call each built the index. The plugin commands need no login. `claude mcp list`
showed `plugin:reflex-mcp:reflex: rfx mcp - ✔ Connected`. Not tested:
`claude plugin marketplace add reflex-search/reflex` (reads GitHub; the marketplace
is only on `feat/agent-edge-phase1` until it is merged).

### Findings

1. **The npm `rfx` is a Node wrapper (`run-rfx.js`): +~240 ms on every call.** Same
   container, fresh index, 3 runs each:

   | | `rfx --version` | `rfx query update_if_stale --count` |
   | --- | --- | --- |
   | npm wrapper (`/usr/local/bin/rfx`) | 244–258 ms | 270–343 ms |
   | native (`node_modules/.bin_real/rfx`) | 6–18 ms | 26–59 ms |

   For the MCP route it is paid once per server start. For the skill route (arm S) it
   is paid on every Bash call: latency, not tokens.
2. **The shell installer gives the native binary.**
   `curl --proto '=https' --tlsv1.2 -LsSf https://github.com/reflex-search/reflex/releases/download/v2.3.1/reflex-search-installer.sh | sh`:
   2.54 s, `rfx --version` 10 ms. One manual step: `~/.cargo/bin` must be on `PATH`
   (the installer says `source $HOME/.cargo/env`). The `latest/download/` URL form
   works the same.
3. **npm 12 (12.2.2) blocks `postinstall`** with a warning
   (`npm install -g --allow-scripts=reflex-search` to allow it). `rfx` still works: the
   wrapper downloads the binary at the first run (1.83 s), then 0.22 s per run.
4. **Alpine (musl) fails.** `node:24-alpine`: `npm error Platform with type "Linux" and
   architecture "x64" is not supported by reflex-search.` The release has
   `*-unknown-linux-gnu` binaries only (`dist-workspace.toml` `targets`). `cargo install
   reflex-search` is the only route there. Fix: add `x86_64-unknown-linux-musl` and
   `aarch64-unknown-linux-musl` to the dist targets (needs a CI run to prove the C
   dependencies — tree-sitter grammars, bundled SQLite, zstd — build on musl).

   **Fixed (2026-11-10, 2.3.1 + branch):** both musl targets are in `dist-workspace.toml`.
   - `dist plan`: native runners (`ubuntu-22.04`, `ubuntu-22.04-arm`) with `musl-tools`.
   - Local build (`rust:1-bookworm` + `musl-tools`, rustc 1.99.1): 4 min 17 s, a
     `static-pie` binary of 41.8 MB.
   - In `node:24-alpine` (Alpine 3.24) it ran `rfx query --count` (index built, 800 ms),
     `rfx refs --count`, `rfx locations` and an MCP `find_references` call. Tree-sitter,
     SQLite and zstd all work.
   - The generated npm package (`dist build --artifacts=global`) reads the libc with
     `detect-libc`: musl → `*-unknown-linux-musl-dynamic` (the static tarball); a glibc
     older than the build's → `*-musl-static`. The shell installer has the same table.
   - Not tested: the CI build itself and an npm install from a real release (needs a tag).

## Phase 0: arm S (CLI + skill) vs Beager (MCP) vs A (Grep) — 2026-11-10

Branch `feat/agent-edge-phase1` at `56ac4e8` (rfx 2.3.1 + branch), Claude Code 2.1.318,
Sonnet 5.5 (`claude-sonnet-5-5`), `session_bench.py` investigate sessions (12 questions:
8 find-every-occurrence, 2 where-defined, 2 how-many-files), 1 trial per arm and corpus.
Results: `benches/efficacy/results-sessions/sonnet55-phase0-investigate/`.

Arm S (`runner.py`): no MCP server, `--plugin-dir plugins/reflex`, the built `rfx` first
on PATH, the tree indexed before the trial (as for the MCP arms). Slash commands stay on,
so Claude Code's ~20 bundled skills are listed too (deny rules do not hide them).

### The skill alone does not fire

Smoke session (reflex corpus, skill only, no hook): the `reflex:reflex` skill was listed
and `Skill` was allowed. The agent never invoked it: Grep for 12 of 12 questions,
accuracy 1.000, $0.154 (`results-sessions/sonnet55-skill-smoke-nohook/`). A skill
description does not pull a plain search away from a built-in tool.

Fix: a SessionStart hook in the `reflex` plugin (`plugins/reflex/hooks/`) prints the
routing rules (965 chars, later 1,037) when `rfx` is on PATH. Same session with the hook:
`rfx` for 13 of 13 searches, Grep 0, accuracy 1.000, $0.146.

### Results (cost = `total_cost_usd`; weighted = input + output + 0.1 cache read + 1.25 cache write)

| Arm | Corpus | Turns | Reflex calls | Grep calls | Weighted | Cost $ | Acc |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | reflex | 24 | 0 | 12 | 76,379 | 0.149 | 1.000 |
| A | ripgrep | 24 | 0 | 12 | 80,734 | 0.161 | 1.000 |
| A | tokio | 24 | 0 | 12 | 96,645 | 0.208 | 1.000 |
| Beager | reflex | 24 | 12 | 0 | 84,687 | 0.160 | 1.000 |
| Beager | ripgrep | 24 | 12 | 0 | 89,449 | 0.173 | 1.000 |
| Beager | tokio | 24 | 12 | 0 | 105,769 | 0.228 | 1.000 |
| S | reflex | 25 | 13 | 0 | 73,423 | 0.146 | 1.000 |
| S | ripgrep | 25 | 13 | 0 | 72,657 | 0.149 | 1.000 |
| S | tokio | 25 | 1 | 12 | 99,445 | 0.237 | 1.000 |

Ratios vs A (median of sessions): Beager weighted 1.11×, cost 1.07×; S weighted 0.96×,
cost 0.98×. Where S used `rfx` (reflex, ripgrep): weighted 0.90–0.96×, cost 0.93–0.98×,
and 0.86–0.92× Beager's cost.

Warm-up prefix (cache write + read): A 19,662 tokens, S 17,007, Beager 22,660.

### Why S fell back to Grep on tokio

The first call was `rfx locations spawn_named tokio/src/` → `error: unexpected argument
'tokio/src/' found`. The agent said "My `rfx` call failed on an argument error, so I
didn't retry it" and used Grep for the remaining 11 questions. The reflex smoke session
made the same mistake (`... --preview src`) but retried without the path. Fix: `rfx
query`, `rfx refs` and `rfx locations` take grep-style PATH arguments (2026-11-10).

### Reading

- On plain grep questions, S is at parity with Grep (0.96× weighted) and cheaper than
  MCP (Beager 1.11×): its fixed text is a 1 KB hook, not ~7.8 KB of instructions and
  schemas. This leans D2 toward CLI + skill + hook. Not a D5 clear win (≤0.85× cost):
  investigate questions are grep's home ground.
- Open: the tokio S session with PATH arguments; the `aware` sessions (code-only uses,
  where `rfx refs` should win); 1 trial each, so ±5 % is noise.

### Tokio re-run with PATH arguments (2026-11-10, `5434e5c`)

`results-sessions/sonnet55-phase0-tokio-s/`: `rfx` for 12 of 12 searches (8 ×
`rfx locations X tokio/src/`, 2 × `--symbols`, 2 × `--paths tokio/src/`), Grep 0,
accuracy 1.000, weighted 71,818 (A 96,645: 0.74×), $0.154 (A $0.208: 0.74×; Beager
$0.228). Run ~1 h after A and Beager, so its prompt-cache state may differ.

### Aware sessions (code-only uses), A vs S vs Beager (2026-11-10, `5434e5c`)

`results-sessions/sonnet55-phase0-aware/`, 12 questions per session (10 lists, 2 counts
of the uses of a name in code, with comment and string lines left out), 1 trial.

| Arm | Corpus | Reflex calls | Grep calls | Weighted | Cost $ | Acc |
| --- | --- | --- | --- | --- | --- | --- |
| A | reflex | 0 | 12 | 87,664 | 0.179 | 1.000 |
| A | ripgrep | 0 | 12 | 90,697 | 0.184 | 1.000 |
| A | tokio | 0 | 12 | 102,003 | 0.219 | 1.000 |
| Beager | reflex | 12 | 0 | 91,383 | 0.170 | 1.000 |
| Beager | ripgrep | 13 | 0 | 98,052 | 0.183 | 1.000 |
| Beager | tokio | 12 | 0 | 98,783 | 0.186 | 1.000 |
| S | reflex | 13 | 0 | 73,717 | 0.143 | 1.000 |
| S | ripgrep | 12 | 0 | 72,888 | 0.143 | 1.000 |
| S | tokio | 12 | 0 | 84,035 | 0.177 | 1.000 |

Ratios vs A: S weighted 0.82×, cost 0.80×; Beager weighted 1.04×, cost 0.95×. S used
`rfx refs` for every question (`--count` for the counts) and never re-checked with grep.
S vs Beager: 0.78–0.95× cost.

### Phase 0 reading so far (D2)

- The CLI route (skill + SessionStart hook) beats MCP on every session measured: same
  accuracy, 0.68–0.95× its cost. The fixed text is the difference (~1 KB hook vs ~7.8 KB
  of instructions and schemas on every call).
- Against Grep: parity on plain searches (investigate 0.93–0.98× cost where S stayed on
  `rfx`; 0.74× on the tokio re-run), and **0.80× cost on code-only questions** — under
  D5's 0.85× line for this workflow. D5 also needs the LSP arm (L) and 2 of 3 headline
  workflows; neither is measured yet.
- 1 trial per cell: treat ±5 % as noise. Accuracy is 1.000 everywhere, so the decision
  rests on cost.

## Phase 0: arm L (LSP) — 2026-11-10/11, Claude Code 2.1.318, Sonnet 5.5

Setup (`benches/efficacy/README.md`): `plugins/lsp-rust` (the official
`rust-analyzer-lsp` server entry) by `--plugin-dir`, `LSP` in `--allowedTools`, Grep
allowed, no Reflex. rust-analyzer 1.99.1. The corpora's crates were fetched into the
Cargo cache on copies first (`cargo metadata --offline` failed before: the LSP arm would
have had no workspace). Full `rust-analyzer analysis-stats` per corpus (the warm-up's
upper bound, wall time, not tokens): ripgrep 22 s, tokio 61 s, reflex 81 s.

| Arm | Session | Grep calls | LSP calls | Weighted | Cost $ | Acc |
| --- | --- | --- | --- | --- | --- | --- |
| A | tokio aware | 12 | 0 | 102,003 | 0.219 | 1.000 |
| L | tokio aware | 12 | 0 | 100,416 | 0.212 | 0.917 |
| Lnudge | tokio aware | 12 | 0 | 112,476 | 0.265 | 1.000 |
| S | tokio aware | 0 | 0 (12 `rfx refs`) | 84,035 | 0.177 | 1.000 |

- **L:** the `LSP` tool was in the session (init `tools`); its schema is deferred (the
  warm-up prefix equals arm A's, 19,664 tokens). The agent never loaded or called it.
- **Lnudge:** L plus 383 chars of system prompt ("prefer the LSP tool (workspaceSymbol,
  then findReferences or incomingCalls) over Grep"). Still Grep for 12 of 12. Its cost
  is inflated: the appended prompt changed the prefix (warm-up cache write 19,814,
  read 0).
- Possible reason, not checked: an LSP reference search needs a file position first
  (2–3 calls per question vs 1 grep), and tokio's `cfg(windows)` code is not analysed
  on Linux.
- Stopped after the two smoke sessions (the user approved 5 more each): on code-only
  questions an agent with LSP behaves like arm A. For D5, beating A on these
  workflows is beating L. L may still matter for `explain` (call hierarchy) and
  `impact` sessions (tasks 0.3, 0.4), which do not exist yet.

## Compiler answer keys: `explain` and `impact` sessions (tasks 0.3, 0.4) — 2026-11-11

`session_bench.py generate-compiled` (`benches/efficacy/compiler_keys.py`) writes one
`explain` and one `impact` session of 8 questions per corpus (reflex, ripgrep, tokio).
rustc 1.99.1 on Linux x86_64. Each probe adds `__impact_probe: u32` to one function in
a scratch copy (`/scratch/cache/compiler-keys/<repo>`), runs `cargo check` twice
(normal and `--profile test`), and restores the file. 1–3 s per probe once the target
dir is warm; a full run with the first build: about 7 min.

- **impact key:** every error primary-span line under the scope (E0061, E0593 for a
  function used as a value). 3–25 lines per question.
- **explain callers key:** the innermost fn around each error line. Callees key: the
  `name(` / `.name(` / `path::name(` calls in the body's code text, minus keywords,
  macros, capitalised names and locals. So `new`, `map` and `collect` are in it; the
  prompt says to list standard-library calls too.
- No arm's tool writes a key: not Reflex, not rust-analyzer, not grep.

What the compiler cannot see, and the filter for each (a question is dropped):

| Gap | Example | Filter |
| --- | --- | --- |
| `cfg` this host does not build | `globals`: calls in `tokio/src/signal/windows/sys.rs` | a code line naming the fn in a file outside cargo dep-info (`compiled_files`) |
| cargo skips units that need the failed crate | `instant_to_tick`: tokio's `lib test` unit needs the lib (dev-dependencies), so `runtime/time/tests/mod.rs:174` was never checked | a grep code line not in the key that is in test code or in another package. Test code: a `tests/` path, a `mod` under any `cfg` naming `test` (`#[cfg(all(test, not(loom)))]`; the first filter, `#[cfg(test)]` only, missed `from_histogram`'s calls in `histogram.rs:330`), or an out-of-line test module (`#[cfg(test)] mod testutil;`) |
| `macro_rules!` bodies are checked only where expanded | `output_mut` at `macros/try_join.rs:234` | the same, for lines in a macro body |
| `tokio_unstable` code | `task::Builder` | built with `RUSTFLAGS=--cfg tokio_unstable` (as tokio's CI) |

Hand check of the 48 questions kept: 34 have no grep code line outside the key. In the
other 14, every extra line is a different item with the same name (a field
`index_status`, `Interest::is_writable`, `Instant::checked_add` vs
`usize::checked_add`, `StandardImpl::trim_ascii_prefix`), a local of the same name
(`let haystack_builder`), or a `mod` / `use` line. Self-callers are wrappers of the same
name, not recursion: `StandardImpl::trim_ascii_prefix` calls `util::trim_ascii_prefix`,
`Wheel::next_expiration` calls `Level::next_expiration`,
`AsyncReadExt::read_to_string` calls `io::util::read_to_string`.

Name-based limits of the grader: callers and callees are graded as bare names (F1), so
two callers with one name count once.

## Phase 0: tokio `explain` + `impact`, arms A, S, L — 2026-11-11, Sonnet 5.5, 1 trial

Claude Code 2.1.318, rfx 2.3.1 (`17cd51d`), `results-sessions/sonnet55-phase0-compiled/`.
8 questions per session. Spend: $1.31 plus warm-ups.

| Arm | Session | Turns | rfx calls | Grep / grep calls | LSP calls | Weighted | Cost $ | Acc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | explain | 30 | 0 | 11 | 0 | 106,244 | 0.239 | 1.000 |
| A | impact | 24 | 0 | 9 | 0 | 79,182 | 0.178 | 1.000 |
| L | explain | 31 | 0 | 8 | 0 | 109,068 | 0.244 | 1.000 |
| L | impact | 24 | 0 | 10 | 0 | 84,612 | 0.194 | 1.000 |
| S | explain | 32 | 2 | 10 | 0 | 106,187 | 0.238 | 1.000 |
| S | impact | 25 | 8 | 5 | 0 | 95,444 | 0.219 | 1.000 |

Vs A: L 1.05× weighted and cost; S 1.10× weighted, 1.11× cost. One trial: within noise.

- **Key bugs found by the run, fixed before this table** (every arm lost the same
  points): `#[cfg(all(...))]` attributes put `cfg`, `all`, `not` in the callees key
  (`new_unnamed`), and a turbofish holding `()` hid `cast::<()>()` (`waker_ref`).
  `callees` now blanks attributes and reads turbofishes 3 levels deep.
  `detect_circular_dependencies` (`collect::<Result<Vec<_>, _>>`) and
  `async_trace_leaf` (`#[inline]`) keys changed too.
- **Same workflow in every arm:** read the function, search its name, read the hits to
  tell same-name items apart. No accuracy headroom: every arm 1.000.
- **L:** 0 LSP calls again (the schema is deferred; Grep is enough). L ≈ A on all four
  Phase 0 session kinds measured.
- **S fell back to shell grep in `explain`** after two `rfx refs` calls. `rfx refs
  waker_ref` named `current_thread/mod.rs:563` as "the definition"; the question was
  `util/wake.rs:35`. tokio has three `waker_ref` functions, and `refs` lists every
  use of the name. `rfx refs read_to_string` named a `mod` line. So `refs` gave the
  agent grep's work plus a wrong label, and it used `grep -rn` for the other 6
  questions. In `impact` it kept `rfx refs` (8 of 13 searches).
- **Reading for D5:** on these two workflows Reflex has no edge yet. The gap is the
  one the questions name: "uses of THIS definition", not "uses of this name". Candidate
  (Phase 2): `rfx refs X --at path:line`, binding each use to a definition by imports,
  `self.`/`Type::` qualifiers and the file's own items, with the unbound uses listed
  apart. Measure it on these sessions (keys are ready) before building more.

## `rfx refs X --at path:line`: uses of ONE definition, scored offline — 2026-11-11

rfx 2.3.1 + `src/bind.rs` (branch `feat/agent-edge-phase1`). No agent runs: scored on
compiler answer keys with `benches/efficacy/score_at.py`. MCP: `find_references` with
the hidden `at` parameter (unlisted, in `HIDDEN_PARAMS`).

**What it does.** `rfx refs X` lists every use of the NAME. `--at path:line` sorts each
of those lines into `This` (uses the definition at that line), `Other` (another item,
a local, a field, a module, a `std` or dependency type) or `Possible` (the rules
cannot tell). It prints the `This` lines, each with its caller (`[in f]`), and the
`Possible` lines apart. Rules, from the tree-sitter syntax tree only (no type
inference, no macro expansion, no trait resolution):

- `use` paths; `Self::` / `Type::` / `module::` qualifiers (with re-exports from an
  ancestor module); the file's own free fns and imports; locals, parameters, patterns.
- Method calls: the receiver's written type: `self`, a typed parameter or `let`,
  `Foo::new()` / `Foo::now() + d`, `self.field` (the struct's field type),
  `self.f[i]`, `for x in self.f.iter()`. A type that the file imports from `std` or
  from a package dependency (`Cargo.toml`) that is not a workspace crate cannot reach
  an inherent method here. A builder chain rooted in a dependency's type stays there.
- Unknown receiver: `This` only when the target is the only method with that name,
  else `Possible`. Item-level brace macros (`cfg_rt! { … }`) are opened up first.
- Rust only (`--at` on another language is an error).

**Scores** (F1 of the impact key's sites, `use` lines left out; callers = F1 of the
explain key's callers from `in`; plain = `rfx refs X` without `--at`):

| Set | Questions | plain F1 | `--at` F1 | exact plain / `--at` | callers F1 | Possible lines |
| --- | --- | --- | --- | --- | --- | --- |
| Tuning (tasks/sessions.json explain + impact; rules built on it) | 48 | 0.851 | 0.989 | 34 / 46 | 0.989 | 2 |
| Held-out 1, blind (first look) | 48 | 0.663 | 0.953 | 21 / 43 | 0.953 | 3 |
| Held-out 1 after its 4 general fixes (no longer blind) | 48 | 0.663 | 0.997 | 21 / 47 | 0.996 | 3 |
| Held-out 2, blind, after the fixes (`tasks/at_holdout_2.json`) | 48 | 0.734 | 0.951 | 22 / 42 | 0.965 | 18 |

Held-out 1 is 16 impact questions per corpus (tokio, ripgrep, reflex), the next
candidates after the tuning set (`holdout_keys.py`, `tasks/at_holdout_1.json`). Its blind misses and the fixes
(each a general rule, with a unit test, `type_origin_and_typed_self`):

- `if self.config.unicode { … }` inside `vec![…]`: the macro rule read the `if` block
  as call arguments. A call now needs a `(…)` token tree.
- `deadline.saturating_duration_since(..)` with `use std::time::Instant` (tokio has its
  own `Instant`): type origin from the file's imports.
- `decode_builder.encoding(..)….bom_sniffing(..)` (`encoding_rs_io`) and
  `TranslatorBuilder::new()….unicode(..)` (`regex_syntax`): dependency builder chains.
- `fn try_acquire_owned(self: Arc<Self>)`: a typed `self` was not seen as a method
  receiver, so every `.try_acquire_owned()` was `Other`.

Held-out 2 (the next 16 per corpus, built after the fixes, not tuned on) misses:
`as_u64` (5 false `This`: `id.as_u64()` on receivers of unknown type, the target is
the only project `as_u64`), `with_current` (6 uses all `Possible`, 0 `This`),
`path_is_symlink` (4 `Possible`), `sleep_until` (1 false `This`), `poll_write_priv`
(2 `Possible`). The unknown-receiver rule is the main source of error in both sets.

Left (documented limits): tokio `checked_add` on integer locals whose type is not
written (`last`, `tail.rx_cnt`; `This` because the target is the only project method
`checked_add`); a use inside `debug_assert!(…)` is `Possible`; `enter_runtime` from a
receiver of unknown type (`Possible`).

**Reading.** The plain name search is the problem the tokio `explain` run showed:
0.663 F1 on held-out names (21 of 48 exact), because common names (`storage`,
`pretty`, `unicode`) have many items. `--at` answers the question "uses of THIS
definition" at 0.95 F1 on two blind sets (0.99 on the tuning set), with 3 and 18
`Possible` lines in 48 questions. Next: a light live
run (tokio explain + impact, arm S with `--at` in the skill and hook) to see whether
agents use it and stop re-reading hits.

### Live run: arm S with `--at` in the skill and hook — 2026-11-11, Sonnet 5.5, 1 trial

`8eb8376`, Claude Code 2.1.318, `results-sessions/sonnet55-at/` (A copied from the
`sonnet55-phase0-compiled` run the same day). Spend: $0.41 plus a warm-up.

| Arm | Session | Turns | rfx calls | grep calls | Weighted | Cost $ | Acc |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | explain | 30 | 0 | 11 | 106,244 | 0.239 | 1.000 |
| A | impact | 24 | 0 | 9 | 79,182 | 0.178 | 1.000 |
| S | explain | 30 | 8 | 5 | 100,865 | 0.232 | 1.000 |
| S | impact | 21 | 8 | 3 | 77,048 | 0.180 | 1.000 |

S vs A: 0.96× weighted, 0.99× cost (was 1.10× / 1.11× without the flag in the text).
One trial: within noise.

- **0 of 16 `rfx refs` calls passed `--at`**, though the SessionStart hook text named
  it (checked in both transcripts) and every question gives the definition's
  `path:line`. The agent ran `rfx refs X tokio/src/`, then found each caller by hand
  (`awk 'NR<=339 && /fn /…'`, `grep -n "fn " file`): the `[in f]` that `--at` prints.
- S stayed on `rfx refs` in `explain` this time (8 calls; it fell back to grep after 2
  before). Reason unknown (one trial).
- **Reading:** a flag named once in the preamble is not found. Agents follow what a
  tool's own output tells them (the zero-result `hint` pattern). Candidate: when the
  name has more than one definition, `rfx refs X` (and `find_references`) lists them
  and says `pass --at PATH:LINE for the uses of one`; plain `rfx refs` could print
  `[in f]` for every use too.

### Live run 2: `definitions` + hint, `[in f]` on every use — 2026-11-11, Sonnet 5.5, 1 trial

`d1ae6dc`, `results-sessions/sonnet55-at2/` (A: the same-day `sonnet55-phase0-compiled`
run). Spend: $0.38 plus a warm-up.

| Arm | Session | Turns | rfx calls | grep calls | Weighted | Cost $ | Acc |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | explain | 30 | 0 | 11 | 106,244 | 0.239 | 1.000 |
| A | impact | 24 | 0 | 9 | 79,182 | 0.178 | 1.000 |
| S | explain | 26 | 8 | 0 | 82,366 | 0.197 | 1.000 |
| S | impact | 23 | 1 | 11 | 82,023 | 0.184 | 1.000 |

- **explain: 0.78× A's weighted tokens, 0.82× its cost.** One `rfx refs X tokio/src/`
  per question, then the answer: no grep, no `awk`/`grep -n "fn "` to find callers
  (the `[in f]` column answered that). Still 0 calls with `--at`: with the callers
  shown and the definitions listed, the agent did not need it.
- **impact: 1.04× weighted, 1.03× cost.** After one `rfx locations X --preview` the
  agent used `grep -rnw` for every other question (the routing line for "where does
  X occur" points at `locations`, which keeps comment lines; it then filtered with
  `grep -v`). Same as the first S run on impact? No: run 1 kept `rfx refs` (8 calls).
  One trial each: routing on impact varies between runs.
- **Reading:** first single-trial result under D5's 0.85× cost line on a headline
  workflow (explain). Needs more trials (A and S) before it counts.

### Explain confirmation: A and S, 2 more trials — 2026-11-11, Sonnet 5.5, `d1ae6dc`

`results-sessions/sonnet55-explain3/`. Spend: $0.84 plus warm-ups.

| Arm | Trial | Turns | rfx calls | grep calls | Weighted | Cost $ | Acc |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | 1 | 30 | 0 | 9 | 102,974 | 0.230 | 1.000 |
| A | 2 | 30 | 0 | 8 | 106,825 | 0.235 | 1.000 |
| S | 1 | 24 | 8 | 0 | 79,573 | 0.193 | 1.000 |
| S | 2 | 25 | 8 | 0 | 77,140 | 0.186 | 1.000 |

Pooled with the earlier same-day trial of each arm (3 vs 3): A $0.235, 105,348
weighted; S $0.192, 79,693 weighted. **S = 0.82× A's cost, 0.76× its weighted
tokens, accuracy 1.000 in all 6.** Spread is small (S $0.186–0.197, A $0.230–0.239).
Vs L (1 trial, $0.244, 0 LSP calls): 0.79×.

- Every S trial: Read the function, one `rfx refs X tokio/src/`, answer. No grep, no
  caller search by hand. The `[in f]` column and the `definitions` list do the work
  A does with grep plus reads. 0 calls with `--at` in 3 trials.
- **D5:** explain meets the cost line (≤0.85× at equal accuracy) vs A, and vs L on
  1 trial of L. Workflow 1 of the 2 needed. Not yet: Opus, other corpora (ripgrep,
  reflex have explain keys), impact (≈1.0×, routing varies).

### Explain on ripgrep and reflex: A and S, 1 trial — 2026-11-11, Sonnet 5.5, `d1ae6dc`

`results-sessions/sonnet55-explain-xrepo/`. Spend: $0.89 plus warm-ups.

| Corpus | Arm | Turns | rfx calls | grep calls | Weighted | Cost $ | Acc |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ripgrep | A | 33 | 0 | 10 | 110,459 | 0.239 | 0.993 |
| ripgrep | S | 25 | 8 | 1 | 73,994 | 0.182 | 0.984 |
| reflex | A | 30 | 0 | 8 | 101,227 | 0.246 | 1.000 |
| reflex | S | 27 | 8 | 1 | 88,774 | 0.223 | 1.000 |

Per corpus, S vs A cost: ripgrep 0.76×, reflex 0.91×, tokio 0.82× (3 vs 3).
**All explain trials pooled (5 vs 5, three corpora): S $0.981 vs A $1.189 = 0.83×
cost; accuracy S 0.997, A 0.999.**

- Accuracy: each arm lost points on one ripgrep question. A named two extra callees
  (`find_iter_at_in_context`). S named `matched` as a caller of `add_def`: the use at
  `types.rs:514` is inside a `macro_rules! matched` body, `rfx refs` printed no
  `[in f]` for it, the agent read the file and named the macro (the key leaves macro
  bodies out). Candidate: print `[in macro matched!]` for a line in a
  `macro_rules!` body.
- reflex is the weakest corpus (0.91×): `search_with_metadata` and
  `to_prompt_string` have many uses; S used one grep and more reads there.
- **D5 on explain:** 0.83× pooled at accuracy within 0.002 of A (one disputed
  macro caller). Below the 0.85× line, by a small margin; reflex alone is above it.

### Impact with the `--at` routing line: A and S, 1 trial — 2026-11-11, Sonnet 5.5, `f2aba72`

`results-sessions/sonnet55-impact/`. Spend: $0.36 plus warm-ups.

| Arm | Turns | rfx calls | grep calls | Weighted | Cost $ | Acc |
| --- | --- | --- | --- | --- | --- | --- |
| A | 24 | 0 | 9 | 76,176 | 0.168 | 1.000 |
| S | 20 | 9 | 1 | 81,468 | 0.193 | 1.000 |

S vs A: 1.07× weighted, 1.15× cost, 0.83× turns. All S impact runs so far: $0.180,
$0.184, $0.193; A: $0.178, $0.168.

- **The routing line works: `--at` on 8 of 8 questions** (0 in the runs before, when
  the hook named it only in a parenthesis).
- **But every `--at` call came with `rfx locations X --preview` in the same command**,
  plus `sed` reads of the left-out lines: the agent checks what `--at` left out. The
  answer printed "N lines name other items (left out)" without naming them, so the
  agent fetched them. Fewer turns, more tokens per turn.
- Candidate: print the left-out lines in the `--at` answer itself (grouped
  `path:line,line`, with the definition each one names where known), so one call is
  the whole answer and its own check.

### Impact with `left_out` in the `--at` answer: A and S, 1 trial — 2026-11-11, `f04cf34`

`results-sessions/sonnet55-impact2/`. Spend: $0.36 plus warm-ups.

| Arm | Turns | rfx calls | grep calls | Weighted | Cost $ | Acc |
| --- | --- | --- | --- | --- | --- | --- |
| A | 21 | 0 | 11 | 77,617 | 0.171 | 1.000 |
| S | 19 | 8 | 1 | 80,587 | 0.192 | 1.000 |

S vs A: 1.04× weighted, 1.13× cost (was 1.07× / 1.15×).

- `--at` on 8 of 8 questions again. The paired check moved from `rfx locations
  --preview` to `grep -rn X` in the same command: the agent checks a completeness
  answer from a new tool whatever the answer shows. It also `sed`-read the false
  `This` lines of `checked_add` (integer receivers) and dropped them (accuracy 1.000).
- **Impact across runs (Sonnet 5.5, tokio): S $0.180, $0.184, $0.193, $0.192; A
  $0.178, $0.168, $0.171.** About 1.1× A. A's answer is cheap here (8 short grep calls,
  few hits per name), so a second check costs S its margin.
- Not tried: telling agents not to re-check `--at`. It is not exact (F1 0.95 blind;
  `checked_add` has 3 false `This` lines in this very session), so the check is what
  keeps accuracy at 1.000. The "do not re-check" sentence stays on plain `rfx refs`,
  which is exact for its question.
- **D5 status:** explain meets the line (0.83×, 5 vs 5). Impact ("change a signature
  safely") does not (≈1.1×). The third workflow ("find the tests for a change") has no
  session yet.

### Tests for a change: test-run keys and an offline caller walk — 2026-11-11, 2.3.1 + `--at`

Why agents re-checked `--at` in impact: the question asks for calls *and* value uses,
and the `--at` answer did not say it covers value uses (it does: `.map(case_variants)`).
The CLI now prints "Uses are every mention in code: calls, values (`.map(f)`) and
paths." under the `--at` summary. Not measured live yet.

**Key (`tests_keys.py`, `tasks/tests_keys.json`).** A marker `println!` at the start of
the function's body; the unit tests (`--lib --bins`) run with `--show-output`; a test
whose captured output holds the marker runs the function. Threads a test starts
(tokio workers) inherit the capture. Not a failure key: a panic probe misses tests that
catch panics. Integration tests and subprocesses (reflex's CLI tests) are out of
scope. Per probe: ripgrep 2–4 s, tokio 4–14 s, reflex not yet (125 s cold baseline).
16 questions (8 ripgrep, 8 tokio), 1–18 tests each; candidates with 0 or > 20 tests
dropped (ripgrep `as_byte` 137, `set_pos` 129).

**Offline walk (`score_tests.py`).** From the function: `rfx refs X --at`, take each
use's `in`, find that `fn` line above the use, repeat; a caller with a test attribute
is an answer.

| Walk | Mean F1 | Exact | rfx calls / question |
| --- | --- | --- | --- |
| name only (`rfx refs X`, every caller by name: a grep walk) | 0.040 | 0 | 834 |
| `--at` | **0.410** | 5 | 20 |
| `--at` + `possible` lines | 0.356 | 5 | 535 |

- A name walk reaches almost every test (412 of ripgrep's, 230 of tokio's): one
  generic name (`new`, `poll`) on the path joins everything.
- `--at` is 10× better, and still misses most runtime-wide reach:
  - receivers whose type is not written: `CurrentThread::new` and `block_on` are
    called on fields (`exec.block_on(...)`), so `--at` marks them `possible` (117 for
    `new`, 36 for `block_on`) and the walk stops (`set_thread_id` 0 of 18);
  - trait dispatch: `copy_to` ← `File::poll_read` ← `AsyncReadExt::read` in tests
    (0 of 8);
  - extras from tests the key never runs: `cfg(loom)`, `signal/windows/sys.rs`.
- So this workflow needs receiver types from field declarations (and trait impls),
  which is type inference. rust-analyzer (arm L) has it.

### Declared types for chains and field paths — 2026-11-11, 2.3.1 + `--at`

`bind.rs` now types three more receiver shapes, from declarations in the parsed files
(the files that name X, plus the `--at` file):
- a chain `Builder::new_current_thread().enable_all().build()`: each method's declared
  return type in turn (`method_returns`; `-> &mut Self` → the impl type,
  `io::Result<T>` / `Option<T>` → `T`; `unwrap`, `expect`, `clone` keep the type);
- `T::f()` with no `new`/`default` name: `f`'s declared return type;
- `x.a.b` for any typed `x`, with the struct in any parsed file (was: `self.a`, struct
  in the same file); `let v = <chain>;` gets the chain's type.
A wrapper root with no known inner type (`Arc::new(x).clone()`) stays unknown.

`find_references` no longer refuses a 2-character name (`rt`): it forces the symbol
lookup that refused it. `rfx refs rt` failed outright before.

| Set | `--at` F1 before | after |
| --- | --- | --- |
| tuning 48 | 0.989 | 0.989 |
| held-out 1 | 0.997 | 0.997 |
| held-out 2 | 0.951 | 0.951 |
| tests walk 16 (`score_tests.py`) | 0.410 | **0.482** (6 exact) |

The tests scorer now drops answers in files the test build never compiles
(`cfg(loom)`, Windows): the key cannot judge them. Before the change, with that rule,
the walk scored about 0.43.
- `set_thread_id` 0.00 → 0.91: `Builder::build` went from 0 uses / 37 possible to 29
  uses / 6 possible, so the walk reaches the runtime tests.
- Over-reach is the new error: a walk that reaches `Builder::build` reaches every
  runtime test, but `globals` runs only with the signal driver on (`enable_all`).
  Static reach is "may run"; the key is "did run". ripgrep `quit_byte` / `binary_data`
  reach 101 printer tests the same way (key: 6).
- Still 0: trait dispatch (`copy_to` via `poll_read`, 0 of 8), `is_cancelled`.
- Held-out 2 misses are unchanged (`as_u64` unknown receiver, `with_current`): those
  receivers are locals with no written type and no chain.

### Tests for a change, live: arm A, 1 trial, tokio — 2026-11-11, `384449d`

`results-sessions/sonnet55-tests/`, `session_bench.py generate-tests` (prompt: "Which
unit tests under `tokio/src/` run it, directly or through other functions? List each
test function by the line of its `fn`"). Grade: F1 against the test-run key; an
attribute line counts as its `fn` line; tests in files the key build never compiled
count neither way. Spend: **$1.116** (estimate was $0.20: 59 turns, 51 tool calls).

| Question | Key tests | Answered | F1 | Turns |
| --- | --- | --- | --- | --- |
| spawn_named | 2 | 15 | 0.00 | 10 |
| is_cancelled | 1 | 3 | 1.00 | 3 |
| globals | 4 | 3 | 0.86 | 9 |
| async_trace_leaf | 9 | 16 | 0.80 | 15 |
| instant_to_tick | 8 | 9 | 1.00 | 6 |
| set_thread_id | 18 | 43 | 1.00 | 6 |
| copy_to | 8 | 8 | 1.00 | 6 |
| waker_ref | 14 | 22 | 1.00 | 4 |

Accuracy **0.832**; the offline `--at` walk scored 0.482 on the same keys. Answer
counts include `cfg(loom)` tests (they count neither way).
- No test runs: `grep`, `sed` and reads only. The agent reasons where a walk cannot:
  `File::read` → `poll_read` → `copy_to` (trait dispatch, walk 0 of 8, agent 8 of 8);
  which runtime tests turn the signal driver on (`globals`).
- So a `--tests` walk does not beat a grep agent on accuracy. Reflex can only win
  this workflow on cost, by shortening the caller-following part of those 59 turns.

### Tests for a change, live: arm S, 1 trial, tokio — 2026-11-11, `7e32028`

Same session as arm A above. Spend: $1.098.

| Arm | Turns | Calls | rfx | grep | Weighted | Cost $ | Acc |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | 59 | 51 | 0 | 43 | 549,335 | 1.116 | 0.832 |
| S | 63 | 55 | 15 | 32 | 535,251 | 1.098 | **0.970** |

S vs A: 0.98× cost, 0.97× weighted, +0.138 accuracy. Per question (F1, S/A):
`spawn_named` 1.00/0.00, `async_trace_leaf` 0.90/0.80, the rest equal.
- The gain is mostly one question: `spawn_named`. S's `rfx refs spawn_named --at`
  led it to both compiled tests (`idle_notified_set.rs:501`,
  `task_combinations.rs:69`); A listed only `cfg(loom)` tests, which count neither way.
- 1 trial: one question decides most of the gap, so it needs a repeat.
- **D5:** meets the accuracy rule vs A (≥ 0.05 at ≤ 1.0× cost) on this one trial. Not
  run vs L.
- One `--at` call failed: run in `tokio/src` with a path relative to it
  (`--at runtime/scheduler/…`); `--at` read paths from the index root. Fixed: a path
  that exists from the working directory is taken relative to it.

### Tests for a change, live: A, S, L — 2026-11-11, Sonnet 5.5, `9239357`

`--plan tokio-session-tests:3 ripgrep-session-tests:2`, arms A S L (tokio trial 1 of A
and S is the run above). API-equivalent cost (Max plan usage, not a bill).

| Corpus | Arm | Cost $ (per trial) | Mean cost | Acc (per trial) | Mean acc |
| --- | --- | --- | --- | --- | --- |
| tokio | A | 1.116, 0.972, 1.063 | 1.050 | 0.832, 0.961, 0.905 | 0.900 |
| tokio | S | 1.098, 0.890, 1.241 | 1.076 | 0.970, 0.912, 0.863 | 0.915 |
| tokio | L | 1.161, 1.039, 1.081 | 1.094 | 0.925, 0.738, 0.887 | 0.850 |
| ripgrep | A | 0.272, 0.259 | 0.265 | 0.917, 1.000 | 0.958 |
| ripgrep | S | 0.297, 0.277 | 0.287 | 1.000, 1.000 | 1.000 |
| ripgrep | L | 0.335, 0.251 | 0.293 | 1.000, 1.000 | 1.000 |

- S vs A: tokio 1.02× cost, +0.015 accuracy; ripgrep 1.08× cost, +0.042.
  Pooled ratio of medians: 1.06× cost, 1.05× weighted tokens.
- S vs L: tokio 0.98× cost, +0.065; ripgrep 0.98× cost, +0.000.
- **D5: not met vs A** (gain < 0.05 and cost > 1.0× on both corpora). Vs L the tokio
  gain qualifies, but L is not a real LSP arm here (next point).
- **Arm L made 0 LSP calls in all 5 sessions**, though the tool was listed in every
  init. On this workflow L is arm A plus a larger tool list; its numbers say nothing
  about LSP call hierarchy.
- The spread is one question: `spawn_named` (tokio q0). F1 per trial: A 0.0, 1.0, 1.0;
  S 1.0, 0.67, 0.0; L 0.67, 0.0, 1.0. S trial 3 ran `rfx refs spawn_named` without
  `--at` and listed only `cfg(loom)` tests, A trial 1's miss. `--at` use varies per
  trial (tokio: about 12, 14 and 7 calls). The other 7 tokio questions are within ±0.1 across arms,
  except `globals` (A3 0.40, L2 0.00) and `async_trace_leaf` (L3 0.17).
- Turns: tokio A 51–59, S 50–65, L 52–61. Reflex replaces some grep calls
  (S 25–38 vs A 39–43) but agents still read the code to trace each path.

## Arm Lforce: text search denied, LSP routed — 2026-11-12, Sonnet 5.5, Claude Code 2.1.318

L and Lnudge made 0 LSP calls in every session, so neither measured LSP. Lforce
(`runner.py`) = L + `--disallowedTools Grep,Glob,Bash(grep:*),Bash(egrep:*),
Bash(fgrep:*),Bash(rg:*),Bash(ag:*),Bash(ack:*),Bash(git grep:*),Bash(find:*)` + a
system prompt routing to workspaceSymbol / findReferences / incomingCalls, with "the
position is the line of the name, not of an attribute above it".
- Checked first: deny rules hold under `--dangerously-skip-permissions`, also inside a
  pipe (`cat f | grep x` denied) and in the comma-joined form the runner passes.
- Smoke (tokio, `spawn_named`): LSP works, but `incomingCalls` on the `#[track_caller]`
  line returns "No call hierarchy item"; on the name line it finds 2 callers. It misses
  `Builder::spawn_on` (`task/builder.rs:108`, `cfg(tokio_unstable)`); `rfx refs --at`
  lists all 3.

API-equivalent cost (Max plan usage, not a bill). A and S are the earlier runs
(unique trials; `sonnet55-at`/`at2`/`phase0-compiled` share A's trial).

| Session | A | S | Lforce | S vs Lforce |
| --- | --- | --- | --- | --- |
| tokio explain (A 3, S 3, Lf 3) | 0.235, 1.000 | 0.192, 1.000 | 0.315, 1.000 | 0.61× |
| ripgrep explain (1 each) | 0.239, 0.993 | 0.182, 0.984 | 0.281, 0.993 | 0.65×, −0.009 |
| reflex explain (1 each) | 0.246, 1.000 | 0.223, 1.000 | 0.297, 1.000 | 0.75× |
| tokio impact (A 3, S 2 latest, Lf 2) | 0.172, 1.000 | 0.188, 1.000 | 0.215, 1.000 | 0.88× |
| tokio tests (3 each) | 1.050, 0.900 | 1.076, 0.915 | 1.252, 0.734 | 0.86×, +0.181 |
| ripgrep tests (2 each) | 0.265, 0.958 | 0.287, 1.000 | 0.496, 1.000 | 0.58× |

- LSP calls per session: 3–92 (tokio tests trial 3: 51 `incomingCalls`, 31
  `findReferences`, 164 turns). 4 denied text-search attempts in that session.
- Lforce costs more than A on every session (1.2–1.9×): a reference search needs a
  position first, and each level of a caller walk is a call.
- Accuracy: equal to A except tokio tests. Per question there: `is_cancelled` 0.0 in
  all 3 trials (A and S: 1.0; trait dispatch), `globals` 0.4–1.0, `copy_to` 0.0–1.0.
- **D5 vs LSP (Lforce):** explain met (0.61–0.75×), tests met (tokio +0.181 at 0.86×,
  ripgrep 0.58× at equal accuracy), impact not (0.88×, needs ≤ 0.85×). Against A only
  explain is met, so "both A and L on 2 of 3" is not yet met.

## Caller walk (`[in f:LINE]` + tests routing line): S, 2 more A trials — 2026-11-12, Sonnet 5.5, `5f3a98e`

`[in spawn:188]` on each use (JSON `in_line`), and the hook/skill route "which tests
reach X" to walking callers with `--at`. S: tokio tests ×5, ripgrep tests ×2, tokio
explain ×3, impact ×2 (`results-sessions/sonnet55-walk`); A: tokio tests ×2 more
(`sonnet55-walk-A`; pooled with the 3 in `sonnet55-tests`). API-equivalent cost.

| Session | A | S (walk) | Lforce |
| --- | --- | --- | --- |
| tokio tests, cost mean / median | 1.095 / 1.116 (n=5) | 1.100 / 1.105 (n=5) | 1.252 / 1.274 (n=3) |
| tokio tests, acc mean / median | 0.881 / 0.875 | **0.937 / 0.940** | 0.734 / 0.704 |
| ripgrep tests, cost / acc | 0.265 / 0.958 (n=2) | 0.319 / 0.938 (n=2) | 0.496 / 1.000 |
| tokio explain, cost / acc | 0.235 / 1.000 | 0.192 / 0.985 (n=3) | 0.315 / 1.000 |
| tokio impact, cost / acc | 0.172 / 1.000 | 0.185 / 1.000 (n=2) | 0.215 / 1.000 |

- Routing took: every `rfx refs` in the tests sessions passed `--at` (12–17 per
  session; before: 7–14 of 22–30). `spawn_named` 1.0 in 4 of 5 trials (before 1 of 3,
  A 2 of 5).
- tokio tests vs A: +0.056 accuracy (mean), +0.065 (median); cost 1.005× (mean), 0.99×
  (median). **D5's accuracy rule is met on medians and missed by 0.5 % on means.**
- ripgrep tests got worse: 1.20× A's cost (walk adds calls: 11–12 rfx vs 1–8 before),
  and trial 2 missed `trim_ascii_prefix` by giving each `fn` line + 1 (2287 for
  `fn trim_ascii` at 2286): an agent error, the grader is right.
- Explain and impact unchanged (explain 0.82× A; impact 1.08× A; agents still use
  grep for 8–10 of the impact lookups).
- **D5 by workflow now:** explain met vs A and Lforce; tests met vs Lforce on tokio
  (0.88×, +0.20), vs A borderline on tokio and not met on ripgrep; impact met by
  neither (vs A 1.08×, vs Lforce 0.88×).

## Fair baseline: `--warm-tree` and arm Askills — 2026-11-12, Sonnet 5.5, `f28a03f`

Two bench asymmetries, both against arm S, found in the impact transcripts:
1. **Working directory in the prompt.** Each trial has its own tree path; text after it
   missed the per-arm warm-up. Same "Reply OK" call: S in a new directory read 11,208 /
   wrote 5,998, in the same directory read 17,206 / wrote 0; A 16,848 / 2,915.
   `session_bench.py run --warm-tree` makes one uncounted call in each trial's tree.
   Effect: small (first message reads +1.7K in both arms). S still wrote 4,331 in its
   first message vs A's 1,284: the skill listing and the hook sit in the first user
   message, which every new session writes once.
2. **A ran with skills disabled** (`--disable-slash-commands`); a default install lists
   19 bundled skills (S lists them + `reflex:reflex`). Arm **Askills** = A with them
   (user skills still out). Its first message writes 3,726.

Also in this run: the impact routing line restored (`--at` on 8 of 8 impact questions
again; the folded callers+tests line had dropped it to 0 of 16).

tokio, API-equivalent cost (mean of trials), all with `--warm-tree`:

| Session | A | Askills | S | S vs Askills |
| --- | --- | --- | --- | --- |
| explain (2 each) | 0.231, 1.000 | 0.237, 1.000 | 0.189, 1.000 | **0.79×** (weighted 0.74×) |
| impact (3 each) | 0.171, 1.000 | 0.182, 1.000 | 0.185, 1.000 | 1.02× (weighted 1.00×) |
| tests (3 each) | 1.048, 0.843 | 1.035, 0.905 | 1.185, 0.905 | 1.14×, ±0.000 |

- The skill listing costs Askills only +$0.006–0.011 per session, less than estimated.
- tests, every tokio trial since the caller walk (`sonnet55-tests`, `-walk`, `-walk-A`,
  `-warmtree`): Grep arms n=11 cost 1.066, acc 0.877 (sd 0.050); S n=8 cost 1.132, acc
  0.925 (sd 0.046). **S vs Grep: 1.06× cost, +0.047 accuracy.**
- Impact is one lookup per question in both arms (21–23 turns per 8 questions); grep
  answers it in one call, so `--at` cannot save turns there.

**D5 (Sonnet 5.5, tokio-led):** explain met vs Grep (0.79×) and LSP (Lforce 0.61×);
tests met vs LSP only (vs Grep 1.06×, +0.047: both conditions missed, narrowly);
impact met by neither (1.02× Grep, 0.88× Lforce). 1 of 3 workflows; D5 needs 2.

## Impact is biased toward easy names; a wide key and the binder on any fn — 2026-11-12, 2.3.1 + `--at`

**Bias.** The `impact` sessions take only `pub` items with a name defined once and
5–30 grep hits (`session_bench.py candidates()`). In tokio/src, 71 % of 3,966 fn
definitions share their name with another one (only 1,177 names are unique). Those
are the cases where grep over-fetches and a binder can win; the benchmark leaves them out.
Grep answers a unique name in one call, so `impact` measured the case Reflex cannot win.

**Wide key** (`benches/efficacy/impact_keys.py`). Any fn in a compiled file, in hash
order, not a trait-impl method, 3–25 use sites:
- Sites: `#[deprecated(note = "REFLEX_PROBE")]` above the fn, `cargo check` for each
  CHECKS entry, plus one build without the RUSTFLAGS cfgs (tokio: no `tokio_unstable`).
  Each warning's primary span is a site. Unlike adding a parameter, the build keeps
  going, so test code is checked too. It matched the parameter key exactly on
  `set_thread_id` and `copy_to`. `use` lines are dropped (a `util::{` group line too).
  A trait-impl method cannot carry the attribute: skipped.
- Don't care: a line that names the fn, is not a site, and sits in code no build
  compiled. Found with a live probe: an undefined name at the start of the enclosing fn
  body, of a `#[cfg(..)] { .. }` block, or before a `#[cfg(..)]` statement (the attribute
  is copied, so the probe and the statement share the cfg). No error → don't care.
  Examples: `cfg_metrics_variant!` stable branches, `tokio_unstable + tracing`
  `let s = resource_span.in_scope(|| Semaphore::new(..))`, ripgrep `aarch64` blocks.
  Graders drop don't-care lines from both sides.
- `session_bench.py generate-impact-wide [--keys FILE ...] [--n 8] [--skip N]` writes
  `<repo>-session-impact-wide`; `grade` drops `dontcare`; `score_at.py` reads it.

**Binder changes** (`src/bind.rs`), each with a unit test:
- A `use` inside a block shadows the module's names (`semaphore_batch.rs:264`).
- `Arc::new(T::new())`, `Rc::new`, `Box::new`, `Box::pin` are a `T`.
- `let (a, b) = f()` / `q::f()` / an imported `f()`: the tuple element of `f`'s return
  type (same file, a path, or an import). `_` counts as an element.
- A method's return type is tagged where it is written (`-> &inject::Shared<..>`).
- `?` and `.await` keep the receiver type; methods not declared on the type that keep
  it: `project`, `lock`, `borrow(_mut)`, `get_mut`, `read`, `write`, `as_ref`,
  `as_mut`, `as_deref`, `context`, `with_context`, `map_err`, `ok`, `ok_or(_else)`,
  `unwrap_or(_else)`, `cloned`, `copied` (this crate's types only).
- `type EntryList = LinkedList<..>`: a unique alias resolves to its type.
- Every type name defined twice or more is tagged with its module (`homes_of`, cached),
  not only the target's. A field read (`h.inner`, `self.shared`) reads the struct in
  that module; a shared name with no known module gives "unknown" (was: the first
  struct of that name in a HashMap, so random). This fixed a hidden miss (true lines
  scored "other") that the wider tags exposed in `self.shared.inject.push(..)`.

**Scores** (`--at`, sure lines vs the key; "+possible" = sure + possible lines):

| Set | Exact | Sure precision | Sure recall | +possible recall | Possible lines (grep lines) |
| --- | --- | --- | --- | --- | --- |
| tokio dev, 24 (tuned on) | 21 | 0.980 | 0.943 | 1.000 | 464 (6,463) |
| tokio holdout, 24 | 16 | 1.000 | 0.839 | 1.000 | 331 (3,415) |
| ripgrep, 24 | 24 | 1.000 | 1.000 | 1.000 | 42 (2,943) |
| reflex, 24 | 24 | 1.000 | 1.000 | 1.000 | 110 (4,383) |

Before this round (old key, tokio dev): exact 13/24, precision 0.735, recall 0.714.
Caveats: the ripgrep and reflex keys were fixed after their misses were read (key
defects: `use` groups, `aarch64` blocks); one reflex binder case (`open(..).context(..)?`)
was fixed after it was seen. A fresh tokio set (questions 49–72) was not looked at
before scoring: see the next section. Correction (2026-11-12): the two tokio dev
"extras" (`tests/queue.rs:15, 28`) were key defects, not cfg twins. `in_use` read a
statement after a `use` line as part of it; the key now ends a `use` at `;` or `}`.
Left as "possible" on purpose: closure parameters (`with_inner(|inner| inner.list..)`),
a value from a generic cell (`ctx.get()` in a `match`), trait dispatch.

### Binder round 2 and an unseen tokio set — 2026-11-12, 2.3.1 + `--at` (`5bad2c0`)

Binder changes (`src/bind.rs`), each with a unit test:
- Wrapper-named types: an inherent `impl<T> UnsafeCell<T>` is the crate's own type, a
  trait `impl X for Arc<Handle>` is Handle's. The target's own wrapper-named type is
  not unwrapped (tokio's loom `UnsafeCell`, its async `Mutex`).
- Labelled macro arms (`cfg_metrics_variant! { stable: {..}, unstable: {..} }`) are
  blanked before parsing, so the enclosing `impl` parses.
- Closure parameters: written type, a struct pattern, or the callee's bound
  (`F: FnOnce(&mut Inner)`). Match arms, `if let`, `while let`: `Some`/`Ok` of the
  scrutinee, a tuple variant or tuple struct field. Later `let`s shadow them.
- `Self` in a written type is the impl type. A `receiver_type` depth guard (64) turns
  a missed cycle into "unknown", never a stack overflow (`watch.rs:992` overflowed).
- Another crate (or the package's `tests/`) reaches only a plain `pub` fn of a plain
  `pub` type: tokio-util's `buf.is_empty()` is Other for `pub(crate)`
  `LinkedList::is_empty`. Dependencies are not checked (ripgrep core reaches
  grep-printer through the `grep` facade).
- `use a::b::{self as c}` is an alias of `b`. A lifetime is not a generic's type
  (`MutexGuard<'_, InnerState>` → InnerState).
- A chain reaching a type that no input file declares the method for reads the file
  that defines the type: the tagged home module, or the only file defining that name
  (`lock.wheel.poll(now)` → `TimerHandle`). Reading every file of that name merged
  tokio's many `Handle`/`Inner` methods and lost true lines: do not widen it.
- A method returning another module's type of the same name resolves the written
  path (`scheduler::Handle::driver() -> &driver::Handle`); it was read as `-> Self`.

Key fix: `impact_keys.py` `in_use` ends a `use` at `;`/`}` (the old rule dropped
`oneshot.rs:1433`, `tests/queue.rs:15,28`). `--after PATH:LINE` continues a set.

| Set | Exact /24 | Sure precision | Sure recall | +possible recall | Possible lines (grep) |
| --- | --- | --- | --- | --- | --- |
| tokio dev (seen) | 23 | 1.000 | 0.981 | 1.000 | 199 (6,463) |
| tokio holdout (seen this round) | 19 | 1.000 | 0.889 | 1.000 | 212 (3,415) |
| tokio fresh, 49–72 (seen this round) | 22 | 0.993 | 0.986 | 1.000 | 198 (4,304) |
| **tokio unseen, 73–96 (scored before any miss was read)** | **18** | **1.000** | **0.853** | **1.000** | 172 (3,103) |
| ripgrep | 24 | 1.000 | 1.000 | 1.000 | 20 (2,943) |
| reflex | 24 | 1.000 | 1.000 | 1.000 | 110 (4,383) |

Reading: on names the binder has not been tuned on, a "sure" line is always a true
site, and sure lines hold 85 % of the sites; the rest are in the "possible" lines
(172 against grep's 3,103). The fresh set went 20 → 22 exact, recall 0.801 → 0.986,
but only after its misses were read: the unseen set is the honest number.
Still "possible" by design or not yet handled: std `thread_local!` `with`, a call in
`write!`, an `Err((x, ..))` arm (needs the `Err` type), `let (c, r) = ctx.enter(.., || ..)`.

**After the unseen score** (the set is now seen): calls inside expression macros
(`ready!(..)`, `assert_eq!(..)`, `write!(..)`: `!` → `_`, same offsets, put back when the
arguments do not parse), indexing on any field path (`dst.inner.buffer[i]`), and
`a & b` / `a | b` of one known type. Unseen set 18 → 19 exact, recall 0.853 → 0.894;
holdout 19 → 20, 0.889 → 0.894; dev, fresh, ripgrep, reflex unchanged.

### Live: impact-wide on the unseen keys — 2026-11-12, Sonnet 5.5, 3 trials, `5bad2c0`

8 questions (the first 8 of the unseen set: `reset`, `with` (18 sites), `async_io` (24),
`wake_rx`, `instant_to_tick`, `poll_write_vectored_priv`, `new` (4 sites in ~1,146 grep
lines), `is_error`), `--warm-tree`, arms A, Askills, Lforce, S. Graded by F1 vs the key.

| Arm | Turns | Calls | Weighted tokens | Cost (API-equivalent) | Accuracy | Cost vs A |
| --- | --- | --- | --- | --- | --- | --- |
| A | 22 | 14 | 102,670 | $0.246 | 1.000 | — |
| Askills | 24 | 16 | 107,146 | $0.263 | 1.000 | 1.07× |
| Lforce | 28 | 20 | 99,939 | $0.210 | 0.925 | 0.85× |
| S | 19 | 11 | 106,223 | $0.250 | 1.000 | 1.01× |

Reading: Grep agents are already exact here. They read the `\bname\b` lines and filter
them in their head (`with`: one 6 KB grep, 18/18; `new`: grep the type name
`MetricAtomicU64`, not `new`). Every arm needs 2–4 turns per question, and the fixed
prefix decides the cost. S uses fewer calls (11 vs 14) but carries the skill text: parity.
The binder's offline gains do not show up as accuracy, because the baseline has none
to lose. D5 is not met on impact (needs ≤0.85× at equal accuracy). Do not tune the
binder further for this workflow; a win has to come from questions where the grep
answer is too large to filter by reading (hundreds of lines, many files).

### Live: impact-wide on Haiku 5.5 — 2026-11-12, 3 trials, `ef7e74c`

Same 8 unseen-key questions, `--warm-tree`, arms A, Askills, S (no Lforce).

| Arm | Turns | Calls | Weighted tokens | Cost (API-equivalent) | Accuracy |
| --- | --- | --- | --- | --- | --- |
| A | 49 | 41 | 248,452 | $0.038 | 0.986 |
| Askills | 58 | 50 | 244,008 | $0.039 | 1.000 |
| S | 22 | 14 | 152,846 | $0.024 | 1.000 |

Ratios vs A (median of sessions): S cost 0.63×, weighted 0.62×, turns 0.45×; Askills
cost 1.03×. Per trial, S cost $0.0234 / $0.0239 / $0.0247; A $0.0380 / $0.0349 /
$0.0444; Askills $0.0349 / $0.0465 / $0.0392: no overlap. Accuracy: S 1.000 in every
trial; A lost one question in trial 3 (0.958).

Reading: Haiku with grep does not filter in its head as Sonnet does: it reads files
(41 calls for 8 questions, 16 of them greps). With `--at` it takes the answer
(14 calls, 9 of them `rfx`). Impact-wide meets D5 on Haiku vs A and Askills
(≤0.85× cost at equal or better accuracy). On Sonnet it is parity (above). The edge
is the model's, not the corpus's: the weaker the filter, the larger the win.

## Haiku 5.5: explain and tests — 2026-11-13, 2.3.1 + `--at` (`ef7e74c`, then `left_out_by_file`)

`--warm-tree`, 3 trials per arm, API-equivalent cost (mean of trials).

**Explain (tokio)** — `results-sessions/haiku55-explain-tests/`:

| Arm | Cost $ | Turns | Acc |
| --- | --- | --- | --- |
| A | 0.024 | 41 | 1.000 |
| Askills | 0.023 | 42 | 0.996 |
| S | **0.015** | 25 | 1.000 |

S 0.61× A's cost, 0.63× Askills'. Every S trial is cheaper than every grep trial.
**Explain meets D5 on Haiku.**

**Tests for a change** (key: tests that *did* run X; F1):

| Run | Repo | Arm | Cost $ | Acc | Note |
| --- | --- | --- | --- | --- | --- |
| explain-tests | tokio | A | 0.975 | 0.982 | |
| explain-tests | tokio | Askills | 0.965 | 0.878 | |
| explain-tests | tokio | S (old line) | 0.592 | 0.769 | trial 3 gave up: 0.441, $0.053 |
| tests-leftout | tokio | S (old line, grouped left-out) | 0.614 | 0.791 | trial 1 gave up: 0.540 |
| tests-stop | tokio | S (stop line) | 0.868 | **0.947** | 3 of 3 finished |
| tests-noline | tokio | S (no tests line) | 0.684 | 0.855 | trial 2 gave up: 0.611 |
| tests-rg-grep | ripgrep | A | 0.044 | 1.000 | |
| tests-rg-grep | ripgrep | Askills | 0.063 | 0.926 | trial 1 over-listed |
| tests-stop | ripgrep | S (stop line) | 0.048 | 0.771 | trials 2, 3 over-listed |
| tests-noline | ripgrep | S (no tests line) | 0.051 | 0.771 | same 3 questions, same trials |

- **Giving up.** On tokio the `--at` walk reaches runtime-wide callers (`Runtime::spawn`:
  51 uses, 61 possible; the park path through enum dispatch). Haiku then answers
  "I did not finish, the list is partial", and repeats that on every later question in
  3–5 turns. The grep arm reasons top-down ("every test that builds a runtime") and
  never gives up.
- **Output size was not the cause.** `rfx refs spawn --at runtime.rs:230` printed 127 KB
  (1,028 left-out rows); Claude Code saved it to a file and showed a 2 KB preview. Past
  40 left-out lines the answer now groups them by file with no text (`left_out_by_file`,
  21.5 KB). Kept (it is 6× smaller), but a trial still gave up.
- **The stop line fixed giving up on tokio**: "At a caller most tests reach (runtime
  setup, `block_on`), stop the walk and list every test that uses it." 3 of 3 finished.
  Removing the tests line brought giving up back (1 of 3). Kept.
- **Over-listing on ripgrep is a may-run vs did-run error**, with or without the line:
  `quit_byte` is reached statically by 132 tests (every `search_reader` test); the key
  has 6 (the tests that set binary quit). The grep arm reads the condition; S lists the
  static reach in 2 of 3 trials (Askills 1 of 3).
- **Tests does not meet D5 on Haiku**: tokio 0.89× A's cost at −0.035 accuracy;
  ripgrep 1.09× at −0.229. A walk answers "may run"; the question is "does run".

**Haiku standing:** explain 0.61× (met), impact-wide 0.63× (met), tests not met.
2 of 3 workflows → D5 met on Haiku 5.5. Sonnet 5.5: explain met, impact parity, tests ≈ parity.

## Live: impact-wide on Opus 5.5 — 2026-11-13, `e2f9081`

Same 8 unseen-key questions, `--warm-tree`, 3 trials, arms A, Askills, S
(`results-sessions/opus55-impactwide-new/`). API-equivalent cost:

| Arm | Turns | Calls | Weighted | Cost $ | Acc |
| --- | --- | --- | --- | --- | --- |
| A | 25 | 17 | 136,399 | 0.608 | 0.972 |
| Askills | 25 | 17 | 131,406 | 0.615 | 0.958 |
| S | 21 | 13 (9 rfx) | 106,442 | 0.511 | **1.000** |

- S 0.83× A's cost (median of sessions), 0.83× Askills' (means); weighted 0.78×.
- Per trial: S $0.500–0.531; A $0.560–0.662; Askills $0.583–0.644. No overlap.
- Grep arms miss part of `is_error` in 5 of 6 trials (F1 0.67); S is exact in 3 of 3.
- **Impact meets D5 on Opus 5.5** (≤ 0.85× cost at better accuracy). Sonnet 5.5 is the
  only model at parity: it filters grep lines in its head as well as `--at` does.

## Live: explain on Opus 5.5 — 2026-11-14, `5824911`

tokio explain, `--warm-tree`, 3 trials (`results-sessions/opus55-explain/`):

| Arm | Turns | Calls | Weighted | Cost $ | Acc |
| --- | --- | --- | --- | --- | --- |
| A | 25 | 17 | 118,319 | 0.491 | 1.000 |
| Askills | 24 | 16 | 99,459 | 0.459 | 1.000 |
| S | 17 | 9 (8 rfx) | 82,121 | 0.403 | 1.000 |

- S 0.82× A's cost, **0.88× Askills'** (means); weighted 0.69× A. No trial overlap
  (S $0.402–0.403; Askills $0.432–0.490; A $0.464–0.517).
- Meets D5 vs A; vs Askills it misses the 0.85× bar by 0.03 at equal accuracy.

## Standing by model — 2026-11-14

Cost of S (the `reflex` plugin) ÷ grep, tokio unless named; vs A / vs Askills:

| Workflow | Haiku 5.5 | Sonnet 5.5 | Opus 5.5 |
| --- | --- | --- | --- |
| explain | 0.61× / 0.63×, acc = | 0.82× / 0.80×, acc = | 0.82× / 0.88×, acc = |
| impact-wide | 0.63× / 0.62×, acc +0.014 | 1.01× / 0.95×, acc = | 0.84× / 0.83×, acc +0.03 |
| tests | 0.89×, −0.035 (ripgrep 1.09×, −0.229) | 1.06×, +0.047 (pooled) | not measured |

## Tests design: why the walk misses, and a filter — 2026-11-14, offline, `0308e13`

Prototype: `$S/tests_proto.py` (scratch; the walk of `score_tests.py` plus guards,
dead ends and a trait hop). Binary `frozen-leftout`. 16 questions (8 ripgrep, 8 tokio),
keys from a test run (`tests_keys.py`). F1 counts compiled files only.

Error classes of the `--at` walk (offline F1 0.564, reach recall 0.615):

| Class | Questions | What happens |
| --- | --- | --- |
| data guard (over-reach) | `quit_byte`, `binary_data`, `globals`, `async_trace_leaf` | the call sits under a condition only some tests turn on: `glue.rs:83` `&& self.config.binary.quit_byte().is_some()`; 101 tests reach it, 6 run it |
| trait dispatch (miss) | `trim_ascii_prefix`, `copy_to`, part of `quit_byte` | the walk dies in `impl Sink for StandardSink`, `impl AsyncRead for File`, `impl Drop for Reset`: callers go through the trait, so `--at` finds 0 uses |
| unknown receiver (miss) | `is_cancelled`, `waker_ref` | `err.is_cancelled()` on a `match` binding with no written type |

Measured:
- **Trait hop** (at a dead end in `impl Trait for Type`, go on from every function
  that names `Type`): reach recall 0.615 → **0.740** (`trim_ascii_prefix` 0 → 1.00,
  `copy_to` 0 → 1.00), F1 0.564 → 0.595: precision falls (70 and 31 tests).
- **Body filter on the reach, best word the walk output shows** (an upper bound: it
  picks the word with the key): F1 0.595 → 0.686. Reach caps it: `quit_byte` reaches 2
  of its 6 key tests.
- **Body filter over every test in scope**: tests whose body names `binary_detection(`
  or `BinaryDetection::quit` are exactly the 6 `quit_byte` key tests (F1 1.00, walk 0.04).
  Tests in `fs/file/tests.rs` that call `.read(`: 13, all 8 `copy_to` key tests (F1 0.76).
- A guard shows on a first or second hop in 12 of 16 questions (some are only closures,
  `loom::model(|| {`); the setter the agent needs
  (`binary_detection`) is a word of the guard (`searcher.binary_detection().quit_byte()`).

Design (not built):
1. **Walk in one call**: `rfx refs X --at P:L --tests` (MCP: hidden `tests: true`)
   walks callers to test functions server-side, with the trait hop, and stops at hub
   callers (most tests reach them). Each test row carries the hop chain; each hop its
   guard line. Replaces the 3–8 `--at` turns per question.
2. **Test-marked callers**: in `find_references`, `in` names a test as a test
   (`[in test binary1:693]`), and `--tests` on a plain `rfx refs NAME` keeps only uses
   inside tests. Then "which tests turn on the guard" is one call:
   `rfx refs binary_detection --tests`.
3. Routing: "walk with `--tests`; at a guard, list the tests that set what it reads
   (`rfx refs SETTER --tests`)". Live gate: tests sessions, Haiku and Sonnet, 3 trials.

Not solved by this: unknown receivers (`is_cancelled`), and guards on runtime data no
test body names (`globals`: signal driver on).

### Built: `--tests` walk and test-marked callers — 2026-11-16, offline, `feat/tests-walk`

Parts 1 and 2 of the design are built (`walk_tests` in `src/mcp.rs`, `is_test_fn` and
`guards` in `src/bind.rs`, `walk_text` in `src/cli/tools.rs`). Scorer: `$S/score_walk.py`
(walk alone), `$S/score_walk2.py` (walk + best setter filter, an upper bound). Same 16
questions and keys as above.

| Walk version | recall | F1 | largest text answer |
| --- | --- | --- | --- |
| prototype + trait hop (above) | 0.740 | 0.595 | — |
| Rust walk, hub = >40 uses | 0.740 | 0.591 | 26 KB (JSON) |
| hub counts only non-test uses | 0.740 | 0.589 | — |
| + follow `possible` lines at any dead end | 0.915 | 0.553 | 54 KB |
| + trait hop first, then `possible` | 0.978 | 0.590 | 47 KB |
| **final**: `possible` only for a non-trait fn with ≤12 such lines; text lists guards ≤3 calls away | **0.973** | **0.659** | **13.4 KB** |

What each step fixed:
- The hub was not what cut `quit_byte`. The binder could not place
  `config.search_reader(…)` in `SearcherTester::test` (a receiver with no written type),
  so the walk stopped there. Following those `possible` lines reaches all 6 key tests.
- Following `possible` lines everywhere took ripgrep's `SummarySink::finish` into
  every `debug_struct(…).finish()` in the tree (`quit_byte` 327 tests, 47 KB). The
  trait hop now runs first, and `possible` is followed only for a fn that is not a
  trait method and has ≤12 such lines (`WALK_POSSIBLE_FOLLOW`).
- The text answer listed every guarded call (204 for `quit_byte`, 41 KB). It now lists
  guards ≤3 calls from the function (`TEXT_GUARD_DEPTH`); `--json` keeps all of them.
- `set_thread_id` is now exact (18 of 18); `is_cancelled` 0 → 1.00 (`possible`).

Setter filter bound on the final walk (keep the walk's tests that also call a word of a
guard, the best word per question): **F1 0.827** (prototype bound 0.686). Walk alone 0.659. `quit_byte`'s guard shows only the left operand
(`self.binary_byte_offset.is_some() &&`), so `binary_detection` is not among the words;
the agent must read the right operand. `binary_data` has no setter in its guards
(best 0.33).

Routing (hook and SKILL.md, 1,382 bytes): "`rfx refs X --at FILE:LINE --tests` walks
its callers up to the tests in one call. A test runs X only if it makes each guard on
the way true: list the tests that set what a guard reads (`rfx refs SETTER --tests`)."
It does not ask for a strict intersection (that drops the `glue.rs` tests reached
through `possible`).

Next: live tests sessions, Haiku 5.5 and Sonnet 5.5, 3 trials, arms A, Askills, S.

### Live round 1: tests sessions with the walk — 2026-11-16, `16cc387`

Arms A, Askills, S; 3 trials; tokio and ripgrep tests sessions; `--warm-tree`. Cost is
API-equivalent (Max plan).

| Model | S cost vs A | S accuracy | A accuracy | D5 |
| --- | --- | --- | --- | --- |
| Sonnet 5.5 (`sonnet55-tests-walk`) | 0.88× (turns 0.88×) | 0.939 | 0.955 | not met |
| Haiku 5.5 (`haiku55-tests-walk`) | 0.64× (turns 0.46×) | 0.890 | 0.965 | not met |

S used the walk on every question (Sonnet 8–14 rfx calls per session). Losses:
- **No chain shown** (Sonnet, `async_trace_leaf`): the text gave `742
  sync_all_ordered_after_write<-sync_all`; the agent could not see that `sync_all`
  reaches the target and wrote "fs/file/tests.rs never reach one of the seven call
  sites" (7 of 9 key tests dropped).
- **Hub cut a test helper** (both, `globals`): unscoped, `block_on` (148 uses) is a hub,
  and `run_test` in `process/unix/pidfd_reaper.rs` (a helper in `#[cfg(test)] mod`,
  calling `create_runtime().block_on(…)`, a `possible` line) was not followed: 3 of 4
  key tests missing. Scoped to `tokio/src` it is not a hub.
- **List returned whole** (Haiku trial 3, ripgrep): 134 tests for `quit_byte`
  ("I did not check whether each test's inputs satisfy the guard conditions"), F1 0.09
  on three questions.
- Agents cut the text with `| head -40` … `| head -100`; tests came after the calls.

### Round 2 changes — 2026-11-16, offline

- `chains` (`{calls_at: [fn, …, target]}`); each test row gets the location of the
  function it calls; the text groups tests under `via FN PATH:LINE -> … -> target`,
  shortest chains first, before the guarded calls.
- At a hub, callers in test code (`bind::in_test_code`: a `tests/` path, `tests.rs`,
  `testutil.rs`, or a `#[cfg(test)]` module), sure or `possible`, are walked.
- `likely`: past 20 tests, the tests whose body names the target, its type (Camel and
  snake) or a word of a depth-0 guard (`bind::bodies_name`), listed first in the text.
- `WALK_POSSIBLE_FOLLOW` 12 → 24 (unscoped `is_cancelled` has 20 possible lines).

| | scoped recall | scoped F1 | likely-first F1 | unscoped recall | unscoped F1 | likely-first F1 | largest text |
| --- | --- | --- | --- | --- | --- | --- | --- |
| round 1 (`16cc387`) | 0.973 | 0.659 | — | 0.920 | 0.639 | — | 13.4 KB |
| round 2 | 0.978 | 0.656 | **0.802** | **0.987** | 0.701 | **0.823** | 18.8 KB |

"Likely-first" = the `likely` tests when present, else all. Words that mark too much:
`handle` (`set_thread_id`, 30 of 229 tests, 9 of 18 key), `time_source`
(`instant_to_tick`, 5 of 8 key); a count limit cannot separate them from `copy_to`
(`buf`, 32 of 90, 8 of 8 key).

### Live round 2 — 2026-11-16, `de35f58`

Same plan as round 1 (3 trials, arms A / Askills / S, `--warm-tree`; API-equivalent cost).

| Model | Repo | S cost vs A | S acc | A acc | Askills acc |
| --- | --- | --- | --- | --- | --- |
| Sonnet 5.5 | tokio | 0.94× | **0.979** | 0.908 | 0.841 |
| Sonnet 5.5 | ripgrep | 1.01× | 1.000 | 1.000 | 1.000 |
| Sonnet 5.5 | all (`sonnet55-tests-walk2`) | 0.98× (turns 0.76×) | **0.990** | 0.954 | 0.920 |
| Haiku 5.5 | tokio | **0.46×** | 0.836 | 0.885 | 0.897 |
| Haiku 5.5 | ripgrep | 0.85× | 1.000 | 1.000 | 0.958 |
| Haiku 5.5 | all (`haiku55-tests-walk2`) | **0.65×** (turns 0.56×) | 0.918 | 0.942 | 0.928 |

- Sonnet: S is never below A on any question; tokio meets D5 (+0.071 at 0.94×); overall
  +0.036 at 0.98× (ripgrep is at the ceiling for every arm). Round 1 → 2 on tokio:
  0.877 → 0.979.
- Haiku: ripgrep fixed by `likely` (round 1 trial 3 returned 134 tests, 0.09; now 1.000
  in all trials). Tokio still loses: trial 3 returned the whole list for `globals` (52)
  and `async_trace_leaf` (41), where no test body names a guard word, so no `likely`;
  trial 1 kept the Windows signal tests and dropped `pidfd_reaper.rs` (its group comes
  late: chains are ordered shortest first). A is noisy on the same questions (`globals`
  0.08 in one trial).
- D5 not met on either model overall. Open: guards on runtime state (signal driver on,
  I/O enabled) that no test body names; ordering groups by `likely`/test-code helpers
  before long chains.


### Harder ripgrep tests questions — 2026-11-16/17

The round 2 ripgrep set was at the ceiling (every arm 1.000): 6 of 8 questions had 1–3
tests, most calling the function directly. `benches/efficacy/tests_keys_hard.py` picks
functions that the tests reach only through other functions, with tool-independent rules:
- candidates: non-test `fn`s under `crates/` (no trait impl, no `const fn`), at least one
  caller outside tests, at most 2 mentions in test code (plain text); 733 candidates;
- keys: the test run (`tests_keys.probe`), not any arm's tool; 300 probes
  (`tasks/tests_hard_probes.json`);
- pick: 5–40 key tests, one question per name, sha1 order of `path:line`. Set 1
  (`ripgrep-session-tests-hard`) = picks 1–8; set 2 (`…-hard2`, holdout) = picks 9–16.

Set 1: `write_exceeded_line`, `sink_slow_multi_line`, `cross`, `trim_ascii_prefix`
(standard.rs:1620), `make_not_prefix`, `generate_work`, `visit`, `make_inexact` (6–17
tests each, none named in a test body). Set 2: `matched_dir_entry`, `get_work`,
`trim_line_terminator`, `add_child_path`, `append_char`, `is_line_dependent`,
`create_gitignore`, `sink_matched_inverted`.

What makes them hard: runtime guards. `printer`: 62 tests reach the target through the
test helper `sink`; only the multi-line ones run it (`if self.multi_line() && …`).
`regex`: most key tests sit behind the test helper `e`; the 90 tests through
`RegexMatcher::new` almost never run the target.

Bugs found on the way:
- `use crossbeam_deque::{Stealer, Worker as Deque}` made the local `struct Worker` look
  external (`imported_root` took the path of a `use … as` for the bound name): the walk
  found 0 of 13 tests for `generate_work`. Fixed (`0e06b42`); walk recall on set 1
  0.875 → 1.000.
- The `--tests` note on stderr landed mid-line in a merged capture: stdout is flushed first.
- `likely` from guard words that the caller binds: `while let Some((start, end)) =
  stepper.next(bytes)` marked 1 wrong test of 70; Haiku answered with it (0.0).
  `guard_words` now drops names the caller binds (`bind::bound_names`), lowercase path
  segments (`hir::`) and methods called on a bound name. Offline, 24 questions:
  likely-first recall 0.802 → 0.912, F1 0.702 → 0.681; set 2 (holdout): recall 0.757 →
  0.876, F1 0.570 → 0.613. Tried and dropped: guards at depth ≤ 1 (recall 0.861, F1
  0.659); following `let NAME = VALUE` to VALUE's words (recall 0.870: `Match`, `TSeq`,
  `trim_ascii` from locals no test sets); no impl-type words (F1 0.664 → 0.656,
  `quit_byte` recall 1.00 → 0.17).
- Agents read an early `return` inside X as a guard (`trim_ascii_prefix` returns at once
  unless `trim_ascii`; the key counts every test that calls it). Routing now says "X runs
  even if it returns at once".

Group features over 32 questions (questions with > 20 walk tests): a group whose entry is
in the target's file has precision 0.34 (others 0.08) and holds 59 % of the key tests;
chains of length ≤ 3 are precise (0.54–0.91) but rare. No clean rule for which groups
to keep.

Still open: `append_char` — `from_str` in `impl FromStr` runs through `str::parse`, which
names no `from_str`; the walk misses those tests (std-trait desugaring: `parse`, `into`,
`?`).

### Live round 3 — 2026-11-16, `0e06b42`, set 1 only (3 trials, `--warm-tree`)

| Model | S cost vs A | S acc | A acc | Askills acc |
| --- | --- | --- | --- | --- |
| Sonnet 5.5 | 0.91× | 0.895 | **0.928** | 0.891 |
| Haiku 5.5 | 0.95× | 0.801 | **0.861** | 0.907 |

The set separates the arms, in grep's favour. S made 6 Reflex calls in 24 questions
(Sonnet), 10 (Haiku). The gap is `trim_ascii_prefix` (S 0.0 in 3/3 Haiku, 1/3 Sonnet
trials: the early return read as a guard).

### Live round 4 — 2026-11-17, `66400c7`: a wording regression

Same plan, sets 1 + 2 + tokio. Routing said "a test runs X **when** it makes each guard
true" (was "only if"). Sonnet: S 0.867 vs A 0.941 at 0.66× cost; tokio `globals` 1.0 →
0.27 in 3/3 trials (S kept all 53 tests the walk lists). Haiku: S 0.745 vs A 0.924 at
0.31×. "Only if" is the filter; `32f562e` restores it (`tests/plugin_manifest.rs` says
why). Haiku also returns the whole walk list when it cannot check the guards (`cross`
115 tests, F1 0.2, in 2 of 3 trials).

### Live round 5 — 2026-11-17, `32f562e` (sets 1 + 2 + tokio, 3 trials, `--warm-tree`)

API-equivalent cost. A has no plugin, so its rounds 4 and 5 pool (6 trials) as a steadier
baseline: Sonnet A pooled 0.902, Haiku A pooled 0.916.

| Model | Set | S cost vs A | S acc | A acc | Askills acc |
| --- | --- | --- | --- | --- | --- |
| Sonnet 5.5 | hard (set 1) | 1.04× | **0.933** | 0.799 (pooled 0.859) | 0.880 |
| Sonnet 5.5 | hard2 (holdout) | 0.81× | 0.928 | 0.949 (pooled 0.949) | 0.941 |
| Sonnet 5.5 | tokio | **0.64×** | **0.934** | 0.841 (pooled 0.899) | 0.880 |
| Sonnet 5.5 | all (`sonnet55-tests-walk5`) | **0.81×** | **0.932** | 0.863 (pooled 0.902) | 0.901 |
| Haiku 5.5 | hard (set 1) | 0.65× | 0.836 | 0.905 | 0.950 |
| Haiku 5.5 | hard2 (holdout) | 0.47× | 0.765 | 0.883 | 0.901 |
| Haiku 5.5 | tokio | **0.55×** | **0.968** | 0.933 | 0.883 |
| Haiku 5.5 | all (`haiku55-tests-walk5`) | 0.63× | 0.856 | 0.907 (pooled 0.916) | 0.911 |

- Sonnet: S meets D5 against this round's A (+0.069 at 0.81×); against pooled A it is
  +0.030 at 0.81×. `trim_ascii_prefix` fixed (S 0.77–0.80 in 3/3; round 4 0.0 twice).
- Haiku: tokio meets D5 (+0.035 at 0.55×). The hard sets lose: `sink_matched_inverted`
  S 0.0 in 3/3 (a long guard trace that kept the 3 multi-line printer tests; the key is
  the 5 `glue.rs` tests that `SearcherTester` runs in multi-line mode), `cross` /
  `make_inexact` 0.43 / 0.49 in one trial (part of the whole walk list),
  `trim_line_terminator` 0.04 once, `append_char` 0.8 (the `FromStr` gap).

### Round 6 changes — 2026-11-18, offline
Where Haiku lost in round 5 (S vs A, per answer: hits / size / key):
- Kept too much: `cross` 13/47 of 13, `make_inexact` 10/31 of 10, `trim_line_terminator`
  20/70 of 20. Grep agents build the list bottom-up and start small; S agents get 70–134
  tests and must filter.
- Dropped the wrong tests: `sink_matched_inverted` 0/3 of 5 in 3/3. The 6 printer
  `invert*` tests do not run it (checked with a marker: `multi_line_with_matcher` is
  false, as `grep_regex::RegexMatcher` cannot match `\n` for `(?s:.{0})Sherlock`). Haiku
  read that guard and judged the regex the wrong way round. No tool change fixes that.
- `append_char` 4/4 of 6: two tests call `.parse::<HyperlinkFormat>()`.

Changes:
- **Early exits are guards** (`bind::guard_parts`): `if C { …; return }` before a call →
  `unless C` (`if !C` → `if C`), `let P = V else { return }` → `let P = V`; also
  `continue`, `break`, `panic!`, `unreachable!`, `bail!`; nearest 3 per line. The
  decisive guard of `cross` was invisible: `InnerLiterals::new` returns early when no
  line terminator is set, so the 100 `RegexMatcher` tests do not run it. Same for
  `write_colored_matches` (`unless !…supports_color() || spec.is_none()`: printer tests
  use `NoColor`).
- `likely` still takes only the condition around the call: with the early exits too,
  `quit_byte` went 9 → 86 tests (`unless self.sink.match_count == 0` adds `sink`).
- **Guards per test group**: JSON `chain_guards` `{calls_at: [[depth, "FN LINE: GUARD"]]}`;
  the text prints `guards 3+ calls away:` under each group (at most 4), as the list of
  calls near it stops at 2 calls. Largest text: ripgrep 12,130 → 12,996 B, tokio 17,725 →
  19,017 B.
- **`str::parse`**: for `from_str` in `impl FromStr for T`, a line with `parse::<T>` or
  `: T = ….parse()` is a call. Walk recall on the 24 ripgrep keys 0.986 → 1.000.
- Offline `likely` unchanged (ripgrep likely-first F1 0.646 → 0.655 with the parse fix;
  tokio walk recall 0.955 both).

### Live round 6 — 2026-11-18, walk6 (early exits + group guards, no parse fix), S only
S arm only, 3 trials; A pooled from rounds 4 and 5 (6 trials). API-equivalent cost.

| Model | Set | S cost vs pooled A | S acc (round 5) | S acc (round 6) | pooled A acc |
| --- | --- | --- | --- | --- | --- |
| Haiku 5.5 | hard | 0.38× | 0.836 | 0.844 | 0.912 |
| Haiku 5.5 | hard2 | 0.44× | 0.765 | **0.838** | 0.903 |
| Haiku 5.5 | tokio | 0.17× | 0.968 | 0.812 | 0.931 |
| Sonnet 5.5 | hard | 0.97× | 0.933 | 0.924 | 0.859 |
| Sonnet 5.5 | hard2 | 0.74× | 0.928 | 0.917 | 0.949 |
| Sonnet 5.5 | tokio | 0.58× | 0.934 | 0.901 | 0.898 |

- Haiku hard sets: `cross` 0.43/0.93/1.0 → 0.96/0.96/0.93, `trim_line_terminator`
  0.44/0.87/0.04 → 0.78/0.89/0.74, `make_inexact` 0.49 → 0.87–0.95.
- Haiku tokio: 2 of 3 sessions were short (28 and 18 tool calls; round 5: 58–70) and
  returned the whole walk list (`globals` 52 for a key of 4). Short sessions so far:
  rounds 1, 2, 4, 5, 6 = 0, 1, 1, 0, 2 of 3. The short session read the walk through
  `--json` from question 3 on, and the JSON had no guard rule: the walk JSON now carries
  it as `note` (walk7).

### Live round 7 — 2026-11-18, walk7 (round 6 + `str::parse` + JSON `note`), S only
Haiku: tokio 6 trials, hard sets 3 each; Sonnet 3 each. A pooled from rounds 4 and 5.

| Model | Set | S cost vs pooled A | S acc | pooled A acc |
| --- | --- | --- | --- | --- |
| Sonnet 5.5 | hard | 0.87× | **0.929** | 0.859 |
| Sonnet 5.5 | hard2 | 0.74× | 0.948 | 0.949 |
| Sonnet 5.5 | tokio | **0.67×** | **0.938** | 0.898 |
| Sonnet 5.5 | all | **0.75×** | **0.939** | 0.902 |
| Haiku 5.5 | hard | 0.49× | 0.756 | 0.912 |
| Haiku 5.5 | hard2 | 0.49× | 0.888 | 0.903 |
| Haiku 5.5 | tokio | 0.38× | 0.858 | 0.931 |
| Haiku 5.5 | all | 0.43× | 0.834 | 0.916 |

- Sonnet meets D5 against pooled A (+0.037 at 0.75×). `append_char` 1.0 in 3/3 on Haiku.
- Haiku: 2 of 12 sessions short (8 and 13 tool calls), each returning the whole walk
  list (`cross` 115 tests for 13). The JSON `note` did not stop it: tokio trial 4 quoted
  the rule and listed 51 tests anyway.
- Haiku rounds 6 + 7 by session kind: normal sessions hard 0.876, hard2 0.863, tokio
  0.881 (pooled A 0.912 / 0.903 / 0.931); short sessions 0.418 (hard), 0.766 (tokio).
  So the gap is both: the short "whole list" sessions, and filtering that drops too much
  or too little in normal ones (`globals` 1/7, 1/6, 3/51 of 4 hits).

### Round 8 changes — 2026-11-19, the setter check (walk8, Reflex 2.3.1 dev)
Goal: make Haiku's lazy answer (the whole walk list) close to right, so the walk itself
leaves out the tests that cannot pass a guard.
- The walk records every call edge with its guard parts, also into functions seen
  before (`calls_of`), and every function each test calls (`test_calls`).
- `set_words`: the names a guard needs on. `if x.w`, `while x.w`, `let Some(p) = x.w`,
  `unless x.w.is_none()`, `else of if !x.w`, each part of `a && b`. Nothing for `||`,
  comparisons or negated parts. A standalone name bound in the function (`if enabled`)
  is a local, not a setting. A call with arguments (`self.include(&label)`) is a
  computation: not a setting itself, but a one-expression function is expanded
  (`exceeds_max_columns` → `self.config().max_columns.map_or(false, …)` → `max_columns`).
- `bind::sets_word`: a body sets `w` with `.w(v)`, `w: v`, `w = v`, where `v` is not
  `None`, `false` or empty. So `.w()` (a getter) and `path: None` do not count.
- A name is a setting only when a walked test, or a walked function other than the
  guard's own, sets it (`binary_byte_offset` is state `detect_binary` keeps).
- A test is left out (`unset`) when no path to the target passes: on each path, a guard
  needs a setting that neither the test nor a function above it sets, up to the call
  line. The cut at the call line matters: `build_many` writes `config.line_terminator`
  after it calls `InnerLiterals::new`.
- Dead ends: expanding a predicate through a method call with arguments
  (`with_inner(|inner| …)` → `with_mut`) lost a `waker_ref` key test: tests call
  `.with_mut(closure)`. Fixed by taking only field reads and empty getters.

Offline (32 questions, compiled keys), walk7 → walk8:

| | walk recall | walk F1 | likely-first F1 | likely-first recall |
| --- | --- | --- | --- | --- |
| walk7 | 0.989 | 0.600 | 0.670 | 0.913 |
| walk8 | 0.989 | **0.742** | **0.751** | 0.913 |

Key tests lost: 0. Questions that narrowed (tests kept / key):
`trim_ascii_prefix` (util) 70 → 3 / 3, `write_exceeded_line` 70 → 17 / 17,
`is_line_dependent` 70 → 8 / 7, `cross` 115 → 21 / 13, `make_not_prefix` 115 → 21 / 6,
`make_inexact` 115 → 21 / 10, `sink_slow_multi_line` 70 → 26 / 11,
`sink_matched_inverted` 134 → 11 / 5.
Not narrowed: `trim_line_terminator` and `trim_ascii_prefix` (standard) pass through
`supports_color()`, which depends on the writer type; tokio guards (`globals`
`if enabled`, a parameter set from `cfg.enable_io`) need the argument followed to the
caller. `sink_matched_inverted` keeps 6 printer `invert` tests: the binder links
`search_reader` to `SliceByLine::run`, not `ReadByLine::run`.

### Live round 8 — 2026-11-19, walk8 (setter check), S only
Haiku: tokio 6 trials, hard sets 3 each; Sonnet 3 each. A pooled from rounds 4 and 5.

| Model | Set | S cost vs pooled A | S acc (round 7) | pooled A acc |
| --- | --- | --- | --- | --- |
| Sonnet 5.5 | hard | 0.58× | 0.826 (0.929) | 0.859 |
| Sonnet 5.5 | hard2 | 0.69× | 0.930 (0.948) | 0.949 |
| Sonnet 5.5 | tokio | 0.59× | **0.979** (0.938) | 0.898 |
| Sonnet 5.5 | all | 0.62× | 0.912 (0.939) | 0.902 |
| Haiku 5.5 | hard | 0.06× | 0.709 (0.756) | 0.912 |
| Haiku 5.5 | hard2 | 0.28× | 0.834 (0.888) | 0.903 |
| Haiku 5.5 | tokio | 0.27× | 0.841 (0.858) | 0.931 |
| Haiku 5.5 | all | 0.22× | 0.795 (0.834) | 0.916 |

- Worse on ripgrep: both models now trust the narrowed list. Sonnet `sink_slow_multi_line`:
  round 7 saw "70 tests" and "likely: 26 of the 70", read `needs_match_granularity` and
  answered 18 (key 11); round 8 saw "26 tests", "likely: 26 of the 26", ran one call and
  answered 26. `trim_ascii_prefix` (no test left out): Sonnet read "no tests left out"
  as "every guard passed" and answered 70 (round 7: 19).
- All 3 Haiku hard sessions were short (~100 s): each answer is the walk list.
- walk9: `likely` is dropped when it marks every kept test; the `left out` line and the
  JSON `note` add "the walk checks no other guard: check the rest for the N tests kept".

### Live round 9 — 2026-11-19, walk9 (round 8 + "the walk checks no other guard"), S only
Same plan as round 8. A pooled from rounds 4 and 5. Cost is API-equivalent.

| Model | Set | S cost vs pooled A | S acc (round 8, round 7) | pooled A acc |
| --- | --- | --- | --- | --- |
| Sonnet 5.5 | hard | 0.83× | **0.908** (0.826, 0.929) | 0.859 |
| Sonnet 5.5 | hard2 | 0.80× | 0.953 (0.930, 0.948) | 0.949 |
| Sonnet 5.5 | tokio | **0.70×** | **0.975** (0.979, 0.938) | 0.898 |
| Sonnet 5.5 | all | **0.77×** | **0.945** (0.912, 0.939) | 0.902 |
| Haiku 5.5 | hard | 0.06× | 0.709 (0.709, 0.756) | 0.912 |
| Haiku 5.5 | hard2 | 0.80× | 0.894 (0.834, 0.888) | 0.903 |
| Haiku 5.5 | tokio | 0.23× | 0.847 (0.841, 0.858) | 0.931 |
| Haiku 5.5 | all | 0.30× | 0.816 (0.795, 0.834) | 0.916 |

- Sonnet meets D5 (+0.043 at 0.77×), its best round. The sentence brought back its own
  guard checks: `cross` 13/14 in 3 of 3 (round 8: 16–21), `make_not_prefix` 6–7 (7–9),
  `trim_ascii_prefix` 19–27 (19–70).
- Haiku: all 3 hard-set sessions were short again ($0.11 each); each answer is the walk
  list. The setter check made those lists shorter (`cross` 21, was 115), but
  `trim_ascii_prefix` (1620) still returns 70 for a key of 12. Haiku's score on the hard
  set is the walk's F1, so the next gain is in the walk: more guard kinds judged.

### Round 10 changes — 2026-11-21, more guard kinds (walk10, Reflex 2.3.1 dev)
Goal (from round 9): Haiku's hard-set answer is the walk list, so the walk must judge
more guards itself.
- **Parameter guards** (`if enabled`): `param_need` follows the parameter to what each
  caller passes (`create_io_stack(cfg.enable_io)` → `enable_io`), up to `PARAM_DEPTH`=3
  callers; call sites off the walk are found by name, at most `PARAM_SITES`=8.
- **Variant guards** (`match self { TimeDriver::Enabled { driver, .. } => …}`):
  `variant_need` reads where the variant is built (at most `VARIANT_BUILDS`=8 lines) and
  takes the conditions around each build (`if enable` → the parameter → `enable_time`).
  A build with no condition, or in a test, gives no need. Std types are skipped.
- **Setter functions** (`setters_of`): free functions count only in their own file and
  only in files on the walk; methods only when they act on `self` (`self.enable_io()`);
  associated functions with no `self` are named with their type (`Builder::new`) and
  count only in walk files (ripgrep's test-only `RegexMatcher::new` in
  `searcher/testutil.rs` set `multi_line` for every printer test). Past
  `SETTERS_DIRECT`=6 direct setters (counting the ones off the walk), only a direct
  setting counts: `Config::default { path: true }` → `StandardBuilder::new` credited
  every test with the sink's `path` (`is_line_dependent` 8 → 70 tests).
- `line_sets`: a condition (`if self.multi_line(..)`) or `let m = self.w(..)` reads the
  word, it does not set it; a one-line function's body after `{` is read.
- **Forwarders cost no level** (`forwards`: every body line calls the callee, or is a
  `let` / `if` / `match` / brace). tokio's typed path from `smoke` to `instant_to_tick`
  is 11 calls. On a chain with a possible hop the forwarders cost a level again: untyped
  `new` calls reach `Walk::new`, and free hops took `add_child_path` 41 → 153 tests.
  Walk depth 12 instead was tried: `smoke` found, but 18 s and 28 KB (forwarders: 13–17 s).
- Binder: a same-name function whose argument takes no closure no longer stops closure
  parameter typing (`self.enter(|mut core, context| ..)` next to `Context::enter(&self,
  core, f)`); a path through a `use std::…` import is std (`thread::sleep`); a `cfg` pair
  of aliases (`type ProcessDriver = process::Driver` / `= SignalDriver`) is `This` when
  either is the target's type. Variant fields (`Pick::Named`) and `Option<T>` fields type
  their bindings; `take` keeps the type.

Offline (32 questions, compiled keys), walk8 → walk10:

| | walk recall | walk F1 | likely-first F1 | likely-first recall |
| --- | --- | --- | --- | --- |
| walk8 | 0.989 | 0.742 | 0.751 | 0.913 |
| walk10 | 0.989 | **0.749** | **0.759** | 0.913 |

Key tests lost: 0. `globals` 23 → 9 tests (F1 0.30 → 0.62; 15 left out, they set no
`enable_io`), `instant_to_tick` 9 → 8 (F1 1.00). Worse: `async_trace_leaf` 23 → 28
(F1 0.56 → 0.49); `cross`, `make_not_prefix`, `make_inexact` keep one more test.
Not judged yet: `supports_color()` (writer type), `needs_match_granularity`, tests in
`cfg(loom)` files (tokio's `cfg_loom!`: a plain `rfx refs instant_to_tick --tests`
keeps 2 loom tests; the scorers count tests in files the test build never compiles
neither way, `score_tests.py`).

### Live round 10 — 2026-11-21, walk10 (more guard kinds), S only
Same plan as rounds 8–9. A pooled from rounds 4 and 5. Cost is API-equivalent.

| Model | Set | S cost vs pooled A | S acc (round 9) | pooled A acc |
| --- | --- | --- | --- | --- |
| Sonnet 5.5 | hard | 0.74× | 0.869 (0.908) | 0.859 |
| Sonnet 5.5 | hard2 | 0.69× | 0.928 (0.953) | 0.949 |
| Sonnet 5.5 | tokio | 0.67× | 0.961 (0.975) | 0.898 |
| Sonnet 5.5 | all | **0.70×** | 0.920 (0.945) | 0.902 |
| Haiku 5.5 | hard | 0.42× | **0.784** (0.709) | 0.912 |
| Haiku 5.5 | hard2 | 0.32× | **0.912** (0.894) | 0.903 |
| Haiku 5.5 | tokio | 0.48× | **0.904** (0.847) | 0.931 |
| Haiku 5.5 | all | 0.43× | **0.867** (0.816) | 0.916 |

- Haiku: best round on the tests sets (+0.051). tokio: `globals` 4/9 in 5 of 6 trials
  (round 9: 1/9, 1/16, 4/52), `instant_to_tick` finds all 8 in 4 of 6 (round 9: 2 of 6).
  Hard set: 1 session in 3 checks the guards itself (`cross` 13/13, `make_inexact`
  10/10, `make_not_prefix` 6/6, `trim_ascii_prefix` 12/18); the other 2 still return
  walk lists (`trim_ascii_prefix` 70 for a key of 12: `supports_color()` is not judged).
- Sonnet: −0.025, still over A at 0.70× (meets D5's cost bar at higher accuracy). Most
  of the drop is one `cross` answer: the walk kept all 13 key tests in 22, Sonnet read the
  regex patterns itself and kept 3. `trim_line_terminator` 31 (round 9: 24–26). With 3
  trials per set this is within run-to-run noise; no walk change caused it.
- Next for Haiku's hard set: judge `supports_color()` (the writer type) and
  `needs_match_granularity`; the walk list is its answer in 2 of 3 sessions.

### Round 11 changes — 2026-11-21, locals and filled collections (walk11, Reflex 2.3.1 dev)
Goal (from round 10): judge ripgrep's color and match-granularity guards, so the walk
list for `trim_ascii_prefix` is close to its key.
- `supports_color()` itself is not judged: the writer type (`NoColor`, `Ansi`) is in
  termcolor, outside the tree. The walk judges the guard's other part instead:
  `unless !…supports_color() || spec.is_none()` needs `spec` on.
- **A local read from the settings** (`let spec = self.config().colors.matched()`):
  `bind::let_value` reads the last `let` of the local before the guard; the need is the
  last field of the `self` chain (`colors`, set by `color_specs`). The last field, not
  each: `self.config.colors` also reads `config`, which every build copies.
- **A collection that must not be empty** (`else of if self.sunk.matches().is_empty()`,
  `if !x.is_empty()`): `fill_need` finds the lines in the walk's files that fill it
  (`matches.push(…)`, at most `FILL_SITES`=4) and takes their conditions (`if
  !self.needs_match_granularity { return }` in `record_matches`). A field named like a
  method of its file holds what the method returns: `bind::fn_tail` reads the method's
  last expression with its `let`s put in, and `or_clauses` turns `(color && colored) ||
  column || …` into clauses that each need one word (`colors or column or replacement or
  per_match or only_matching or stats`). A part of an `&&` with no setting is left out
  (the need is weaker); a truthy call names itself (`supports_color`, no setter, so its
  clause is dropped). Naming the field instead (`wtr`) lost the one color test.
- **Conditions around the nearest one** (`bind::guard_parts_outer`, at most 3) are
  judged too, not shown: ripgrep's `sink` calls `sink_slow_multi_line` under `if
  self.multi_line()`, inside `else of if …matches().is_empty()`.
- `sets_word`: a default value (`ColorSpecs::default()`, `Default::default()`) and a
  wrapped off value (`Arc::new(None)`) are off; a `let` of a local with the setting's
  name sets nothing (`let stats = if self.config.stats { … }` in `Standard::sink`
  credited every test with `stats`).

Offline (33 questions, compiled keys):

| | walk recall | walk F1 | likely-first F1 | likely-first recall |
| --- | --- | --- | --- | --- |
| walk10 | 0.989 | 0.749 | 0.759 | 0.913 |
| rule A only (locals) | 0.989 | 0.769 | 0.778 | 0.913 |
| walk11 (A + collections) | 0.989 | **0.781** | **0.790** | 0.913 |

Key tests lost: 0; no other question changed. `trim_ascii_prefix` (key 12) 70 → 20
tests (F1 0.29 → 0.75), `trim_line_terminator` (key 20) 70 → 27 (0.44 → 0.85),
`sink_slow_multi_line` 26 → 19 (0.59 → 0.73). Left: the 8 extra `trim_ascii_prefix`
tests set every setting, but their regex cannot match a line terminator, so
`multi_line()` is false at run time (`multi_line_with_matcher`): not static.

### Live round 11 — 2026-11-21, walk11 (locals and filled collections), S only
Same plan as rounds 8–10. A pooled from rounds 4 and 5. Cost is API-equivalent.

| Model | Set | S cost vs pooled A | S acc (round 10) | pooled A acc |
| --- | --- | --- | --- | --- |
| Sonnet 5.5 | hard | 0.79× | **0.908** (0.869) | 0.859 |
| Sonnet 5.5 | hard2 | 0.50× | 0.938 (0.928) | 0.949 |
| Sonnet 5.5 | tokio | 0.72× | **0.977** (0.961) | 0.898 |
| Sonnet 5.5 | all | **0.68×** | **0.941** (0.920) | 0.902 |
| Haiku 5.5 | hard | 0.23× | **0.826** (0.784) | 0.912 |
| Haiku 5.5 | hard2 | 0.15× | 0.911 (0.912) | 0.903 |
| Haiku 5.5 | tokio | 0.29× | 0.857 (0.904) | 0.931 |
| Haiku 5.5 | all | **0.25×** | 0.865 (0.867) | 0.916 |

- Haiku hard set: every session returns the walk lists, now close to the keys:
  `trim_ascii_prefix` 12/20 in 3 of 3 (round 10: 12/70, 12/70, 12/18),
  `trim_line_terminator` 20/27 in 3 of 3 (19/33, 20/70, 20/31), `sink_slow_multi_line`
  11/19. Cost fell 0.43× → 0.25×: it checks less by hand.
- Haiku tokio −0.047 is not the walk (no tokio question changed offline): one
  `async_trace_leaf` answer 2/49 of 9, one `globals` 1/6 of 4, `waker_ref` 11/20 of 14
  in 3 of 6 (round 10: 14/26 in 3). Run-to-run noise with 6 trials.
- Sonnet: best round, +0.039 over A at 0.68× its cost (D5 met).
- Haiku is still 0.051 under A overall, at a quarter of its cost. Its errors now are
  walk precision (`async_trace_leaf` 9 in 19–52, `set_thread_id` 18 in 48–56,
  `spawn_named` 2 in 15) and one-off misses on tokio.

## Held-out check of the walk rounds — 2026-11-22, offline, frozen walk1–walk11 (2.3.1 dev)

Why: rounds 8–11 were tuned on the same 33 questions they were scored on
(`MULTI_LANGUAGE_PLAN.md`, risk "overfitting"). New questions, keys from test runs only:
- ripgrep: 39 (`tasks/tests_holdout_ripgrep.json`): every `tests_hard_probes.json`
  pick after sets 1–2 (5–40 key tests, sha1 order), less `quit_byte` (easy set).
- tokio: 16 (`tasks/tests_holdout_tokio.json`): `tests_keys.py --per-repo 24`, the 16
  after the 8 used; 7 have 5+ key tests, 9 have 1–4.

| build | tuned 33: recall / F1 | ripgrep held-out: recall / F1 / likely-first F1 | tokio held-out: recall / F1 |
| --- | --- | --- | --- |
| walk1 | — | 0.880 / 0.477 / 0.477 | 0.790 / 0.445 |
| walk5 | — | **0.931** / 0.496 / 0.517 | 0.852 / 0.440 |
| walk8 | 0.989 / 0.742 | 0.901 / 0.595 / **0.576** | 0.852 / 0.440 |
| walk9 | — | 0.901 / 0.595 / 0.576 | 0.852 / 0.440 |
| walk10 | 0.989 / 0.749 | 0.897 / 0.581 / 0.536 | **0.873** / **0.463** |
| walk11 | 0.989 / **0.781** | 0.892 / **0.598** / 0.541 | 0.873 / 0.463 |

Findings:
- **The setter check (walk8) carries over**: ripgrep held-out F1 0.496 → 0.595. Most of
  it is the regex-crate questions (`union` 115 → 22 tests, `enforce_literal_len`,
  `is_poisonous`, `has_poisonous_literal`, `match_by_line_fast_invert` 134 → 11).
- **Rounds 10–11 mostly fit the tuned set**: tuned F1 +0.039, ripgrep held-out +0.003,
  tokio +0.023. Walk11's rules fire on 2 held-out questions (`write_colored_matches`
  70 → 27, `start_color_match` 70 → 27), not on tokio.
- **"No key test lost" did not hold out.** Walk11 drops 23 key tests on 5 questions:
  `allocate` and `replace_with_captures_in_context` lose all 10 (since walk10);
  `add_bytes_printed`, `add_searches`, `add_elapsed` lose 1 each (walk11, `stats`).
  Cause of the 10s: `StandardSink::replace` has two callers, `matched` (no guard) and
  `context` (`if searcher.invert_match()`). The walk keeps one path,
  `context → replace`, so the setting check judges only that guard and leaves out 64
  tests, 10 of them in the key. A function with several callers must count each path.
- **Recall was lower than the tuned set says**: 0.89 ripgrep, 0.87 tokio (tuned 0.989).
  Misses in every build: `from_entry_os` 0/13, `absolute_base` 0/29 (the walk finds 1
  test), `value_to_bucket` 0/4.
- **`likely` got worse after walk8** (ripgrep likely-first recall 0.759 → 0.702,
  tokio `new_unnamed` 1.00 → 0.07, `file_type` 1.00 → 0.07 in walk10).
- Absolute level: held-out F1 ~0.60 (ripgrep), ~0.46 (tokio) vs 0.78 tuned. The live
  numbers of rounds 8–11 were on tuned questions; they overstate the held-out case.

These held-out sets are now used (the `replace` cause was read from them). The next
check needs new probes.

### Walk12 — 2026-11-22, two fixes from the held-out check (2.3.1 dev)

- **Every trait method of a hopped type is a path.** The walk hopped a type once
  (`hopped: HashSet`); a second method of the same impl (`matched` after `context`)
  got no callers. Now the type's callers are kept (`hopped: HashMap<type, edges>`) and
  given to each method: no function is walked twice (`seen`), but `calls_of` records
  each path. Test: `refs_tests_counts_every_trait_method_of_a_hopped_type`.
- **`definition` is the target's.** Forwarders taken at depth 0 (`free_hops`) were bound
  at depth 0 too and overwrote it (`leaf` showed `replace`). `likely` takes words from
  `definition.impl`, so this also fed it a wrong type.

| set | walk11 recall / F1 / likely-first F1 / likely-first recall | walk12 |
| --- | --- | --- |
| tuned 33 | 0.989 / 0.781 / 0.790 / 0.913 | same |
| ripgrep held-out 39 | 0.892 / 0.598 / 0.541 / 0.702 | **0.944** / **0.611** / **0.554** / **0.753** |
| tokio held-out 16 | 0.873 / 0.463 / 0.539 / 0.735 | 0.873 / 0.463 / **0.555** / **0.793** |

Changed questions: `allocate`, `replace_with_captures_in_context` 6 tests (0 of 10 in
the key) → 70 (10 of 10; F1 0.00 → 0.25); tokio `new_unnamed` likely 1 → none, F1
0.13 → 0.38. Still lost on held-out: 1 key test each on `add_bytes_printed`,
`add_searches`, `add_elapsed` (`stats`).

### Walk13 — 2026-11-22, a field built from a conditional local (2.3.1 dev)

Cause of the 3 `stats` losses: ripgrep's `SummaryBuilder::sink_with_path` builds the
sink's `stats` from `let stats = if self.config.stats ||
self.config.kind.requires_stats() { Some(…) } else { None };`. Since walk11 a `let`
sets nothing, so `SummarySink::finish` (`if let Some(ref mut stats) = self.stats`)
needed `stats`, and `count_matches` (`.kind(SummaryKind::CountMatches)`) was left out.

Rules (`local_need`, `bind::true_variants`, `bind::sets_word`):
- A field read by a guard, built in the guard's own file (else the walk's files) from
  `let w = if COND { on } else { None | false }`, needs what `COND` needs
  (`or_clauses`). Only lines that are the `let` itself; the same condition twice is one.
- A method in `COND` whose body is a `match` of `true` / `false` arms
  (`requires_stats`) needs one of its `true` variants (`CountMatches`).
- A variant given as a value (`.kind(SummaryKind::CountMatches)`, `kind: Kind::Quiet`)
  sets it; a pattern (`=>`, `|`) or a comparison (`==`, `!=`, `matches!`) does not.

| set | walk12 recall / F1 | walk13 |
| --- | --- | --- |
| tuned 33 | 0.989 / 0.781 | same |
| ripgrep held-out 39 | 0.944 / 0.611 | **0.949** / **0.612** |
| tokio held-out 16 | 0.873 / 0.463 | same |

The 3 questions: 77 tests (14 of 15 in the key) → 78 (15 of 15); the 16 summary tests
of other kinds stay out ("stats or CountMatches"). No question of the 88 loses a key
test now.

## Fresh held-out sets 2 and 3 — 2026-11-22, offline, frozen walk1 / walk11 / walk13 / walk14 (2.3.1 dev)

Why: the first held-out sets are used (the `replace` and `stats` causes were read from
them). Keys come from test runs only (`tests_keys_hard.py`, now `--repo`).

How:
- **Candidates**, as for the hard ripgrep sets: non-test `fn`s, not in a trait impl,
  with a caller outside tests and at most 2 mentions in test code. ripgrep 733 (430 new
  probed), tokio 1,664 (450 probed), delta 378 (all probed). Probes take ~5 s each.
- **Pick**: 5–40 key tests, sha1 order of `path:line`, no name used in
  `tests_keys.json` or the first held-out sets. ripgrep 87, tokio 53, delta 71.
- **Repeats**: ripgrep's 87 questions have 49 distinct key sets (one group of 14
  functions shares one set), tokio 53 → 27, delta 71 → 46. Kept: at most 2 questions per
  key set; a group goes whole to one set; groups go to set 2 and set 3 in turn.
- **Set 2** (`tasks/tests_holdout2.json`, 77: ripgrep 32, tokio 17, delta 28) is for
  checks. **Set 3** (`tasks/tests_holdout3.json`, 78: 32 / 17 / 29) is sealed: score it
  only for a final check.
- **delta** (`dandavison/delta` 0.21.2, `c3962af`, 35k lines, 551 unit tests in
  `--bins`) is a new corpus. Config-driven, a different author. Its libgit2 build needs
  zlib headers (repos.md).
- Checks: every key test line is a test `fn` named in the run's test names (3,167
  lines, 0 bad); two delta keys read by hand (`write_boxed_with_underline` ←
  `test_commit_style_box_ul`, `hunk_removes_and_adds_lines` ← the side-by-side tests).

Key script fixes found on delta (`tests_keys.py`):
- `#[rstest]` makes a test (`TEST_ATTR`), and an attribute block can be longer than 6
  lines (`is_test_fn`: many `#[case]` lines).
- An rstest test name has case segments after the fn (`…::test_diff_real_files::
  case_1::args_1_vec___`): the fn is the last segment that names a test fn.
- Same test name in two files (`ansi::tests::test_truncate_str` in `ansi/mod.rs` and
  `ansi/console_tests.rs`): the file whose module path starts the name wins. Where the
  old rule gave an answer, the new rule gives the same one (ripgrep 35, tokio 77, delta
  3 names with 2+ test fns checked). 203 delta probes had failed as "unlocated"; 0 now.
- ripgrep keeps 52 "unlocated" probes: tests made by a macro (`glob::tests::any1`).
- `compiled_files` reads cargo's new layout too (`debug/build/<pkg>/<hash>/out/*.d`).
  ripgrep gains only `build.rs`, `build/probe.rs`; tokio unchanged.

Reflex bug found: walk11–walk13 panic on delta's `parse_command_line`
(`src/utils/process.rs:236`): `last_name` sliced at `rfind(..) + 1`, inside a `…`
(3 bytes). The whole `find_references` call failed. Walk14 fixes it; no crash on any of
the 378 delta functions. The scorer counts a crash as an empty answer.

Set 2 results (walk recall / walk F1 / likely-first F1; key tests left out by `unset`):

| build | ripgrep 32 | tokio 17 | delta 28 |
| --- | --- | --- | --- |
| walk1 | 0.930 / 0.418 / 0.418 | 0.745 / 0.529 / 0.529 | 0.730 / 0.142 / 0.142 |
| walk11 | 0.906 / 0.566 / 0.473; 10 lost | 0.815 / 0.549 / 0.592 | 0.771 / 0.137 / 0.153 (1 crash) |
| walk13 | 0.938 / 0.598 / 0.485; 0 lost | same as walk11 | same as walk11 |
| walk14 | 0.938 / 0.598 / 0.485 | 0.815 / 0.549 / 0.592 | **0.806 / 0.144 / 0.161** |

Findings:
- **ripgrep carries over**: walk1 → walk14 F1 0.418 → 0.598, recall up too. The
  walk12–13 fixes hold on new questions (walk11 lost 10 key tests, walk13 none).
- **tokio**: recall 0.745 → 0.815, F1 +0.020. `likely` helps (0.592 > 0.549).
- **delta is the weak case.** Median walk list 201 tests for a median 12 in the key; 23
  of 28 lists are over 3× the key. Recall 0.806. The rules add little there (F1 0.142 →
  0.144). Not yet read why (the set is for checks; read causes on set 2 only, then
  confirm on set 3).
- `likely` is below the walk on ripgrep (0.485 < 0.598): the `likely` regression of
  walk8–11 holds on new questions.
- `#[rstest]` fns are not tests to the binder (`bind::is_test_fn`, "do not count"):
  0 key tests in set 2, 5 of 522 in set 3.

### delta's settings in text — 2026-11-22, offline, frozen walk14 / walk15–18 (2.3.1 dev)

Cause of delta's long lists, read on set 2: delta's tests set options as text, not as
fields. A test passes `"--side-by-side"` to `make_config_from_args`, or a git config
string `"side-by-side = true"`. `sets_word` saw neither, so `side_by_side` was "not a
setting" (0 of 204 tests set it) and its guard was dropped. Every test then passed.

Rules added (`bind.rs`):
- `flag_sets`: `--w-w` (clap's flag for field `w_w`) sets `w_w`, unless an off value
  follows (`--w=false`) or it is `--no-w`. A 2+ word key first in a string or on its
  line (`"side-by-side = true"`) sets it too, unless its value is off.
- `built_flag_sets`: a test that builds its flags at run time (`format!("--{feature}")`)
  sets each flag its file names as a string (`"color-only"` in `BUILTIN_FEATURES`).
- `walk_tests` binds one level past `WALK_DEPTH` and records the calls of tests already
  listed. `test_word_diff` calls `with_input` (on level 8) and `with_args`. Only the
  `with_args` path was seen, and it needs `map_styles`, so 3 key tests were left out.

Set 2 delta (walk recall / walk F1 / likely-first F1; key tests left out by `unset`):

| build | delta 28 |
| --- | --- |
| walk14 | 0.806 / 0.144 / 0.161; 0 lost |
| walk15: `flag_sets` | 0.794 / 0.182 / 0.195; 4 lost |
| walk16: + level 9 that also lists its tests | 0.854 / 0.177 / 0.191; 0 lost |
| walk17: + level 9 for calls only | 0.804 / 0.181 / 0.195; 1 lost |
| walk18: + `built_flag_sets` | 0.806 / 0.177 / 0.187; 0 lost |
| walk20: + a variant's string (`variant_strings`) | 0.806 / 0.226 / 0.236; 0 lost |
| walk21: + derived values, declarations | 0.805 / 0.262 / 0.249; 1 lost (and ripgrep worse) |
| walk22: + declarations count as common, short flags | **0.806 / 0.262 / 0.248; 0 lost** |

Tuned, old held-out ripgrep and tokio, and set 2 ripgrep and tokio: walk18 = walk14,
0 lost. Example: `hunk_removes_and_adds_lines` 204 tests listed → 36.

Tried and not kept: walk16 (list level 9's tests). Recall rose (tuned 0.989 → 1.000,
old tokio 0.873 → 0.922, delta 0.806 → 0.854), but most new tests were wrong: ripgrep's
`matched_dir_entry` 20 → 41 tests, tuned F1 0.781 → 0.762. A deeper walk needs its own
precision first.

Walk20 (2026-11-22): `match decoration_style => DecorationStyle::BoxWithUnderline`
had no need, because both builds of the variant are match arms
(`bits if bits == BOX | UL => …`), which `variant_need` skips. When a variant has no
other build, the need is the string the code writes on one line with it, outside the
tests (`BoxWithUnderline(style) => (style, "box ul")`). A test sets it when one of its
strings holds the words between quotes or spaces (`"blue box ul"`). It is no need
when the string is also a `default_value`. `write_boxed_with_underline` 194 tests
listed → 6 (5 key), `write_boxed_with_horizontal_whisker` 88 → 2. Only these 2 of the
183 questions changed; the other sets are byte-identical.

Walk22 (2026-11-22): `if opt.computed.side_by_side` left out no test, because every
path "set" `side_by_side` three wrong ways:
- `set_options` assigns `opt.computed.side_by_side = side_by_side_is_active(opt.side_by_side, …)`
  and `Config::from` writes `side_by_side: opt.computed.side_by_side && !is_word_diff()`.
  A value that reads `.w` itself (with no `||`) passes the setting on; it sets nothing.
- `paint_minus_and_plus_lines` has the parameter `side_by_side: bool,` on its own line.
  `w: <type>` (`type_like`: a primitive, `&…`, `impl`/`dyn`, `Foo<…>`) declares `w`; it
  is no value.
- Short flags: `test_diff_header_relative_paths` passes `"-s"`. `short_flag` reads
  `#[arg(short = 's', …)]` above the field; a test naming `"-s"` sets the word.
Walk21 (the first two rules alone) lost ripgrep's `path` need (`from_path` 22 → 88
tests): the parameter lines had pushed `path` past `SETTERS_DIRECT` (6), the cut for a
word that many types share. Without them, `Config::default` (`path: true`) credited
every test. Declarations now count toward that cut without being setters (`declares`).
Changed questions: `config_max_line_length` 227 → 38 tests (34 key),
`wrap_minusplus_block` 194 → 34, ripgrep's `write_path`, `start_hyperlink` and
`end_hyperlink` 18 → 14 (F1 0.62 → 0.73). No other question changed.

Still open on delta: most lists are over 3× the key.

### The `likely` regression — 2026-11-22, offline, frozen walk23 / walk24 (2.3.1 dev)

`likely` (the tests whose body names the target, its type or a guard word) was worse
than the walk list on ripgrep: set 2 likely-first F1 0.492 vs walk F1 0.605. Per
question, `likely` hurt when the walk list was already short (22–45 tests) and `likely`
named 1–6 tests: `build_global` 45 tests, F1 0.85 → 0.00; `extract_untagged`,
`union`, `choose`, `file_type`: 1 test each. It helped on long lists (78–205 tests:
`add_bytes_printed`, `quit_byte`, `read_from`, delta's `write_hunk_header_raw`).

Rules simulated on the walk23 rows (likely-first F1; tuned / old ripgrep / old tokio /
set 2 ripgrep / set 2 tokio / set 2 delta):

| rule | F1 |
| --- | --- |
| `likely` past 20 tests (walk23) | 0.790 / 0.557 / 0.554 / 0.492 / 0.592 / 0.248 |
| past 40 | 0.809 / 0.631 / 0.483 / 0.579 / 0.592 / 0.275 |
| **past 50 (= past 60)** | **0.822 / 0.648 / 0.483 / 0.605 / 0.592 / 0.275** |
| 3+ marked tests | 0.809 / 0.646 / 0.554 / 0.569 / 0.592 / 0.238 |
| past 50, or under 30 tests with no `unset` and 3+ marked | 0.822 / 0.648 / 0.554 / 0.605 / 0.592 / 0.275 |
| never | 0.780 / 0.615 / 0.463 / 0.604 / 0.550 / 0.262 |

Kept: past 50 (`WALK_LIKELY_MIN`). The last rule is best on every set, but its extra
clause fits 2 old tokio questions (`push_back` 16 tests, `from_histogram` 25); not kept.

Walk24 measured: tuned 0.822 (recall 0.913 → 0.963), old ripgrep 0.648 (0.753 → 0.918),
old tokio 0.526 (was 0.555), set 2 ripgrep 0.605 (0.735 → 0.906), tokio 0.592 same,
delta 0.276 (0.570 → 0.612). Walk F1 and recall unchanged, 0 lost. Set 3 checks it.


## Set 3 final check — 2026-11-23, offline, frozen walk14 / walk22 / walk23 / walk24 (2.3.1 dev, `c279652`)

Set 3 (`tasks/tests_holdout3.json`, 78 questions: ripgrep 32, tokio 17, delta 29) was
sealed until now. It is now used: a cause below was read from it. It is no longer a
clean held-out set.

| corpus | build | walk recall | walk F1 | likely-first F1 | likely-first recall |
| --- | --- | --- | --- | --- | --- |
| ripgrep | walk14 | 0.903 | 0.602 | 0.545 | 0.697 |
| ripgrep | walk24 | 0.903 | 0.602 | 0.642 | 0.852 |
| tokio | walk14 | 0.790 | 0.515 | 0.489 | 0.671 |
| tokio | walk24 | 0.790 | 0.515 | 0.489 | 0.671 |
| delta | walk14 | 0.810 | 0.277 | 0.246 | 0.496 |
| delta | walk22 | 0.800 | 0.387 | 0.323 | 0.555 |
| delta | walk23 | 0.817 | 0.396 | 0.332 | 0.573 |
| delta | walk24 | 0.817 | 0.396 | 0.398 | 0.652 |

- The walk20–24 rules carry over: delta walk F1 0.277 → 0.396 (set 2: 0.144 → 0.262).
  9 delta questions fall from ~200 tests to 34–37 (`has_long_lines` F1 0.25 → 0.86,
  `paint_minus_and_plus_lines` 0.28 → 0.94, `look_ahead_at_hunk` 0.07 → 0.32).
- `likely` past 50 (walk24) carries over: ripgrep likely-first F1 0.545 → 0.642; 6
  ripgrep walks of 22–41 tests lose a bad `likely` (`sink_slow` 0.34 → 0.84). Delta
  0.332 → 0.398. Tokio: no change.
- `#[rstest]` (walk23): the key test is `test_diff_real_files`
  (`src/subcommands/diff.rs:134`) in 5 questions. Walk23 lists it in 3
  (`hostname`, `handle_help_and_version`, `from_args_and_git_config`). The other 2
  (`parse_first_style`, `ansi_term_color_equality`) stop at `WALK_DEPTH` (8) before
  `run_app`.
- **New key-test loss (walk18+)**: `ansi_term_color_equality_key` (`src/style.rs:327`)
  loses 3 of 10 key tests (`src/handlers/hunk.rs:283, 301, 342`) to `unset` need
  `map_styles` (`parse_styles_map 45: if let Some(styles_map_str) = &opt.map_styles`).
  The target has a second, unguarded path: `paint::parse_style_sections`
  (`src/paint.rs:857`, `styles_map` is `unwrap_or(&empty_map)`) ←
  `update_diff_style_sections` ← `paint_zero_line` … ← the test. The walk stops at
  depth (`stopped: "depth"`) before that path reaches any test, so every test it does
  reach comes through `parse_styles_map`. Cause: `unset` trusts the paths the walk saw
  when the walk was cut. Walk14 had no `map_styles` unset here (listed all 227).
- **Old loss (walk14 and earlier)**: `set_unified_format` (`src/features/line_numbers.rs:213`)
  loses 5 key tests to need `line_numbers` (`new 84: if config.line_numbers`). The tests
  turn on side-by-side; delta's `side-by-side` feature turns `line-numbers` on. The walk
  does not see a setting turned on by a feature.

### The depth fix (walk25–walk28) — 2026-11-23, offline, 2.3.1 dev

Cause (above): `unset` judged a test only on the paths the walk saw, and a walk cut at
`WALK_DEPTH` hides paths. Walk14 already looked one level past the depth for the calls of
listed tests; `ansi_term_color_equality_key` is one call further down.

| build | rule | result |
| --- | --- | --- |
| walk25 | every function cut at the last level is one more start for every test | fixed (10/10), but F1 tuned 0.781 → 0.742, set 2 ripgrep 0.605 → 0.568: ripgrep's cut `search_path` / `search_reader` (`crates/core/search.rs`) are binary code no test reaches (`is_line_dependent` 8 → 70 tests) |
| walk26 | 4 more levels (`WALK_SHADOW_DEPTH`, ≤ 300 functions) record calls, guards and test calls, list nothing; only what is still cut is a start | ripgrep back to walk24; set 2 tokio F1 0.549 → 0.521: `fire` kept 10 tests through cut `Handle::spawn_blocking`, reached by a possible hop (`shutdown` by name) |
| walk27 | a function on a possible-hop path is never cut | tokio 0.527: the extra levels still took possible hops (`fire` 8 → 15 tests) |
| walk28 | the extra levels take only sure calls | **kept** |

Walk28 vs walk24: every set the same (tuned, old ripgrep, old tokio, set 2 ripgrep /
tokio, set 3 ripgrep / tokio), except delta: set 3 recall 0.817 → 0.828 (F1 0.396 →
0.395), `ansi_term_color_equality_key` 7/10 → 10/10 key tests (92 → 206 tests listed);
set 2 `ansi_term_style_equality_key` 201 → 206 tests. 0 key tests lost on any set.
Test: `refs_tests_keeps_a_test_that_can_reach_the_target_past_the_depth` (a 10-call
path found by the extra levels, a 14-call path cut, a path no test calls).
Time (set 3, one run each, sequential): delta 29 questions 75.8 s → 87.1 s (median
2.69 → 2.84 s, max 5.09 → 6.02 s); tokio 17 questions 397.8 s → 426.7 s (median 13.08 →
13.22 s). +7–15 %.

## Subagents and the plugin hook — 2026-12-06, live, 2.4.0 (`reflex` plugin from `main`)

Question: does the SessionStart routing text reach a subagent? Setup: ripgrep clone
(`4649aa9`), "find every call of `search_path`" (7 call sites), `claude -p` 2.1.336,
Sonnet 5.5 main agent, the user's own plugins and hooks loaded, `--allowedTools`
`Bash(rfx:*)` `Bash(grep:*)` `Bash(rg:*)` `Bash(find:*)` Grep Glob Read Agent Task.

| Session | Main agent's prompt to the subagent | Explore subagent's tools |
| --- | --- | --- |
| no subagent | — | `rfx refs` + `rfx locations` (main agent, 1 call) |
| delegate, free prompt, 1 | no `rfx` | Grep, `grep -rIn`, Read ×4 |
| delegate, free prompt, 2 | "Tip: … `rfx`" | `rfx locations`, `rfx refs`, then Grep and `grep -rIn` anyway |
| delegate, task text word for word, installed plugin ×2 | no `rfx` | Grep only (2 of 2) |
| delegate, word for word, + SubagentStart hook ×2 | no `rfx` | `rfx refs` / `rfx locations` only (2 of 2) |

Every session found the 7 call sites. Cost $0.11–0.20 per session (API-equivalent),
the same with and without the hook. So SessionStart text is parent-only (as the
ponytail plugin documents); a SubagentStart hook must print
`{"hookSpecificOutput":{"hookEventName":"SubagentStart","additionalContext":…}}`, plain
text is dropped. Shipped as `plugins/reflex/hooks/subagent-start.sh`.

Harness trap: in `auto` permission mode (the user's default), a PreToolUse hook that
rewrites the Agent prompt (context-mode does) makes auto mode refuse the Agent call
("a hook changed this call's input after auto mode reviewed it"). Agents usually resend
the rewritten input and go on; told to pass the task "word for word", they resent the
original and were refused twice (4 of 4 sessions, no subagent ran). Run probes with
`--permission-mode default`.

Installed check (2026-12-06, after PR #74 merged): `claude plugin install reflex@reflex`
(user scope) took `8d25438`; a `claude -p` probe from an empty folder started one
subagent, which quoted routing.md's first sentence (the SubagentStart hook output is in
its transcript). $0.18.

## `at` and `tests` for MCP agents — 2026-12-06, live, 2.4.0 + branch `feat/mcp-refs-at-tests`

Item: the CLI route (`routing.md`) teaches `--at` and `--tests`; the MCP route hid both
(`HIDDEN_PARAMS`) and its instructions never named them. Change: `find_references`
lists `at` and `tests`; `MCP_INSTRUCTIONS` gets routing.md's two lines in MCP words
(`WALK_TEXT`); `REFLEX_MCP_AT_TESTS=0` restores the old surface (arm `Beager_noat`).
Cost of the listing: `tools/list` 5,938 → 6,209 bytes; instructions +~520 bytes.

### Pilot: the walk's JSON does not fit through MCP

tokio tests session, Sonnet 5.5, 1 trial each, `--warm-tree`
(`results-sessions/sonnet55-tests-mcpwalk-pilot`). API-equivalent cost.

| Arm | Turns | Reflex calls | Grep calls | Tool output chars | Cost $ | Acc |
| --- | --- | --- | --- | --- | --- | --- |
| Beager (walk listed) | 48 | 11 | 20 | 257,719 | 1.286 | 0.988 |
| Beager_noat | 56 | 2 | 37 | 156,238 | 1.145 | 0.970 |

- The agent called the walk on 8 of 8 questions (`at` + `tests: true`).
- The walk JSON is 2–4× the CLI text (tokio and ripgrep: `spawn_named` 12.8 / 6.6 KB,
  `set_thread_id` 42.3 / 18.5, `waker_ref` 64.0 / 15.5, `quit_byte` 27.0 / 10.8,
  `add_child_path` 21.4 / 6.0).
- Claude Code refused 3 of 11 walk answers ("result (52,376 characters across 1 line)
  exceeds maximum allowed tokens") and saved them to files the agent read in pieces.
  The agent passed `limit: 3`/`5` to shrink the rest; `limit` does not cut a walk.
- The JSON `note` named the CLI (`rfx refs NAME --tests`).

Fix: MCP sends a walk as the CLI's walk text in `walk` (`mcp::walk_reply`; `walk_text`
moved to `src/bind/walk.rs`, without the `--json` hints), beside `status`,
`can_trust_results`, `has_more`, `test_count` and a `note` that names
`find_references NAME with tests:true`. `rfx refs --json` keeps the JSON. Replies:
`spawn_named` 7.0 KB, `set_thread_id` 19.0, `waker_ref` 16.0, `instant_to_tick` 16.5,
`globals` 22.1 (was 52 KB, refused), `quit_byte` 11.2, `trim_line_terminator` 6.6,
`add_child_path` 6.4.

### Live: A / Beager / Beager_noat — 2026-12-07 (00:16 EST), walk text, Sonnet 5.5

Binary: the branch build (`at_tests=on` in all 13 Beager server logs, `off` in all 13
Beager_noat logs). `--warm-tree`, 6 jobs. API-equivalent cost, mean per session.
`results-sessions/sonnet55-tests-mcpwalk`, `…/sonnet55-explain-impact-mcpwalk`.

| Set (3 trials) | A cost, acc | Beager cost, acc | Beager_noat cost, acc |
| --- | --- | --- | --- |
| ripgrep hard | 0.787, 0.902 | 0.629, 0.920 | 0.808, 0.844 |
| ripgrep hard2 | 0.927, 0.953 | 0.625, 0.945 | 0.855, 0.867 |
| tokio | 1.042, 0.891 | 1.080, **0.979** | 1.147, 0.894 |
| all (9 sessions) | 0.837, 0.915 | **0.660, 0.948** | 0.883, 0.868 |

- Cost vs A (median over sessions): Beager **0.80×** (weighted tokens 0.76×, turns
  0.76×); Beager_noat 1.05×. **D5 met** for the MCP route on Rust tests questions:
  ≤ 0.85× at +0.033 accuracy. Arm S's standing figure is 0.68× at 0.941 vs 0.902
  (round 11, 2026-11-21; different A runs).
- Beager vs Beager_noat: 0.75× the cost, +0.080 accuracy. Beager walked on every
  question: 74 of 74 `find_references` calls had `at` + `tests`. Beager_noat made 21
  `find_references` calls, none with `at`, and 30 Grep calls per session on average.
- hard2 is the one set where Beager is not more accurate than A (−0.008, inside the
  run-to-run spread: A 0.91–0.98).
- tokio explain and impact (2 trials each): Beager used `at` in 13 of 23
  `find_references` calls. Cost: explain A 0.244 / Beager 0.205 / noat 0.206; impact
  0.190 / 0.184 / 0.188. Accuracy 1.000 in every session. The extra listing and
  instructions (+~800 bytes per call) showed no cost there.
- Spend: ~$22 (27 tests sessions) + ~$2.5 (12 explain/impact) + $2.4 pilot.
