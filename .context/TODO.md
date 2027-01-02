# Reflex TODO

**Last Updated:** 2026-12-16 (Reflex 2.8.3; organic architecture round 3)

> **⚠️ AI Assistants:** Read the "Context Management & AI Workflow" section in `CLAUDE.md`.
> Update this file as you work. Keep it to LIVE work: open tasks, current policy, open
> follow-ups. Finished work belongs in CHANGELOG.md and git history, not here.

> **History:** the pre-2026-09 roadmap (MVP plan, per-module task lists, 2025 status
> summaries, old benchmarks) was removed on 2026-09-28 because it described an
> architecture that no longer exists. Read it with `git show fc8da6b:.context/TODO.md`.

---

## 🌱 Organic architecture (2026-12-08): each repeated correction becomes a check

Build the structure; the code grows around it. Evidence, method and the score of each
check: `.context/ORGANIC_ARCHITECTURE_RESEARCH.md`. Pick the next item from this list
before follow-up bugs, and mine again (the method there) after every two or three items.
Round 1 (2026-12-08): 8 code classes and 2 process classes, all checked (#76 – #94).
Round 2 (2026-12-14): classes 4 and 7 came back; 4 new classes.
Round 3 (2026-12-16): class 2 came back once (test code); 3 new classes (E, F, G).
Round 4 (2026-12-22): classes 3 and 4 came back; 3 new classes (H, I, J). H is checked:
`tests/stable_output.rs` runs every read command in each repository state (`STATES`), and
clippy refuses `load_index_config`, which reads no saved languages. I is checked: each
exit 0 of `scripts/agent-check.sh` says what it is, `scripts/ci-done.py` reads the REST API
and ends the wait on an error, and `tests/front_ends.rs` sends each row's requests with
matches, with none and on a stale index.
A is checked: `src/front_ends.rs` holds each front end to one answer per operation
(`GAPS` is 0), and the count, the paths, the summary and the lists of `analyze` each have
one function (`mcp::*_result`) that every front end calls.
K is checked: `tests/input_effects.rs` tries each argument and flag in each mode of the
search and graph commands and of `GET /query` (it changes the answer, is refused, or has a
reason in `NO_EFFECT`), and gives each `rfx …` command of the docs to clap.
Class 2 (line endings) is checked: `* text=auto eol=lf` in `.gitattributes`, held by
`every_text_file_is_checked_out_with_lf` (`tests/agent_hooks.rs`).
J is checked: `rust-toolchain.toml` names the one Rust version (held by
`every_workflow_uses_the_pinned_rust`); each Monday `next-rust.yml` runs clippy with the
beta and says when a newer stable is out, and `audit.yml` runs `cargo audit` (also in a
pull request that changes `Cargo.lock`). A red one is the signal: take the new Rust or
the update in a pull request of its own.
4 (paths) is checked: `IndexPath::given` decides "inside the index" for each path a user or
an agent gives; one test holds each `Here` row of `cli::PATH_ARGS` to it, one each string
argument of each MCP tool.
M is checked: a speed limit is a share of a fixed job timed beside it
(`test_helpers::machine`; twice the usual share fails), and
`no_test_holds_a_time_in_milliseconds` refuses a fixed one.
Round 5 (2026-12-23): class 2 (line endings) and class 4 came back; 2 new classes (K, L).
Round 6 (2026-12-24): class J (a fact from outside expires) came back; 1 new class (M).
Round 7 (2026-12-25): class 4 (paths outside the index) came back; 1 new class (N).
N is checked since 2026-12-25 (`every_ignored_test_is_run_by_a_workflow`, `weekly-tests.yml`).
Round 7's K (time limit) is checked since 2026-12-26 (`a_symbol_search_stops_at_its_time_limit`).
Round 8 (2026-12-26): class 4 came back (the import graph); 1 new class (O).
The root `tsconfig.json` is checked since 2026-12-27 (`tests/import_probes/aliases.rs`, `spellings`).
The ways TypeScript writes an import are checked since 2026-12-27 (`TS_FORMS`, `tests/import_probes/internal.rs`).
Project setups are checked since 2026-12-28 (`SETUPS`, `tests/import_probes/aliases.rs`).
In order (evidence for each: round 8 in the research file):

- [ ] **4. TypeScript, what is left** (small): `import('./a')` with a literal (to decide: the
  docs leave dynamic imports out), `export import a = require('./a')`, aliases that only a
  bundler's config has (webpack `resolve.alias`, Vite), a `file:` dependency.
- [ ] **4. Python without a config file** (`requirements.txt`, Django's `manage.py`, scripts) or
  without `__init__.py`: every absolute import is `external`.
- [ ] **O. An index that is cut off or cannot be written.** A first `rfx index` stopped halfway:
  `rfx query` says "corrupted" on every try. A read-only index: every read command fails, where
  the docs promise an answer. Check: each read command over each bad state.
- [ ] **4. The other languages' import gaps** (Gradle without `group`, C `include/`, Ruby
  `require 'foo/a'`, PHP `__DIR__`, a renamed Rust dependency), and a warning when an `external`
  import has the name of a project file or folder.
- [ ] **L's rest.** CI tests macOS on an Intel runner since 2026-12-23 (`ci.yml`): GitHub
  is short of Apple-chip ones. A macOS job that got no runner (cancelled, 0 steps) may be
  rerun up to 3 times per PR without a question (the user, 2026-12-23); one that ran and
  failed is a real failure. Go back to `macos-latest` when the shortage ends, or
  before GitHub retires the Intel image. Still on Apple-chip runners: the release build
  and the Pulse workflows (2 of 10 release jobs got none).
- [ ] **B. Work done twice** (3 times; #116 closed as #115's twin). Before an item
  starts: open PRs and recent merges that touch its files; mark it here as in progress
  with its branch.
- [ ] **`each_repository_state_gives_the_same_answers` failed once** (2026-12-25, 5 other test
  binaries at the same time on 4 cores; which answer differed was not kept). 11 later runs
  passed, 9 of them under load. If it fails again, keep its message.
- [ ] **Class 7 hole:** `iter_over_hash_type` sees `for` loops only (#117; "Determinism"
  below).
- [ ] **Round 1 gaps, no new evidence:** `clippy::string_slice` outside `bind/` (137
  slices), no real fuzzer, the `bind` → `mcp` import (`bind/walk.rs`), the `unwrap`
  ban, misread requests (no check found).

---

## 🎯 Agent edge plan (2026-11-09) — Phase 1 and the multi-language tests walk shipped in 2.4.0 (2026-12-02)

Make Reflex a clear win over built-in Grep and the LSP tool for coding agents. Spec,
decisions D1–D8 and the checklist: `.context/AGENT_EDGE_PLAN.md`. Measurements:
`.context/AGENT_EDGE_RESEARCH.md` (Rust: tokio, ripgrep, delta; by model) and
`.context/MULTI_LANGUAGE_PLAN.md` (12 languages; "Standing"). The round-by-round history
that was here is in those files and in git (`git show 2124f8f:.context/TODO.md`).

Shipped in 2.4.0 (CHANGELOG.md): `rfx refs` / `rfx locations`; the `reflex` plugin, the
primary Claude Code route (D2); `--at`; the caller on every use; `--at … --tests` in 13
languages.

Standing (Sonnet 5.5, tests questions, pooled, 2026-12-01): D5 met in Rust (0.68× A's
cost, 0.941 vs 0.902), Go, TypeScript, Java and Zig; not met in C#, Kotlin, Python, C,
PHP, C++ and Ruby. Other workflows (Rust, tokio, 2026-11-12 – 14): explain met on Haiku,
Sonnet and Opus; impact met on Haiku and Opus, parity on Sonnet.

- [ ] **Python tests walk on rich: D5 not met (2026-12-11, 2.6.0).** With the class
  hop and the cache-order keys pruned, S beats A on accuracy in every rich round
  (+0.024–0.036) at 0.93–1.01× its cost. The cost is agents reading test files to check
  guards (163K of 226K chars per session); a shorter walk text did not change it
  (compact walk, 2026-12-11: no measured win, branch `perf/compact-walk` not merged).
  MULTI_LANGUAGE_PLAN.md step 7.
- [ ] **Class hops in other languages** (`parity.rs`, 10 gaps since 2026-12-09): a
  method only a library or an untyped value calls stops the walk. Go `String`, Java
  `toString`, Ruby and JS untyped receivers. Measure a language's misses first.
- [ ] **MCP walk in other languages and models.** `find_references` `at` / `tests`
  are listed since 2026-12-07 (D1 win on Rust tests, Sonnet 5.5: 0.80× Grep's cost,
  0.948 vs 0.915). Not measured on MCP: the other 12 languages, Haiku, Opus.
- [ ] **Step 6 near misses: stopped 2026-12-01.** Reopen only with a second corpus per
  language (fresh held questions left: Kotlin 2, Python 1, C# 0, Ruby 0). Not tried: a
  separate group for the tests only a default-built interface reaches (C#); GC and
  `__call__` callers (Python); the Kotlin `TaggableTest` recall gap (found on a held
  question, so a fix would not be blind).
- [ ] **Walk precision where input data chooses the tests** (delta, commonmark, liquid,
  nghttp2, leveldb): lists are often 3× the key or more. The `likely` study (2026-12-01)
  found no static rule. delta: `set_unified_format` loses 5 key tests to a feature that
  turns on another (`side-by-side` → `line-numbers`).
- [ ] **Tests walk on Haiku 5.5** (Rust, round 11, 2026-11-21): S 0.865 vs A 0.916 at
  0.25× cost, not met. Open: walk precision on tokio (`async_trace_leaf` 9 in 28,
  `set_thread_id` 18 in 48, `spawn_named` 2 in 15); tests in `cfg(loom)` files.
- [ ] **Per-language follow-ups** (details per step in MULTI_LANGUAGE_PLAN.md). The
  setting check (`unset`) reads Rust and Python (`Spec::settings`, Python since
  2026-12-18, 2.8.4dev); the other 11 languages are gaps (`docs/language-support.md`).
  A new language is one `Settings` reader (`src/bind/settings.rs`). Go next: `if c.Term
  == nil`, keyed literals `Cfg{Term: v}`, functional options (`WithX(v)`); its
  `on_self` needs the receiver's name. Go: name `FuzzX` in the
  tests prompt. TypeScript: value-guarded hubs list every JSX test (`styleObjectForEach`
  461 for 41); `createApp` / `createHandlers` hit a tree-sitter-typescript 0.23.2 fault.
  Python: the setting check does not narrow the value-guarded hubs (`indentation`
  425 → 421, `split_arg_string` 426 → 422, `stop` 333: their guards read a `--help`
  callback's value, an env var, a captured stream); monkeypatched functions, untyped
  helper parameters (`_exit_code(cli, …)`). Java: precision through `Evaluator.matches` (27 tests →
  1,000+ listed); overrides of JDK calls (`AbstractMap.entrySet`).
- [ ] **`find_references` latency: the definition lookup** (2.6.0). `rfx mcp` keeps
  parsed trees since 2026-12-12 (`bind::trees`): `mcp/find_references` 10.15 → 8.28 ms
  (load 16–18). What is left is the `symbols: true` lookup of the definition, ~4–5 ms
  for one file (`rfx query get_1234 --symbols --timing` on the synthetic corpus:
  verify 5.7 ms), the whole `mcp/symbol_lookup` shape. A first call still parses.
- [ ] **Arm L (LSP):** agents made 0 LSP calls in every round, nudged or not (L ≈ A).
  Unmeasured: Opus, more than 1 trial.
- [ ] **Later phases** (AGENT_EDGE_PLAN.md, items still unchecked there): 2.1 code /
  comment / string split from tree intervals; 2.2 symbol facts (scope, signature; symbol
  format v4); 2.3 call captures; 2.4 import graph accuracy; 3.x outline, body, scope on
  every match; 4 impact of a diff; 5 call graph; 7 rename plan and unused symbols;
  8 headline benchmark.

---

## 📚 Pulse revamp: grounded, Stripe-grade docs site on Starlight (2026-09-25) — MERGED, items left

Plan: `~/.claude/plans/i-want-to-revamp-purrfect-stonebraker.md` (copy lands in
`docs/features/PULSE.md` at M7). Merged to `main` in PR #50; the **Left** items below
are still open.

Decisions (with the user, 2026-09-25):
- Two tabs: **Docs** (users: overview, get started, guides, CLI + API reference,
  changelog, glossary) and **Internals** (contributors: architecture, modules, dep map, health).
- Renderer: **Astro Starlight**. Node + npm deps are on-demand downloads (system Node
  reused when the major fits), never inside the rfx binary. `-o` = static HTML only.
  CI avoids `npm install`: prebuilt pruned runtime tarball (release asset, SHA-256 pinned).
- LLM: grounded writer on a complete no-LLM base; sentence-level citations; deterministic gate.
- Keep + rethink Map, Changelog, Glossary. Drop Timeline, Explorer, Onboard, wiki dump.
- Defaults: Reflex's Docs tab leads with the CLI (library opt-in via `[docs] public`);
  LLM cache key includes the model; ships as MINOR with a migration note.
- The JSON page bundle is the model/renderer seam; a native Rust renderer is the
  fallback if the M0a spike says no-go.

| # | Milestone | Status |
| --- | --- | --- |
| M0a | Renderer spike: template scaffold, synthetic bundles 100/1k/5k/20k, runtime tarball size, build time + RSS, go/no-go | completed (2026-09-26): CONDITIONAL GO → user chose Starlight design D (Rust renders all HTML, Astro lays out). `.context/PULSE_RENDERER_SPIKE.md` |
| M0b | Provider layer (`CompletionRequest`, JSON mode, error kinds, usage); content-addressed write cache (no snapshot id); executor (dry-run, budget, whole-run degrade, scoped force, prune); drop `postprocess_narration`; typed changelog slot; concurrency default 4 | completed (2026-09-26): `src/semantic/providers/wire.rs`, `src/pulse/write/{cache,run,provider}.rs`; e2e: re-index → 3/3 cache hits |
| M1 | Docs Model (`src/pulse/model/`), file roles, Linker, FactStore, slugs, `rfx pulse model --json`; port map/modules/changelog | completed (2026-09-26): `src/pulse/{model,extract,build}/`; Reflex: 12 pages, 0 broken links, 101 fixture + 31 test files kept out of modules |
| M2 | Starlight renderer replaces Zola: runtime modules, `pulse-runtime.yml`, template v1, `render/*`, `astro.rs`, `publish.rs`, `serve.rs`; delete Zola path | mostly done (2026-09-26): `render/{html,bundle,project}.rs`, `runtime.rs` (npm ci into `~/.reflex/pulse/runtime/<deps-hash>`), `publish.rs`, `serve.rs`, new `site.rs`; Zola/Pagefind/explorer deleted. Reflex: 438 pages, 5.5 s. **Left:** Node download, Pagefind sharding > 8k pages, page caps (prebuilt runtime done in M7) |
| M3 | Rust API reference: `src/parsers/api/rust.rs`, `api.db`, surface resolver, reference pages, clap CLI adapter, manifest entry points + capabilities | mostly done (2026-09-26): extractor, `api.db`, Rust surface (pub reachability, impl attach, `pub use` inlining), module/type reference pages, intra-doc links, clap CLI pages, `pulse.toml [docs]`. Reflex: 412 Docs pages (32 CLI), 0 broken links, model in 0.25 s. **Left:** manifest entry points + capability facts (moved to M5, where the writer needs them) |
| M4 | TS/JS, Python, Go extractors + surfaces; usage scan; markdown guide ingestion | in progress (2026-09-26): guides done (`build/guides.rs`, `build/links.rs`); language-neutral surface done; Python and Go reference merged 2026-09-26 (`parsers/api/{python,pydoc,go}.rs`, `extract/surface/{python,go}.rs`, `EXTRACTOR_VERSION` 5); TS/JS agent running; usage scan pending |
| M5 | Grounded writer: evidence packs, contracts, gate + claim guards, guides, how-tos, `--explain`/`--strict` | mostly done (2026-09-26): capabilities from imports, `model::evidence`, `build::evidence`, `write::{contract,gate}`, grounded prompt, `--explain`, write report. Reflex: 10/10 sections, 0 dropped. **Left:** concept guides + how-tos, critic, `--strict`, live eval harness |
| M6 | Changelog (release surfaces, API diff, `since`) + Glossary rework | changelog done (2026-09-26): `build/releases.rs` (tags, CHANGELOG sections, API delta via `git cat-file --batch`), release pages + index. **Left:** `since` per symbol, glossary rework |
| M7 | pulse-action, `pulse.yml` migration, eject, critic, eval harness, generic extractor, docs | in progress (2026-09-26): prebuilt runtime download (`runtime.rs`, `runtime.lock.json`, sha256 `DEPS_HASH`, `REFLEX_PULSE_MIRROR`), `rfx pulse runtime key/status/install`, `.github/workflows/pulse-runtime.yml` (5 platforms, smoke = `fixtures/smoke` + `scripts/smoke-check.mjs`), composite action `.github/actions/pulse` + `pulse.yml` migration, wiki/onboard/timeline removed, PULSE.md/README/CHANGELOG rewritten. **Left:** first `pulse-runtime` release, eject, `serve --dev`, critic, eval harness, generic extractor |

Known defects this fixes (found 2026-09-25): LLM cache key includes the snapshot
timestamp (`llm_cache.rs:44`) → CI never hits; `json_mode` never used; `postprocess_narration`
corrupts identifiers in JSON; TUI classified as HttpServer by filename (`onboard.rs`);
`/wiki/` links ignore `--base-url`; Mermaid/D3 from CDN; `tests/corpus` fixtures in nav;
failed Zola build still exits 0.

---

## 🐛 Open bugs

- **The tests walk is slow on this repository** (2027-01-01, 2.8.4, release build):
  `rfx refs NAME --at FILE:LINE --tests` took 17 s on ripgrep's `Override::matched`,
  33–57 s here on `normalize`, `classify` and `slugify`, over 100 s on `levenshtein`,
  and 2–3 min on `parsers/rust.rs:416 extract_symbols`. Blocks the launch demo
  (`reflex-marketing-plan.md`, `rfx impact`).
- **The tests walk binds `conn.execute(..)` to `Cli::execute`** (2027-01-01, 2.8.4): a
  receiver from `open_meta_db` has no written type, and the `execute` hub still lists
  such uses in tests, so `classify` (`pulse/extract/roles.rs:84`) names
  `test_validate_missing_schema_table`, which never reaches it. On ripgrep 15.2.0
  `Override::matched` likewise names `test_context_separator`.
- **`use super::Item;` reaches no file** (2026-12-14, `fix/import-resolution`, which
  made `crate::Item` reach the crate root). At the top of a file it names the parent
  module's file (`a.rs`, `a/mod.rs`, `lib.rs`); inside `mod tests { }` it names the
  file itself. Falling back to the parent module would add the wrong edge for the
  second: tokio has 58 unresolved `super::` rows at column 0 and 72 indented (mostly
  test modules), ripgrep 1 and 55. Needs the extractor to record each `use`'s
  inline-module path where `reresolve` reads it (it resolves from the stored row).
  A `mod` row already carries its own (`support::io`, 2026-12-16) and `reresolve`
  passes the row's type.
- **A Rust `mod` inside a macro call has no row** (2026-12-16): 209 `mod x;` lines in
  tokio are in `cfg_time! { ... }`-style calls, whose body tree-sitter leaves a token
  tree (ripgrep: 0). Every `mod` row tokio has resolves (281 of 281).
- **Rust `mod` rules not read** (2026-12-16, `fix/mod-decl-and-python-package`): a
  crate root named other than `lib.rs` / `main.rs` outside a target directory
  (`[lib] path = "src/rg.rs"`, `[[bin]] path`) is read as a module, so its `mod x;`
  looks in `rg/` (0 rows on tokio and ripgrep; needs the manifests' target paths,
  `RustCrate`). An inline module's own `#[path]` (moves the directory of the modules
  in it) is not read. A fallback beside the file was rejected: it links the sibling
  module while `a/x.rs` is missing.
- **`--at` and the tests walk read a `src/bin/foo.rs` as part of the library**
  (2026-12-14): `bind::rust::crate_module` climbs from `src/bin/` to `src/` (it has
  `lib.rs`), so `crate::x` in the bin binds to `src/x.rs`, not `src/bin/x.rs`; the
  same for files directly in `tests/`, `examples/`, `benches/`. The import resolver
  treats each as its own root (`parsers::rust::crate_root_dir`). bind keys a crate's
  roots by package name and finds a root as `base/lib.rs` / `base/main.rs`
  (`Cx::module_file`), so a bin root named `foo.rs` needs a root file per target.
- **`from __future__ import annotations` has no row** (2026-12-14): tree-sitter's
  `future_import_statement` is not an `import_from_statement`.

- **C# usings that do not resolve: 11.4 % of dotnet/runtime's** (2026-10-01, after
  aliases and `using static` were fixed). Mostly NuGet namespaces whose root a repo file
  also declares (`Microsoft.CodeAnalysis.Testing`, `Xunit.Abstractions`), so the NuGet
  exclusion (root namespace declared by no file) keeps them. Telling them apart needs
  `.csproj` `PackageReference`s.
- **C/C++ include resolution is 62–64 %** (dotnet, 2026-10-01). Includes are resolved
  beside the including file, then by a unique whole-segment suffix; there is no
  include-path search (`-I`, `target_include_directories`, compile_commands.json). PHP
  (98.9 % on laravel) and Ruby (97.1 % on rails) were fixed on
  `fix/package-import-resolution`.

---

## 📐 Current policy (decisions still in force)

**Language parity (2026-12-08).** `src/parity.rs` is the one table of what each
language supports (`docs/language-support.md` is generated from it). A feature lands in
every language that has the construct. A language that must wait is a `Gap` cell with
its reason, and `GAPS` in the table's tests counts them: it only goes down, and raising
it is a decision the commit explains. Code builds language lists with `parity::names`;
a list in the docs must match a column. Tests fail on any disagreement.

**Stored paths (2026-12-08).** A path becomes text only in `src/index_path.rs`:
`IndexPath` (relative to the index root, `/` between parts) for anything stored or
looked up, `rel_slash` / `slash` / `slash_text` for other path text. `clippy.toml`
refuses `Path::to_string_lossy` and `Path::to_str` elsewhere (an `#[expect]` with a
reason is the escape, used twice: SQLite `ATTACH` file names in Pulse), and
`index_path::tests::separators_are_rewritten_only_here` refuses `replace('\\', "/")`
and `MAIN_SEPARATOR`. The writers of the content store and trigram index take
`IndexPath`; readers return the stored `&str`.

**Panics, stdout and exit (2026-12-11).** A panic in one MCP request is that
request's JSON-RPC error (-32603), and `rfx mcp` goes on (`mcp::unless_it_panics`):
the server reads requests on one thread, so a panic used to end it. Every shared
`Mutex` a tool locks takes a poisoned lock's value. `rfx serve` already turned a
panicked request into an error (`spawn_blocking`). So `unwrap` / `expect` are not
banned: 148 sites in library code, most of them on invariants (tree-sitter queries
built from constants), and a panic now costs one call. Only the CLI front ends write
to stdout (`print_stdout` in Cargo.toml, `io::stdout` in `clippy.toml`; an
`#[expect]` with the reason marks each allowed module or site). `process::exit` is
refused outside `main` (the crash-test knob `set_abort_point` is the one exception):
a command that has printed its own error returns `cli::Reported`, and `main` exits 1.

**Environment variables (2026-12-11).** Every variable Reflex reads at run time is a
row of `src/env_vars.rs` (`VARS`: name, kind, value, what it does): settings, credentials,
benchmark arms, diagnostics, standard variables (`NO_COLOR`, `EDITOR`, `HOME` …) and
two read by ignored tests. Code reads one with `env_vars::NAME.get()`; `clippy.toml`
refuses `std::env::var` / `var_os` elsewhere (test harness reads and `build.rs` carry
an `#[expect]`). `docs/environment.md` is generated from the table; tests fail when it
is stale or when a `REFLEX_` name in `src/` has no row. Each row says what value it
accepts (`Value`: text, flag, count, number, on/off switch, one of a list); `main` runs
`env_vars::check_all` before every command, and a value its row does not accept stops
the command with the valid values and the nearest one, as a bad `[mcp]` setting stops
`rfx mcp` ("No silent widening"). An empty value counts as unset. The typed getters
(`number`, `switch`, `choice`, `flag`) return the default for a bad value, for a library
caller that never ran the check.

**Routing rules (2026-12-08).** `src/routing.rs` (`RULES`) holds every sentence that
routes an agent to Reflex: one row per rule, one cell each for the MCP instructions,
`hooks/routing.md` and `SKILL.md` (the exact text, or `Omit` with the reason), and
`why`, the measurement behind the wording. The MCP instructions are built from the
rows. Tests fail when `routing.md` holds text no row has, when either file loses a
row's text, or when the `--at` and `--tests` routes share a line. A wording change
starts in the table, and `why` gets the new measurement.

**No silent widening (2026-12-08).** An input Reflex does not know is an error that
names the valid values (and the nearest one, `src/suggest.rs`), never "no filter", a
default or a log line. This holds for MCP arguments (`normalize_arguments`: unknown
key, `lang`, schema `enum` values, symbol `kind`), the CLI, `rfx serve`, `glob` /
`exclude` patterns (`check_glob_patterns`), `.reflex/config.toml`
(`src/project_config.rs`; retired template keys stay accepted) and the `[mcp]` user
settings (`rfx mcp` does not start). A path a user types is under the root or refused
(`DependencyIndex::find_named_file`), and a suffix match is named. A zero that a filter
caused carries a `hint`. The matching modes are held to ripgrep line by line
(`tests/ripgrep_parity.rs`; CI installs `rg` on Linux and sets `REFLEX_REQUIRE_RG=1`).

**Checks inside the agent's loop (2026-12-09).** An agent's changes meet the CI clippy
step and the lib tests before the agent ends its turn, not at CI: `scripts/agent-check.sh`
is a `Stop` / `SubagentStop` hook (`.claude/settings.json`), and lefthook's pre-push runs
clippy for other pushes. Measured on 2.5.0 (warm `/scratch/cache/target`): clippy 5.1 s
after a lib edit, 0.3 s after a test-file edit; `cargo test --lib` 35 s to rebuild and
5.9 s to run (1,217 tests); `cargo test --no-run` 70.5 s and the full suite 187.5 s, so
the full suite stays in CI. A test that depends on the machine (`/tmp/.git`) is a bug:
the hook needs a green local suite.

**Every wait has a deadline (2026-12-09).** `scripts/wait-guard.py` (`PreToolUse` on
`Bash` and `Monitor`) refuses a background poll loop with no deadline and a `pgrep -f` /
`pkill -f` / `ps | grep` pattern that matches its own command; `scripts/wait-for.sh`
is the wait to use. Evidence, this repo's transcripts 2026-10-25 to 2026-12-09 (8,114
Bash calls): 44 background wait loops, 3 with a deadline; 2026-11-27, 9 of them hung
about 16 hours; `pgrep -f` loops that matched their own shell never ended (2026-10-28,
2026-11-30). Replayed through the guard, it refuses 97 calls: the 41 loops and 56 more
with a self-matching pattern (pkill among them: it killed its own shell). Read one by
one, none of the 97 was a correct command.

**The working directory is the CLI's input (2026-12-09).** Library code takes the index
root as a parameter; `clippy.toml` refuses `std::env::current_dir` / `set_current_dir`
outside `cli::command_root()` and the one move to the root in `execute`. Every path
argument of a command that answers from the enclosing index is in `cli::PATH_ARGS`,
held to clap's arguments by a unit test and run from a subdirectory by
`tests/cli_tools.rs`. Evidence: `rfx refs --at` (9239357) and `rfx context --path`
(found 2026-12-09) were read from the root after `execute` moved there; the two other
fix commits of the mining row (4b73e65, 6c0b17d) were shell scripts.

**The same query prints the same bytes (2026-12-09).** `tests/stable_output.rs` runs
every read command (51 cases) and MCP tool (23 calls) in three processes, then over a
second build of the same tree, and compares the bytes; a JSON answer may carry no run
time. `every_command_is_run_or_named` fails on a command or listed MCP tool with no case
and no reason in `NOT_RUN`. `clippy::iter_over_hash_type` refuses a `for` loop over a
HashMap / HashSet (19 sites: 9 fixed, 2 walk loops sorted, 8 marked `#[expect]` with the
reason). Evidence: 826ccde (six outputs in HashMap order), 7a5dbf5; found by the test
2026-12-09: `rfx context` config groups, a tsconfig alias that resolved to either of two
files (5 graphs in 12 builds), `pulse map` hotspot lines, `query --count --json`
`timing_ms`. Each fix was put back and the test failed (3 of 3 runs).

From the agent edge plan (2026-11-10): **the `reflex` plugin (CLI + skill + SessionStart
hook) is the primary route for Claude Code** (D2); `reflex-mcp` is for clients without a
shell. Docs recommend the plugin first. The skill alone does not fire: keep the hook.

From the 1.7.2 MCP correctness release (2026-09-22):

1. **Auto-update everywhere (decided 2026-09-29; replaces "honest staleness over
   auto-refresh" from 1.7.2 and the earlier in-process watcher plan).** Every command that
   reads the index updates it first when the freshness check says stale, and always waits
   for the update. No index → build it. Opt-out: `--no-update` on every command. Plan and
   decisions: `.context/AUTO_UPDATE_RESEARCH.md`. Shipped in 2.1.0.
2. **Stale always means `can_trust_results: false`**, including a zero-result search.
   Scope (did a changed file appear in the results?) only sharpens the warning text.
3. **Readers degrade, writers refuse.** Refuse only when a different released version
   owns the cache. Refusing on the schema hash alone breaks every upgrade. Since
   2026-11-09 (D8 in `AGENT_EDGE_PLAN.md`): servers take over an OLDER release's cache
   (an upgrade) and still refuse a NEWER one; the CLI takes over any version's.
4. **The symbol pass yields rather than holding the lock.** It stops at its next batch
   on a cancel sentinel, so `index_project` is never blocked for the whole pass.
5. **Text tier on by default** (`[index] text_tier = false` opts out), and exempt from
   `[index] languages`.

From 2.0.0 (2026-09-23):

- Dot-directories stay skipped unless `[index] hidden = true`; non-UTF-8 is decoded
  lossily; generated detection is by file name only.
- The dependency resolver's suffix match treats `_`/`%` literally.
- `find_references` count mode returns the count AFTER string/comment filtering;
  with `include_strings: true` it is the raw total.
- New symbol queries go into the language's `SYMBOL_QUERIES`, never a separate
  per-kind `QueryCursor` (one combined query per language per file).

From the grep-parity work (user decisions, 2026-10-27):

- `tools/list` shows six tools. `search_ast`, `gather_context`, `index_project` and
  `check_index_status` are listed only with `[mcp] extra_tools`; `--no-update` lists the
  two index tools. A tool `tools/list` does not show is never named as advice: with
  `index_project` unlisted, `action_required` and error text name `rfx index`.
- REF-219 (file-grouped rows for `search_code` / `search_regex`) is dropped: 0.1–0.9 % of
  reply text in current sessions (`.context/GREP_PARITY_RESEARCH.md`).

---

## 🔭 Open follow-ups

Language parity (2026-12-08, `src/parity.rs`):
- Walk probes (2026-12-10, `tests/walk_probes.rs`): 47 Yes probes, 30 gap probes, and
  3 more spellings of Yes cells (NUnit, MSTest, RSpec, 2026-12-11). A probe shows one
  case per column, the plainest spelling; a Yes cell can still miss other spellings:
  - C# hooks: xUnit's `IAsyncLifetime.InitializeAsync` and NUnit's `[SetUpFixture]`
    class are not read.
  - RSpec: a use in a lazy `let` / `subject` block serves every test of its group, also
    the tests that never name it. A `before` in a `shared_examples` block serves the
    tests around that block, not the tests of the groups that include it.
  Seen while writing them:
  - Setup code saves only a test a dispatch need would drop (`dispatch_left_out`), so
    Java and Kotlin, whose dispatch is a gap, have no setup-code gap probe.
  - Rust dispatch: in the probe the trait-impl hop already gives the right tests; the
    walk never follows `s.draw()` in `paint`.
  - Gap probes skipped: hooks (pytest `autouse`, CMocka), implicit calls (TS/JS: no name
    to start from), string uses (JS), settings (all but Go).
- 49 gaps (`docs/language-support.md`). Biggest groups: the setting check (11
  languages), class hops (10), dispatch through an interface or base type (8),
  implicit calls (6).
- Ruby `def self.x` is stored as the symbol `self.x`, so `--symbols x` may miss it
  (seen 2026-12-08, not checked further).

Stored paths (2026-12-08, `src/index_path.rs`):
- The indexer's `rels` (69 uses) and `OpenIndex::file_id_for` still carry `String` /
  `&str`; every value comes from `IndexPath`. Typing them is the next step.
- `PathResolver` / `DependencyIndex` lookups still take text (an index path); typed
  input goes through `find_named_file`.
- Seven binders and Pulse extractors keep their own `parent_dir` / `join` on
  `/`-spelled text (`bind/{go,py,ts,java,kotlin}.rs`, `pulse/extract/surface/*`).

No silent widening (2026-12-08):
- A zero over an index limited to some languages says so when the filter names another
  one. Two zeros still do not (2026-12-22): a search with no filter, and an AST search
  (`--ast`, `search_ast`), whose answer has no `hint` at all.
- `every_search_tool_reads_each_argument_it_accepts` (`src/mcp.rs`) covers the 5 search
  tools; the others read their arguments in shared code it does not follow.
- `every_flag_is_read` (`src/cli/mod.rs`, 2026-12-22) finds a CLI flag that nothing reads,
  not one that only a mode of its command reads: the `rfx analyze` summary ignores
  `--limit`, `--offset`, `--all` and `--sort`.
- MCP `analyze` has no `glob` / `exclude` (it refuses them, as every unknown key); the
  CLI has them since 2026-12-22.
- `[pulse]` in `.reflex/config.toml` is read with serde, which ignores unknown keys
  (`src/pulse/config.rs`, no `deny_unknown_fields`).
- `~/.reflex/config.toml`: only `[mcp]` is strict. Other unknown sections get a stderr
  warning from the `rfx ask` loader; an `[index]` there does nothing (seen on a real
  user file, 2026-12-08).
- Whole-identifier mode and `rg -w` differ by design at a pattern edge that is not a
  word character (`blank?`); the parity test leaves such patterns out.
- The ripgrep parity tests run on Windows and macOS only when `rg` is installed there.

Checks inside the agent's loop (2026-12-09, `scripts/agent-check.sh`):
- Only changed `tests/X.rs` files run; an integration test that a `src/` change breaks
  is found by CI. Next step if that recurs: map `src/` modules to the test files that
  use them.
- Not run on Windows without Git Bash (the hook is a bash script; a hook that cannot
  start is reported and the agent stops).
- The hook reaches sessions that start after it is merged; a running session needs
  `/hooks` or a restart.

Waits with a deadline (2026-12-09, `scripts/wait-guard.py`, `scripts/wait-for.sh`):
- The guard reads shell text with regexes and a small word splitter, not a shell
  parser: a loop hidden in a script file, `eval` or `$(…)` text is not seen, and a
  `timeout … sh -c` earlier in the same command counts as the loop's deadline.
- It needs `python3` (a hook that cannot start is reported; the call goes ahead).
- `tail -f` / `inotifywait -m` in a background Bash command also never end (Monitor is
  the tool for those); no session did it, so the guard does not check it.
- Any deadline passes, however long. A cap (say 2 h) waits for evidence that agents
  pick deadlines that are too long.

Working directory (2026-12-09, `cli::PATH_ARGS`):
- `rfx index` run in a subdirectory of an indexed project builds a second index there,
  and later commands in that subdirectory answer from it: results from that
  subdirectory only, with no note. Decided 2026-12-09 (user): keep it. `rfx index`
  indexes the directory it is given; it does not update an enclosing index.
- A path-like argument is found by its name and value name (path, file, dir, glob,
  exclude, scope, root) or a `PathBuf` parser; a path argument named otherwise
  (`--target`) is not caught.

Stable output (2026-12-09, `tests/stable_output.rs`):
- The tests walk answered two ways from run to run (fixed 2026-12-13: a crate root
  taken in hash order; CHANGELOG, PERFORMANCE_RESEARCH.md). Left, found by reading
  `src/bind/`, not reproduced:
  - Per-thread binder state kept across calls (`SHARED` / `*_CX` in Kotlin, PHP, Ruby,
    C#, Zig) memoises with a cycle placeholder (`Ty::Unknown` while a declaration is
    read) or a depth cut that the key does not hold: in `rfx mcp` an answer may depend
    on the calls before it on that thread (kotlin `decl_type`, php `exprs`, ruby
    `ret_of`, csharp `exprs`, zig `expr_ent`). One CLI run binds in one fixed order.
  - `needs_reach` (`dispatch_left_out`) stores a function on a cycle as reaching
    nothing while it is explored, so a later test can be judged on that (now in one
    order; the answer can still be wrong).
  - Rust crates are keyed by package name (`Home`): a `crate::` path is looked for
    under every root of the package, and when two roots have the module the first in
    path order wins, not the root of the file the path is written in.
- The lint sees `for` loops only: `.iter().map(…).collect()` over a HashMap, and a
  `HashMap` field that serde writes, are caught only by the end-to-end test (two such
  fields today, `IndexStats` sorts both with `serialize_with`).

Wide chars (2026-12-10, `tests/wide_chars.rs`, `src/bind/cut.rs`):
- `clippy::string_slice` is denied in `bind/` only. Outside it, 137 slices remain
  (`parsers/` 66, `pulse/` 23, `semantic/` 13, `ast_query.rs` 12, 23 more). The fuzz
  test indexes and searches the corpus written with wide chars and found none of
  them panicking; it does not run `pulse` or `semantic`.

Deep input (2026-12-12, `tests/deep_input.rs`, `src/bind/up.rs`):
- No stack overflow found. Files nested 20,000 deep (parentheses, blocks, arrays,
  arrow functions, object literals; 8 languages) pass `rfx index`, the symbol pass,
  search, `--symbols`, `--ast`, `deps`, `analyze`, `context` in under 1 s each (debug).
  The two Windows overflows (ef34cbf, 3933c5c) were clap's parser, pinned by
  `tests/cli_stack.rs`. The caller lookup runs on a 2 MiB thread in `deep_input.rs`.
- Python (2026-12-13, `parsers::python::grammar_text`): tree-sitter-python 0.23.6's
  scanner saves each indentation width in one byte, so a block at column 256 or more
  (4 spaces: 64 deep, tabs: 32) made the whole file one ERROR node: no caller, no
  symbol. Each width is now renumbered in the same bytes before parsing. Left: a file
  with more than 256 widths (1,000 nested `if`s) is still one ERROR; it is not Python
  (CPython stops at 100 levels: "too many levels of indentation"). The 12 other
  grammars name the caller of a call under 1,000 nested `if`s.
- The C++ binder reads `.c` files (a C file can call an `extern "C"` function). A C
  file that defines its own `target` (or declares it `static`) is no use of a C++
  `target` (`cpp::Bound::c_owns`, 2026-12-13). Left: a C call of a C++ function with
  no C linkage is still a sure use, though it cannot link; the linkage often comes
  from a header's `extern "C" {` around the declaration, not the definition's file.
- An index outlives its tree on another thread: each thread keeps the entry of the
  last tree it stepped in (`bind::up`, `LAST`), and a tree dropped elsewhere frees its
  index only when that thread steps in another tree. At most one index per thread
  (48 B a node); not measured.

Release dry run (2026-12-10, `release.yml`, `scripts/release_assets.py`, RELEASE.md):
- `publish-packages.yml` is not dry-run; `tests/publish_triggers.rs` (2026-12-11)
  plays its events instead. The GitHub behaviour it models is what the 4 fixes taught
  (written in the test's header); a GitHub change outside those stays unseen. Only
  the steps whose outputs an `if` reads run for real; `gh release download` and the
  publish commands are counted, not run. `cargo publish --dry-run` (the crate builds
  from its packaged files) is not run either; no fix traces to it yet.
- No way to dry-run on `main` before Bump & Release (`workflow_dispatch` on
  `release.yml` would publish: `publishing` is "not a pull request").
- `{{date}}` in the CHANGELOG replacement is the UTC date (an evening release in
  Eastern time gets the next day).

Routing rules (2026-12-08, `src/routing.rs`):
- `SKILL.md` is checked one way only: it must hold each `skill` cell, but a sentence
  added to the skill alone is not caught (the skill also holds the full command
  reference).
- The skill's guard sentence says "each guard true"; the MCP text and `routing.md`
  say "each guard on the way true". Not measured apart; align it with the next
  skill benchmark.
- Not in the table: the tool descriptions in `tools/list`, `rfx --help`, and the docs
  that quote the rules (`docs/mcp-tool-cheatsheet.md`, `docs/ai-agent-integration.md`).

Issue #39 (Qt Linguist `.ts` parsed as TypeScript; fixed in #55): leave it open until
the reporter sends Unreal numbers.

Indexing and freshness:
- The 1 s verdict memo: in `rfx mcp` / `rfx serve`, an edit made within 1 s of the
  previous check can be missed by the next call (`REFLEX_FRESHNESS_TTL_MS`).
- **Nothing-changed gate not fully met** (incremental index, 2026-09-29): 0.19 s against a
  0.15 s walk (+30 %). Left: the meta.db commit (8 ms, `synchronous=FULL`, it writes
  "Last updated" and the branch row), fixed process costs, classify.
- Decide whether the first update after an `rfx index` should wait for the symbol pass
  that run spawned (~76 ms today; auto-update restarts a cancelled pass).
- An add or a delete through `update_paths` re-resolves every internal import (~90 ms on
  Kubernetes); a reverse index of unresolved/suffix-matched imports would make it local.
- `Indexer::update_paths` asks `git status` about the named paths only, so
  `branches.is_dirty` can stay `true` after every edit is reverted, until the next
  `rfx index`; meanwhile `rfx stats` can miss "Uncommitted changes not indexed".
- `symbol_cache::ensure_schema` treats a failed `pragma_table_info` read as an old
  schema (`unwrap_or(0)`): a query racing the background symbol pass right after
  `rfx index` can warn "Symbol cache schema outdated", drop the symbol cache and
  rebuild it. Seen once in 7 golden captures (2026-09-29).
- `latency_budget` small shapes (`rare_ident`, `ci_regex`, `zero_hit`; 0.1–0.3 ms) move
  ±7 % between runs of the same binary (2026-12-04, 2.3.1 vs 2.4.0, load 4–6; ranges
  overlap). Read a change under 10 % on them as noise.
- The read pool is the indexing floor (3.4 s on Kubernetes, tree-sitter parsing every
  file for imports). A line-scan `#include`/`import` extractor needs an equivalence test first.
- Lexical `..` resolution instead of `canonicalize()` in `c.rs`/`cpp.rs` (resolves more
  includes; changes `rfx deps` output).
- Found during the incremental work (2026-09-29), not fixed (each changes output or
  needs its own decision):
  - The resolver-config walk ignores `[index]` include/exclude patterns (`PathPolicy`);
    kept for identical dependency rows.
  - `OpenIndex::posting_cap` is unused and the build-side cap is never applied.
  - Import resolution that reads the disk (`.exists()` in `rust.rs`, `canonicalize` in
    `c.rs`/`cpp.rs`/`zig.rs`/`ruby.rs`) can change without any indexed path changing; an
    update only sees it when a named path changes.
- `cleanup_stale` tail: instrumented, not yet measured on a large repo.
- `@generated` content marker (needs language persisted in the index). The same would let
  a Qt Linguist `.ts` file report `language: text` instead of `typescript`.
- Bytes-per-line minified guard (deferred; V4 per-line postings bound the cost).

Line filter (`src/line_filter.rs`, rewritten 2026-10-24) — what one line cannot tell:
- A block comment or a multi-line string that began on an earlier line: its inside
  counts as code (the match is kept). Fixing it needs the file, not the line.
- Not modelled: PHP heredocs, `$"…"` raw C# strings with `$$`,
  Rust format-string captures (`"{name}"`), HTML comments in Vue/Svelte templates.

Query latency:
- First symbol query after a re-index fills the symbol cache (Hearth `RealmId --symbols`:
  4 s cold, ~105 ms warm). Worth a background warm-up.
- The first `--symbols` call in a fresh process on a cache miss is ~60 ms (parser + query
  compilation, once per process).
- Count-mode result building (`verify`+`group` ~30 ms for 52k rows).
- Background symbol pass: once logged `128 file(s) parsed but not persisted: database is
  locked`. The single writer retries once; watch `rfx index status` `error`.

MCP:
- 1.7.0 item E: measure first-call correctness on a fresh Claude Code session with
  deferred tools, in a consumer project.

Tests:
- `git::tests::test_is_git_repo` fails on a machine where `is_git_repo("/tmp")` is true
  (seen 2026-11-09 although `git -C /tmp rev-parse` says no repo); use a fresh temp dir.
- A skipped update over MCP leaves `action_required: null` (seen 2026-11-09 with a
  newer release's cache); the advice is only in `warnings`.
- `estimate_is_within_band_on_synthetic_corpus` is `#[ignore]` (builds the 30 MB corpus):
  `cargo test --release --test query_early_termination -- --ignored`.

---

## 🗂️ Backlog (not started)

### 1. Grep parity (priority)

**Goal: token parity or better with built-in Grep on Grep-like searches** (user decision,
2026-09-28). Do not route plain searches to Grep; make Reflex cheap enough for them.
Baseline (`.context/EFFICACY-2.0.3.md`): using Reflex costs 1.55–1.7× Grep's tokens, from
extra turns, not payload. Re-measure every step with `benches/efficacy/run-ref222.sh`
(~$6, 35 min on Opus 5.5); pass = token CI includes 1.0 or sits below it.

- **A. Keep the index fresh automatically.** Shipped in 2.1.0 (auto-update). Sonnet 5
  status calls 33 → 0; Opus 5.5 never made them.
- **B. Shrink the tool surface, then load it eagerly.** Shipped in 2.1.0: 17 → 10 tools,
  `tools/list` 44 KB → 10.6 KB, old names callable. Measured with `session_bench.py`
  (`AUTO_UPDATE_RESEARCH.md`): Sonnet 1.05× (12 q) / 1.11× (50 q), Opus 1.15× / 0.89×
  cost vs Grep. Opus drifted to grep after one preview-less `list_locations` in short
  sessions; re-measured 2026-10-25 (`GREP_PARITY_RESEARCH.md`): the drift is gone.
- **D. Close the gap left at equal turns (1.03–1.09×).** IN PROGRESS
  (`.context/GREP_PARITY_RESEARCH.md`). Merged in #56 (2026-10-25): `list_locations`
  grouped by file (`{path: [line, ...]}`, `REFLEX_MCP_GROUPED=0` = flat). Measured
  (Sonnet 5, investigate sessions): replies −45–54 %, cost 0.91–0.97× flat, 160/160 list
  answers exact after the "every matching line" wording fix. Not worth it: duplicate
  reply metadata (6–8 % of reply weight, <1 % of a session); file-grouped rows for
  `search_code` / `search_regex` (REF-219, 0.1–0.9 % of reply text; dropped 2026-10-27).
  Opus 12-question investigate sessions (2026-10-25, `main`): 1.02× Grep's cost, 1.10×
  its weighted tokens, Bash greps 11.1 → 1.1 per session; the rest is the fixed text
  (+5K tokens on every call). **Fewer listed tools** (2026-10-27, branch
  `feat/fewer-listed-tools`): 10 → 6 listed, fixed text 12,653 → 10,386 chars (−18 %).
  Measured (Sonnet 5.5, 18 sessions): eager 1.06× Grep's cost, deferred 1.06×, accuracy
  1.000; the fixed text (+4K tokens per call) is still the gap. **Hidden parameters**
  (2026-10-28, branch `feat/hidden-params`): `tools/list` 8,054 → 6,847 chars, −487
  tokens per call; the session effect is below the noise. Open:
  - `aware` / `aware-large` sessions (uses in code only, comments and strings left
    out; `session_bench.py`, warm-up on): Grep was exact and cheaper in both. On Rust,
    agents drop comment lines with `rg … | rg -v '^…\s*//'`; Reflex agents used
    `list_locations preview:true`, not `find_references` (GREP_PARITY_RESEARCH.md).
    With routing text (code-only questions → `find_references`, trusted): Reflex
    0.64–0.69× Grep's cost on `aware-large`, accuracy 1.000 (warm re-run, 1 trial);
    `investigate` unchanged (0 `find_references` calls, accuracy 1.000).
  - Import-graph questions for `aware` (who imports a file, transitive deps): need an
    answer key written apart from Reflex's resolver. Prototype on `tokio/src`: Reflex
    finds 304 of 417 edges (73 %); misses: `use` inside `cfg_*!` macro bodies, items
    imported from `lib.rs` / parent `mod.rs`, one module of a `{…}` group
    (GREP_PARITY_RESEARCH.md). Fix those first.
  - `search_regex` folded into `search_code` (`regex: true`, 2026-10-30): fixed text
    9,300 → 8,315 chars. Measured 2026-10-31 (`regex` sessions, Sonnet 5.5, 1 trial):
    eager 1.02× Grep's cost (1.06× with `search_regex`), accuracy 1.000; agents send
    fewer regex questions to Reflex (12 of 36, was 33). More trials only if adoption
    on regexes starts to matter.
  - Instructions trimmed (2026-10-31): call shapes and argument-name rules left;
    2,377 → 1,838 chars, fixed text 8,315 → 7,776 (−208 tokens per call). Measured
    2026-10-31 (`investigate`, Sonnet 5.5, 1 trial): adoption held (deferred 3 of 3),
    no wrong argument names, accuracy 1.000.

### 2. Capabilities (as parameters on existing tools — never new tools)

Every new tool adds schema tokens to every session, which works against section 1. Each
item below is a parameter or mode on an existing tool; measure its schema cost with B.

- **Enclosing symbol on every match** — a `scope` column (`fn handle_request`,
  `impl Indexer`) from the symbol cache spans. Aim: remove follow-up `Read` turns in
  comprehension tasks (REF-225 arm B made 46 `search_regex` calls, now `search_code` `regex: true`). Adds bytes per row;
  measure with the REF-225 design, not only REF-222. `find_references` rows carry it
  since 2.4.0 (`in`, `in_line`); `search_code` rows do not.
- **Many patterns in one call** — `patterns: [...]` on `search_code`,
  one result block per pattern. Aim: fewer turns in multi-search comprehension work.
- **Co-occurrence** — files that contain all of A and B and none of C, optionally within
  N lines, as `search_code` parameters. Posting-list intersection makes it cheap.
- **Changed files only** — `changed_since: <ref>` (MCP) / `--changed`, `--since <ref>`
  (CLI), with the file list from `src/git.rs`. For review: "did my change leave callers?"
- **Callers of callers** — `depth` on `find_references` (1–3), built on the enclosing
  symbol. Aim: transitive "who calls this" in one call. 2.4.0 walks callers up to the
  tests (`at` + `tests: true`); a general `depth` is still open.
- Deferred until a test shows the need: file outline (a `search_code` mode with
  `symbols: true` + `file`). The test locator shipped in 2.4.0 as `tests: true` on
  `find_references`.

### 3. Other

- Advanced dependency path resolution: Cargo workspace members, Python virtualenv paths.
- One query across several indexed repositories (a `repo` column).
- `reflexd` background daemon.
- LSP adapter.

---

## 🏛️ Architecture decisions (short history)

1. **2025-10-31 — full-text, not symbol-only.** Reflex is a trigram-indexed full-text
   search engine. The symbol-only index found 1 of 8 occurrences of a name.
2. **2025-11-03 — no symbols in the main index.** `symbols.bin` was removed; symbols come
   from tree-sitter on the candidate files only.
3. **2025-11-09 → 2.0.0 — background symbol cache.** `rfx index` spawns
   `rfx index-symbols-internal`, which stores zstd symbol blobs in `meta.db`
   (`SYMBOL_FORMAT_VERSION` 3). Symbol queries read the cache first and parse misses on demand.
4. **2.0.0 — V4 trigram format, content-based freshness, tracked-file coverage.**
   See CHANGELOG.md 2.0.0 and `.context/BINARY_FORMAT_RESEARCH.md`.
