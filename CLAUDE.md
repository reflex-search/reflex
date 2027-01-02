# CLAUDE.md

## Project Overview
**Reflex** is a local-first, full-text code search engine written in Rust. It's a fast, deterministic replacement for Sourcegraph Code Search, designed specifically for AI coding workflows and automation.

Reflex uses **trigram-based indexing** to enable instant full-text search across large codebases (10k+ files). Unlike symbol-only tools, Reflex finds **every occurrence** of patterns—function calls, variable usage, comments, and more—not just definitions. Results include file paths, line numbers, and surrounding context, with optional symbol-aware filtering.

---

## Core Principles
1. **Local-first**: Runs fully offline; all data stays on the developer's machine
2. **Complete coverage**: Finds every occurrence, not just symbol definitions
3. **Deterministic results**: Same query → same answer; no probabilistic ranking
4. **Instant access**: Trigram index + memory-mapping enables instant queries
5. **Agent-oriented**: Clean JSON output built for AI coding agents and automation
6. **Regex support**: Extract trigrams from patterns for fast regex search

---

## Architecture Overview

### Components
| Module | Description |
| --- | --- |
| **Trigram Indexer** | Extracts trigrams from all code files; builds inverted index (trigram → file locations) |
| **Content Store** | Stores full file contents (memory-mapped); enables context extraction around matches |
| **Query Engine** | Intersects trigram posting lists; verifies matches; returns line-by-line results with context |
| **Runtime Symbol Parser** | Uses Tree-sitter to parse candidate files that miss the symbol cache, at query time |
| **Background Symbol Indexer** | `rfx index-symbols-internal`, started after `rfx index`, `index_project`, `POST /index` and automatic updates (`BackgroundIndexer::start`, only from the `rfx` binary); parses every file with a grammar and fills the symbol cache |
| **Symbol Cache** | zstd-compressed symbol blobs in `meta.db` (`src/symbol_cache.rs`); symbol queries read it first |
| **Language parity table** | `src/parity.rs`: what each language supports (symbols, imports, `find_references`, each construct the tests walk reads); tests hold it to the code and the docs |
| **Routing rules** | `src/routing.rs`: the text that sends an agent to Reflex, one row per rule with its MCP, `routing.md` and `SKILL.md` wording; the MCP instructions are built from it, tests hold the two files to it |
| **Front-end table** | `src/front_ends.rs`: every operation, and how the CLI (`--json`), MCP and `rfx serve` reach it. One primary answer per row; each other front end is held to it (`Identical`, `Core`, or a counted gap) or says why it does not offer it. Tests find every `--json` command, MCP tool and serve route; `tests/front_ends.rs` compares the answers with matches, with none and on a stale index. A new command, tool or route goes in the table first |
| **Stored paths** | `src/index_path.rs`: the only place a path becomes text. `IndexPath` (relative to the root, `/` on every OS) for stores and lookups; `rel_slash` / `slash` / `slash_text` for other path text |
| **CLI / API Layer** | Single binary for human and programmatic use (CLI and optional HTTP/MCP) |
| **Incremental updates** | `rfx index` and `Indexer::update_paths` publish a delta over the base instead of rebuilding (`src/snapshot.rs`, `src/indexer.rs`) |
| **Auto-update** | Every command that reads the index updates a stale one first (`src/auto_update.rs`); `--no-update` opts out |
| **Watcher (optional)** | Incrementally updates index on file changes |

### Index Cache Structure (`.reflex/`)
    .reflex/
      meta.db          # SQLite: files (stable ids, walk_seq, vendored) + freshness fingerprints, branches, stats, dependencies (+ package_members, import_edges view), exports, symbol cache
      manifest.json    # The commit point: which store files make up the index (generation, base, delta, recent, tombstones)
      content.<g>.bin  # Base content store (V2) for verification and context, generation g
      trigrams.<g>.bin # Base inverted index (V4): trigram → [file_id, line_no] posting lists
      trigrams.<g>.plan  # Id-free planning size per trigram (the candidate planner's order and stop rule)
      delta.<g>.*      # Delta tier: files added/modified since the base (content, trigrams, plan), tombstoned sizes (.tomb, .dtomb)
      recent.<g>.*     # Recent tier: the latest updates, rebuilt by each update, folded into a new delta past its limit
      content.bin, trigrams.bin  # Hard links to the base, only while the base alone is the index (for older binaries)
      resolver-configs.json  # Resolver config files the last walk found (`update_paths` parses them without walking)
      .index-run       # Marker whose mtime is the run's start (race threshold for recorded mtimes)
      config.toml      # Project settings (index, performance)
      .gitignore       # `*`: keeps the folder out of git (written if missing; an edited one is kept)
      index.lock       # Advisory lock held by `rfx index` for the whole run
      indexing.status  # Progress of the background symbol pass (`rfx index status`)
      pulse/           # Pulse docs-site cache (only after `rfx pulse`)

See `.context/BINARY_FORMAT_RESEARCH.md` for the on-disk formats and
`.context/INCREMENTAL_INDEX_RESEARCH.md` for the update design.

### Incremental updates
- `rfx index` stats every file and hashes only those whose (size, mtime) moved; unchanged
  files are not read. Nothing changed → only fingerprints, flags and branch rows are written.
- A change is published as a **delta**: added/modified files go to a small **recent**
  segment rebuilt by each update (folded into the **delta** tier past 256 files or 1/16 of
  the delta limit); superseded or deleted base/delta files are **tombstoned**. Past 2000
  files or 5 % of the corpus text, the delta is **merged** into a new base, taking
  unchanged files' text from the published stores (byte-identical to a fresh build).
- Rows keep their id across runs (`INSERT … ON CONFLICT(path)`), so symbols, other
  branches' rows and unchanged files' dependencies survive; `files.walk_seq` keeps
  walk order for every id-ordered output.
- Publish order: store files, then `manifest.json` (tmp + fsync + rename), then one
  `meta.db` transaction recording the same generation. Readers open the snapshot the
  manifest names (`IndexSnapshot`); a manifest ahead of `meta.db` (a crash) forces a
  full rebuild on the next run.
- `Indexer::update_paths(root, paths)` is the library entry point for a caller that
  knows what changed (1-file edit on Kubernetes: 51–53 ms at load 10; `rfx index` after
  the same edit 0.3 s, nothing changed 0.19 s; see PERFORMANCE_RESEARCH.md). It falls back to
  `Indexer::index` for ignore files, `.reflex/config.toml`, resolver configs, a branch
  change or the merge limit. Test knobs are Rust APIs (`set_merge_limits`,
  `set_recent_limits`, `set_abort_point`), never env vars. Every variable Reflex does
  read is a row of `src/env_vars.rs` (`docs/environment.md` is generated from it);
  `clippy.toml` refuses `std::env::var` / `var_os` elsewhere. A value its row does not
  accept stops every command (`env_vars::check_all` in `main`).

### Auto-update
- Every command that reads the index (`rfx query`, `deps`, `analyze`, `stats`, `context`,
  `list-files`, `ask`, `snapshot`, `pulse`, interactive mode, `rfx mcp` tools, `rfx serve`)
  calls `auto_update::update_if_stale` first. The freshness check plans it
  (`query::update_plan`): nothing; `update_paths` on the listed paths; a full `index` run
  (lists truncated at 100, a rule-file edit, a format change, a parser change). No index → built.
- Searches run the check alongside the search (`QueryEngine::with_update`): fresh costs
  nothing extra; stale → update → search again (at most twice). Other readers update
  before they run (`cli::update_before`, the MCP `handle_call_tool` chokepoint).
- `--no-update` (global flag; `rfx mcp --no-update`, `rfx serve --no-update`) = the old
  behaviour. `QueryEngine::new` has no update (library default); front ends build engines
  through `cli::engine` / `mcp::engine_in` (a test fails on any other `QueryEngine::new` in `src/`).
- Never fails the command: `Updated::Skipped(reason)` → answer from the current index,
  `stale`, reason in `warnings`. The CLI rebuilds another version's cache; servers
  rebuild an older release's cache (an upgrade) and skip a newer one (`auto_update::SelfHeal`).
  Waits for `index.lock` forever (`LOCK_WAIT_FOREVER`). A failed plan over the same bytes is
  not retried.
- Rule files: an index run records the blake3 of `.reflex/config.toml`, the root ignore
  files and every dirty ignore file (`statistics.rule_files`); a change plans a full run.
- The verdict memo (1 s per process) still applies: in `rfx mcp`, an edit made within 1 s
  of the previous check can be missed by the next call. Plan and gates:
  `.context/AUTO_UPDATE_RESEARCH.md`.

### User Configuration (`~/.reflex/`)
    ~/.reflex/
      config.toml      # User settings (semantic query provider, API keys, model preferences)

---

## CLI Usage

**Indexing:**
```bash
rfx index                        # Build/update cache (every command also updates a stale index itself)
rfx index status                 # Check background symbol indexing
rfx index compact                # Manually compact cache
rfx watch                        # Auto-reindex on file changes
```

**Searching:**
```bash
# Full-text search (finds all occurrences)
rfx query "extract_symbols"

# Every matching line, grouped by file (the MCP list_locations): src/a.rs:4,128,193
rfx locations "extract_symbols"            # --preview adds the line text

# Definition + every use in code, not in comments or strings (the MCP find_references)
rfx refs "extract_symbols"                 # --count, --json
rfx refs "run" --at src/a.rs:3              # Rust, Go, TS, JS, Python, Java, Kotlin, C#, PHP, Ruby, C, C++, Zig: only the uses of the `run` defined at that line
rfx refs "run" --at src/a.rs:3 --tests      # Rust, Go, TS, JS, Python, Java, Kotlin, C#, PHP, Ruby, C, C++, Zig: walk its callers up to the tests, with each call's guard
rfx impact src/a.rs:3                       # both: uses outside tests with their callers, then the tests (CLI only, `src/cli/tools.rs`)
rfx refs "builder" --tests                  # only the uses inside test functions ([in test f:LINE]); every language with a grammar

# Symbol definitions only (--symbols finds DEFINITIONS, not usages)
rfx query "extract_symbols" --symbols

# Filter by language, file patterns
rfx query "unwrap" --lang rust --glob "src/**/*.rs"

# Case-insensitive (rg -i); with --contains it is rg -i -F. Still uses the index.
rfx query "realmid" -i
rfx query "(?i)realm_?id" --regex

# JSON output for AI agents
rfx query "format!" --json

# Answer from the index as it is (no automatic update, no build)
rfx query "format!" --no-update

# Patterns that start with `-` (clap would read them as flags)
rfx query --pattern '-> Result<'      # or: rfx query -- '-> Result<'
```

**AST Queries** (⚠️ SLOW - use --symbols in 95% of cases):
```bash
rfx query "(function_item) @fn" --ast --lang rust --glob "src/**/*.rs"
```

**Dependency Analysis:**
```bash
rfx deps src/main.rs             # Show file dependencies
rfx deps src/config.rs --reverse # Show what depends on this file
rfx analyze --circular           # Find circular dependencies
rfx analyze --hotspots           # Find most-imported files
```

**Other:**
```bash
rfx setup                        # Connect Claude Code (plugin), Codex, Cursor, Gemini CLI, OpenCode (MCP); --dry-run
rfx serve --port 7878            # HTTP API server
rfx mcp                          # Start MCP server on stdio (for AI coding assistants)
```

---

## MCP Tools (for AI Coding Assistants)

When using Reflex as an MCP server (`rfx mcp`), the following tools are available as `mcp__reflex__<name>`.
Claude Code may register MCP tools as *deferred*: their schemas are not in context until loaded.
If Reflex tools appear in a deferred-tools list, load them first with
`ToolSearch("select:mcp__reflex__search_code,mcp__reflex__find_references")`.
Installed from the `reflex-mcp` plugin, the tools are `mcp__plugin_reflex-mcp_reflex__<name>`;
the plugin sets `REFLEX_MCP_TOOL_PREFIX` so that ToolSearch line names them.

**Claude Code plugins** (`.claude-plugin/marketplace.json`, `plugins/`): `reflex` is a
skill that teaches the `rfx` CLI through Bash (no server) plus a SessionStart hook
(`plugins/reflex/hooks/routing.md`) that puts the routing rules in context: the skill
alone never fired (0 of 12 searches, 2026-11-10). A SubagentStart hook
(`subagent-start.sh`) gives each subagent the same file as JSON `additionalContext`:
SessionStart text never reaches a subagent (2026-12-06). `reflex-mcp` is the server. The
`reflex` plugin is the primary route for Claude Code (D2, 2026-11-10: 0.80× Grep's cost
on code-only questions, MCP 0.95×).
Versions live only in each `plugin.json`; `release.toml` bumps them and
`tests/plugin_manifest.rs` checks them. `rfx refs` / `rfx locations` run the MCP tools
(`mcp::call_tool_data`), so their `--json` is the MCP answer (`tests/cli_tools.rs`).
The routing sentences live in one table, `src/routing.rs` (`RULES`): one row per
rule, one cell each for the MCP instructions, `hooks/routing.md` and
`skills/reflex/SKILL.md`, plus `why` (what the wording was measured to change). The
MCP instructions are built from it; tests fail when `routing.md` says what no row
says, or when either file loses a row's text. Change a routing sentence in the table
first.

The required argument is always `pattern` (never `query`, `symbol`, `text`); the result cap is `limit`
(never `max_results`); the path filter is `file` (substring) or `glob` (array), never `path`. The
server accepts those wrong names as aliases and returns a `warnings` field; unknown keys are rejected with a
did-you-mean error, an unknown `lang` is rejected (it used to search every language), and numeric strings
like `"40"` are coerced. A value outside a schema's `enum` (`mode: "cnt"`) and an unknown symbol
`kind` are rejected with the valid values (they ran list mode, and answered a confident zero); case is
ignored. An invalid `glob` / `exclude` pattern is an error (it was skipped: an invalid exclude excluded
nothing). Policy: "No silent widening" in `.context/TODO.md`.

### Matching semantics

Literal search matches **whole identifiers** by default. `verify_csrf` does **not**
match `verify_csrf_form_field`. Three modes, each with a case-insensitive variant:

| Mode | How | Behaves like |
| --- | --- | --- |
| whole identifier | default | `grep -w` |
| substring | `contains: true` | `grep -F` |
| regular expression | `regex: true` (`search_code`) | `grep -E` |
| any of the above, case-insensitive | `ignore_case: true` (`-i` / `--ignore-case` on the CLI) | `rg -i` (+ `contains` = `rg -i -F`) |

- `contains` is available on `search_code`, `list_locations` and `find_references`. A
  regex is already substring-based, so `search_code` ignores `contains` with `regex: true`.
- `ignore_case` is available on those three (with `regex: true` it prepends `(?i)`).
- A literal search whose pattern looks like a regex (`\w`, `\s`, `\d`, `\b`, an escaped
  regex character, `.*`, `.+`; no brackets) still runs as literal text, and `warnings`
  names `search_code` with `regex: true` / `--regex` (`filter::regex_syntax_warning`;
  `list_locations` and `find_references` take no `regex` key). A `(?i)` literal is looked up in the trigram index under every case
  variant, so it costs about what the case-sensitive query costs. A whole-identifier `ignore_case` search keeps
  whole-identifier semantics (`realmid` finds `RealmId`, not `realm_id`), reports
  `kind: text_match`, and produces no zero-result substring `hint`. Counts match
  ripgrep `-i` exactly, including the Unicode folds of `k` (KELVIN SIGN) and `s`
  (LONG S); a non-ASCII literal under `(?i)` still scans, and says so in `warnings`.
- A pattern containing brackets (`()`, `[]`, `<>`) is regex-escaped and run through the
  regex path automatically, with the rewrite reported in `warnings`. Whole-identifier
  matching wraps the pattern as `\b…\b`, which a pattern ending in `)` or `>` can
  never satisfy. The rewrite lives in the engine, so `rfx query`, `rfx serve` and MCP
  all apply it: the CLI prints
  `Warning:` on stderr and carries `warnings[]` / `hint` in `--json` output.
- A zero result carries a `hint` naming the substring count:
  `"0 whole-identifier matches; 89 substring matches — pass contains:true"`.

### Freshness contract

Every MCP answer that reads the index (search, count mode, `list_locations`, `find_references`,
`analyze`, `get_dependencies`, `search_ast`, `gather_context`) and `check_index_status` (also with no index:
`missing`, `false`) carry `status` and `can_trust_results`. The list answers wrap their list:
`get_dependencies` → `{dependencies}` (with `reverse` → `{dependents}`), `search_ast` →
`{results}` (bare arrays until 2026-12-12). The CLI's `--json` answers do too (`rfx query --count`
/ `--paths`, `rfx deps`, `rfx analyze`, `rfx list-files`, `rfx stats`, `rfx context`; all but
`rfx query` through `cli::print_json_with_status`, which adds `warning` when stale). The index is updated before every call (see
Auto-update), so `check_index_status` and `index_project` are not listed (see below). Freshness is judged by
**file content, not by commit**: every indexed file has a recorded fingerprint (size,
mtime, blake3 hash), and the index is stale only when a file on disk differs from it —
edited, added or deleted, committed or not.

```json
{ "status": "stale", "can_trust_results": false,
  "reason": "Files changed since the index was built (1 modified, 1 added)",
  "action_required": "index_project",
  "files_modified": ["src/storage/mod.rs"],
  "files_added": ["src/storage/zz_probe.rs"],
  "files_deleted": [],
  "changed_count": 2 }
```

- **A stale index always yields `can_trust_results: false`.** No exception — including
  a zero-result search, which is exactly where an agent concludes "no callers".
- Edit → stale; `index_project` → fresh again, with no commit needed. Committing
  already-indexed content, or switching to a branch with the same tree, stays fresh
  (`details.indexed_commit` and `details.current_commit` may differ). Reverting a file
  after its edit was indexed IS stale.
- `details.checked_by` is `git` (candidates from `git status`, confirmed by fingerprint)
  or `walk` (every file is stat'ed: no git repository, or the git candidate query failed).
- The file lists are paths, capped at 100 per category; `truncated` says when.
- `action_required` is `rfx index` in the CLI, `rfx serve` and the library. MCP names its
  tool (`index_project`) when `tools/list` shows it (Claude Code can call only listed tools). Error advice follows the
  same rule (`mcp_facing_message`).
- With auto-update (default), a search that finds the index stale updates it and answers
  again, so `stale` appears only when the update could not run (`warnings` says why) or
  with `--no-update`. `check_index_status` never updates: it reports the truth.
- The verdict is memoised for 1 s per workspace (`REFLEX_FRESHNESS_TTL_MS`; `0`
  disables). `check_index_status` always bypasses the memo.

Five listed tools (since 2026-10-30; 6 from 2026-10-27, 10 from 2026-09-30, 17 before). Claude Code carries
every listed schema on every turn, so `tools/list` is kept small (~6.2 KB, guarded by
`tests/mcp_tool_surface.rs`, cap 7,000 bytes). The search schemas leave out `HIDDEN_PARAMS` (`exclude`,
`force`, `dependencies`, `preview_length`, `expand`, `exact`: no agent passed them in
5,914 calls); the server still accepts them; the shared matching / coverage / freshness rules live in
the instructions (`src/routing.rs`), said once. `find_references` lists `at` and `tests` (since
2026-12-06), and the instructions carry routing.md's two `--at` / `--tests` lines in MCP
words (`routing::WALK_RULES`); `REFLEX_MCP_AT_TESTS=0` hides both (benchmark arm `Beager_noat`). Four more tools (`HIDDEN_TOOLS`) are callable by name but
listed only on request: `[mcp] extra_tools = ["search_ast", ...]` in
`~/.reflex/config.toml` (a name that is no tool, an unknown `[mcp]` key or a wrong type stops
`rfx mcp` with the reason). `rfx mcp --no-update` lists `index_project` and
`check_index_status` (the only way to refresh the index then). The freshness paragraph of
the instructions follows the listing (`instructions()`).

| Tool | Listed | Purpose |
|------|--------|---------|
| `search_code` | yes | Literal search with previews (default limit 200); `regex: true` = regex search (`->`, `::`, alternation); `mode: "count"` → `{count, files}` |
| `list_locations` | yes | Path+line only, grouped by file (`{path: [line, ...]}`) — cheapest; `preview: true` gives `[line, text]` (120 chars); `REFLEX_MCP_GROUPED=0` = the flat `[{path, line}]` array |
| `find_references` | yes | Definition + all usages in one atomic call (default limit: 200); `at: "path:line"` (Rust, Go, TypeScript, JavaScript, Python, Java, Kotlin, C#, PHP, Ruby, C, C++, Zig: `src/bind/go.rs`, `src/bind/ts.rs`, `src/bind/py.rs`, `src/bind/java.rs`, `src/bind/kotlin.rs`, `src/bind/csharp.rs`, `src/bind/php.rs`, `src/bind/ruby.rs`, `src/bind/c.rs`, `src/bind/cpp.rs`, `src/bind/zig.rs`) keeps only the uses of that one definition (`src/bind/`; CLI `rfx refs X --at path:line`). Each reference carries `in` (its caller) and `in_line` (the line of its name; the CLI prints `[in f:LINE]`), in every language with a grammar except Swift, Vue and Svelte (`src/bind/table.rs`; a test-call block such as `it("x", …)` is named by its string, a function nested in a test is part of it); several same-name functions → `definitions` + a `hint` naming `at`. Lines of other same-name items: `left_out` rows, or past 40 `left_out_by_file` (`{path: [line, ...]}`). A row whose caller is a test function carries `in_test` (CLI `[in test f:LINE]`); `tests: true` keeps only those rows (`not_in_tests` counts the rest); with `at`, the walk to the tests. MCP sends the walk as the CLI's text in `walk`, beside `status`, `can_trust_results`, `has_more`, `test_count` and a `note` (`mcp::walk_reply`; the JSON was 2–4× larger and over Claude Code's tool-result limit). The JSON is `rfx refs --json` (`walk_tests`: `tests` `{path: [[line, name, calls, calls_at]]}`, `chains` `{calls_at: [fn, ..., target]}`, `functions` with `guard` / `via` (trait hop) / `possible`, `hubs`; past 50 tests, `likely` `{path: [line]}` (the text names only those tests): tests whose body names the target, its type or a word of a guard next to it that the caller does not bind, `likely_words`; `unset` `[{needs, guard, count, tests}]`: tests left out because every path has a guard that needs a setting on (`unless c.term.is_none()`) that neither the test nor a function above sets, `unset_count`) |
| `get_dependencies` | yes | What a file imports, `{path, line, import_type, resolved_paths, symbols}` per import (as written; the files it reaches; empty fields left out); `reverse: true` = what imports it; `depth: N` = transitive. `rfx deps --json` is this answer (`mcp::call_tool_data`) |
| `analyze` | yes | Import graph: `kind` = summary / hotspots / circular / unused / islands (hidden with `[mcp] enable_structural_tools = false`) |
| `search_ast` | `extra_tools` | Tree-sitter AST pattern matching (⚠️ slow — requires `glob`) |
| `gather_context` | `extra_tools` | Project structure, frameworks, entry points: the `rfx context --json` answer; with no section named, `project_type` and `entry_points` and a `hint` |
| `index_project` | `extra_tools`, `--no-update` | Force an index run (every tool updates first) |
| `check_index_status` | `extra_tools`, `--no-update` | Report freshness without updating |

Removed names still work, unlisted, with a deprecation warning (`LEGACY_TOOLS`):
`search_regex` (= `search_code` with `regex: true`, since 2026-10-30),
`count_occurrences`, `get_dependents`, `get_transitive_deps`, `find_hotspots`,
`find_circular`, `find_unused`, `find_islands`, `analyze_summary`.

See [`docs/mcp-tool-cheatsheet.md`](./docs/mcp-tool-cheatsheet.md) for a decision tree by agent intent.

**Columnar result format (`search_code`, list mode):** To cut token
cost from repeated JSON keys, it returns matches in a columnar shape
instead of an array of per-file objects (flat rows still repeat `path`/`language`):

```json
{
  "columns": ["path", "language", "start_line", "end_line", "preview", "kind", "symbol"],
  "rows": [
    ["src/mcp.rs", "rust", 955, 957, "fn make_tool_result", "Function", "make_tool_result"]
  ],
  "pagination": { "total": 1, "has_more": false, "total_is_exact": true },
  "status": "fresh", "total_count": 1, "returned_count": 1, "has_more": false,
  "total_is_exact": true
}
```

When the page filled before every candidate was verified, `total` and `total_count`
are **`null`** and `approx_total` carries an estimate:

```json
{ "pagination": { "total": null, "count": 1, "has_more": true, "total_is_exact": false,
                  "approx_total": 26580 },
  "total_count": null, "total_is_exact": false, "approx_total": 26580, "has_more": true }
```

Each `rows[i]` is one match; element `j` corresponds to `columns[j]`. The five base
columns (`path`, `language`, `start_line`, `end_line`, `preview`) are always present;
`kind`/`symbol`/`context_before`/`context_after`/`dependencies` are appended only when
a match carries them. Top-level metadata (`status`, `pagination`, `total_count`, …) is
unchanged. Set env `REFLEX_MCP_COLUMNAR=0` to restore the legacy `results[]` object
shape. `count` mode (`{count, pattern}`) and the other tools are unaffected.
`paths: true` returns `{status, can_trust_results, paths, total_files}` (plus
`has_more` when a `limit` cut the list) with no rows at all.

### Early termination and totals

A list-mode `search_code` call verifies candidates in path order
and **stops once the page is full** (`offset + limit` results). The page is identical
to the same slice of a full run, but the total is not always exact:

| field | meaning |
| --- | --- |
| `total_is_exact: true` | `total_count` / `pagination.total` counts every match (count mode, no `limit`, symbol/AST searches, `find_references`) |
| `total_is_exact: false` | verification stopped early: `total_count` / `pagination.total` are **`null`** (never the verified-so-far number), `approx_total` is a **sampled estimate** (32 files spread over the remaining candidates, ≤16 lines each; typically within ±30%, omitted for a regex with no literal), and `has_more` is `true` |

When 32 files or 128 candidate lines or fewer remain after the page fills, the search
finishes instead and the total is exact. `mode: "count"`, `list_locations` and
`find_references` always verify everything. The CLI prints an
inexact total as `Found 10 results (~1234 total, estimated)` and points at `--count`.
Library readers: `PaginationInfo::exact_total()` (the total or `None`) and
`best_total()` (exact, else estimate, else page end; for thresholds only).

### Glob rules

`glob` / `exclude` (every MCP search tool), `rfx query --glob` / `--exclude` and
`[index] include.patterns` / `exclude.patterns` follow **gitignore / ripgrep rules**:

| pattern | matches |
| --- | --- |
| `src/**/*.rs` | `.rs` files under `src/` **at the index root only** (a `/` anchors) |
| `**/src/**/*.rs` | `.rs` files under any `src/` directory |
| `*.rs`, `Makefile` | at any depth (no `/` in the pattern) |
| `target/` | any `target/` directory and everything under it |
| `src/*.rs` | directly in `src/`; `*` never crosses `/` |

`./` and a leading `/` are dropped. An invalid pattern is an error. A zero result whose globs match no
indexed path (or whose excludes leave out every one) carries a `hint` with the anchoring rule
(`excluded_reason: "no_path_matches"`).

### Latency diagnostics

- `rfx query <pattern> --timing` prints per-phase timings (open, candidates, verify,
  status, group) to stderr; with `--json` they appear as a `timings` object
  (`update_us` when an automatic update ran).
- `REFLEX_MCP_TIMING=1` adds the same `timings` object to `search_code` responses
  from `rfx mcp`.
- `timings.index_path` is `"trigram"` (candidates from the inverted index) or `"scan"`
  (every line verified: a pattern under 3 chars, a regex with no 3-byte literal such
  as `\w+_?id`, a non-ASCII literal under `(?i)`, or a keyword symbol query). A scan
  also puts its reason in `warnings[]`. `(?i)<literal>` is `"trigram"`.
- `rfx mcp` and `rfx serve` keep the index open across calls (memory maps, path map,
  thread pool) and reopen only when the index files change on disk or after
  `index_project`. The freshness verdict is memoised for `REFLEX_FRESHNESS_TTL_MS`.
- Query-time verification runs on a pool sized by `[performance] parallel_threads`
  (`0` = 80% of cores, up to 32).
- `find_references` names each use's caller (`bind::enclosing_fns`): one tree-sitter
  parse per file that holds a use, on rayon's global pool (not `parallel_threads`).
  Java, Kotlin, C# and PHP parse on the calling thread: their parsed files live in
  per-thread caches (`Spec::keeps_files_per_thread`). `rfx mcp` keeps the trees of the
  other languages across calls (`bind::trees`): keyed by the file's bytes (blake3), so
  an edit is parsed again; least recently used out past 92 MiB, estimated: 34 B a byte
  of text for a tree, 48 B a node for the index its climbs may build (`bind::up`),
  counted before it is built. The CLI does not keep them (`bind::keep_parsed_files`).
- The background symbol pass (`rfx index-symbols-internal`, spawned by `rfx index`) runs
  on `[performance] symbol_threads` (`0` = 50% of cores, up to 32; `REFLEX_SYMBOL_THREADS`
  overrides). It is a streaming pipeline: workers parse files from `content.bin`, run
  ONE combined tree-sitter query per language per file (`parsers::LanguageQueries`), and
  hand zstd-compressed symbol blobs to a single writer thread that commits in 1024-file
  batches. `rfx index status` shows `parsed`/`cached`/`write_failed` counts and the phase.
  Files with no symbol parser (text tiers, Swift) are skipped, not stored as empty rows.
  Kubernetes (27k files, 15k with a parser): 44.9 s → 3.4 s on 8 threads (2.0.0, 2026-09-23).
- `rfx index` uses the same pool rule. It reads, hashes, extracts imports and trigram
  postings in the pool, builds each batch per trigram shard in parallel, and merges
  partials by byte copy (`src/trigram_build.rs`); output is byte-identical whatever
  the batch boundaries. Batches are bounded by files and bytes
  (`REFLEX_INDEX_BATCH_FILES`, default 5000; `REFLEX_INDEX_BATCH_BYTES`, default
  48 MiB). `RUST_LOG=info rfx index` prints per-phase timings. Kubernetes (27k files,
  245 MB) indexes from scratch in ~8 s on 16 cores (2.0.0, 2026-09-23; 1.7.2 took
  532 s, 95% of it in per-import SQLite lookups).
- `tests/latency_budget.rs` (`cargo test --release --test latency_budget -- --ignored
  --nocapture --test-threads=1`) measures the field-test query shapes in-process and
  through a real `rfx mcp` stdio round-trip; CI asserts budgets with
  `REFLEX_LATENCY_BUDGET=1`. A speed limit is never a number of milliseconds (that
  measures the runner): it is a share of a fixed job timed beside it
  (`test_helpers::machine`), and twice the usual share fails. `usual` comes from CI's
  printed `/ref` column and holds on GitHub's Linux runners only.

**MCP efficiency:**
- **A/B vs built-in Grep/Glob (2.0.3, 2026-09-28, `.context/EFFICACY-2.0.3.md`):** Reflex
  costs more tokens — 1.66× on find-all-usages (Opus 5.5 and Sonnet 5), 1.26× on
  comprehension tasks (Opus 5.5) — with equal or better accuracy. The cost is extra
  round-trips (ToolSearch for deferred schemas, `check_index_status`), not payload size.
  Do not claim token savings over grep yet. **Goal:** parity or better on plain Grep-like
  searches — do not route them to Grep; see the backlog in `.context/TODO.md`.
- **Re-run after auto-update (2026-09-30):** Opus 5.5 1.675× (unchanged: it never called
  `check_index_status`, 0 in 200 trials); Sonnet 5 1.603× (was 1.646×): its 33 status
  calls fell to 0, arm-B median 4 → 3 turns and 148k → 101k tokens. What is left, on both
  models, is the ToolSearch turn for the deferred schemas (backlog §1 B).
- **`alwaysLoad` (eager schemas, 2026-09-30):** removes the ToolSearch turn (turns = Grep's)
  and cuts cost: Sonnet 1.77× → 1.20×, Opus 1.32× → 0.98× Grep. Tokens: Sonnet 1.63× →
  1.53×, Opus 1.68× → 1.82× (every turn carries the 44 KB `tools/list`). The docs'
  example configs set it. Schema size is now the whole gap.
- **Long sessions (`benches/efficacy/session_bench.py`, 2026-09-30):** per query Reflex
  costs what Grep costs; the gap is the ~16K-token schema prefix per turn, so it shrinks
  with session length. Cost vs Grep with `alwaysLoad`: 1.18–1.36× (12 questions), **1.10×**
  (50 questions, Sonnet; cheaper than Grep on tokio). With deferred schemas agents mostly
  skip Reflex in long sessions (22/30 Sonnet sessions used Grep only). The instructions' last paragraph
  decides adoption (the schemas are deferred): keep a Reflex-first fallback rule there —
  dropping it took adoption from 37/72 to 2/72 (`.context/AUTO_UPDATE_RESEARCH.md`).
- **Slim tool surface (10 tools, 10.6 KB, 2026-09-30):** cost vs Grep with `alwaysLoad` —
  Sonnet 1.05× (12 questions), 1.11× (50); Opus 1.15× (12; it drifts back to grep after
  one preview-less `list_locations`), **0.89×** (50). Keep "where does X occur → list_locations"
  in the instructions: without it agents return 1.3–1.9K-char previews per lookup.
- **Grouped `list_locations` (2026-10-25, `.context/GREP_PARITY_RESEARCH.md`):** `{path: [line, ...]}`
  replies are 45–54 % smaller than the flat array; Sonnet 5 investigate sessions cost 0.91–0.97×
  flat, answers exact. The description must say "every matching line": with "every match"
  agents read files to check lines with two matches (+16 % on tokio).
- **Opus re-measure (2026-10-25, 12-question investigate sessions):** 1.02× Grep's cost
  (was 1.17× on the same sessions), 1.10× its weighted tokens. Opus no longer drifts to
  Bash grep (11.1 → 1.1 per session; Reflex calls 2.5 → 11.3). The rest is the fixed
  text: +5K tokens of instructions and schemas on every call.
- **Fewer listed tools (6 tools, 2026-10-27):** `search_ast`, `gather_context`,
  `index_project` and `check_index_status` are listed only on request. Fixed text
  12,653 → 10,386 chars (−18 %). Sonnet 5.5, 12-question investigate sessions (6 per arm):
  eager 1.06× Grep's cost, 1.12× its weighted tokens; deferred 1.06× (4 of 6 sessions
  used Reflex); accuracy 1.000. The fixed text (+4K tokens per call) is still the gap.
- **Hidden parameters (2026-10-28):** `tools/list` 8,054 → 6,847 chars, −487 tokens per
  call; accuracy 1.000, no tool errors. The session-level saving (~1 %) is below the
  run-to-run noise: arms started with different prompt-cache warmth. Cuts alone cannot
  reach parity (Grep stays listed, so Reflex text is pure extra); `aware` sessions
  (`session_bench.py`) measure questions grep answers badly. See GREP_PARITY_RESEARCH.md.
- **Code-only questions (`aware` / `aware-large`, 2026-10-28):** "every use of X in code,
  not in comments or strings". On Rust, Grep agents filter with `rg … | rg -v '^…\s*//'`
  (exact, cheap). Reflex wins only when the instructions route these to
  `find_references` and say not to re-check: 0.72–0.77× Grep's weighted tokens, 0.64–0.69×
  its cost on names with 100–400 grep lines (warm re-run 2026-10-29; 1.05–1.26× before),
  accuracy 1.000 (Grep 0.972: lines mixing code and a string); plain searches unchanged
  (eager 1.05× weighted, 0.98× cost).
  Keep that sentence. Runs before 2026-10-29 started every arm cold (the warm-up used
  text input, trials stream-json: different prefixes); compare those with the cold
  prefix at the read price.
- **`search_regex` folded into `search_code` (`regex: true`, 2026-10-30):** `tools/list`
  6,959 → 5,938 chars, fixed text 9,300 → 8,315 (−11 %; −405 tokens per call). Sonnet 5.5
  `regex` sessions (12 regex questions, 1 trial, 2026-10-31): eager 1.02× Grep's cost,
  1.09× its weighted tokens (`main` with `search_regex`: 1.06×, 1.17×); accuracy 1.000.
  Agents use Reflex less on regexes: `search_regex` drew 33 of 36 questions, the flag
  12 of 36 (the rest went to Grep, exact on regexes). Accepted: no accuracy edge to lose.
- **Instructions trimmed (2026-10-31):** the call shapes and argument-name rules left
  (a deferred schema is loaded before the first call; `ARG_ALIASES` rewrites the wrong
  names; 0 of 6,526 saved Reflex calls used one): 2,377 → 1,838 chars, fixed text
  8,315 → 7,776 (−6.5 %; −208 tokens per call). Sonnet 5.5 `investigate` sessions:
  deferred used Reflex in 3 of 3 (was 2 of 3), eager 3 of 3; no wrong argument names;
  accuracy 1.000; cost vs Grep deferred 1.02×, eager 1.03× (Grep's own run was 8 %
  cheaper on tokio; eager's tokens fell 1.0–1.7 %).
  `test_instructions_keep_the_routing_rules` pins the sentences measured to matter.
- **`at` and `tests` listed (2026-12-07, `.context/AGENT_EDGE_RESEARCH.md`):** Sonnet 5.5,
  Rust tests questions (tokio, ripgrep hard and hard2, 3 trials each): eager MCP with the
  walk 0.80× Grep's cost, accuracy 0.948 vs 0.915 (D5 met); the old surface
  (`Beager_noat`) 1.05×, 0.868. Agents walked on every tests question (74 of 74
  `find_references` calls). tokio explain and impact (2 trials): equal cost, 1.000.
- **structuredContent: evaluated and rejected.** MCP `outputSchema`/`structuredContent` was
  built and removed: Claude Code transmits *both* `content[text]` and `structuredContent`,
  so it saved nothing. Do not re-attempt unless using a client that honors `outputSchema`
  and drops the text block.

---

## AST Pattern Matching

⚠️ **PERFORMANCE WARNING**: AST queries are **SLOW** — they parse every `--lang` file that `--glob` selects, with no trigram narrowing. **Use `--symbols` instead in almost every case**; it reads the symbol cache.

**When to use** (RARE):
- Need to match code structure, not just text (e.g., "all async functions with try/catch blocks")
- `--symbols` search is insufficient
- Very specific structural pattern that cannot be expressed as text

**Supported languages**: All tree-sitter languages (Rust, Python, Go, Java, C, C++, C#, PHP, Ruby, Kotlin, Zig, TypeScript, JavaScript)

**Architecture**: Centralized grammar loader in `src/parsers/mod.rs` - adding a new language automatically enables AST queries.

**Example**:
```bash
rfx query "(function_item) @fn" --ast --lang rust --glob "src/**/*.rs"
```

**ALWAYS use `--glob` with AST queries.**

---

## Supported Languages

**15 languages** with full symbol extraction support (functions, classes, variables, etc.):

- **Systems**: Rust, C, C++, Zig
- **Backend**: Python, Go, Java, C#, PHP, Ruby, Kotlin
- **Frontend**: TypeScript, JavaScript, Vue, Svelte
- **Swift**: Symbols temporarily disabled (tree-sitter-swift 0.7.x grammar incompatibility). `--lang swift` / `lang: "swift"` selects Swift files for full-text search; a symbol search on Swift (`--symbols`, `--kind`, the `find_references` definition) returns nothing and says why in `warnings`. Imports are read from the text (`src/parsers/swift_imports.rs`) and resolve to SwiftPM targets.

**Symbol extraction**: Functions, classes, methods, variables (global + local), interfaces, traits, enums, attributes/annotations, and more.

**Per-language support, gaps included:** `docs/language-support.md`, generated from
`src/parity.rs`. A new language feature is a new column there, decided for every
language (`Yes`, `Gap(why)` or `NotApplicable(why)`); the compiler refuses a row that
leaves a cell out. Tests fail when a cell disagrees with the code, when a language list
in the docs matches no column, when code spells a language list instead of calling
`parity::names`, or when the gap count (`GAPS`) changes. Regenerate the page with
`cargo test --lib parity::tests::write_language_support_doc -- --ignored`.
Each walk cell is also held to an answer (`tests/walk_probes.rs`): one probe per column,
the same case in every language (`tests/walk_probes/<column>.rs`), run through
`find_references` with `at` and `tests`. A `Yes` cell needs a probe that passes; a
`Gap` probe (optional) must fail, so a closed gap is seen; `NotApplicable` has none. A
`Yes` cell can also list other spellings of its construct (`spellings`: NUnit and MSTest
hooks beside xUnit's constructor, RSpec `before` beside a minitest class body); each must
pass. A new walk column does not compile there until it has a test.
The import forms (`ImportForms`: internal imports, aliases, groups, split lines, stdlib,
package roots) are columns too, each held to `get_dependencies` by `tests/import_probes.rs`:
one probe per language (`tests/import_probes/<column>.rs`), the exact rows it must give,
no other row. The single `imports` cell said yes while 4 fixes found forms it missed.

**Special features**:
- **React/JSX**: Components, hooks, TypeScript support
- **Attributes/Annotations**: `--kind Attribute` finds annotation definitions (Rust proc macros, Java @interface, Kotlin annotation class, PHP #[Attribute], C# Attribute classes)


### Plain-Text Tier (every non-binary file)

Reflex indexes non-code files, because **agents do not partition searches by file
type**. A config key lives in the YAML, the Rust struct *and* the spec paragraph;
returning only the struct and a confident `0` for the rest is a wrong answer.

**Coverage rule (`[index] mode = "tracked"`, the default)**: ripgrep's defaults —
every non-binary file (no NUL byte anywhere) that is not excluded by `.gitignore` /
`.ignore` / `.rgignore` / `[index] exclude` and not under a dot-directory (`.github/`,
`.githooks/`, `.cargo/`; `[index] hidden = true` walks them). So `OWNERS`, `SECURITY_CONTACTS`,
`foo.po`, `a.css`, `data.jsonl`, `Makefile`, `Dockerfile` and every other extensionless
or unlisted name are `language: "text"`. Code is still classified by extension
(`.mjs` / `.cjs` are JavaScript, with symbols). Non-UTF-8 text (Latin-1 `.po`) is
decoded lossily, not dropped. `Language::from_path` plus `PathPolicy::classify` is the
one classifier the indexer, watcher, freshness check and query engine share.

**Two more tiers, indexed but excluded from every search unless asked for:**

| tier | judged by | `lang` | widen with |
| --- | --- | --- | --- |
| `lock` | name: `Cargo.lock`, `package-lock.json`, `*-lock.json`, `*.lock`, `yarn.lock`, `pnpm-lock.yaml`, `go.sum`, `flake.lock`, `uv.lock`, `bun.lock` | `"lock"` | `include_locks: true` / `--include-locks` |
| `generated` | name: `*.pb.go`, `*_generated.*`, `*.generated.*`, `*.min.js`, `*.min.css`, `*.map` | `"generated"` | `include_generated: true` / `--include-generated` |

A zero result whose candidates were only such files says so: `excluded_by_default: N`
plus a `hint`. "Which lockfile pins serde 1.0.190?" is a real query, and a confident
zero with no way in is the failure this tier exists to fix. A `@generated` content
marker is **not** read (the query engine derives language from the path).

**Trigram-indexed only.** No tree-sitter, no symbol extraction, no import extraction. So:

| Tool / flag | Text / lock / generated tiers |
| --- | --- |
| `search_code`, `list_locations` | text **included by default**; lock and generated on request |
| `--symbols`, `--kind`, `--ast`, `search_ast` | excluded (there is no grammar) |
| `find_references`, `get_dependencies`, `analyze` | excluded (a mention in a changelog is not a call site) |

- **Select the text tier**: `--lang text` (aliases `txt`, `plaintext`, `plain`).
- **Exclude it**: `exclude_text=true` on `/query` of `rfx serve` (`QueryFilter::exclude_text`). The
  CLI and MCP have no such input: name a `lang`, or `exclude` the files.
- **Turn it off**: `[index] text_tier = false` in `.reflex/config.toml`.
- **Allowlist mode**: `[index] mode = "allowlist"` indexes only code by
  extension plus the fixed list `md mdx txt yaml yml toml json proto html htm sh bash
  ini cfg sql graphql bru` and the names `Makefile`, `Dockerfile`, `Justfile`; lock and
  generated files are not indexed. For trees where the long tail of data files is not
  worth the index size.
- **Hidden files**: dot-directories and dotfiles are skipped, like ripgrep without
  `--hidden`. `[index] hidden = true` walks them (`.githooks/pre-commit`); `.git/` and
  `.reflex/` are never walked.
- **Not subject to `[index] languages`.** That option means "which parsers do I care
  about"; a user with `languages = ["rust"]` keeps their documentation searchable.
  `text_tier = false` is the way to turn the tier off.
- `rfx index` prints `Text: N files, Lock: N, Generated: N` and the count of binary
  files it skipped.

**Note**: files outside every tier (binaries, files over `max_file_size`, hidden paths
unless `hidden = true`) are not indexed, and a change to one never makes the index stale.

---

## Dependency/Import Extraction

**Experimental feature** for analyzing import statements to understand codebase structure.

### Key Design Principle: Static-Only Imports

**IMPORTANT**: Reflex **intentionally** extracts **only static imports** (string literals) and filters out dynamic imports.

**Why?**
- **Deterministic**: Same codebase → same dependency graph
- **Fast**: No runtime code evaluation required
- **Accurate**: Avoids false positives from computed imports

**What gets captured**:
```python
import os                    # ✅ Static import
from json import loads       # ✅ Static import
```

**What gets filtered**:
```python
importlib.import_module(var) # ❌ Dynamic import (variable)
import(f"./templates/{name}") # ❌ Template literal
```

### Resolution

An internal import reaches files in one of two ways:
- **One file** (`file_dependencies.resolved_file_id`): TS/JS, Rust, Python, PHP, Ruby,
  C/C++, Zig, Vue/Svelte.
- **A package key** (`resolved_package`, `resolved_member`): Go `go:<dir>`, Java/Kotlin
  `jvm:<package>` + class or top-level name, C# `cs:<namespace>`, Swift
  `swift:<target dir>` (targets from `Package.swift`). Each file records the packages it
  belongs to in `package_members` when it is extracted.

Every graph reader uses the `import_edges` view, which expands package keys to files,
and a row's names that are submodules to their files (Python `from pkg import a` →
`pkg/a.py`, Rust `use crate::m::{a, B};` → `m/a.rs`). Do not read `resolved_file_id`
directly. `analyze` and `get_dependencies` warn when a
language resolves under 50 % of 100+ internal imports. Numbers and design:
`.context/DEPENDENCY_RESOLUTION_RESEARCH.md`.

### Vendored code

Vendored files (`files.vendored`, rules in `src/vendor.rs`) are indexed and searchable,
but are not graph nodes: `import_edges` drops every edge that touches one, and graph
node queries use `CODE_FILES`, which leaves them out. A repo that commits `vendor/`
gets the graph of one that gitignores it. Rules, in order:
1. `[index.vendored] patterns` (gitignore rules; `!dir/` = project code)
2. toolchain markers: Go `vendor/modules.txt`, `vendor/composer/installed.json`,
   `.cargo-checksum.json`, `pyvenv.cfg`, `build.zig.zon` path dependencies
3. `node_modules`, `bower_components`, `site-packages`, `dist-packages`, installed gems
4. per-language names (`vendor_dir_names`); none for Go, PHP, Rust and Ruby

Markers are resolver configs, so adding or removing one re-flags every file.

### Classification

Imports are classified as:
1. **Internal**: Project code (relative paths, tsconfig aliases)
2. **External**: Third-party packages
3. **Stdlib**: Standard library

### Commands

```bash
rfx deps src/main.rs            # Show file dependencies
rfx deps src/config.rs --reverse # What depends on this file
rfx analyze --circular          # Find circular dependencies
rfx analyze --hotspots          # Find most-imported files
rfx analyze --unused            # Find orphaned files
```

A path for `rfx deps` / `get_dependencies` is relative to the root or absolute under it
(`DependencyIndex::find_named_file`); a path outside the root is an error. The end of a
path is enough when one file ends with it (`mcp.rs` → `src/mcp.rs`); the CLI prints a
note and MCP adds a warning naming the file.

### Use Cases

Designed for **codebase structure analysis**:
- Understanding module boundaries
- Identifying coupling hotspots
- Finding circular dependencies
- Architecture review

**Not suitable for**: Build systems, package management, runtime resolution

---

## Tech Stack
- **Language**: Rust (Edition 2024)
- **Core Algorithm**: Trigram-based inverted index (inspired by Zoekt/Google Code Search)
- **Crates**:
  - **Indexing**: Custom trigram extraction, `memmap2` (zero-copy I/O)
  - **Parsing**: `tree-sitter` + language grammars (background symbol pass, cache misses at query time, imports)
  - **Storage**: `rusqlite` (metadata, symbol cache), custom binary formats (trigrams + content), `zstd` (symbol blobs)
  - **Incremental**: `blake3` (content hashing), `ignore` (gitignore support)
  - **Performance**: `rayon` (parallel indexing), memory-mapped I/O
  - **CLI**: `clap` (argument parsing), `serde_json` (JSON output)

---

## Development Workflow

### Build
    cargo build --release

### Test
    cargo test
    scripts/windows-check.sh   # Windows clippy from Linux/macOS (lefthook pre-push; skips without mingw)
    scripts/agent-check.sh     # what the agent hook runs (reads hook JSON on stdin; `echo '{}' |`)
    scripts/wait-for.sh 30m -- grep -q '^done' run.log   # a wait with a deadline (exit 124 at it)

**Checks inside the agent's loop.** `.claude/settings.json` runs `scripts/agent-check.sh`
as a `Stop` and `SubagentStop` hook. When an agent ends its turn with uncommitted
changes (outside `.context/`, `.claude/`, `benches/efficacy/`) not yet checked, it runs
`cargo clippy --all-targets -- -D warnings`, `cargo test --lib`, and `cargo test --test X`
for each changed `tests/X.rs`; a failure is sent back to the agent (exit 2), which keeps
working. Each set of changes is checked once (fingerprint in the worktree's git
directory), so after a reported failure the agent may stop if it changes nothing more.
Exit 0 is not always a pass: the one line on stdout says `passed`, `passed before`, `not
run: <why>` or `NOT passed. Already reported …`.
About 5 s for clippy and 35 s to rebuild the lib tests after a lib edit; the full
suite (~4 min) stays in CI. `REFLEX_AGENT_CHECK=0` turns it off for a session.
lefthook's pre-push also runs the clippy step.

**Waits with a deadline.** `scripts/wait-guard.py`, a `PreToolUse` hook on `Bash` and
`Monitor`, refuses (exit 2, the fix in the message):
- a background poll loop (`while`/`until … do … sleep`, `run_in_background` or detached
  with `&`) with no deadline (`timeout` / `gtimeout` / `wait-for.sh … sh -c` around it,
  or `$SECONDS` in it). A foreground command has the Bash tool's timeout.
- a `pgrep -f` / `pkill -f` / `ps … | grep` pattern that matches the command's own text:
  Claude Code runs a command as `zsh -c '… eval <command>'`, so `pgrep -f X` always
  finds that shell and `pkill -f X` kills it. `[s]ession_bench` does not match itself;
  a later `| grep -v pgrep` drops the shell's line.

Wait with `scripts/wait-for.sh DEADLINE [--every N] -- CMD…` (or `--pid PID`, or
`--gone PATTERN`, which leaves out its own shell): exit 0 when the condition holds, 124
at the deadline. A background task needs no wait: Claude Code reports when it exits.
`REFLEX_WAIT_GUARD=0` turns the guard off. Tests: `tests/agent_hooks.rs`.

Wait for a pull request's CI with `scripts/wait-for.sh 60m --every 60 --
scripts/ci-done.py PR HEAD_SHA` (in the background). The line before `done` is the
answer: `GREEN`, `FAILED <job> (<why>)`, `CONFLICTING`, or `ERROR <why>` when no later run
can answer (wrong PR, closed PR, no access), given once the head is
`HEAD_SHA` and every `Test (os)` job of `ci.yml` is listed and done (a rerun job leaves
the list for a while; #122 merged with macOS queued); a conflicting PR gets no CI at
all. It reads the REST API, so it runs in a cloud session too. Merge on `GREEN` only. A macOS `CANCELLED` with no steps had no runner: `gh run
rerun RUN --failed`.

**Ignored tests.** An `#[ignore]` test in `tests/` needs a workflow that runs its program with
`--ignored` (`every_ignored_test_is_run_by_a_workflow`): `ci.yml` runs the speed tests,
`weekly-tests.yml` (Mondays) the slow ones and those that need the 2.0.3 release
(`scripts/fetch-old-release.sh`).

**Checkouts that share a target folder** (one `CARGO_TARGET_DIR` for every worktree)
share their builds. Cargo rebuilds only what is older than a watched file, so a
checkout whose files are older than another checkout's last build runs that build's
code and `build.rs` values, with no warning. `build_checkout::tests` (in `cargo test
--lib`, so the agent check runs it) fails when the code or `build.rs` came from another
checkout; the fix is `touch build.rs src/lib.rs`, or one target folder per checkout.

### Refresh Index
    rfx index

### Debug Queries
    RUST_LOG=debug rfx query "fn main"

---

## Symbol Detection Architecture

Symbol queries combine the trigram index with tree-sitter, and a persistent cache sits
between them.

1. **`rfx index`**: extracts trigrams (and imports, with tree-sitter) from the files
   that changed, publishes the stores (see Incremental updates), then spawns the
   background symbol pass.
2. **Background symbol pass** (`rfx index-symbols-internal`): parses every file that has
   a grammar and no cached symbols for its current hash (after a 1-file edit, that one
   file), runs one combined tree-sitter query per language per file
   (`parsers::LanguageQueries`), and stores zstd symbol blobs in `meta.db`
   (`src/symbol_cache.rs`). Files with no grammar (text tiers, Swift) are skipped.
3. **Query time** (`--symbols`, `--kind`, `find_references`):
   1. Trigram search narrows the tree to candidate files.
   2. Candidates are read from the symbol cache; a cache miss (pass still running, or a
      file changed) is parsed on demand with the same extractors.
   3. Results are filtered to symbol definitions.

Full-text queries never touch tree-sitter. New symbol kinds go into the language's
`SYMBOL_QUERIES`, never a separate per-kind `QueryCursor`.

---

## Design Notes
- **Trigram Algorithm**: Extracts 3-character substrings; builds inverted index for O(1) lookups
- **Symbol detection**: symbol cache first, tree-sitter on cache misses among trigram candidates (see above)
- **Paths as text**: only through `src/index_path.rs`. `clippy.toml` refuses `Path::to_string_lossy` / `Path::to_str` elsewhere (escape: `#[expect(clippy::disallowed_methods, reason = "...")]`), and a test refuses `replace('\\', "/")` and `MAIN_SEPARATOR` outside the module. A path spelled the OS's way (`src\util.rs`) misses every index lookup without an error
- **Text cuts in `bind/`**: only through `bind::cut::Cut::cut`, which moves an offset inside a wide char to the char's edge instead of panicking. `clippy::string_slice` is denied in `bind/` (`s[a..b]` panicked on `…` and failed the whole call: c034367 and three more). Word edges (is a match the whole name?) only through `bind::word`, by char: a byte test made `中target` name `target`. `tests/wide_chars.rs` writes the test corpus and two Rust guard crates with wide chars next to names, runs the index, the symbol pass and every read tool, and fails on a panic on any thread
- **Climbs in tree-sitter trees**: `Node::parent` (and each sibling call, which starts with it) walks down from the root, so a climb with it costs depth². `clippy.toml` refuses `Node::parent`, the four sibling calls and `Parser::parse`: parse with `bind::up::ParseIndexed::parse_indexed` (a tree registered by its address) and step with `bind::up::Climb` (`up`, `prev_sib`, `next_sib`, `prev_named_sib`), which reads a parent/sibling index of the tree built on its 65th step (one cursor walk); the caller lookup climbs a path from `bind::up::up` (one walk down). `tests/deep_input.rs` runs plain `refs`, `--at` and `--at --tests` on uses nested 20,000 deep in every language, with a time limit
- **Panics, stdout and exit**: a panic in one MCP request is that request's error, and `rfx mcp` goes on (`mcp::unless_it_panics`); shared state takes a poisoned lock's value. Only the CLI front ends write to stdout, which carries the MCP protocol: `print_stdout` (Cargo.toml) and `std::io::stdout` (`clippy.toml`) are refused elsewhere, and an `#[expect]` with a reason marks each allowed module or site. `clippy.toml` refuses `std::process::exit` (it skips every `Drop`): return an error; a command that printed its own error returns `cli::Reported`, and `main` exits 1
- **The working directory is the CLI's input**: `clippy.toml` refuses `std::env::current_dir` / `set_current_dir`; the CLI reads it through `cli::command_root()` and moves to the enclosing index root once, in `execute`. Library code takes the root as a parameter. A path argument a user types on a command that answers from the enclosing index is listed in `cli::PATH_ARGS` (read from where `rfx` ran, from the root, or not a path); a test holds the table to clap's arguments and `tests/cli_tools.rs` runs each "from here" row in a subdirectory (`--at` and `context --path` were read from the root) and refuses a path outside the index there. Inside or outside has one answer, `IndexPath::given`; in `src/mcp.rs` a test takes each new string argument of a tool for a path until `NOT_A_PATH` names it
- **Change detection by stat, then content**: files whose (size, mtime) match their row are not read; the rest are hashed (`blake3`). A change publishes a delta (see Incremental updates); a schema or extraction-code change forces one full rebuild
- **Memory-mapped I/O**: Zero-copy access to the stores the manifest names
- **Regex support**: Extracts guaranteed trigrams from patterns; falls back to full scan if needed
- **Deterministic**: the same query prints the same bytes. `tests/stable_output.rs` runs every read command and MCP tool in three processes, over a second build of the same tree, and in each repository state (`STATES`: no commit, new branch, moved or detached HEAD, worktree, subdirectory: the answers are those of the same files without git) (a new command needs a case there, or a reason in `NOT_RUN`); a JSON answer carries no run time unless asked (`--timing`). `clippy::iter_over_hash_type` (`[lints.clippy]` in Cargo.toml) refuses a `for` loop over a `HashMap` / `HashSet`: use a `BTreeMap` or sort, or say why the order reaches no answer in `#[expect(clippy::iter_over_hash_type, reason = "...")]`. Search results are sorted by file:line; graph lists follow walk order, which is by name on every file system (the test also builds the tree written in reverse order). Walk and list directories through `walk_order::walk_builder` / `walk_order::read_dir`: `clippy.toml` refuses `ignore::WalkBuilder::new` and `std::fs::read_dir`, whose order differs between machines (creation order on xfs, hash order on ext4)
- **Respects .gitignore**: Uses the `ignore` crate to skip gitignored files (untracked, non-ignored files are indexed)
- **Programmatic output**: File-grouped results with spans and previews:
  ```json
  {
    "path": "src/parsers/rust.rs",
    "matches": [
      {
        "kind": "Function",
        "symbol": "extract_symbols",
        "span": { "start_line": 67, "end_line": 89 },
        "preview": "pub fn extract_symbols(source: &str, ...) -> Vec<SearchResult> {"
      }
    ]
  }
  ```
- **`SymbolRef` — stable symbol reference type**: Symbol data serializes as a named struct, not a positional tuple. Fields are additive-safe (new optional fields can be appended without shifting existing positions or requiring a version bump):
  ```json
  { "name": "extract_symbols", "kind": "Function", "span": { "start_line": 67, "end_line": 89 } }
  ```
- **Language field forward-compatibility**: The `language` field serializes as a **lowercase** enum string (`"rust"`, `"python"`, `"typescript"`, …) — the enum carries `#[serde(rename_all = "lowercase")]`. Docs, config and template files serialize as `"text"` (see the plain-text tier below); an unrecognized file type serializes as `"unknown"`. Callers **must not** exhaustively match on this field without a fallback — treat `"unknown"` as the forward-compatible sentinel for any language Reflex does not yet recognise. New languages may be added in minor releases.

---

## Security / Threat Model

### `rfx serve` (HTTP API server)

- **Bind address**: Defaults to `127.0.0.1:7878` — loopback only. The server is intentionally not authenticated; it is designed for local, single-user use.
- **Risk if exposed**: Passing `--host 0.0.0.0` (or any non-loopback address) exposes the index and all search results to the network without any authentication or rate-limiting. Do not do this on shared or internet-facing machines.
- **No auth by design**: There are no API keys, tokens, or access controls on `rfx serve`. This is a deliberate local-tool trade-off, not a bug. If you need network-accessible search, add a reverse proxy with authentication in front of it.
- **CORS**: The server enables permissive CORS headers (`Any` origin) for localhost browser tooling — another reason not to expose it externally.

### Summary

| Concern | Default behaviour | Risk if changed |
|---------|-------------------|-----------------|
| Bind address | `127.0.0.1` (loopback) | Network exposure with no auth |
| Authentication | None | Unauthenticated read access to codebase index |
| Port | `7878` | Firewall / port conflict only |

---

## Repository Conventions
- Source: `src/`
- Core library: `src/lib.rs`
- CLI entrypoint: `src/main.rs`
- Tests: `tests/`
- Local cache/config: `.reflex/` (added to `.gitignore`)
- Context/planning: `.context/` (tracked in git)
- Project config: `REFLEX.md` (optional, workspace root)

---

## Configuration Files

Reflex uses two types of configuration files:

### 1. Project Configuration (`.reflex/config.toml`)
Located in the workspace's `.reflex/` directory.

**Purpose**: Project-specific settings for indexing and search behavior.

**Sections**:
- `[index]`: Languages, the plain-text tier, coverage mode, hidden files, file size limits, symlink handling, include/exclude patterns
- `[performance]`: Thread counts for querying, indexing and the background symbol pass
- `[pulse]`: Pulse docs-site settings (`src/pulse/config.rs`)

**Read strictly** (`src/project_config.rs`): an unknown section or key, a wrong type, an
unknown language or `mode`, or an invalid pattern stops `rfx index` with the key, the
value and a did-you-mean; a search over an older index answers `stale` with the reason
in `warnings`. `[search]`, `[semantic]` and `[performance] compression_level`, which
templates before 2.0 wrote, are accepted and do nothing.

**Example**:
```toml
[index]
languages = []  # Empty = all supported languages (does not affect the text tier)
text_tier = true  # Also index docs, config and every other non-binary file
mode = "tracked"  # every non-binary, non-gitignored file; "allowlist" = code + fixed docs/config list
hidden = false    # true also walks dot-directories (.githooks/), never .git/ or .reflex/
max_file_size = 10485760  # 10 MB
follow_symlinks = false
# gitignore rules: a pattern with `/` is anchored at the root, a bare name matches anywhere.
# include.patterns = ["src/**/*.rs", "docs/**"]   # whitelist (directories are still walked)
# exclude.patterns = ["vendor/**", "*.generated.rs"]
# vendored.patterns = ["libs/acme/", "!third_party/ours/"]  # searchable, not in the import graph

[performance]
parallel_threads = 0  # 0 = auto (80% of cores, max 32)
symbol_threads = 0  # background symbol pass (rfx index-symbols-internal); 0 = auto (50% of cores, max 32)
```

**Git tracking**: `.reflex/.gitignore` (`*`) ignores it with the index; to share it,
`git add -f .reflex/config.toml` once (git keeps tracking it after that).

### 2. User Configuration (`~/.reflex/config.toml`)
Located in your home directory's `~/.reflex/` folder.

**Purpose**: User-specific settings for AI providers and credentials.

**Sections**:
- `[semantic]`: Preferred AI provider for `rfx ask`
- `[credentials]`: API keys and model preferences

**Example**:
```toml
[semantic]
provider = "openai"  # Options: openai, anthropic, openrouter, openai-compatible

[credentials]
openai_api_key = "sk-..."
openai_model = "gpt-4o-mini"
anthropic_api_key = "sk-ant-..."

# OpenAI-compatible endpoints (LMStudio, Ollama, llama.cpp, vLLM, litellm, …)
openai_compatible_base_url = "http://localhost:1234/v1"
openai_compatible_model = "qwen2.5-coder-32b-instruct"
# openai_compatible_api_key = "sk-..."   # optional; omit for keyless local servers
```

**Env vars** (CI / headless usage):
- `REFLEX_PROVIDER`, `REFLEX_MODEL`, `REFLEX_AI_API_KEY` (works with any provider)
- Provider-specific: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY`, `OPENAI_COMPATIBLE_API_KEY`, `OPENAI_COMPATIBLE_BASE_URL`

**Git tracking**: Should NOT be committed (contains API keys).

**Configuration wizard**: Run `rfx llm config` to set up interactively.

### 3. Project Context (REFLEX.md)
**Optional**: Create a `REFLEX.md` file at workspace root to customize `rfx ask` behavior with project-specific context.

**Use cases**:
- Document unconventional directory structures
- Provide project-specific search patterns
- Add domain-specific terminology
- Explain monorepo organization

**Location**: Place at same level as `.reflex/` directory.

**Git tracking**: Recommended to commit for team-wide consistency.

---

## Context Management & AI Workflow

### `.context/` Directory Structure

The `.context/` directory contains planning documents, research notes, and decision logs to maintain context across development sessions. **All AI assistants working on Reflex must actively use and update these files.**

#### Required Files

**`.context/TODO.md`** - Primary task tracking and implementation roadmap
- **MUST be consulted** at the start of every development session
- **MUST be updated** when:
  - Starting work on a task (mark as `in_progress`)
  - Completing a task (mark as `completed`)
  - Discovering new tasks or requirements
  - Making architectural decisions that affect the roadmap
  - Changing priorities or timelines
- Contains only live work: in-progress projects, open bugs, current policy (decisions
  still in force), open follow-ups and the backlog. Finished work moves to CHANGELOG.md
  or is deleted (git keeps history).

#### Research Files

Create `{TOPIC}_RESEARCH.md` files to cache findings from a focused investigation.
See `.context/README.md` for the files that exist today (formats, trigram design,
performance rounds, symbol detection). Rules:
- Date every measurement and name the Reflex version it was taken on.
- Include what was tried and why it did not work (avoid repeated dead ends).
- When the code changes what a file describes, update it or add a dated banner.

### AI Assistant Workflow

**Organic architecture** is the standing goal (since 2026-12-08): each repeated
correction becomes a check the code is held to. When you choose the next item, and
when you resume after a compaction, read the 🌱 section of `.context/TODO.md` and take
the next item from it; follow-up bugs come after. Evidence and the mining method:
`.context/ORGANIC_ARCHITECTURE_RESEARCH.md`.

When working on Reflex, AI assistants should:

1. **Start Every Session:**
   - Read `CLAUDE.md` for project overview
   - Read `.context/TODO.md` to understand current state
   - Identify which tasks are blocked, in progress, or ready to start

2. **During Development:**
   - Update `.context/TODO.md` task statuses in real-time
   - Create/update RESEARCH.md files when conducting investigations
   - Document decisions and rationale inline
   - Add new tasks as they're discovered

3. **Before Ending Session:**
   - Ensure all task statuses are accurate; move finished work out of TODO.md (CHANGELOG.md or delete)
   - Document any blocking issues or open questions
   - Update implementation notes if approach changed
   - Commit research findings to appropriate RESEARCH.md files

4. **When Conducting Research:**
   - Create focused RESEARCH.md files rather than losing findings
   - Include code examples, links, and specific version numbers
   - Note what was tried and why it didn't work (avoid repeated dead ends)
   - Cross-reference related TODO.md tasks

5. **Decision Documentation:**
   - Decisions still in force go in `.context/TODO.md` under "Current policy"
   - Technical deep-dives go in specific RESEARCH.md files
   - Quick notes and TODOs stay in source code comments

### Example: Starting a New Language Parser

```bash
# 1. Check TODO.md for the task
# 2. Create research file
touch .context/RUST_PARSER_RESEARCH.md

# 3. Document investigation
# - Examine tree-sitter-rust grammar
# - List all node types for symbols
# - Create example AST traversal code
# - Note edge cases (macros, proc macros, etc.)

# 4. Update TODO.md
# - Mark parser task as in_progress
# - Add any new subtasks discovered
# - Document key decisions

# 5. Implement based on research
# 6. Remove the finished task from TODO.md; record user-visible changes in CHANGELOG.md
# 7. Reference RESEARCH.md in code comments
```

### Context Preservation Goals

The `.context/` directory enables:
- **Session continuity:** Pick up where previous work left off
- **Decision tracking:** Understand why choices were made
- **Avoiding rework:** Don't re-research solved problems
- **Onboarding:** New contributors understand the project state
- **AI handoff:** Different AI assistants can collaborate effectively

---

## Project Philosophy
Reflex favors local autonomy, speed, and clarity.

- Fast enough to call multiple times per agent step.
- Deterministic for repeatable reasoning.
- Simple to rebuild: delete `.reflex/` and re-index at any time.

> "Understand your code the way your compiler does — instantly."

---

## Pull requests and releases

The maintainer gives an agent that works at their request this standing permission, for its own pull requests:

- Commit, push, and open the pull request without asking, when the work is ready and you know of no unresolved blocker.
- Merge it without asking, when each check passes, it has no conflict, and each review comment has an answer. Then go on with the next part of the task.
- Release without asking, on the same terms, also when the merge itself publishes.

Ask the maintainer first about new spending, a deletion of data, the disclosure of a security problem, or the direction of the product. A pull request of another person is theirs to decide. What they say in a task wins over this section.

---

## Release Management

See [RELEASE.md](./RELEASE.md) for full release process, semantic versioning, and changelog format.

**Dry run.** A pull request that changes a release file (`RELEASE_FILES` in
`.github/workflows/release.yml`: the release workflows, `dist-workspace.toml`,
`release.toml`, `cliff.toml`, `Cargo.toml`, `Cargo.lock`, `build.rs`,
`scripts/release_assets.py`) runs the whole release but the `Create GitHub Release` step,
plus `cargo release patch` in its dry-run mode. `scripts/release_assets.py check` fails
on a missing or extra binary, a missing installer, an npm tarball with links or another
version, and an x86_64 Linux binary that does not print the version. Most release fixes
were found only at a tag push. `publish-packages.yml` is not dry-run (its events never come
from a pull request): `tests/publish_triggers.rs` plays each release story's events
through its `on:` filters, `if:`s and output-setting bash steps, and counts the publish
steps that run (once per release, never for a pull request or a prerelease, crates.io
never on `workflow_run`).
`CHANGELOG.md` is written by hand: a release only puts `## [x.y.z] - date` under
`## [Unreleased]` (`release.toml`).

---
