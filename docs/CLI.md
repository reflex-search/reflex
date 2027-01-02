# CLI, install and configuration

## CLI usage

Reflex also works as a standalone CLI for humans and shell scripts.

```bash
# Full-text search (finds every occurrence)
rfx query "extract_symbols"

# Every matching line, grouped by file (the MCP list_locations): src/a.rs:4,128,193
rfx locations "extract_symbols"            # --preview adds the line text

# Definition + every use in code, not in comments or strings (the MCP find_references)
rfx refs "extract_symbols"                 # --count, --json

# Only the uses of the `run` defined at that line (other items called `run` are left out)
rfx refs "run" --at src/a.rs:3

# The tests that run it: its callers walked up to the tests, with each call's condition
rfx refs "run" --at src/a.rs:3 --tests

# Both at once: the uses outside tests, each with its caller, then the tests.
# Takes the function's line or any line inside it; --json gives both full answers.
rfx impact src/a.rs:3

# Only the uses inside test functions
rfx refs "builder" --tests

# Symbol definitions only (faster, uses tree-sitter)
rfx query "extract_symbols" --symbols

# Filter by language and symbol kind
rfx query "parse" --lang rust --kind function --symbols

# Regex search
rfx query "fn.*test" --regex

# Case-insensitive (like rg -i); still uses the trigram index
rfx query "realmid" -i
rfx query "(?i)realm_?id" --regex

# Patterns that start with `-`
rfx query --pattern '-> Result<'

# Count only, with per-phase timings on stderr
rfx query "unwrap" --count --timing

# Include lock files / generated files, or search the plain-text tier only
rfx query "1.0.190" --include-locks
rfx query "timeout" --lang text

# JSON output for programmatic use
rfx query "unwrap" --json --limit 10

# Pipe file paths to other tools
vim $(rfx query "TODO" --paths)
```

**Interactive TUI mode** — run `rfx query` with no pattern to launch live search with keyboard navigation.

### Dependency analysis

```bash
rfx deps src/main.rs              # Show direct imports
rfx deps src/config.rs --reverse  # What imports this file
rfx deps src/api.rs --depth 3     # Transitive dependencies
rfx analyze --circular            # Find circular dependency chains
rfx analyze --hotspots            # Most-imported files
rfx analyze --unused              # Files with no incoming dependencies
```

### Natural language search

```bash
rfx ask "Find all TODOs in Rust files"         # Translate to rfx query and run
rfx ask "How does authentication work?" --agentic  # Multi-step codebase reasoning
rfx ask                                        # Interactive chat mode
```

Requires an AI provider configured via `rfx llm config` (OpenAI, Anthropic, OpenRouter, or any OpenAI-compatible endpoint).

### Other commands

```bash
rfx index                 # Build / update the search index (then spawns the symbol pass)
rfx index --force         # Full rebuild from scratch
rfx index status          # Background symbol indexing status
RUST_LOG=info rfx index   # Per-phase timings (read/extract, database, trigram write)
rfx watch                 # Auto-reindex on file changes
rfx stats                 # Index statistics
rfx list-files            # Every indexed file
rfx clear                 # Delete the local cache
rfx context               # Codebase context for AI prompts
rfx snapshot              # Structural snapshots for change tracking
rfx pulse generate        # Documentation site (static HTML) from the index
rfx pulse serve           # Preview it locally
rfx pulse map             # Architecture diagram (Mermaid / D2)
rfx serve --port 7878     # Local HTTP API server
```

Run `rfx <command> --help` for full options.

### Documentation sites (Pulse)

`rfx pulse generate` builds a two-tab docs site from the index: **Docs** (overview,
guides, CLI and API reference for Rust, Python and Go, a changelog page per release) and
**Internals** (architecture, dependency map, module pages). The output is plain HTML for
any static host. It needs Node 22.12+ to build; the site runtime downloads once. An
optional LLM adds prose, and a deterministic gate drops any sentence the index does not
support. A GitHub Action is included. See [PULSE.md](features/PULSE.md).

## Installation

### NPM (recommended)

```bash
npm install -g reflex-search
```

The npm `rfx` is a Node wrapper around the binary. It adds about 240 ms to each call
(measured 2026-11-10). That is paid once per `rfx mcp` start, but on every call when an
agent runs `rfx` through a shell (the `reflex` skill). npm 12 blocks the install
script; `rfx` then downloads the binary at its first run.

### Shell installer (native binary)

```bash
curl --proto '=https' --tlsv1.2 -LsSf https://github.com/reflex-search/reflex/releases/latest/download/reflex-search-installer.sh | sh
```

It installs `rfx` into `~/.cargo/bin`; put that on `PATH` (`source $HOME/.cargo/env`).
Windows: `reflex-search-installer.ps1` from the same release.

### Cargo

```bash
cargo install reflex-search
```

On Alpine and other musl systems, npm and the shell installer pick the static musl
binary (2.4.0 and later).

**Setup note:** run `rfx` commands from your project root directory. The index keeps itself out of git: `.reflex/.gitignore` ignores everything in `.reflex/`. To share the project settings, `git add -f .reflex/config.toml`.

## Agent setup

`rfx setup` connects Reflex to the coding agents on this machine, once for every project:

| Agent | What `rfx setup` does |
| --- | --- |
| `claude` | `claude plugin marketplace add reflex-search/reflex`, `claude plugin install reflex@reflex` |
| `codex` | `codex mcp add reflex -- rfx mcp` |
| `gemini` | `gemini mcp add -s user reflex rfx mcp` |
| `opencode` | `opencode mcp add reflex -- rfx mcp` |
| `cursor` | adds `reflex` to `~/.cursor/mcp.json`, running `rfx mcp --editor-workspace` |

With no agent named, it sets up each one it finds. It replaces a `reflex` entry that is
already there, so it is safe to run again. `--dry-run` prints the steps and changes
nothing. To remove it, use the agent's own command (`claude plugin uninstall
reflex@reflex`, `codex mcp remove reflex`, ...).

Gemini CLI turns user MCP servers off in a folder it does not trust.

Cursor starts a user-level server outside the project. `--editor-workspace` makes
`rfx mcp` search the folder Cursor names in `WORKSPACE_FOLDER_PATHS` (the first, when
there are several). With no name and a server started in the home directory or `/`, it
stops instead of indexing all of it.

## MCP server by hand

With Claude Code:

```bash
# every project
claude mcp add-json --scope user reflex '{"type":"stdio","command":"rfx","args":["mcp"],"alwaysLoad":true}'
# this project only (writes .mcp.json)
claude mcp add-json --scope project reflex '{"type":"stdio","command":"rfx","args":["mcp"],"alwaysLoad":true}'
```

`"alwaysLoad": true` makes Claude Code load Reflex's tool schemas at session start, so the
agent can call Reflex at once instead of first spending a turn on ToolSearch. The plain
`claude mcp add --scope user reflex -- rfx mcp` also works, without it.

For other MCP clients, register a stdio server with command `rfx` and args `["mcp"]`.

Your AI assistant can now call `search_code`, `find_references`, `get_dependencies`, and more.

Tools, listing options and matching rules: [MCP tool cheatsheet](mcp-tool-cheatsheet.md). Setup help: [Claude Code quickstart](ai-agent-integration.md).

## Supported languages

Full symbol extraction (functions, classes, methods, types, etc.) for 15 languages:

**Systems:** Rust, C, C++, Zig  
**Backend:** Python, Go, Java, C#, PHP, Ruby, Kotlin  
**Frontend:** TypeScript, JavaScript, Vue, Svelte

`rfx refs --at` and the tests walk (`--at FILE:LINE --tests`) work in Rust, Go, TypeScript, JavaScript, Python, Java, Kotlin, C#, PHP, Ruby, C, C++ and Zig. Each use names its caller (`[in f]`) in every language with a grammar except Swift, Vue and Svelte.

> **Swift** symbols are temporarily disabled (tree-sitter-swift 0.7.x grammar incompatibility). `--lang swift` selects Swift files for full-text search; a `--symbols` or `--kind` search on Swift finds nothing and prints a warning that says why. Swift imports are read from the text and resolve to the targets of `Package.swift`.

### Coverage

Coverage matches ripgrep's defaults: every non-binary file that is not gitignored and not under a dot-directory (.github/, .githooks/, .cargo/ …). Hidden paths are not indexed unless `[index] hidden = true`. Lock and generated files are indexed but left out of results unless you pass include_locks / include_generated. Select the non-code tier with `--lang text`; select lock or generated files alone with `--lang lock` / `--lang generated`. `[index] mode = "allowlist"` indexes only code plus a fixed docs/config extension list; `[index] hidden = true` indexes dot-directories (never `.git/` or `.reflex/`). A zero result names its cause in `excluded_reason` (`hidden`, `not_indexed`, `no_path_matches`, `lock_or_generated`, `whole_identifier`) and a `hint`. Files without a symbol parser (the text tiers, Swift) are fully text-searchable but yield no `--symbols` results.

---

## Configuration

```toml
# .reflex/config.toml (project-level)
[index]
languages = []          # Empty = all supported languages
mode = "tracked"        # ripgrep's defaults; "allowlist" = code + a fixed docs/config extension list
hidden = false          # true walks dot-directories (never .git/ or .reflex/)
text_tier = true        # index docs, config and data files as `text`
max_file_size = 10485760  # 10 MB
# Optional, gitignore rules (a `/` anchors at the root; bare names match anywhere):
# include.patterns = ["src/**/*.rs"]
# exclude.patterns = ["vendor/**"]

[performance]
parallel_threads = 0    # indexing and query pools; 0 = auto (80% of cores, max 32)
symbol_threads = 0      # background symbol pass; 0 = auto (50% of cores, max 32)
```

Environment variables are listed in [environment.md](environment.md).

For AI provider configuration (`rfx ask`, `rfx pulse`), run `rfx llm config`.

## Security

`rfx serve` binds to `127.0.0.1:7878` by default — loopback only, no authentication. Do not expose it to the network. See [CLAUDE.md](../CLAUDE.md#security--threat-model) for the full threat model.
