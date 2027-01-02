//! CLI argument parsing and command router

// The parser clap derives for `Command` needs over 1 MiB in a debug build; `main` runs it
// on a thread sized for that (tests/cli_stack.rs). Clippy 1.101 does not know this lint:
// `unknown_lints` goes when rust-toolchain.toml says 1.102.
#![allow(unknown_lints, clippy::large_unopt_stack_frames)]

use crate::cache::CacheManager;
use anyhow::Result;
use clap::{CommandFactory, Parser, Subcommand};
use std::path::PathBuf;

/// An error the command has already printed (`rfx query --json` prints its error as
/// a JSON object): `main` exits with 1 and prints nothing more. Return it instead of
/// calling `process::exit`, which skips every `Drop`.
#[derive(Debug)]
pub struct Reported;

impl std::fmt::Display for Reported {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the error was already printed")
    }
}

impl std::error::Error for Reported {}

mod ask;
mod deps;
mod index;
mod llm;
mod misc;
mod pulse;
mod query;
mod serve;
mod setup;
pub use serve::QUERY_PARAMS as SERVE_QUERY_PARAMS;
#[cfg(test)]
pub(crate) use serve::{check_query as check_serve_query, routes as serve_routes};
mod snapshot;
mod tools;
mod watch;

pub use self::query::truncate_preview;

/// Reflex: Local-first, structure-aware code search for AI agents
#[derive(Parser, Debug)]
#[command(
    name = "rfx",
    version,
    about = "A fast, deterministic code search engine built for AI",
    long_about = "Reflex is a local-first, structure-aware code search engine that returns \
                  structured results (symbols, spans, scopes) with sub-100ms latency. \
                  Designed for AI coding agents and automation."
)]
pub struct Cli {
    /// Enable verbose logging (can be repeated for more verbosity)
    #[arg(short, long, action = clap::ArgAction::Count)]
    pub verbose: u8,

    /// Answer from the index as it is: do not update a stale index or build a
    /// missing one first (every command that reads the index does by default)
    #[arg(long, global = true)]
    pub no_update: bool,

    #[command(subcommand)]
    pub command: Option<Command>,
}

#[derive(Subcommand, Debug)]
pub enum IndexSubcommand {
    /// Show background symbol indexing status
    Status,

    /// Compact the cache by removing deleted files
    ///
    /// Removes files from the cache that no longer exist on disk and reclaims
    /// disk space using SQLite VACUUM. This operation is also performed automatically
    /// in the background every 24 hours during normal usage.
    ///
    /// Examples:
    ///   rfx index compact                # Show compaction results
    ///   rfx index compact --json         # JSON output
    Compact {
        /// Output format as JSON
        #[arg(long)]
        json: bool,

        /// Pretty-print JSON output (only with --json)
        #[arg(long)]
        pretty: bool,
    },
}

#[derive(Subcommand, Debug)]
pub enum Command {
    /// Build or update the local code index
    Index {
        /// Directory to index (defaults to current directory)
        #[arg(value_name = "PATH", default_value = ".")]
        path: PathBuf,

        /// Force a full rebuild even when no file changed
        #[arg(short, long)]
        force: bool,

        /// Languages to include (empty = all)
        #[arg(short, long, value_delimiter = ',')]
        languages: Vec<String>,

        /// Suppress all output (no progress bar, no summary)
        #[arg(short, long)]
        quiet: bool,

        /// Subcommand (status, compact)
        #[command(subcommand)]
        command: Option<IndexSubcommand>,
    },

    /// Query the code index
    ///
    /// If no pattern is provided, launches interactive mode (TUI).
    ///
    /// Search modes:
    ///   - Default: Word-boundary matching (precise, finds complete identifiers)
    ///     Example: rfx query "Error" → finds "Error" but not "NetworkError"
    ///     Example: rfx query "test" → finds "test" but not "test_helper"
    ///
    ///   - Symbol search: Word-boundary for text, exact match for symbols
    ///     Example: rfx query "parse" --symbols → finds only "parse" function/class
    ///     Example: rfx query "parse" --kind function → finds only "parse" functions
    ///
    ///   - Substring search: Expansive matching (opt-in with --contains)
    ///     Example: rfx query "mb" --contains → finds "mb", "kmb_dai_ops", "symbol", etc.
    ///
    ///   - Regex search: Pattern-controlled matching (opt-in with --regex)
    ///     Example: rfx query "^mb_.*" --regex → finds "mb_init", "mb_start", etc.
    ///
    /// Patterns starting with `-` (clap reads them as flags): put them after `--`
    /// or use --pattern:
    ///   rfx query -- '-> Result<'
    ///   rfx query --pattern '-> Result<'
    ///
    /// Interactive mode:
    ///   - Launch with: rfx query
    ///   - Search, filter, and navigate code results in a live TUI
    ///   - Press '?' for help, 'q' to quit
    Query {
        /// Search pattern (omit to launch interactive mode)
        pattern: Option<String>,

        /// Only these files or directories, like grep's path arguments (`src/`, `lib/a.rs`)
        #[arg(value_name = "PATH")]
        scope: Vec<String>,

        /// Search pattern, as a named flag: for patterns that start with `-`
        /// (`--pattern '-> Result<'`), so agents never have to reach for `--`.
        /// Every positional argument is then a PATH.
        #[arg(long = "pattern", value_name = "PATTERN", allow_hyphen_values = true)]
        pattern_flag: Option<String>,

        /// Search symbol definitions only (functions, classes, etc.)
        #[arg(short, long)]
        symbols: bool,

        /// Filter by language
        /// Supported: rust, python, javascript, typescript, vue, svelte, go, java, php, c, c++, c#, ruby, kotlin, swift, zig
        #[arg(short, long)]
        lang: Option<String>,

        /// Filter by symbol kind (implies --symbols)
        /// Supported: function, class, struct, enum, interface, trait, constant, variable, method, module, namespace, type, macro, property, event, import, export, attribute
        #[arg(short, long)]
        kind: Option<String>,

        /// Use AST pattern matching (SLOW: 500ms-2s+, scans all files)
        ///
        /// WARNING: AST queries bypass trigram optimization and scan the entire codebase.
        /// In 95% of cases, use --symbols instead which is 10-100x faster.
        ///
        /// When --ast is set, the pattern parameter is interpreted as a Tree-sitter
        /// S-expression query instead of text search.
        ///
        /// RECOMMENDED: Always use --glob to limit scope for better performance.
        ///
        /// Examples:
        ///   Fast (2-50ms):    rfx query "fetch" --symbols --kind function --lang python
        ///   Slow (500ms-2s):  rfx query "(function_definition) @fn" --ast --lang python
        ///   Faster with glob: rfx query "(class_declaration) @class" --ast --lang typescript --glob "src/**/*.ts"
        #[arg(long, conflicts_with_all = ["symbols", "regex", "contains", "ignore_case", "exact"])]
        ast: bool,

        /// Use regex pattern matching
        ///
        /// Enables standard regex syntax in the search pattern:
        ///   |  for alternation (OR) - NO backslash needed
        ///   .  matches any character
        ///   .*  matches zero or more characters
        ///   ^  anchors to start of line
        ///   $  anchors to end of line
        ///
        /// Examples:
        ///   --regex "belongsTo|hasMany"       Match belongsTo OR hasMany
        ///   --regex "^import.*from"           Lines starting with import...from
        ///   --regex "fn.*test"                Functions containing 'test'
        ///
        /// Note: Cannot be combined with --contains (mutually exclusive)
        #[arg(short = 'r', long)]
        regex: bool,

        /// Output format as JSON
        #[arg(long)]
        json: bool,

        /// Pretty-print JSON output (only with --json)
        /// By default, JSON is minified to reduce token usage
        #[arg(long)]
        pretty: bool,

        /// Print per-phase timings (open, candidates, verify, status, group) to stderr;
        /// with --json they are included as a `timings` object
        #[arg(long)]
        timing: bool,

        /// AI-optimized mode: returns JSON with ai_instruction field
        /// Implies --json (minified by default, use --pretty for formatted output)
        /// Provides context-aware guidance to AI agents on response format and next actions
        #[arg(long)]
        ai: bool,

        /// Maximum number of results (default 200)
        #[arg(short = 'n', long)]
        limit: Option<usize>,

        /// Pagination offset (skip first N results after sorting)
        /// Use with --limit for pagination: --offset 0 --limit 10, then --offset 10 --limit 10
        #[arg(short = 'o', long)]
        offset: Option<usize>,

        /// Show full symbol definition (entire function/class body)
        /// Only applicable to symbol searches
        #[arg(long)]
        expand: bool,

        /// Filter by file path (supports substring matching)
        /// Example: --file math.rs or --file helpers/
        #[arg(short = 'f', long)]
        file: Option<String>,

        /// Exact symbol name match (no substring matching)
        /// Only applicable to symbol searches
        #[arg(long)]
        exact: bool,

        /// Use substring matching for both text and symbols (expansive search)
        ///
        /// Default behavior uses word-boundary matching for precision:
        ///   "Error" matches "Error" but not "NetworkError"
        ///
        /// With --contains, enables substring matching (expansive):
        ///   "Error" matches "Error", "NetworkError", "error_handler", etc.
        ///
        /// Use cases:
        ///   - Finding partial matches: --contains "partial"
        ///   - When you're unsure of exact names
        ///   - Exploratory searches
        ///
        /// Note: Cannot be combined with --regex or --exact (mutually exclusive)
        #[arg(long)]
        contains: bool,

        /// Match letters regardless of case (like `rg -i`)
        ///
        /// Works with the default whole-identifier search, with --contains and
        /// with --regex. The literals are still looked up in the trigram index
        /// under every case variant, so the query costs about the same as a
        /// case-sensitive one.
        #[arg(short = 'i', long)]
        ignore_case: bool,

        /// Also search lock files (Cargo.lock, package-lock.json, *.lock, go.sum)
        ///
        /// Lock files are indexed but left out of every search unless asked for.
        /// `--lang lock` selects them alone.
        #[arg(long)]
        include_locks: bool,

        /// Also search generated files (*.pb.go, *.min.js, *.map, *_generated.*)
        ///
        /// Judged by name; indexed but left out of every search unless asked for.
        /// `--lang generated` selects them alone.
        #[arg(long)]
        include_generated: bool,

        /// Only show count and timing, not the actual results
        #[arg(short, long)]
        count: bool,

        /// Query timeout in seconds (0 = no timeout, default: 30)
        #[arg(short = 't', long, default_value = "30")]
        timeout: u64,

        /// Use plain text output (disable colors and syntax highlighting)
        #[arg(long)]
        plain: bool,

        /// Include files matching glob pattern (can be repeated)
        ///
        /// Patterns follow gitignore rules (like ripgrep -g):
        ///   a pattern containing / is anchored at the index root
        ///   a bare name (*.rs, Makefile) matches at any depth
        ///   ** = recursive match (all subdirectories)
        ///   *  = single level match (never crosses /)
        ///
        /// Examples:
        ///   --glob src/**/*.rs          All .rs files under src/ at the root only
        ///   --glob **/src/**/*.rs       All .rs files under any src/ directory
        ///   --glob app/Models/*.php     PHP files directly in Models/ (not subdirs)
        ///   --glob tests/**/*_test.go   All test files under tests/
        ///
        /// Tip: Use --file for simple substring matching instead:
        ///   --file User.php             Simpler than --glob **/User.php
        #[arg(short = 'g', long)]
        glob: Vec<String>,

        /// Exclude files matching glob pattern (can be repeated)
        ///
        /// Same syntax as --glob (** for recursive, * for single level)
        ///
        /// Examples:
        ///   --exclude target/**         Exclude all files under target/
        ///   --exclude **/*.gen.rs       Exclude generated Rust files
        ///   --exclude node_modules/**   Exclude npm dependencies
        #[arg(short = 'x', long)]
        exclude: Vec<String>,

        /// Return only unique file paths (no line numbers or content)
        /// Compatible with --json to output ["path1", "path2", ...]
        #[arg(short = 'p', long)]
        paths: bool,

        /// Disable smart preview truncation (show full lines)
        /// By default, previews are truncated to ~100 chars to reduce token usage
        #[arg(long)]
        no_truncate: bool,

        /// Number of context lines before and after each match (max: 10), in the --json
        /// answer. Example: --json -C 3
        #[arg(short = 'C', long, value_name = "N")]
        context: Option<usize>,

        /// Return all results (no limit)
        #[arg(short = 'a', long)]
        all: bool,

        /// Force execution of potentially expensive queries
        /// Bypasses broad query detection that prevents queries with:
        /// • Short patterns (< 3 characters)
        /// • High candidate counts (> 5,000 files for symbol/AST queries)
        /// • AST queries without --glob restrictions
        #[arg(long)]
        force: bool,

        /// Include dependency information (imports) in results
        /// Currently only available for Rust files
        #[arg(long)]
        dependencies: bool,
    },

    /// Find a name's definition and every use in code (the MCP `find_references`)
    ///
    /// Lines where the name is only in a comment or a string are left out by a
    /// whole-file scan, so no re-check is needed. Code files only (no docs, no text).
    /// Prints `definition path:line kind name`, then `path:line:text` per use;
    /// `--json` prints the MCP answer.
    ///
    /// Examples:
    ///   rfx refs update_if_stale
    ///   rfx refs Config --lang rust --count
    ///   rfx refs parse --glob 'src/**' --json
    Refs {
        #[command(flatten)]
        filters: tools::ToolFilters,

        /// Symbol kind of the definition (function, struct, class, …)
        #[arg(short, long)]
        kind: Option<String>,

        /// Keep the lines where the name is only in a comment or a string
        #[arg(long)]
        include_strings: bool,

        /// Print only the number of uses in code
        #[arg(short, long)]
        count: bool,

        /// Maximum number of uses (default 200)
        #[arg(short = 'n', long)]
        limit: Option<usize>,

        /// Skip the first N uses
        #[arg(short, long)]
        offset: Option<usize>,

        /// Only the uses of the function defined at PATH:LINE, each with the function it is
        /// in. Lines that name other items with the same name are left out; lines it cannot
        /// place are listed apart. Languages: docs/language-support.md.
        #[arg(long, value_name = "PATH:LINE")]
        at: Option<String>,

        /// Only the uses inside test functions. With --at: walk the callers of that
        /// function up to the tests that reach it, with the condition each call runs under
        #[arg(long)]
        tests: bool,
    },

    /// List every matching line, by file (the MCP `list_locations`)
    ///
    /// The cheapest answer to "where does X occur": `path:4,128,193` per file, or
    /// `path:line:text` per line with --preview. No limit. Same matching as
    /// `rfx query`; docs and config files included. `--json` prints the MCP answer
    /// (`{path: [line, ...]}`).
    ///
    /// Examples:
    ///   rfx locations update_if_stale
    ///   rfx locations TODO --preview --glob '*.rs'
    #[command(visible_alias = "loc")]
    Locations {
        #[command(flatten)]
        filters: tools::ToolFilters,

        /// Add each matching line (trimmed to 120 characters)
        #[arg(short, long)]
        preview: bool,
    },

    /// What breaks if you change this function: its uses, callers and tests
    ///
    /// Takes the line of a function, or any line inside it. Prints the uses outside
    /// tests, each with the function it is in, then the tests that run it and the
    /// call chain from each to the function. Reads source code; runs nothing.
    /// Languages: docs/language-support.md.
    ///
    /// Example:
    ///   rfx impact src/escape.rs:26
    Impact {
        /// The function: PATH:LINE
        #[arg(value_name = "PATH:LINE")]
        at: String,

        /// Print `{status, can_trust_results, uses, tests}`: the `find_references`
        /// answers with `at`, without and with `tests`
        #[arg(long)]
        json: bool,

        /// Pretty-print the JSON (with --json)
        #[arg(long)]
        pretty: bool,
    },

    /// Start a local HTTP API server
    Serve {
        /// Port to listen on
        #[arg(short, long, default_value = "7878")]
        port: u16,

        /// Host to bind to
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
    },

    /// Show index statistics and cache information
    Stats {
        /// Output format as JSON
        #[arg(long)]
        json: bool,

        /// Pretty-print JSON output (only with --json)
        #[arg(long)]
        pretty: bool,
    },

    /// Clear the local cache
    Clear {
        /// Skip confirmation prompt
        #[arg(short, long)]
        yes: bool,
    },

    /// List all indexed files
    ListFiles {
        /// Output format as JSON
        #[arg(long)]
        json: bool,

        /// Pretty-print JSON output (only with --json)
        #[arg(long)]
        pretty: bool,

        /// Filter by language (e.g. rust, python, typescript)
        #[arg(short, long)]
        lang: Option<String>,

        /// Include files matching glob pattern (can be repeated)
        /// Example: --glob "src/**/*.rs"
        #[arg(short = 'g', long)]
        glob: Vec<String>,
    },

    /// Watch for file changes and auto-reindex
    ///
    /// Continuously monitors the workspace for changes and automatically
    /// reindexes after the debounce period. Useful for IDE integrations and
    /// keeping the index always fresh during active development.
    ///
    /// The debounce timer resets on every file change, batching rapid edits
    /// (e.g., multi-file refactors, format-on-save) into a single reindex.
    Watch {
        /// Directory to watch (defaults to current directory)
        #[arg(value_name = "PATH", default_value = ".")]
        path: PathBuf,

        /// Debounce duration in milliseconds (default: 15000 = 15s)
        /// Waits this long after the last change before reindexing
        /// Valid range: 5000-30000 (5-30 seconds)
        #[arg(short, long, default_value = "15000")]
        debounce: u64,

        /// Suppress output (only log errors)
        #[arg(short, long)]
        quiet: bool,
    },

    /// Start MCP server for AI agent integration
    ///
    /// Runs Reflex as a Model Context Protocol (MCP) server using stdio transport.
    /// This command is automatically invoked by MCP clients like Claude Code and
    /// should not be run manually.
    ///
    /// Register with Claude Code: `claude mcp add --scope user reflex -- rfx mcp`
    /// Equivalent JSON (`.mcp.json` or another client's MCP config):
    /// {
    ///   "mcpServers": {
    ///     "reflex": {
    ///       "type": "stdio",
    ///       "command": "rfx",
    ///       "args": ["mcp"]
    ///     }
    ///   }
    /// }
    ///
    /// `rfx setup` registers it for you.
    Mcp {
        /// Search the folder the editor has open (WORKSPACE_FOLDER_PATHS, set by
        /// Cursor), not the directory the server was started in
        #[arg(long)]
        editor_workspace: bool,
    },

    /// Connect Reflex to your coding agents
    ///
    /// Claude Code gets the `reflex` plugin. Codex, Cursor, Gemini CLI and OpenCode
    /// get the `rfx mcp` server in their user configuration, so every project has it.
    /// A `reflex` entry that is already there is replaced. Safe to run again.
    ///
    /// Examples:
    ///   rfx setup                  # every agent found on this machine
    ///   rfx setup claude codex     # only these
    ///   rfx setup --dry-run        # print what it would do
    Setup {
        /// Agents to set up (default: every one found)
        #[arg(value_enum)]
        agents: Vec<setup::Agent>,

        /// Print what would be run and written; change nothing
        #[arg(long)]
        dry_run: bool,
    },

    /// Analyze codebase structure and dependencies
    ///
    /// Perform graph-wide dependency analysis to understand code architecture.
    /// By default, shows a summary report with counts. Use specific flags for
    /// detailed results.
    ///
    /// Examples:
    ///   rfx analyze                                # Summary report
    ///   rfx analyze --circular                     # Find cycles
    ///   rfx analyze --hotspots                     # Most-imported files
    ///   rfx analyze --hotspots --min-dependents 5  # Filter by minimum
    ///   rfx analyze --unused                       # Orphaned files
    ///   rfx analyze --islands                      # Disconnected components
    ///   rfx analyze --hotspots --count             # Just show count
    ///   rfx analyze --circular --glob "src/**"     # Cycles with a file in src/
    #[command(group(clap::ArgGroup::new("list").args(["circular", "hotspots", "unused", "islands"]).multiple(true)))]
    Analyze {
        /// Show circular dependencies
        #[arg(long)]
        circular: bool,

        /// Show most-imported files (hotspots)
        #[arg(long)]
        hotspots: bool,

        /// Minimum number of dependents for hotspots (default: 2)
        #[arg(long, default_value = "2", requires = "hotspots")]
        min_dependents: usize,

        /// Show unused/orphaned files
        #[arg(long)]
        unused: bool,

        /// Show disconnected components (islands)
        #[arg(long)]
        islands: bool,

        /// Minimum island size (default: 2)
        #[arg(long, default_value = "2", requires = "islands")]
        min_island_size: usize,

        /// Maximum island size (default: 500 or 50% of total files)
        #[arg(long, requires = "islands")]
        max_island_size: Option<usize>,

        /// Output format
        #[arg(short = 'f', long, default_value = "tree", value_parser = ["tree", "table", "json"])]
        format: String,

        /// Output as JSON
        #[arg(long)]
        json: bool,

        /// Pretty-print JSON output
        #[arg(long)]
        pretty: bool,

        /// Only show count and timing, not the actual results
        #[arg(short, long)]
        count: bool,

        /// Return all results (no limit)
        #[arg(short = 'a', long)]
        all: bool,

        /// Use plain text output (disable colors and syntax highlighting)
        #[arg(long)]
        plain: bool,

        /// List only the results with a file that matches the glob pattern (can be repeated)
        /// A cycle or an island is listed whole; import counts are those of the whole graph
        /// Example: --unused --glob "src/**/*.rs" --glob "tests/**/*.rs"
        #[arg(short = 'g', long, requires = "list")]
        glob: Vec<String>,

        /// Leave out the results whose every file matches the glob pattern (can be repeated)
        /// Example: --unused --exclude "tests/**" --exclude "*.gen.rs"
        #[arg(short = 'x', long, requires = "list")]
        exclude: Vec<String>,

        /// Maximum number of results (default 200)
        #[arg(short = 'n', long)]
        limit: Option<usize>,

        /// Pagination offset
        #[arg(short = 'o', long)]
        offset: Option<usize>,

        /// Sort order for results: asc (ascending) or desc (descending)
        /// Applies to --hotspots (by import_count), --islands (by size), --circular (by cycle length)
        /// Default: desc (most important first)
        #[arg(long)]
        sort: Option<String>,
    },

    /// Analyze dependencies for a specific file
    ///
    /// Show dependencies and dependents for a single file.
    /// For graph-wide analysis, use 'rfx analyze' instead.
    ///
    /// Examples:
    ///   rfx deps src/main.rs                  # Show dependencies
    ///   rfx deps src/config.rs --reverse      # Show dependents
    ///   rfx deps src/api.rs --depth 3         # Transitive deps
    Deps {
        /// File path to analyze
        file: PathBuf,

        /// Show files that depend on this file (reverse lookup)
        #[arg(short, long)]
        reverse: bool,

        /// Traversal depth for transitive dependencies (default: 1)
        #[arg(short, long, default_value = "1")]
        depth: usize,

        /// Output format
        #[arg(short = 'f', long, default_value = "tree", value_parser = ["tree", "table", "json"])]
        format: String,

        /// Output as JSON
        #[arg(long)]
        json: bool,

        /// Pretty-print JSON output
        #[arg(long)]
        pretty: bool,
    },

    /// Ask a natural language question and generate search queries
    ///
    /// Uses an LLM to translate natural language questions into `rfx query` commands.
    /// Requires API key configuration for one of: OpenAI, Anthropic, or OpenRouter.
    ///
    /// If no question is provided, launches interactive chat mode by default.
    ///
    /// Configuration:
    ///   1. Run interactive setup wizard (recommended):
    ///      rfx ask --configure
    ///
    ///   2. OR set API key via environment variable:
    ///      - OPENAI_API_KEY, ANTHROPIC_API_KEY, or OPENROUTER_API_KEY
    ///
    ///   3. Optional: Configure provider in ~/.reflex/config.toml:
    ///      [semantic]
    ///      provider = "openai"  # or anthropic, openrouter
    ///      model = "gpt-6-luna"  # optional, defaults to provider default
    ///
    /// Examples:
    ///   rfx ask --configure                           # Interactive setup wizard
    ///   rfx ask                                       # Launch interactive chat (default)
    ///   rfx ask "Find all TODOs in Rust files"
    ///   rfx ask "Where is the main function defined?" --execute
    ///   rfx ask "Show me error handling code" --provider openrouter
    Ask {
        /// Natural language question
        question: Option<String>,

        /// Execute queries immediately without confirmation
        #[arg(short, long)]
        execute: bool,

        /// Override configured LLM provider (openai, anthropic, openrouter, openai-compatible)
        #[arg(short, long)]
        provider: Option<String>,

        /// Output format as JSON
        #[arg(long)]
        json: bool,

        /// Pretty-print JSON output (only with --json)
        #[arg(long)]
        pretty: bool,

        /// Additional context to inject into prompt (e.g., from `rfx context`)
        #[arg(long)]
        additional_context: Option<String>,

        /// Launch interactive configuration wizard to set up AI provider and API key
        #[arg(long)]
        configure: bool,

        /// Enable agentic mode (multi-step reasoning with context gathering)
        #[arg(long)]
        agentic: bool,

        /// Maximum iterations for query refinement in agentic mode (default: 2)
        #[arg(long, default_value = "2")]
        max_iterations: usize,

        /// Skip result evaluation in agentic mode
        #[arg(long)]
        no_eval: bool,

        /// Show LLM reasoning blocks at each phase (agentic mode only)
        #[arg(long)]
        show_reasoning: bool,

        /// Verbose output: show tool results and details (agentic mode only)
        #[arg(long)]
        verbose: bool,

        /// Quiet mode: suppress progress output (agentic mode only)
        #[arg(long)]
        quiet: bool,

        /// Generate a conversational answer based on search results
        #[arg(long)]
        answer: bool,

        /// Launch interactive chat mode (TUI) with conversation history
        #[arg(short = 'i', long)]
        interactive: bool,

        /// Debug mode: output full LLM prompts and retain terminal history
        #[arg(long)]
        debug: bool,
    },

    /// Generate codebase context for AI prompts
    ///
    /// Provides structural and organizational context about the project to help
    /// LLMs understand project layout. Use with `rfx ask --additional-context`.
    ///
    /// By default (no flags), shows all context types. Use individual flags to
    /// select specific context types.
    ///
    /// Examples:
    ///   rfx context                                    # Full context (all types)
    ///   rfx context --path services/backend            # Full context for monorepo subdirectory
    ///   rfx context --framework --entry-points         # Specific context types only
    ///   rfx context --structure --depth 5              # Deep directory tree
    ///
    ///   # Use with semantic queries
    ///   rfx ask "find auth" --additional-context "$(rfx context --framework)"
    Context {
        /// Show directory structure (enabled by default)
        #[arg(long)]
        structure: bool,

        /// Focus on specific directory path
        #[arg(short, long)]
        path: Option<String>,

        /// Show file type distribution (enabled by default)
        #[arg(long)]
        file_types: bool,

        /// Detect project type (CLI/library/webapp/monorepo)
        #[arg(long)]
        project_type: bool,

        /// Detect frameworks and conventions
        #[arg(long)]
        framework: bool,

        /// Show entry point files
        #[arg(long)]
        entry_points: bool,

        /// Show test organization pattern
        #[arg(long)]
        test_layout: bool,

        /// List important configuration files
        #[arg(long)]
        config_files: bool,

        /// Tree depth for --structure (default: 1)
        #[arg(long, default_value = "1")]
        depth: usize,

        /// Output as JSON
        #[arg(long)]
        json: bool,
    },

    /// Internal command: Run background symbol indexing (hidden from help)
    #[command(hide = true)]
    IndexSymbolsInternal {
        /// Cache directory path
        cache_dir: PathBuf,
    },

    /// Take and manage codebase snapshots for structural tracking
    ///
    /// Snapshots capture the structural state of the index (files, dependencies,
    /// metrics) for diffing and historical analysis.
    ///
    /// With no subcommand, creates a new snapshot.
    ///
    /// Examples:
    ///   rfx snapshot               # Create a new snapshot
    ///   rfx snapshot list           # List available snapshots
    ///   rfx snapshot diff           # Diff latest vs previous
    ///   rfx snapshot gc             # Run retention policy
    Snapshot {
        #[command(subcommand)]
        command: Option<SnapshotSubcommand>,
    },

    /// Generate a documentation site from the index (plus changelog, map, glossary)
    ///
    /// Pulse turns the index into a docs site: a Docs tab for users (guides, API and
    /// CLI reference, changelog) and an Internals tab for contributors. `generate`
    /// builds it with Astro/Starlight into plain static HTML.
    ///
    /// Examples:
    ///   rfx pulse generate --no-llm          # Full static site in ./pulse-site
    ///   rfx pulse serve                      # Preview it
    ///   rfx pulse changelog --no-llm         # Structural-only changelog
    ///   rfx pulse map                        # Architecture map (mermaid)
    Pulse {
        #[command(subcommand)]
        command: PulseSubcommand,
    },

    /// Manage LLM provider configuration (shared by `ask` and `pulse`)
    ///
    /// Examples:
    ///   rfx llm config                       # Launch interactive setup wizard
    ///   rfx llm status                       # Show current LLM configuration
    Llm {
        #[command(subcommand)]
        command: LlmSubcommand,
    },
}

#[derive(Subcommand, Debug)]
pub enum SnapshotSubcommand {
    /// Compare two snapshots
    ///
    /// Defaults to latest vs previous snapshot.
    Diff {
        /// Baseline snapshot ID (defaults to second-most-recent)
        #[arg(long)]
        baseline: Option<String>,

        /// Current snapshot ID (defaults to most recent)
        #[arg(long)]
        current: Option<String>,

        /// Output as JSON
        #[arg(long)]
        json: bool,

        /// Pretty-print JSON output
        #[arg(long)]
        pretty: bool,
    },

    /// List available snapshots
    List {
        /// Output as JSON
        #[arg(long)]
        json: bool,

        /// Pretty-print JSON output
        #[arg(long)]
        pretty: bool,
    },

    /// Run snapshot garbage collection
    Gc {
        /// Output as JSON
        #[arg(long)]
        json: bool,
    },
}

/// LLM writing options for `rfx pulse generate`.
#[derive(clap::Args, Debug, Clone)]
pub struct PulseLlmArgs {
    /// LLM writing: `on` (call on cache misses), `off`, or `cache-only` (never call;
    /// use cached answers, e.g. in CI jobs without secrets)
    #[arg(long, value_name = "MODE", default_value = "on")]
    pub llm: String,

    /// Skip LLM narration (same as `--llm off`)
    #[arg(long)]
    pub no_llm: bool,

    /// Ignore cached LLM answers. Bare flag = all; or a comma list of kinds
    /// (overview, modules, architecture, guides, timeline, glossary, changelog)
    /// and task-id globs (e.g. `module:src/pulse*`)
    #[arg(long, value_name = "SCOPES", num_args = 0..=1, default_missing_value = "all")]
    pub force_renarrate: Option<String>,

    /// Print the LLM plan (tasks, cache hits, estimated tokens) and exit without
    /// calling the provider or writing the site
    #[arg(long)]
    pub dry_run: bool,

    /// Stop planning LLM calls once estimated input+output tokens reach this cap;
    /// the rest are deferred to later runs (default: [pulse.write] max_llm_tokens)
    #[arg(long, value_name = "TOKENS")]
    pub max_llm_tokens: Option<u64>,

    /// Model for Pulse only (default: [pulse.write] model, then the `rfx ask` model)
    #[arg(long, value_name = "MODEL")]
    pub llm_model: Option<String>,

    /// LLM answer cache directory (default: .reflex/pulse/write-cache)
    #[arg(long, value_name = "DIR")]
    pub llm_cache_dir: Option<PathBuf>,

    /// Keep cache entries that this run did not use
    #[arg(long)]
    pub no_prune: bool,

    /// Maximum concurrent LLM requests (default: [pulse.write] concurrency, 4)
    #[arg(long)]
    pub concurrency: Option<usize>,

    /// Print every LLM sentence the grounding gate dropped, and why
    #[arg(long)]
    pub explain: bool,
}

impl PulseLlmArgs {
    pub fn to_options(&self) -> anyhow::Result<crate::pulse::write::WriteOptions> {
        use crate::pulse::write::{ForceScope, LlmMode, WriteOptions};
        let mode = if self.no_llm {
            LlmMode::Off
        } else {
            self.llm.parse::<LlmMode>().map_err(anyhow::Error::msg)?
        };
        Ok(WriteOptions {
            mode,
            force: self
                .force_renarrate
                .as_deref()
                .map(ForceScope::parse)
                .unwrap_or_default(),
            dry_run: self.dry_run,
            concurrency: self.concurrency,
            max_llm_tokens: self.max_llm_tokens,
            cache_dir: self.llm_cache_dir.clone(),
            no_prune: self.no_prune,
            model: self.llm_model.clone(),
            explain: self.explain,
        })
    }
}

#[derive(Subcommand, Debug)]
pub enum PulseRuntimeCommand {
    /// Print the runtime id (a cache key for CI)
    Key,
    /// Show Node, the runtime directory and whether a prebuilt runtime exists
    Status,
    /// Install the runtime now (prebuilt download, else `npm ci`)
    Install,
}

#[derive(Subcommand, Debug)]
pub enum PulseSubcommand {
    /// Generate a product-level changelog from recent commits
    Changelog {
        /// Number of recent commits to include (default: 20)
        #[arg(long, default_value = "20")]
        count: usize,

        /// Skip LLM narration (structural content only)
        #[arg(long)]
        no_llm: bool,

        /// Output as JSON
        #[arg(long)]
        json: bool,

        /// Pretty-print JSON output
        #[arg(long)]
        pretty: bool,
    },

    /// Export an architecture map
    Map {
        /// Output format (mermaid, d2)
        #[arg(short, long, default_value = "mermaid")]
        format: String,

        /// Output file (prints to stdout if not set)
        #[arg(short, long)]
        output: Option<PathBuf>,

        /// Zoom level: repo (default) or module path
        #[arg(short, long)]
        zoom: Option<String>,
    },

    /// Generate the documentation site (static HTML)
    ///
    /// Builds the Docs Model from the index, optionally fills narrative sections
    /// with a grounded LLM pass, renders every page to HTML and lays the site out
    /// with Astro/Starlight. Needs Node 22.12+; the site runtime is downloaded once
    /// (see `rfx pulse runtime status`). --base-url sets the host and path prefix.
    Generate {
        /// Output directory for the static site (plain HTML, ready for any CDN)
        #[arg(short, long, default_value = "pulse-site")]
        output: PathBuf,

        /// Where the site is served from: `/`, `/docs/`, or `https://host/sub/`
        #[arg(long, default_value = "/")]
        base_url: String,

        /// Site title
        #[arg(long)]
        title: Option<String>,

        /// Deprecated: the site's sections are no longer selectable (ignored)
        #[arg(long, hide = true)]
        include: Option<String>,

        /// Replace the output directory even if rfx pulse did not create it
        #[arg(long)]
        clean: bool,

        #[command(flatten)]
        llm: PulseLlmArgs,

        /// Maximum directory depth for module discovery (1=top-level only, 2=default)
        #[arg(long, default_value = "2")]
        depth: u8,

        /// Minimum file count for a module to be included
        #[arg(long, default_value = "1")]
        min_files: usize,

        /// Write the site project (template + page bundle) but do not install the
        /// runtime or build HTML; prints where the project is
        #[arg(long)]
        no_build: bool,

        /// Never download or install anything (the runtime must already be installed)
        #[arg(long)]
        offline: bool,

        /// Show the full `astro build` output
        #[arg(long)]
        verbose_build: bool,
    },

    /// Serve a generated site locally (under its base path)
    Serve {
        /// Directory containing the generated site
        #[arg(short, long, default_value = "pulse-site")]
        output: PathBuf,

        /// Port to serve on
        #[arg(short, long, default_value = "1111")]
        port: u16,

        /// Address to bind (loopback by default)
        #[arg(long, default_value = "127.0.0.1")]
        host: String,

        /// Do not open a browser
        #[arg(long)]
        no_open: bool,
    },

    /// Inspect or install the site runtime (Astro/Starlight packages)
    Runtime {
        #[command(subcommand)]
        command: PulseRuntimeCommand,
    },

    /// Build the Docs Model (tabs, pages, facts) without rendering it
    ///
    /// Prints a summary, or the full model with --json. The model is what the site
    /// renderer consumes; its JSON is deterministic, so it diffs well.
    Model {
        /// Print the full model as JSON
        #[arg(long)]
        json: bool,

        /// Site title
        #[arg(long)]
        title: Option<String>,

        /// Maximum directory depth for module discovery (1=top-level only, 2=default)
        #[arg(long, default_value = "2")]
        depth: u8,

        /// Minimum source files for a module to be included
        #[arg(long, default_value = "1")]
        min_files: usize,
    },

    /// Generate cross-cutting symbol glossary
    Glossary {
        /// Skip LLM concept generation (structural evidence only)
        #[arg(long)]
        no_llm: bool,

        /// Output as JSON
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand, Debug)]
pub enum LlmSubcommand {
    /// Launch interactive configuration wizard for AI provider and API key
    Config,
    /// Show current LLM configuration status
    Status,
}

/// Format a byte count into a human-readable string (B, KB, MB, GB, TB).
fn format_bytes(bytes: u64) -> String {
    const KB: u64 = 1024;
    const MB: u64 = KB * 1024;
    const GB: u64 = MB * 1024;
    const TB: u64 = GB * 1024;

    if bytes >= TB {
        format!("{:.2} TB", bytes as f64 / TB as f64)
    } else if bytes >= GB {
        format!("{:.2} GB", bytes as f64 / GB as f64)
    } else if bytes >= MB {
        format!("{:.2} MB", bytes as f64 / MB as f64)
    } else if bytes >= KB {
        format!("{:.2} KB", bytes as f64 / KB as f64)
    } else if bytes > 0 {
        format!("{} bytes", bytes)
    } else {
        "< 1 KB".to_string()
    }
}

/// The query engine every command searches with: it updates a stale index (and
/// builds a missing one) before it answers, unless `--no-update` was given.
pub(crate) fn engine(cache: CacheManager, no_update: bool) -> crate::query::QueryEngine {
    let engine = crate::query::QueryEngine::new(cache);
    if no_update {
        engine
    } else {
        engine.with_update(crate::auto_update::UpdateOptions::cli())
    }
}

/// Print a `--json` answer that reads the index (`rfx deps`, `analyze`, `stats`,
/// `list-files`, `context`) with the freshness fields the MCP answers carry
/// (`status`, `can_trust_results`, and `warning` when stale): the freshness contract.
/// A list goes in under a key (`{dependencies}`, `{files}`), as in the MCP answer.
/// The index was updated before the command ran (unless `--no-update`), so the
/// verdict is read without a second update.
pub(super) fn print_json_with_status(
    mut output: serde_json::Value,
    pretty_json: bool,
) -> Result<()> {
    crate::mcp::add_freshness_fields(&mut output, std::path::Path::new("."));
    let json_str = if pretty_json {
        serde_json::to_string_pretty(&output)?
    } else {
        serde_json::to_string(&output)?
    };
    println!("{}", json_str);
    Ok(())
}

/// Commands that answer from an index found in a parent directory when the current
/// one has none ([`enclosing_index_root`]). Not `index`, `watch` or the servers: they
/// work on the directory they are given.
fn searches_enclosing_index(command: &Command) -> bool {
    matches!(
        command,
        Command::Query { .. }
            | Command::Refs { .. }
            | Command::Locations { .. }
            | Command::Impact { .. }
            | Command::Stats { .. }
            | Command::ListFiles { .. }
            | Command::Analyze { .. }
            | Command::Deps { .. }
            | Command::Context { .. }
    )
}

/// `rel/p` with `/` between parts, the separator of every path in the index (on Windows
/// `Path::join` writes `\`, and `src\util.rs` is not found).
fn join_index_path(rel: &std::path::Path, p: &str) -> String {
    let p = crate::index_path::slash_text(p);
    let rel = crate::index_path::slash(rel);
    if rel.is_empty() {
        p
    } else {
        format!("{rel}/{p}")
    }
}

/// How a path argument of a command that answers from the enclosing index
/// ([`searches_enclosing_index`]) is read when the command runs in a subdirectory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PathArg {
    /// Relative to where the command ran: [`rebase_user_paths`] rewrites it before
    /// `execute` moves to the index root.
    Here,
    /// Relative to the index root, as the help says (globs follow gitignore rules).
    Root,
    /// Not a path: a substring of one.
    NotAPath,
}

/// Every path-like argument of the commands that answer from the enclosing index:
/// (subcommand, clap argument id, how it is read). `--at` broke (9239357) and
/// `context --path` broke the same way: each was read from the root after `execute`
/// moved there. A test holds this table to clap's arguments, and
/// `tests/cli_tools.rs` runs every `Here` row from a subdirectory, and with a path
/// outside the index, which each must refuse (`IndexPath::given`).
pub const PATH_ARGS: &[(&str, &str, PathArg)] = &[
    ("query", "scope", PathArg::Here),
    ("query", "glob", PathArg::Root),
    ("query", "exclude", PathArg::Root),
    ("query", "file", PathArg::NotAPath),
    ("refs", "scope", PathArg::Here),
    ("refs", "at", PathArg::Here),
    ("refs", "glob", PathArg::Root),
    ("refs", "exclude", PathArg::Root),
    ("refs", "file", PathArg::NotAPath),
    ("impact", "at", PathArg::Here),
    ("locations", "scope", PathArg::Here),
    ("locations", "glob", PathArg::Root),
    ("locations", "exclude", PathArg::Root),
    ("locations", "file", PathArg::NotAPath),
    ("list-files", "glob", PathArg::Root),
    ("analyze", "glob", PathArg::Root),
    ("analyze", "exclude", PathArg::Root),
    ("deps", "file", PathArg::Here),
    ("context", "path", PathArg::Here),
];

/// Rewrites the [`PathArg::Here`] arguments of `command`, run in `cwd`, which is
/// `rel` below the index root, as index paths (relative to the root).
///
/// A PATH scope is relative to `cwd`, as grep's path arguments are. `--at` and
/// `context --path` are relative to `cwd` when the path exists from there, and else
/// left as they are (relative to the root, which worked before). A relative `deps`
/// file is rebased; the lookup then also takes the end of a path.
fn rebase_user_paths(command: &mut Command, cwd: &std::path::Path, rel: &std::path::Path) {
    // The index path of `p` when it names something from `cwd`.
    let from_here = |p: &str| {
        (std::path::Path::new(p).is_relative() && cwd.join(p).exists())
            .then(|| join_index_path(rel, p))
    };
    match command {
        Command::Query { scope, .. } => rebase_scope(scope, rel),
        Command::Locations { filters, .. } => rebase_scope(&mut filters.scope, rel),
        Command::Refs { filters, at, .. } => {
            rebase_scope(&mut filters.scope, rel);
            if let Some(at) = at {
                rebase_at(at, &from_here);
            }
        }
        Command::Impact { at, .. } => rebase_at(at, &from_here),
        Command::Deps { file, .. } => {
            if file.is_relative() {
                *file = rel.join(&*file);
            }
        }
        Command::Context {
            path: Some(path), ..
        } => {
            if let Some(rebased) = from_here(path) {
                *path = rebased;
            }
        }
        _ => {}
    }
}

/// `PATH:LINE` with a PATH that exists from here, as an index path.
fn rebase_at(at: &mut String, from_here: &dyn Fn(&str) -> Option<String>) {
    if let Some((path, line)) = at.rsplit_once(':')
        && let Some(path) = from_here(path)
    {
        *at = format!("{path}:{line}");
    }
}

fn rebase_scope(scope: &mut [String], rel: &std::path::Path) {
    for p in scope {
        if std::path::Path::new(p.as_str()).is_relative() {
            *p = join_index_path(rel, p);
        }
    }
}

/// The directory a command works on: where `rfx` ran, or the enclosing index root that
/// `execute` moved to. The one reader of the working directory (clippy.toml): library
/// code takes this root as a parameter.
#[expect(
    clippy::disallowed_methods,
    reason = "the CLI's one reader of the working directory"
)]
pub(crate) fn command_root() -> std::io::Result<std::path::PathBuf> {
    std::env::current_dir()
}

/// The nearest parent of `dir` whose `.reflex/` holds an index (`meta.db`), when `dir`
/// has no `.reflex/` of its own. The walk stops at the first directory with a `.git`
/// (the repository root), so it never leaves the repository; `dir` itself being a
/// repository root ends it at once. `~/.reflex/` (user settings, no `meta.db`) is no
/// index.
pub(crate) fn enclosing_index_root(dir: &std::path::Path) -> Option<std::path::PathBuf> {
    if dir.join(".reflex").exists() || dir.join(".git").exists() {
        return None;
    }
    for parent in dir.ancestors().skip(1) {
        if parent.join(".reflex").join(crate::cache::META_DB).is_file() {
            return Some(parent.to_path_buf());
        }
        if parent.join(".git").exists() {
            return None;
        }
    }
    None
}

/// Commands that read the index without the query engine's own update.
fn reads_index_first(command: &Command) -> bool {
    match command {
        Command::Stats { .. }
        | Command::ListFiles { .. }
        | Command::Analyze { .. }
        | Command::Deps { .. }
        | Command::Ask { .. }
        | Command::Context { .. } => true,
        Command::Snapshot { command } => {
            matches!(command, None | Some(SnapshotSubcommand::Diff { .. }))
        }
        Command::Pulse { command } => matches!(
            command,
            PulseSubcommand::Changelog { .. }
                | PulseSubcommand::Map { .. }
                | PulseSubcommand::Generate { .. }
                | PulseSubcommand::Model { .. }
                | PulseSubcommand::Glossary { .. }
        ),
        _ => false,
    }
}

/// Update the index of `cache` before a command reads it. A build that fails
/// fails the command; an update that cannot run is a warning.
fn update_before(cache: &CacheManager) -> Result<()> {
    use crate::auto_update::{UpdateOptions, Updated, update_if_stale};
    if let Updated::Skipped(reason) = update_if_stale(cache, &UpdateOptions::cli())? {
        crate::output::warn(&format!("⚠️  Index not updated: {reason}"));
    }
    Ok(())
}

/// Try to run background cache compaction if needed
///
/// Checks if 24+ hours have passed since last compaction.
/// If yes, spawns a non-blocking background thread to compact the cache.
/// Main command continues immediately without waiting for compaction.
///
/// Compaction is skipped for commands that don't need it:
/// - Clear (will delete the cache anyway)
/// - Index (rewrites meta.db itself; compaction would wait on its lock)
/// - IndexSymbolsInternal (starts right after an index run)
/// - Watch (long-running watcher process)
/// - Serve (long-running HTTP server)
fn try_background_compact(cache: &CacheManager, command: &Command) {
    // Skip compaction for certain commands
    match command {
        Command::Clear { .. } => {
            log::debug!("Skipping compaction for Clear command");
            return;
        }
        Command::Watch { .. } => {
            log::debug!("Skipping compaction for Watch command");
            return;
        }
        Command::Serve { .. } => {
            log::debug!("Skipping compaction for Serve command");
            return;
        }
        // An index run rewrites meta.db itself and prunes deleted files; a
        // compaction racing it would only wait on its lock.
        Command::Index { .. } => {
            log::debug!("Skipping compaction for Index command");
            return;
        }
        // It starts right after an index run. Its compaction held `index.lock`, so an
        // `rfx index --force` or `rfx clear` at that moment failed: "already running".
        Command::IndexSymbolsInternal { .. } => {
            log::debug!("Skipping compaction for the symbol pass");
            return;
        }
        _ => {}
    }

    // Check if compaction should run
    let should_compact = match cache.should_compact() {
        Ok(true) => true,
        Ok(false) => {
            log::debug!("Compaction not needed yet (last run <24h ago)");
            return;
        }
        Err(e) => {
            log::warn!("Failed to check compaction status: {}", e);
            return;
        }
    };

    if !should_compact {
        return;
    }

    log::info!("Starting background cache compaction...");

    // Clone cache path for background thread
    let cache_path = cache.path().to_path_buf();

    // Spawn background thread for compaction
    std::thread::spawn(move || {
        let cache = CacheManager::new(
            cache_path
                .parent()
                .expect("Cache should have parent directory"),
        );

        // Never alongside an index run: skip when `index.lock` is held, and hold it
        // for the compaction.
        let _lock = match crate::atomic_write::IndexLock::try_acquire(cache.path()) {
            Ok(Some(lock)) => lock,
            Ok(None) => {
                log::debug!("Skipping background compaction: an index run holds the lock");
                return;
            }
            Err(e) => {
                log::debug!("Skipping background compaction: {}", e);
                return;
            }
        };

        match cache.compact() {
            Ok(report) => {
                log::info!(
                    "Background compaction completed: {} files removed, {:.2} MB saved, took {}ms",
                    report.files_removed,
                    report.space_saved_bytes as f64 / 1_048_576.0,
                    report.duration_ms
                );
            }
            Err(e) => {
                log::warn!("Background compaction failed: {}", e);
            }
        }
    });

    log::debug!("Background compaction thread spawned - main command continuing");
}

impl Cli {
    /// Execute the CLI command
    pub fn execute(mut self) -> Result<()> {
        // Setup logging based on verbosity
        let log_level = match self.verbose {
            0 => "warn",  // Default: only warnings and errors
            1 => "info",  // -v: show info messages
            2 => "debug", // -vv: show debug messages
            _ => "trace", // -vvv: show trace messages
        };
        env_logger::Builder::from_env(env_logger::Env::default().default_filter_or(log_level))
            .init();

        // An agent that `cd`s into `src/` must not build a second index there: the
        // read commands answer from the index of the enclosing directory.
        if let Some(command) = self.command.as_mut()
            && searches_enclosing_index(command)
        {
            let cwd = command_root()?;
            if let Some(root) = enclosing_index_root(&cwd) {
                // Path arguments are relative to where the command ran ([`PATH_ARGS`]).
                if let Ok(rel) = cwd.strip_prefix(&root) {
                    rebase_user_paths(command, &cwd, rel);
                }
                #[expect(
                    clippy::disallowed_methods,
                    reason = "the CLI entry point moves to the index root once, before any command runs"
                )]
                std::env::set_current_dir(&root)?;
                eprintln!(
                    "rfx: using the index at {} (results and globs are relative to it)",
                    root.display()
                );
            }
        }

        // Try background compaction (non-blocking) before command execution
        if let Some(ref command) = self.command {
            // Use current directory as default cache location
            let cache = CacheManager::new(".");
            try_background_compact(&cache, command);
        }

        // A command that reads the index brings it up to date first. Searches do it
        // inside the query engine, alongside the search, so a fresh index adds no
        // wait; the other readers do it here.
        let no_update = self.no_update;
        if !no_update && self.command.as_ref().is_some_and(reads_index_first) {
            update_before(&CacheManager::new("."))?;
        }

        // Execute the subcommand, or show help if no command provided
        match self.command {
            None => {
                // No subcommand: show help
                Cli::command().print_help()?;
                println!(); // Add newline after help
                Ok(())
            }
            Some(Command::Index {
                path,
                force,
                languages,
                quiet,
                command,
            }) => {
                match command {
                    None => {
                        // Default: run index build
                        index::handle_index_build(&path, &force, &languages, &quiet)
                    }
                    Some(IndexSubcommand::Status) => index::handle_index_status(),
                    Some(IndexSubcommand::Compact { json, pretty }) => {
                        index::handle_index_compact(&json, &pretty)
                    }
                }
            }
            Some(Command::Query {
                pattern,
                pattern_flag,
                scope,
                symbols,
                lang,
                kind,
                ast,
                regex,
                json,
                pretty,
                timing,
                ai,
                limit,
                offset,
                expand,
                file,
                exact,
                contains,
                ignore_case,
                include_locks,
                include_generated,
                count,
                timeout,
                plain,
                glob,
                exclude,
                paths,
                no_truncate,
                context,
                all,
                force,
                dependencies,
            }) => {
                // If no pattern provided, launch interactive mode (REF-68: require TTY)
                let (pattern, scope) = tools::split_pattern(pattern, pattern_flag, scope);
                let glob = tools::scope_globs(&scope, &glob)?;
                match pattern {
                    None => {
                        use crossterm::tty::IsTty;
                        if !std::io::stdin().is_tty() {
                            anyhow::bail!(
                                "interactive mode requires a terminal (TTY).\n\
                                 Use 'rfx query <pattern>' for non-interactive search."
                            );
                        }
                        query::handle_interactive(no_update)
                    }
                    Some(pattern) => query::handle_query(
                        pattern,
                        symbols,
                        lang,
                        kind,
                        ast,
                        regex,
                        json,
                        pretty,
                        timing,
                        ai,
                        limit,
                        offset,
                        expand,
                        file,
                        exact,
                        contains,
                        ignore_case,
                        include_locks,
                        include_generated,
                        count,
                        timeout,
                        plain,
                        glob,
                        exclude,
                        paths,
                        no_truncate,
                        context,
                        all,
                        force,
                        dependencies,
                        no_update,
                    ),
                }
            }
            Some(Command::Refs {
                filters,
                kind,
                include_strings,
                count,
                limit,
                offset,
                at,
                tests,
            }) => tools::handle_refs(
                filters,
                tools::RefsOptions {
                    kind,
                    include_strings,
                    count,
                    limit,
                    offset,
                    at,
                    tests,
                },
                no_update,
            ),
            Some(Command::Locations { filters, preview }) => {
                tools::handle_locations(filters, preview, no_update)
            }
            Some(Command::Impact { at, json, pretty }) => {
                tools::handle_impact(&at, json, pretty, no_update)
            }
            Some(Command::Serve { port, host }) => serve::handle_serve(port, host, no_update),
            Some(Command::Stats { json, pretty }) => misc::handle_stats(json, pretty),
            Some(Command::Clear { yes }) => misc::handle_clear(yes),
            Some(Command::ListFiles {
                json,
                pretty,
                lang,
                glob,
            }) => misc::handle_list_files(json, pretty, lang, glob),
            Some(Command::Watch {
                path,
                debounce,
                quiet,
            }) => watch::handle_watch(path, debounce, quiet),
            Some(Command::Mcp { editor_workspace }) => {
                misc::handle_mcp(no_update, editor_workspace)
            }
            Some(Command::Setup { agents, dry_run }) => setup::handle_setup(agents, dry_run),
            Some(Command::Analyze {
                circular,
                hotspots,
                min_dependents,
                unused,
                islands,
                min_island_size,
                max_island_size,
                format,
                json,
                pretty,
                count,
                all,
                plain: _, // not read: the text has no colors
                glob,
                exclude,
                limit,
                offset,
                sort,
            }) => deps::handle_analyze(
                circular,
                hotspots,
                min_dependents,
                unused,
                islands,
                min_island_size,
                max_island_size,
                format,
                json,
                pretty,
                count,
                all,
                glob,
                exclude,
                limit,
                offset,
                sort,
            ),
            Some(Command::Deps {
                file,
                reverse,
                depth,
                format,
                json,
                pretty,
            }) => deps::handle_deps(file, reverse, depth, format, json, pretty),
            Some(Command::Ask {
                question,
                execute,
                provider,
                json,
                pretty,
                additional_context,
                configure,
                agentic,
                max_iterations,
                no_eval,
                show_reasoning,
                verbose,
                quiet,
                answer,
                interactive,
                debug,
            }) => ask::handle_ask(
                question,
                execute,
                provider,
                json,
                pretty,
                additional_context,
                configure,
                agentic,
                max_iterations,
                no_eval,
                show_reasoning,
                verbose,
                quiet,
                answer,
                interactive,
                debug,
            ),
            Some(Command::Context {
                structure,
                path,
                file_types,
                project_type,
                framework,
                entry_points,
                test_layout,
                config_files,
                depth,
                json,
            }) => misc::handle_context(
                structure,
                path,
                file_types,
                project_type,
                framework,
                entry_points,
                test_layout,
                config_files,
                depth,
                json,
            ),
            Some(Command::IndexSymbolsInternal { cache_dir }) => {
                index::handle_index_symbols_internal(cache_dir)
            }
            Some(Command::Snapshot { command }) => match command {
                None => snapshot::handle_snapshot_create(),
                Some(SnapshotSubcommand::List { json, pretty }) => {
                    snapshot::handle_snapshot_list(json, pretty)
                }
                Some(SnapshotSubcommand::Diff {
                    baseline,
                    current,
                    json,
                    pretty,
                }) => snapshot::handle_snapshot_diff(baseline, current, json, pretty),
                Some(SnapshotSubcommand::Gc { json }) => snapshot::handle_snapshot_gc(json),
            },
            Some(Command::Pulse { command }) => match command {
                PulseSubcommand::Changelog {
                    count,
                    no_llm,
                    json,
                    pretty,
                } => pulse::handle_pulse_changelog(count, no_llm, json, pretty),
                PulseSubcommand::Map {
                    format,
                    output,
                    zoom,
                } => pulse::handle_pulse_map(format, output, zoom),
                PulseSubcommand::Generate {
                    output,
                    base_url,
                    title,
                    include,
                    clean,
                    llm,
                    depth,
                    min_files,
                    no_build,
                    offline,
                    verbose_build,
                } => pulse::handle_pulse_generate(pulse::GenerateArgs {
                    output,
                    base_url,
                    title,
                    include,
                    clean,
                    write: llm.to_options()?,
                    depth,
                    min_files,
                    no_build,
                    offline,
                    verbose_build,
                }),
                PulseSubcommand::Serve {
                    output,
                    port,
                    host,
                    no_open,
                } => crate::pulse::serve::serve(&output, &host, port, !no_open),
                PulseSubcommand::Runtime { command } => pulse::handle_pulse_runtime(command),
                PulseSubcommand::Model {
                    json,
                    title,
                    depth,
                    min_files,
                } => pulse::handle_pulse_model(json, title, depth, min_files),
                PulseSubcommand::Glossary { no_llm, json } => {
                    pulse::handle_pulse_glossary(no_llm, json)
                }
            },
            Some(Command::Llm { command }) => match command {
                LlmSubcommand::Config => llm::handle_llm_config(),
                LlmSubcommand::Status => llm::handle_llm_status(),
            },
        }
    }
}

#[cfg(test)]
mod flag_tests {
    /// Every flag clap accepts is read. The compiler refuses a variable nothing reads,
    /// so an ignored flag needs one of three spellings, refused here: a handler
    /// parameter `_name: T`, a binding `name: _` (allowed with its reason in a comment)
    /// or a `..` in the dispatch of `execute`. `rfx analyze` took `--glob`, `--exclude`
    /// and `--force` that way, and answered for the whole graph. A flag only one mode of
    /// a command reads (`rfx analyze --limit` without a list) is not seen.
    fn ignored_flags(source: &str) -> Vec<String> {
        let source = source.replace("\r\n", "\n");
        let handlers = source.split("#[cfg(test)]\nmod ").next().unwrap_or("");
        let param = regex::Regex::new(r"^\s*_\w+: ").unwrap();
        let binding = regex::Regex::new(r"^\s*\w+: _,?\s*$|^\s*let _ = \w+;").unwrap();
        let dispatch = handlers.find("pub fn execute(").unwrap_or(handlers.len());
        let mut found: Vec<String> = handlers
            .lines()
            .filter(|l| param.is_match(l) || binding.is_match(l))
            .map(|l| l.trim().to_string())
            .collect();
        found.extend(
            handlers[dispatch..]
                .lines()
                .map(str::trim)
                .filter(|l| *l == ".." || l.contains(".. }) =>"))
                .map(str::to_string),
        );
        found
    }

    #[test]
    fn every_flag_is_read() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/cli");
        let mut files = 0;
        for entry in crate::walk_order::read_dir(&dir).unwrap().flatten() {
            let source = std::fs::read_to_string(entry.path()).unwrap();
            files += 1;
            // As git checks it out on Windows
            let source = source.replace("\r\n", "\n").replace('\n', "\r\n");
            assert_eq!(
                ignored_flags(&source),
                Vec::<String>::new(),
                "{} takes a flag that nothing reads: use it, or remove it from the command",
                entry.path().display()
            );
        }
        assert!(files > 5, "{files} files in {}", dir.display());
        for ignored in [
            "fn handle(\n    _force: bool,\n)",
            "fn handle(force: bool) {\n    let _ = force;\n}",
            "pub fn execute() {\n    force: _,\n}",
            "pub fn execute() {\n    glob,\n    ..\n}",
            "pub fn execute() {\n    Some(Command::Stats { json, .. }) => f(json),\n}",
        ] {
            assert_eq!(ignored_flags(ignored).len(), 1, "{ignored}");
        }
        assert!(ignored_flags("    plain: _, // no colors\n").is_empty());
    }
}

#[cfg(test)]
mod enclosing_index_tests {
    use super::{enclosing_index_root, join_index_path};

    #[test]
    fn rebased_paths_use_forward_slashes() {
        let rel = std::path::Path::new("tokio").join("src");
        assert_eq!(join_index_path(&rel, "util.rs"), "tokio/src/util.rs");
        assert_eq!(
            join_index_path(std::path::Path::new(""), "util.rs"),
            "util.rs"
        );
        if cfg!(windows) {
            assert_eq!(
                join_index_path(&rel, r"runtime\x.rs"),
                "tokio/src/runtime/x.rs"
            );
        }
    }

    #[test]
    fn enclosing_index_is_found_up_to_the_repository_root() {
        let tmp = tempfile::tempdir().unwrap();
        let repo = tmp.path().join("repo");
        let sub = repo.join("src/deep");
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::create_dir_all(repo.join(".git")).unwrap();
        // No index yet: nothing to use, the caller builds where it stands.
        assert_eq!(enclosing_index_root(&sub), None);
        std::fs::create_dir_all(repo.join(".reflex")).unwrap();
        // A `.reflex/` without meta.db (like ~/.reflex/) is no index.
        assert_eq!(enclosing_index_root(&sub), None);
        std::fs::write(repo.join(".reflex/meta.db"), b"").unwrap();
        assert_eq!(enclosing_index_root(&sub), Some(repo.clone()));
        // The root itself, and a directory with its own `.reflex/`, use their own.
        assert_eq!(enclosing_index_root(&repo), None);
        std::fs::create_dir_all(sub.join(".reflex")).unwrap();
        assert_eq!(enclosing_index_root(&sub), None);
        // Never past a repository root: an index above a nested repo is not used.
        let nested = repo.join("vendor/other");
        std::fs::create_dir_all(nested.join(".git")).unwrap();
        std::fs::create_dir_all(nested.join("lib")).unwrap();
        assert_eq!(enclosing_index_root(&nested.join("lib")), None);
    }
}

#[cfg(test)]
mod path_args_tests {
    use super::{Cli, PATH_ARGS, searches_enclosing_index};
    use clap::{CommandFactory, Parser};

    /// `sub` with a value for every required argument, and its first subcommand when
    /// it needs one (`rfx pulse serve`).
    fn sample_argv(sub: &clap::Command) -> Vec<String> {
        let mut argv = vec![sub.get_name().to_string()];
        for arg in sub.get_arguments().filter(|a| a.is_required_set()) {
            let value = arg
                .get_possible_values()
                .first()
                .map(|v| v.get_name().to_string())
                .unwrap_or_else(|| "x".into());
            if !arg.is_positional() {
                argv.push(format!("--{}", arg.get_long().expect("a long name")));
            }
            argv.push(value);
        }
        if sub.is_subcommand_required_set()
            && let Some(first) = sub.get_subcommands().next()
        {
            argv.extend(sample_argv(first));
        }
        argv
    }

    /// The subcommands that answer from the enclosing index, found from clap: each is
    /// parsed with a value for every required argument and asked.
    fn enclosing_subcommands() -> Vec<clap::Command> {
        Cli::command()
            .get_subcommands()
            .filter(|sub| {
                let argv: Vec<String> = std::iter::once("rfx".to_string())
                    .chain(sample_argv(sub))
                    .collect();
                let cli = Cli::try_parse_from(&argv)
                    .unwrap_or_else(|e| panic!("{argv:?} does not parse: {e}"));
                cli.command.as_ref().is_some_and(searches_enclosing_index)
            })
            .cloned()
            .collect()
    }

    /// An argument that takes a file, a directory or a pattern over paths.
    fn looks_like_a_path(arg: &clap::Arg) -> bool {
        if !arg.get_action().takes_values() {
            return false;
        }
        let names = arg
            .get_value_names()
            .map(|v| {
                v.iter()
                    .map(|s| s.to_string())
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .unwrap_or_default();
        let text = format!("{} {names}", arg.get_id()).to_lowercase();
        let parser = format!("{:?}", arg.get_value_parser().type_id());
        ["path", "file", "dir", "glob", "exclude", "scope", "root"]
            .iter()
            .any(|w| text.contains(w))
            || parser.contains("PathBuf")
    }

    /// A new path argument on a command that moves to the enclosing index root is
    /// read from the root unless `rebase_user_paths` rewrites it: `--at` (9239357)
    /// and `context --path`. Each one must be in `PATH_ARGS`, and each row must name
    /// a real argument.
    #[test]
    fn path_args_name_every_path_argument() {
        let subs = enclosing_subcommands();
        let names: Vec<&str> = subs.iter().map(|s| s.get_name()).collect();
        for want in ["query", "refs", "locations", "deps", "context"] {
            assert!(names.contains(&want), "{want} is not found: {names:?}");
        }
        let mut seen = Vec::new();
        for sub in &subs {
            for arg in sub.get_arguments().filter(|a| looks_like_a_path(a)) {
                let key = (sub.get_name(), arg.get_id().as_str());
                assert!(
                    PATH_ARGS.iter().any(|(s, a, _)| (*s, *a) == key),
                    "`rfx {} --{}` looks like a path: add it to cli::PATH_ARGS (Here, \
                     and rewrite it in rebase_user_paths; or Root / NotAPath)",
                    key.0,
                    key.1
                );
                seen.push(key);
            }
        }
        for (sub, arg, _) in PATH_ARGS {
            assert!(
                seen.contains(&(sub, arg)),
                "cli::PATH_ARGS names `{sub} {arg}`, which is no path argument of a command \
                 that answers from the enclosing index"
            );
        }
    }
}
