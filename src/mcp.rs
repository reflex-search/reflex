//! MCP (Model Context Protocol) server implementation
//!
//! This module implements the MCP protocol directly over stdio using JSON-RPC 2.0.
//! It exposes Reflex's code search capabilities as MCP tools for AI coding assistants.

use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::io::{self, BufRead, Write};
use std::path::Path;

use crate::auto_update::{UpdateOptions, Updated, update_if_stale};
use crate::cache::CacheManager;
use crate::dependency::DependencyIndex;
use crate::indexer::Indexer;
use crate::line_filter;
use crate::models::{IndexStatus, Language, SymbolKind};
use crate::query::{QueryEngine, QueryFilter};
use crate::semantic::config::load_mcp_config;

/// Default preview truncation length for MCP responses (characters).
/// Raised from 100 so typical Rust/TS/Python function signatures fit without truncation.
const DEFAULT_MCP_PREVIEW_LENGTH: usize = 180;

/// Default page size for MCP list results when the caller does not specify a
/// `limit`. Raised from 50 → 200 (REF-191).
///
/// Rationale: the efficacy benchmark's residual gap was **turn count** — Reflex
/// reached parity only when it answered in the same number of turns as `grep`.
/// `grep -rn` returns every occurrence in one shot; a 50-result default forces
/// an agent doing a find-all task (e.g. 122 occurrences of `extract_symbols`)
/// to paginate, spending an extra MCP call for the same answer. 200 covers the
/// overwhelming majority of find-all result sets in a single "decisive" call
/// while still bounding token cost (hard cap remains 500 via the `min(500)`
/// clamp on explicit limits). Callers who want a cheap cardinality probe should
/// use `mode="count"`.
const DEFAULT_MCP_RESULT_LIMIT: usize = 200;

/// Characters of the matching line `list_locations` returns with `preview: true`.
const LOCATION_PREVIEW_CHARS: usize = 120;

/// Returns true if every occurrence of `pattern` in `preview` falls inside a
/// string literal or comment for the given `lang`. Conservative: returns false
/// (keep the match) when the language has no filter or the pattern is not found.
fn is_in_string_or_comment(lang: Language, preview: &str, pattern: &str) -> bool {
    let Some(filter) = line_filter::get_filter(lang) else {
        return false;
    };

    let mut pos = 0;
    let mut found = false;

    while pos < preview.len() {
        let Some(rel) = preview[pos..].find(pattern) else {
            break;
        };
        let abs = pos + rel;
        found = true;
        if !filter.is_in_comment_or_string(preview, abs) {
            return false; // at least one occurrence is in real code — keep the match
        }
        pos = abs + 1;
    }

    found
}

/// Whether a `find_references` match is only in comments or strings. The whole file
/// is read ([`line_filter::FileRegions`]), so a block comment or a string that spans
/// lines counts (2026-10-28: the line alone kept `* … generic …` inside a `/*! */`
/// block and the lines of multi-line strings). The matching line alone is the
/// fallback: a language with no rules, an unreadable or changed file, a scan that
/// does not end in code.
fn reference_is_non_code(
    file: Option<&line_filter::FileRegions>,
    lang: Language,
    m: &crate::models::MatchResult,
    pattern: &str,
    whole_word: bool,
) -> bool {
    file.and_then(|f| f.line_is_non_code(m.span.start_line, &m.preview, pattern, whole_word))
        .unwrap_or_else(|| is_in_string_or_comment(lang, &m.preview, pattern))
}

/// The comment and string ranges of one result file, read from disk (the index was
/// updated before the search, and [`line_filter::FileRegions::line_is_non_code`]
/// checks each line against the match).
fn file_regions(
    root: &Path,
    fg: &crate::models::FileGroupedResult,
) -> Option<line_filter::FileRegions> {
    let text = std::fs::read_to_string(root.join(&fg.path)).ok()?;
    line_filter::FileRegions::new(fg.language, text)
}

/// JSON-RPC 2.0 request
#[derive(Debug, Deserialize)]
struct JsonRpcRequest {
    #[allow(dead_code)]
    jsonrpc: String,
    id: Option<Value>,
    method: String,
    params: Option<Value>,
}

/// JSON-RPC 2.0 response
#[derive(Debug, Serialize)]
struct JsonRpcResponse {
    jsonrpc: String,
    // Per JSON-RPC 2.0, Notifications must omit `id` entirely (not set it to null).
    // We never construct a JsonRpcResponse for a Notification, but skip_serializing_if
    // is a defensive guard against ever emitting `"id": null`, which strict clients
    // (e.g. Claude Code's Zod validators) reject.
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<JsonRpcError>,
}

/// JSON-RPC 2.0 error
#[derive(Debug, Serialize)]
struct JsonRpcError {
    code: i32,
    message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    data: Option<Value>,
}

/// Parse language string to Language enum
fn parse_language(lang: Option<String>) -> Option<Language> {
    lang.as_deref().and_then(Language::from_name)
}

/// The `paths: true` response: file paths only, no preview rows.
///
/// `{status, can_trust_results, paths, total_files}`; `has_more` appears only
/// when a `limit` cut the list, `warning` only when the index is stale, and
/// `warnings` / `hint` only when the engine set them. The freshness fields stay
/// because every tool response carries them (see `check_index_status`).
fn paths_only_result(response: &crate::models::QueryResponse) -> serde_json::Value {
    let paths: Vec<&str> = response.results.iter().map(|fg| fg.path.as_str()).collect();
    let mut result = json!({
        "status": response.status,
        "can_trust_results": response.can_trust_results,
        "paths": paths,
        "total_files": paths.len(),
    });
    if let Some(warning) = &response.warning {
        result["warning"] = json!(warning);
    }
    if response.pagination.has_more {
        result["has_more"] = json!(true);
    }
    annotate_literal_result(&mut result, response);
    result
}

/// Attach the engine's literal-search safety nets to a compact response object.
///
/// The engine (`QueryEngine::search_with_metadata`) owns both messages, so the CLI,
/// HTTP and MCP surfaces cannot disagree:
///
/// * `warnings` — the pattern was rewritten (brackets → escaped regex).
/// * `hint` — the result is empty but substring matches exist.
///
/// A handler that serialises the whole `QueryResponse` already carries both fields;
/// this is for the tools that build their own compact object, and it is idempotent
/// (`insert` replaces), so calling it on a full response is harmless.
fn annotate_literal_result(response: &mut Value, engine: &crate::models::QueryResponse) {
    annotate_literal_fields(
        response,
        &engine.warnings,
        engine.hint.as_deref(),
        engine.excluded_reason,
        engine.excluded_by_default,
    );
}

/// [`annotate_literal_result`] for a handler that has already moved the engine
/// response into its JSON and kept only these fields.
fn annotate_literal_fields(
    response: &mut Value,
    warnings: &[String],
    hint: Option<&str>,
    excluded_reason: Option<crate::query::ExcludedReason>,
    excluded_by_default: Option<usize>,
) {
    let Some(obj) = response.as_object_mut() else {
        return;
    };
    if !warnings.is_empty() {
        obj.insert("warnings".to_string(), json!(warnings));
    }
    if let Some(hint) = hint {
        obj.insert("hint".to_string(), json!(hint));
    }
    // The machine-readable cause beside the prose, and the scoped lock/generated
    // count, so a harness can branch without parsing the sentence.
    if let Some(reason) = excluded_reason {
        obj.insert("excluded_reason".to_string(), json!(reason));
    }
    if let Some(n) = excluded_by_default {
        obj.insert("excluded_by_default".to_string(), json!(n));
    }
}

/// The exact total of a search that ran without a limit (or with
/// `require_exact_total`). Such a search is always exact; the fallback to the
/// returned match count only guards the type, never a real path.
fn exact_total_or_count(response: &crate::models::QueryResponse) -> usize {
    response
        .pagination
        .exact_total()
        .unwrap_or_else(|| response.results.iter().map(|fg| fg.matches.len()).sum())
}

/// Parse symbol kind string to SymbolKind enum
fn parse_symbol_kind(kind: Option<String>) -> Option<SymbolKind> {
    kind.as_deref().and_then(|s| {
        let capitalized = {
            let mut chars = s.chars();
            match chars.next() {
                None => String::new(),
                Some(first) => first
                    .to_uppercase()
                    .chain(chars.flat_map(|c| c.to_lowercase()))
                    .collect(),
            }
        };

        capitalized
            .parse::<SymbolKind>()
            .ok()
            .or_else(|| Some(SymbolKind::Unknown(s.to_string())))
    })
}

/// Server instructions sent in the `initialize` response.
///
/// Claude Code defers MCP tool schemas until the model calls `ToolSearch`, so the
/// text carries the ToolSearch hint. It once also carried exact call shapes and
/// the canonical argument names (1.7.0: 14 of 16 sessions opened with `query`
/// instead of `pattern`). Both left on 2026-10-31: a deferred schema is loaded
/// before the first call, `ARG_ALIASES` rewrites the habitual wrong names, and
/// 0 of 6,526 Reflex calls in the saved sessions used one. Keep it compact:
/// every API call carries these tokens. Guarded by tests (`test_instructions_*`).
const MCP_INSTRUCTIONS: &str = r#"Reflex is the full-text code search engine for this workspace. For any task that asks where code is, where a pattern occurs, where a symbol is defined or used, or who imports a file, prefer a Reflex tool over Grep, Glob, ripgrep, or shell grep: call Reflex first. It returns grep's data plus line context, symbol typing, and dependency links, instantly.

Your harness may defer MCP tool schemas. If Reflex tools appear in a deferred-tools list, load them first: ToolSearch("select:mcp__reflex__search_code,mcp__reflex__find_references").

Matching: search_code, list_locations and find_references match WHOLE identifiers, like grep -w: "verify_csrf" does not match "verify_csrf_form_field". contains:true matches substrings (grep -F); search_code regex:true runs a regex (grep -E); ignore_case:true is rg -i. A pattern with brackets runs as an escaped regex. Search for code, not natural language. A zero result carries a hint saying why.

Coverage matches ripgrep's defaults: not gitignored, not binary, not under a dot-directory (.github/, .githooks/ …); use grep for hidden paths. Lock and generated files need include_locks / include_generated. glob follows gitignore rules: "src/**/*.rs" is anchored at the root, "*.rs" matches at any depth.

The index updates itself before every call and is built on first use. can_trust_results: false means the update could not run; warnings say why.

To list where something occurs, use list_locations: path and line only, the cheapest answer; preview:true adds each matching line. For uses in code only (no comments or strings), use find_references; it drops those lines exactly, so do not re-check. Use search_code for context or symbols, get_dependencies with reverse:true for what imports a file. If a Reflex tool fails, retry it once; only fall back to Grep/Glob after the retry also fails."#;

/// The freshness paragraph of [`MCP_INSTRUCTIONS`]: the index updates itself and
/// the index tools are not listed.
const FRESHNESS_TEXT: &str = "The index updates itself before every call and is built on first use. can_trust_results: false means the update could not run; warnings say why.";

/// The instructions for this server. The freshness paragraph names the index tools
/// only when `tools/list` shows them: listed beside the automatic update, agents
/// must be told not to call them after edits (Sonnet 5 made 33 such calls before
/// that sentence, 0 after); under `--no-update` they are how the index is refreshed.
fn instructions(listing: &ToolListing) -> std::borrow::Cow<'static, str> {
    with_tool_prefix(
        instructions_for(listing),
        std::env::var("REFLEX_MCP_TOOL_PREFIX").ok().as_deref(),
    )
}

/// The prefix the ToolSearch line of [`MCP_INSTRUCTIONS`] gives the tool names: what
/// Claude Code calls the tools of a server registered as `reflex`.
const DEFAULT_TOOL_PREFIX: &str = "mcp__reflex__";

/// Claude Code names a tool `mcp__<server>__<tool>`, and a plugin's server
/// `mcp__plugin_<plugin>_<server>__<tool>`. The server cannot see its registered name,
/// so a plugin passes the prefix in `REFLEX_MCP_TOOL_PREFIX`; with the default, the
/// ToolSearch line would select tools that do not exist.
fn with_tool_prefix(
    text: std::borrow::Cow<'static, str>,
    prefix: Option<&str>,
) -> std::borrow::Cow<'static, str> {
    match prefix.map(str::trim) {
        Some(p) if !p.is_empty() && p != DEFAULT_TOOL_PREFIX => {
            std::borrow::Cow::Owned(text.replace(DEFAULT_TOOL_PREFIX, p))
        }
        _ => text,
    }
}

/// [`instructions`] before the tool prefix is applied.
fn instructions_for(listing: &ToolListing) -> std::borrow::Cow<'static, str> {
    let freshness = if !listing.auto_update {
        "This server does not update the index (--no-update): after edits, call index_project before you search. can_trust_results: false means the index is stale."
    } else if listing.lists("index_project") || listing.lists("check_index_status") {
        "The index updates itself before every call and is built on first use: never call index_project or check_index_status after edits. can_trust_results: false means the update could not run; warnings say why."
    } else {
        return std::borrow::Cow::Borrowed(MCP_INSTRUCTIONS);
    };
    std::borrow::Cow::Owned(MCP_INSTRUCTIONS.replace(FRESHNESS_TEXT, freshness))
}

/// Handle initialize request
fn handle_initialize(_params: Option<Value>, listing: &ToolListing) -> Result<Value> {
    Ok(json!({
        "protocolVersion": "2025-11-25",
        "capabilities": {
            "tools": {}
        },
        "serverInfo": {
            "name": "reflex",
            "version": env!("CARGO_PKG_VERSION")
        },
        "instructions": instructions(listing)
    }))
}

/// Parameter schemas shared by the search tools. Short on purpose: Claude Code sends
/// every listed schema on every turn, so each word here is paid per turn per session
/// (the matching and coverage rules are said once, in `MCP_INSTRUCTIONS`).
fn search_params(extra: Value) -> Value {
    let mut props = json!({
        "pattern": {"type": "string", "description": "Text to find"},
        "lang": {"type": "string", "description": "Language filter: rust, python, typescript, text, …"},
        "file": {"type": "string", "description": "Only paths containing this substring"},
        "glob": {"type": "array", "items": {"type": "string"}, "description": "Only paths matching (gitignore rules)"},
        "exclude": {"type": "array", "items": {"type": "string"}, "description": "Skip paths matching (gitignore rules)"},
        "ignore_case": {"type": "boolean", "description": "Case-insensitive (rg -i)"},
        "include_locks": {"type": "boolean", "description": "Also search lock files"},
        "include_generated": {"type": "boolean", "description": "Also search generated files"},
        "force": {"type": "boolean", "description": "Run a pattern too broad to run by default"}
    });
    if let (Some(p), Some(e)) = (props.as_object_mut(), extra.as_object()) {
        for (k, v) in e {
            p.insert(k.clone(), v.clone());
        }
    }
    json!({"type": "object", "properties": props, "required": ["pattern"]})
}

/// Tools `tools/list` leaves out unless `[mcp] extra_tools` names them (2026-10-27).
/// Claude Code sends every listed schema on every API call; these four were 2,203 of
/// its 10,286 characters, and agents made 14 calls to them in 508 benchmark sessions
/// (`.context/GREP_PARITY_RESEARCH.md`). They stay callable by name, but Claude Code
/// can call only listed tools.
const HIDDEN_TOOLS: [&str; 4] = [
    "search_ast",
    "gather_context",
    "index_project",
    "check_index_status",
];

/// Search-tool parameters `tools/list` leaves out (2026-10-28). Agents passed none of
/// them in 5,914 Reflex calls over 520 benchmark sessions (`exact` twice); together they
/// were ~1.2K of the 8,054 characters of the six listed schemas. The server still
/// accepts them: [`tool_specs`] validates against the full schemas in [`tool_list`].
/// `offset` stays listed, because the `search_code` description pages with it.
const HIDDEN_PARAMS: [&str; 8] = [
    "exclude",
    "force",
    "dependencies",
    "preview_length",
    "expand",
    "exact",
    // `find_references` `at` (task 2.x, `bind.rs`): unlisted until it is measured.
    "at",
    // `find_references` `tests`: uses in tests only; with `at`, the walk to the tests.
    "tests",
];

/// The tools whose listed schemas drop [`HIDDEN_PARAMS`]. `search_ast` and
/// `index_project` keep `force`: there it is their main switch.
const SEARCH_TOOLS: [&str; 3] = ["search_code", "list_locations", "find_references"];

/// Which tools `tools/list` shows. Every tool stays callable by name.
#[derive(Debug, Clone)]
struct ToolListing {
    /// `[mcp] enable_structural_tools`: list `analyze`.
    structural: bool,
    /// `[mcp] extra_tools`: hidden tools to list anyway.
    extra: Vec<String>,
    /// The server updates the index before each call (not `--no-update`). Without
    /// it, `index_project` and `check_index_status` are the only way to refresh the
    /// index, so they are listed.
    auto_update: bool,
    /// Leave [`HIDDEN_PARAMS`] out of the search schemas. Default on;
    /// `REFLEX_MCP_HIDDEN_PARAMS=0` lists them (the benchmark's A/B arm).
    hidden_params: bool,
}

impl ToolListing {
    /// The listing for `[mcp]` settings. An `extra_tools` name that is no tool is
    /// reported on stderr and ignored.
    fn from_config(config: &crate::semantic::config::McpConfig, auto_update: bool) -> Self {
        let tools = tool_list();
        for name in &config.extra_tools {
            if !tools.iter().any(|t| t["name"] == name.as_str()) {
                eprintln!(
                    "[warn] ~/.reflex/config.toml: '[mcp].extra_tools' names no tool '{}' — ignored",
                    name
                );
            }
        }
        Self {
            structural: config.enable_structural_tools,
            extra: config.extra_tools.clone(),
            auto_update,
            hidden_params: hidden_params_enabled(),
        }
    }

    /// Whether `tools/list` shows the tool `name`.
    fn lists(&self, name: &str) -> bool {
        if self.extra.iter().any(|t| t == name) {
            return true;
        }
        match name {
            "analyze" => self.structural,
            "index_project" | "check_index_status" if !self.auto_update => true,
            _ => !HIDDEN_TOOLS.contains(&name),
        }
    }
}

/// Every tool `tools/list` can return, in listing order; [`ToolListing`] picks the
/// ones it shows.
///
/// 2026-09-30: 17 tools with ~44 KB of schemas became these 10 (~10.6 KB). Claude Code
/// carries every listed schema on every turn, and that prefix was the whole token
/// gap to Grep in long sessions (`.context/AUTO_UPDATE_RESEARCH.md`). The removed
/// names still work, unlisted ([`LEGACY_TOOLS`]).
fn tool_list() -> Vec<Value> {
    let contains = json!({"type": "boolean", "description": "Substring match (grep -F) instead of whole identifiers"});
    let limit = json!({"type": "integer", "description": "Max results (default 200, at most 500)"});
    let offset = json!({"type": "integer", "description": "Skip this many results (next page)"});
    let mode = json!({"type": "string", "enum": ["list", "count"], "description": "count: {count, files} only"});
    let paths = json!({"type": "boolean", "description": "Return file paths only"});
    vec![
        json!({
            "name": "search_code",
            "description": "Search code for a pattern: every match with path, line and preview (for path and line only, list_locations is cheaper). Whole identifiers by default; contains:true for substrings; regex:true for a Rust regex (alternation, classes, anchors; in JSON double each backslash); symbols:true for definitions only (kind narrows them). Answer: {columns, rows} (each row aligns with columns) plus pagination; when has_more, fetch the next page with offset. total_count is exact only when total_is_exact.",
            "inputSchema": search_params(json!({
                "contains": contains,
                "regex": {"type": "boolean", "description": "Pattern is a regular expression (grep -E)"},
                "symbols": {"type": "boolean", "description": "Definitions only"},
                "kind": {"type": "string", "description": "Symbol kind: function, struct, class, trait, …"},
                "exact": {"type": "boolean", "description": "Exact symbol name"},
                "expand": {"type": "boolean", "description": "Whole symbol body"},
                "dependencies": {"type": "boolean", "description": "Attach each file's imports"},
                "preview_length": {"type": "integer", "description": "Preview characters (default 180)"},
                "mode": mode,
                "paths": paths,
                "limit": limit,
                "offset": offset
            }))
        }),
        json!({
            "name": "list_locations",
            "description": "Where does X occur? Every matching line, by file: {path: [line, ...]}; a line with two matches appears once, like grep -n. The cheapest search, no limit. preview:true gives [line, text] pairs (text trimmed, 120 chars). Same matching as search_code.",
            "inputSchema": search_params(json!({
                "contains": contains,
                "preview": {"type": "boolean", "description": "Add each matching line (120 chars)"},
                "dependencies": {"type": "boolean", "description": "Attach each file's imports"}
            }))
        }),
        json!({
            "name": "find_references",
            "description": "Every line where a name (any identifier, not only a symbol) is used in code, plus its definition, in code files only. Lines where it is only in a comment or string are left out by a whole-file scan, so no re-check is needed (include_strings:true keeps them). Answer: {definition, references, total_references, returned_count, filtered_out, pagination}; mode:\"count\" returns the count after filtering.",
            "inputSchema": search_params(json!({
                "contains": contains,
                "kind": {"type": "string", "description": "Symbol kind of the definition"},
                "include_strings": {"type": "boolean", "description": "Keep matches in strings and comments"},
                "at": {"type": "string", "description": "path:line of one Rust fn: only uses of that fn, each with its caller (in); unsure lines in possible"},
                "tests": {"type": "boolean", "description": "Only uses inside test functions; with at, walk callers up to the tests that reach the fn"},
                "mode": mode,
                "limit": limit,
                "offset": offset
            }))
        }),
        json!({
            "name": "search_ast",
            "description": "Tree-sitter structural search, e.g. `(function_item) @fn`. Slow: parses every file that lang and glob select, so always pass glob. Prefer search_code with symbols:true.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Tree-sitter query (S-expression)"},
                    "lang": {"type": "string", "description": "Language of the query"},
                    "file": {"type": "string", "description": "Only paths containing this substring"},
                    "glob": {"type": "array", "items": {"type": "string"}, "description": "Only paths matching (gitignore rules)"},
                    "exclude": {"type": "array", "items": {"type": "string"}, "description": "Skip paths matching"},
                    "force": {"type": "boolean", "description": "Run without a glob"},
                    "dependencies": {"type": "boolean", "description": "Attach each file's imports"},
                    "paths": paths,
                    "limit": limit,
                    "offset": offset
                },
                "required": ["pattern", "lang"]
            }
        }),
        json!({
            "name": "get_dependencies",
            "description": "The imports of a file: path, line, internal/external/stdlib. reverse:true lists the files that import it instead; depth:N follows imports N levels (a list of {path, depth}). Static imports only; path may be a fragment or file name.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path, fragment or name"},
                    "reverse": {"type": "boolean", "description": "Files that import this file"},
                    "depth": {"type": "integer", "description": "Follow imports this many levels"}
                },
                "required": ["path"]
            }
        }),
        json!({
            "name": "analyze",
            "description": "Import-graph analysis. kind: summary (counts), hotspots (most-imported files), circular (import cycles), unused (files nothing imports; entry points included), islands (disconnected groups). Answers are paginated with limit/offset.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": ["summary", "hotspots", "circular", "unused", "islands"]},
                    "limit": {"type": "integer", "description": "Max results (default 200)"},
                    "offset": offset,
                    "sort": {"type": "string", "description": "asc or desc"},
                    "min_dependents": {"type": "integer", "description": "hotspots/summary: minimum importers"},
                    "min_island_size": {"type": "integer", "description": "islands: minimum files"},
                    "max_island_size": {"type": "integer", "description": "islands: maximum files"}
                },
                "required": ["kind"]
            }
        }),
        json!({
            "name": "gather_context",
            "description": "Project overview: structure, file types, frameworks, entry points, test layout, config files. Pass flags to pick sections (default: all).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Subdirectory"},
                    "depth": {"type": "integer", "description": "Tree depth"},
                    "structure": {"type": "boolean"},
                    "file_types": {"type": "boolean"},
                    "project_type": {"type": "boolean"},
                    "framework": {"type": "boolean"},
                    "entry_points": {"type": "boolean"},
                    "test_layout": {"type": "boolean"},
                    "config_files": {"type": "boolean"}
                }
            }
        }),
        json!({
            "name": "index_project",
            "description": "Force an index run. Rarely needed: every tool updates the index before it answers. force:true rebuilds a corrupted index.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "force": {"type": "boolean", "description": "Full rebuild"},
                    "languages": {"type": "array", "items": {"type": "string"}, "description": "Only these languages"}
                }
            }
        }),
        json!({
            "name": "check_index_status",
            "description": "Report whether the index matches the files on disk, without updating it. Rarely needed: every other tool updates the index first.",
            "inputSchema": {"type": "object", "properties": {}}
        }),
    ]
}

/// Tool names removed from `tools/list` that still work: each call runs as the
/// named replacement and answers with a deprecation warning. Their arguments are
/// checked against the old schema (properties only, no text). `search_regex` left
/// on 2026-10-30 (its schema was ~1.1K of the listing's characters), the rest on
/// 2026-09-30.
const LEGACY_TOOLS: &[(&str, &str)] = &[
    ("search_regex", "search_code with regex:true"),
    ("count_occurrences", "search_code with mode:\"count\""),
    ("get_dependents", "get_dependencies with reverse:true"),
    ("get_transitive_deps", "get_dependencies with depth:N"),
    ("find_hotspots", "analyze with kind:\"hotspots\""),
    ("find_circular", "analyze with kind:\"circular\""),
    ("find_unused", "analyze with kind:\"unused\""),
    ("find_islands", "analyze with kind:\"islands\""),
    ("analyze_summary", "analyze with kind:\"summary\""),
];

/// The input schemas of [`LEGACY_TOOLS`], for argument checking only.
fn legacy_schemas() -> Vec<(&'static str, Value)> {
    let int = json!({"type": "integer"});
    let string = json!({"type": "string"});
    let schema = |props: Value, required: &[&str]| json!({"type": "object", "properties": props, "required": required});
    vec![
        (
            "search_regex",
            search_params(json!({
                "dependencies": {"type": "boolean"}, "mode": string,
                "paths": {"type": "boolean"}, "limit": int, "offset": int
            })),
        ),
        (
            "count_occurrences",
            search_params(json!({
                "contains": {"type": "boolean"}, "symbols": {"type": "boolean"},
                "kind": string, "dependencies": {"type": "boolean"}
            })),
        ),
        ("get_dependents", schema(json!({"path": string}), &["path"])),
        (
            "get_transitive_deps",
            schema(json!({"path": string, "depth": int}), &["path"]),
        ),
        (
            "find_hotspots",
            schema(
                json!({"limit": int, "offset": int, "sort": string, "min_dependents": int}),
                &[],
            ),
        ),
        (
            "find_circular",
            schema(json!({"limit": int, "offset": int, "sort": string}), &[]),
        ),
        (
            "find_unused",
            schema(json!({"limit": int, "offset": int}), &[]),
        ),
        (
            "find_islands",
            schema(
                json!({"limit": int, "offset": int, "sort": string,
                                       "min_island_size": int, "max_island_size": int}),
                &[],
            ),
        ),
        (
            "analyze_summary",
            schema(json!({"min_dependents": int}), &[]),
        ),
    ]
}

/// Handle tools/list request
fn handle_list_tools(_params: Option<Value>, listing: &ToolListing) -> Result<Value> {
    let mut tools = tool_list();
    tools.retain(|t| t["name"].as_str().is_some_and(|name| listing.lists(name)));
    for tool in &mut tools {
        if !listing.hidden_params {
            break;
        }
        if !tool["name"]
            .as_str()
            .is_some_and(|n| SEARCH_TOOLS.contains(&n))
        {
            continue;
        }
        if let Some(props) = tool["inputSchema"]["properties"].as_object_mut() {
            for param in HIDDEN_PARAMS {
                props.remove(param);
            }
        }
    }
    Ok(json!({ "tools": tools }))
}

/// Handle tools/call request
/// Build a successful MCP `tools/call` result.
///
/// REF-215: Reflex emits only the spec-guaranteed `content[text]` baseline — the
/// result data serialized as a JSON string. The spec-optional `structuredContent`
/// field (REF-202) was dropped per the REF-196 board decision: every conforming
/// MCP client must handle `content[text]`, it is what reaches the model in
/// Reflex's primary Claude Code use case, and emitting a single field removes any
/// chance of a client consuming both and double-counting tokens. The columnar
/// `{columns, rows}` shape (REF-209) is independent and still lives inside this
/// text payload.
///
/// Only success paths use this — error results are surfaced through the JSON-RPC
/// error channel in `process_request`, never as a tool result, so there are no
/// `isError` responses to preserve here.
fn make_tool_result(data: Value) -> Value {
    json!({
        "content": [{"type": "text", "text": serde_json::to_string(&data).unwrap_or_default()}]
    })
}

/// Wrap tool data into the MCP `content` envelope, attaching any argument
/// normalisation warnings (deprecated alias used, duplicate key ignored).
///
/// JSON-object data gets a top-level `warnings` array. Prose data
/// (`Value::String`, e.g. `gather_context`) is emitted verbatim as
/// `content[text]`, with the warnings appended as trailing lines. Array data
/// (`get_dependencies`) keeps its shape; the warnings follow as a second
/// `content[text]` item.
fn finish_tool_result(data: Value, warnings: Vec<String>) -> Value {
    match data {
        Value::String(text) => {
            let text = if warnings.is_empty() {
                text
            } else {
                format!("{}\n\nwarnings: {}", text, warnings.join("; "))
            };
            json!({ "content": [{ "type": "text", "text": text }] })
        }
        Value::Array(_) if !warnings.is_empty() => {
            let mut result = make_tool_result(data);
            if let Some(content) = result["content"].as_array_mut() {
                content.push(json!({
                    "type": "text",
                    "text": format!("warnings: {}", warnings.join("; ")),
                }));
            }
            result
        }
        mut other => {
            merge_warnings(&mut other, warnings);
            make_tool_result(other)
        }
    }
}

/// Add `warnings` to a JSON-object answer's `warnings[]`. Merge, don't overwrite: a
/// handler may have already attached its own (a bracket pattern rewritten to a regex).
fn merge_warnings(data: &mut Value, warnings: Vec<String>) {
    if !warnings.is_empty()
        && let Some(obj) = data.as_object_mut()
    {
        let mut all = obj
            .get("warnings")
            .and_then(|w| w.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_str().map(str::to_string))
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        all.extend(warnings);
        obj.insert("warnings".to_string(), json!(all));
    }
}

// ---------------------------------------------------------------------------
// Argument validation (1.7.0)
//
// Field data from 34 real Claude Code sessions: 20 of 21 Reflex failures were
// `Missing pattern` because the agent sent `query`, `symbol`, `max_results`
// or `path`. The schema was correct; the agent never saw it (deferred tool
// schemas). Three defences now sit in front of every tool arm:
//
// 1. Aliases: the habitual wrong names are accepted and rewritten, with a
//    `warnings` entry in the response so the next call is right.
// 2. Unknown keys are rejected with the received keys, the valid keys and a
//    nearest-match suggestion (previously they were silently dropped, so a
//    `max_results: 40` call quietly returned 200 results).
// 3. Numeric strings (`"40"`) and boolean strings (`"true"`) are coerced;
//    anything else that is the wrong type is a typed error, not a silent
//    fallback to the default.
//
// The valid-key and required-key lists are read from the `tools/list` schema
// at runtime, so the validator can never drift from what clients are shown.
// ---------------------------------------------------------------------------

/// Wrong-but-common argument names and the key each one means.
///
/// `path` is only an alias on tools whose schema has no real `path` key
/// (the dependency/context tools take a real `path`).
const ARG_ALIASES: &[(&str, &str)] = &[
    ("query", "pattern"),
    ("symbol", "pattern"),
    ("text", "pattern"),
    ("search", "pattern"),
    ("max_results", "limit"),
    ("path", "file"),
];

/// Keys that must be non-negative integers. Numeric strings are coerced.
const NUMERIC_ARG_KEYS: &[&str] = &[
    "limit",
    "offset",
    "depth",
    "preview_length",
    "min_dependents",
    "min_island_size",
    "max_island_size",
];

/// Keys that must be booleans. `"true"` / `"false"` strings are coerced.
const BOOL_ARG_KEYS: &[&str] = &[
    "symbols",
    "exact",
    "contains",
    "regex",
    "ignore_case",
    "include_locks",
    "include_generated",
    "expand",
    "paths",
    "force",
    "dependencies",
    "include_strings",
    "preview",
    "reverse",
    "tests",
    "structure",
    "file_types",
    "project_type",
    "framework",
    "entry_points",
    "test_layout",
    "config_files",
];

/// Keys that must be strings when present.
const STRING_ARG_KEYS: &[&str] = &[
    "pattern", "lang", "kind", "mode", "file", "path", "sort", "at",
];

/// Keys that must be arrays of strings when present.
const STRING_ARRAY_ARG_KEYS: &[&str] = &["glob", "exclude", "languages"];

/// Per-tool argument contract, derived from the published `inputSchema`.
#[derive(Debug, Clone)]
struct ToolSpec {
    /// Every key the schema declares under `properties`, in schema order.
    valid: Vec<String>,
    /// Keys the schema lists under `required`.
    required: Vec<String>,
}

/// All tool specs, built once from every tool (listed or not) and the removed
/// names, so hidden tools still validate when called directly.
fn tool_specs() -> &'static std::collections::HashMap<String, ToolSpec> {
    static SPECS: std::sync::OnceLock<std::collections::HashMap<String, ToolSpec>> =
        std::sync::OnceLock::new();
    SPECS.get_or_init(|| {
        let mut map = std::collections::HashMap::new();
        let mut listing = tool_list();
        listing.extend(
            legacy_schemas()
                .into_iter()
                .map(|(name, schema)| json!({"name": name, "inputSchema": schema})),
        );
        for tool in &listing {
            let Some(name) = tool["name"].as_str() else {
                continue;
            };
            let required: Vec<String> = tool["inputSchema"]["required"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default();
            // Required keys first so error text leads with `pattern`; the rest
            // follow in serde_json's (alphabetical) map order.
            let mut valid: Vec<String> = required.clone();
            for key in tool["inputSchema"]["properties"]
                .as_object()
                .map(|o| o.keys().cloned().collect::<Vec<_>>())
                .unwrap_or_default()
            {
                if !valid.contains(&key) {
                    valid.push(key);
                }
            }
            map.insert(name.to_string(), ToolSpec { valid, required });
        }
        map
    })
}

/// Spec for one tool, `None` when the tool does not exist.
fn tool_spec(name: &str) -> Option<&'static ToolSpec> {
    tool_specs().get(name)
}

/// Classic two-row Levenshtein edit distance (ASCII keys, so bytes suffice).
fn levenshtein(a: &str, b: &str) -> usize {
    let a = a.as_bytes();
    let b = b.as_bytes();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0usize; b.len() + 1];
    for (i, &ca) in a.iter().enumerate() {
        cur[0] = i + 1;
        for (j, &cb) in b.iter().enumerate() {
            let cost = usize::from(ca != cb);
            cur[j + 1] = (prev[j + 1] + 1).min(cur[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

/// Closest valid key to `key`, if any is close enough to be a likely typo.
///
/// Known aliases count too: `max_resultz` is near the alias `max_results`,
/// so the suggestion is that alias's canonical key, `limit`.
fn nearest_key<'a>(key: &str, valid: &'a [String]) -> Option<&'a str> {
    let threshold = 2.max(key.len() / 3);
    let direct = valid.iter().map(|v| (levenshtein(key, v), v.as_str()));
    let via_alias = ARG_ALIASES.iter().filter_map(|(alias, canonical)| {
        valid
            .iter()
            .find(|v| v == canonical)
            .map(|v| (levenshtein(key, alias), v.as_str()))
    });
    direct
        .chain(via_alias)
        .filter(|(d, _)| *d <= threshold)
        .min_by_key(|(d, _)| *d)
        .map(|(_, v)| v)
}

fn keys_list(keys: &[String]) -> String {
    serde_json::to_string(keys).unwrap_or_default()
}

fn invalid_params(msg: String) -> anyhow::Error {
    crate::errors::ReflexError::InvalidParams(msg).into()
}

/// Short human rendering of a JSON value for error text.
fn describe_value(v: &Value) -> String {
    match v {
        Value::String(s) => format!("\"{}\"", s),
        other => other.to_string(),
    }
}

/// Apply aliases, reject unknown keys, check required keys, coerce types.
///
/// Returns the rewritten arguments plus warnings for the caller. Every error
/// is [`ReflexError::InvalidParams`] and maps to JSON-RPC `-32602`.
fn normalize_arguments(tool: &str, spec: &ToolSpec, args: Value) -> Result<(Value, Vec<String>)> {
    let mut obj = match args {
        Value::Object(o) => o,
        Value::Null => serde_json::Map::new(),
        other => {
            return Err(invalid_params(format!(
                "Invalid arguments for {}: expected a JSON object, got {}",
                tool,
                describe_value(&other)
            )));
        }
    };
    let received: Vec<String> = obj.keys().cloned().collect();
    let mut warnings = Vec::new();

    // Pass 1: aliases.
    for (alias, canonical) in ARG_ALIASES {
        if spec.valid.iter().any(|k| k == alias) {
            continue; // a real key on this tool (e.g. `path` on get_dependencies)
        }
        if !spec.valid.iter().any(|k| k == canonical) {
            continue; // canonical key does not exist here; leave for the unknown-key pass
        }
        if let Some(value) = obj.remove(*alias) {
            if obj.contains_key(*canonical) {
                warnings.push(format!(
                    "ignored \"{}\" because \"{}\" was also given",
                    alias, canonical
                ));
            } else {
                warnings.push(format!(
                    "argument \"{}\" is deprecated; use \"{}\"",
                    alias, canonical
                ));
                obj.insert((*canonical).to_string(), value);
            }
        }
    }

    // Pass 2: unknown keys.
    for key in obj.keys() {
        if !spec.valid.iter().any(|k| k == key) {
            let hint = nearest_key(key, &spec.valid)
                .map(|s| format!(" (did you mean \"{}\"?)", s))
                .unwrap_or_default();
            return Err(invalid_params(format!(
                "Unknown argument \"{}\" for {}{}. Received: {}. Valid: {}",
                key,
                tool,
                hint,
                keys_list(&received),
                keys_list(&spec.valid)
            )));
        }
    }

    // Pass 3: required keys.
    for req in &spec.required {
        if !obj.contains_key(req) {
            return Err(invalid_params(format!(
                "Missing required argument \"{}\" for {}. Received: {}. Valid: {}",
                req,
                tool,
                keys_list(&received),
                keys_list(&spec.valid)
            )));
        }
    }

    // Pass 4: types and coercion.
    for (key, value) in obj.iter_mut() {
        let key = key.as_str();
        if NUMERIC_ARG_KEYS.contains(&key) {
            let coerced = match value {
                Value::Number(n) if n.as_u64().is_some() => None,
                Value::String(s) => s.trim().parse::<u64>().ok().map(Value::from),
                _ => None,
            };
            match coerced {
                Some(n) => *value = n,
                None if value.as_u64().is_some() => {}
                None => {
                    return Err(invalid_params(format!(
                        "Invalid value for \"{}\": expected a non-negative integer, got {}",
                        key,
                        describe_value(value)
                    )));
                }
            }
        } else if BOOL_ARG_KEYS.contains(&key) {
            let coerced = match value {
                Value::Bool(_) => None,
                Value::String(s) => match s.trim().to_ascii_lowercase().as_str() {
                    "true" => Some(Value::Bool(true)),
                    "false" => Some(Value::Bool(false)),
                    _ => None,
                },
                _ => None,
            };
            match coerced {
                Some(b) => *value = b,
                None if value.is_boolean() => {}
                None => {
                    return Err(invalid_params(format!(
                        "Invalid value for \"{}\": expected a boolean, got {}",
                        key,
                        describe_value(value)
                    )));
                }
            }
        } else if STRING_ARG_KEYS.contains(&key) && !value.is_string() {
            return Err(invalid_params(format!(
                "Invalid value for \"{}\": expected a string, got {}",
                key,
                describe_value(value)
            )));
        } else if STRING_ARRAY_ARG_KEYS.contains(&key) {
            // A bare string is a common shorthand for a one-element list.
            if let Value::String(s) = value {
                *value = json!([s]);
            } else if !value
                .as_array()
                .map(|a| a.iter().all(Value::is_string))
                .unwrap_or(false)
            {
                return Err(invalid_params(format!(
                    "Invalid value for \"{}\": expected an array of strings, got {}",
                    key,
                    describe_value(value)
                )));
            }
        }
    }

    // Pass 5: language names. The tools turned an unknown name into no filter, so
    // `lang: "pyhton"` searched every language, Rust and Go included; the CLI
    // and `rfx serve` reject the name. An empty `lang` stays "no filter".
    let unknown_language = |name: &str| {
        invalid_params(format!(
            "Unknown language \"{}\" for {}. Supported: {}",
            name,
            tool,
            Language::supported_names_help()
        ))
    };
    if let Some(name) = obj.get("lang").and_then(Value::as_str) {
        if name.is_empty() {
            obj.remove("lang");
        } else if Language::from_name(name).is_none() {
            return Err(unknown_language(name));
        }
    }
    if let Some(names) = obj.get("languages").and_then(Value::as_array)
        && let Some(name) = names
            .iter()
            .filter_map(Value::as_str)
            .find(|name| Language::from_name(name).is_none())
    {
        return Err(unknown_language(name));
    }

    Ok((Value::Object(obj), warnings))
}

// ---------------------------------------------------------------------------
// Cache corruption auto-recovery (1.7.0)
// ---------------------------------------------------------------------------

/// Build (or force-rebuild) the index for `root`. Shared by the
/// `index_project` tool and the corruption auto-recovery path.
fn rebuild_index(
    root: &Path,
    force: bool,
    languages: Vec<Language>,
) -> Result<crate::models::IndexStats> {
    let cache = CacheManager::new(root);
    // Read before a forced clear: the saved `--languages` lives in meta.db.
    let mut config = cache.effective_index_config(&languages)?;
    config.lock_wait_secs = crate::models::LOCK_WAIT_FOREVER;
    if force {
        log::info!("Force rebuild requested, clearing existing cache");
        cache.clear()?;
    }
    let indexer = Indexer::new(cache, config);
    indexer.index(root, false)
}

fn is_cache_corrupted(e: &anyhow::Error) -> bool {
    matches!(
        e.downcast_ref::<crate::errors::ReflexError>(),
        Some(crate::errors::ReflexError::CacheCorrupted(_))
    )
}

/// Run a tool; if it fails because the on-disk cache is corrupted, rebuild
/// the index once (force) and retry once. `index_project` itself is never
/// wrapped, so recovery cannot recurse. `index_tool`: `tools/list` shows
/// `index_project` (see [`force_rebuild_advice`]).
fn with_corruption_recovery(
    name: &str,
    root: &Path,
    index_tool: bool,
    mut run: impl FnMut() -> Result<Value>,
) -> Result<Value> {
    let first = match run() {
        Ok(v) => return Ok(v),
        Err(e) => e,
    };
    if name == "index_project" || !is_cache_corrupted(&first) {
        return Err(first);
    }

    log::warn!(
        "Cache corruption detected during {}; rebuilding index once and retrying: {}",
        name,
        first
    );
    if let Err(rebuild_err) = rebuild_index(root, true, Vec::new()) {
        if rebuild_err
            .downcast_ref::<crate::errors::ReflexError>()
            .is_some_and(|re| matches!(re, crate::errors::ReflexError::IndexLocked(_)))
        {
            // Someone else is already rebuilding; let the caller retry later.
            return Err(rebuild_err);
        }
        return Err(anyhow::anyhow!(
            "Index is corrupted and automatic rebuild failed: {}. {}.",
            rebuild_err,
            force_rebuild_advice(index_tool)
        ));
    }
    run().map_err(|e| {
        anyhow::anyhow!(
            "Index was rebuilt after corruption but {} still failed: {}. {}.",
            name,
            e,
            force_rebuild_advice(index_tool)
        )
    })
}

/// How MCP text tells an agent to rebuild the index: the `index_project` tool when
/// `tools/list` shows it (`index_tool`), else the CLI. Claude Code cannot call an
/// unlisted tool, and an agent without a shell cannot run the CLI.
fn force_rebuild_advice(index_tool: bool) -> &'static str {
    if index_tool {
        "Call the index_project tool with {\"force\": true}"
    } else {
        "Run `rfx index --force`"
    }
}

/// Error text as an MCP client should read it: `rfx index` advice names the
/// `index_project` tool when `tools/list` shows it (`index_tool`). CLI/HTTP output
/// is untouched (they format the error themselves).
fn mcp_facing_message(e: &anyhow::Error, index_tool: bool) -> String {
    use crate::errors::ReflexError;
    match e.downcast_ref::<ReflexError>() {
        Some(ReflexError::IndexNotFound) if index_tool => {
            "Index not found. Call the index_project tool, then retry.".to_string()
        }
        Some(ReflexError::IndexNotFound) => {
            "Index not found. Run `rfx index`, then retry.".to_string()
        }
        Some(ReflexError::CacheCorrupted(inner)) => format!(
            "Cache appears to be corrupted: {}. {}, then retry.",
            inner,
            force_rebuild_advice(index_tool)
        ),
        // Never surface SQLite's "database is locked" for this. Name the process, its
        // progress, and the fact that waiting is the right move.
        Some(
            err @ ReflexError::SymbolIndexingInProgress {
                processed, total, ..
            },
        ) => {
            let pct = if *total > 0 {
                format!(" ({}%)", processed * 100 / total)
            } else {
                String::new()
            };
            let again = if index_tool {
                "call index_project again"
            } else {
                "retry"
            };
            format!(
                "{}{}. It holds the index database. Wait a few seconds and {}; \
                 searches keep working from the existing index meanwhile.",
                err, pct, again
            )
        }
        Some(err @ ReflexError::CacheVersionMismatch { .. }) => format!(
            "{} {} to rebuild it for this version.",
            err,
            force_rebuild_advice(index_tool)
        ),
        // The engine's text names the CLI flag; `force` is not in the listed schemas.
        _ => {
            let msg = e.to_string();
            if msg.starts_with("Query too broad") {
                format!("{msg}\n\nOver MCP, pass \"force\": true to run it anyway.")
            } else {
                msg
            }
        }
    }
}

/// REF-209: columnar result-format toggle for `search_code` / `search_regex`.
///
/// Default ON. Returns `false` only when `REFLEX_MCP_COLUMNAR` is explicitly set
/// to a falsey value (`0`/`false`/`off`/`no`, case-insensitive), which restores
/// the legacy file-grouped `results` array for backwards compatibility. The
/// emitted payload (`to_columnar`) consults this to decide the shape.
/// `REFLEX_MCP_TIMING=1` adds per-phase `timings` to `search_code` / `search_regex`
/// responses. Off by default: it is a diagnostic, not part of the tool contract.
fn timing_enabled() -> bool {
    std::env::var("REFLEX_MCP_TIMING")
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "on" | "yes"
            )
        })
        .unwrap_or(false)
}

fn columnar_enabled() -> bool {
    match std::env::var("REFLEX_MCP_COLUMNAR") {
        Ok(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
        Err(_) => true,
    }
}

/// [`HIDDEN_PARAMS`] stay out of the listed schemas. Default ON;
/// `REFLEX_MCP_HIDDEN_PARAMS=0` (`false`/`off`/`no`) lists them, for the benchmark's
/// same-wave A/B arm (`Beager_allparams`).
fn hidden_params_enabled() -> bool {
    match std::env::var("REFLEX_MCP_HIDDEN_PARAMS") {
        Ok(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
        Err(_) => true,
    }
}

/// `list_locations` groups its matches by file (`{path: [line, ...]}`). Default ON;
/// `REFLEX_MCP_GROUPED=0` (`false`/`off`/`no`) restores the flat `[{path, line}]`
/// array. Each flat match repeated its path and two key names: replayed on the
/// 2026-09-30 session transcripts (eager arms), grouping removes 51–64 % of the
/// weighted size of Reflex replies (cache write ×1.25, then ×0.1 per later turn).
fn grouped_locations_enabled() -> bool {
    match std::env::var("REFLEX_MCP_GROUPED") {
        Ok(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
        Err(_) => true,
    }
}

/// `list_locations` matches as JSON. Grouped: `{path: [line, ...]}`, or
/// `{path: [[line, text], ...]}` with `preview`; the engine sorts files by path, which
/// is also the order of a `serde_json` object. Flat: `[{path, line[, preview]}]`.
fn locations_json(
    groups: &[crate::models::FileGroupedResult],
    with_preview: bool,
    grouped: bool,
) -> Value {
    // The matching line, trimmed and cut short: enough to tell a definition from a
    // call without a second search (agents that could not see the line re-ran the
    // search with grep).
    let preview = |m: &crate::models::MatchResult| {
        let line = m.preview.lines().next().unwrap_or("").trim();
        let mut short: String = line.chars().take(LOCATION_PREVIEW_CHARS).collect();
        if line.chars().count() > LOCATION_PREVIEW_CHARS {
            short.push('…');
        }
        short
    };
    if grouped {
        let files: serde_json::Map<String, Value> = groups
            .iter()
            .map(|group| {
                let lines: Vec<Value> = group
                    .matches
                    .iter()
                    .map(|m| {
                        if with_preview {
                            json!([m.span.start_line, preview(m)])
                        } else {
                            json!(m.span.start_line)
                        }
                    })
                    .collect();
                (group.path.clone(), Value::Array(lines))
            })
            .collect();
        return Value::Object(files);
    }
    let locations: Vec<Value> = groups
        .iter()
        .flat_map(|group| {
            group.matches.iter().map(move |m| {
                let mut loc = json!({"path": group.path, "line": m.span.start_line});
                if with_preview {
                    loc["preview"] = json!(preview(m));
                }
                loc
            })
        })
        .collect();
    Value::Array(locations)
}

/// REF-212: render a bool as a compact on/off token for the startup diagnostic.
fn onoff(v: bool) -> &'static str {
    if v { "on" } else { "off" }
}

/// REF-212: one-line startup diagnostic summarising the flags the MCP server
/// resolved from its environment, plus build provenance.
///
/// Emitted to **stderr** at startup (never stdout, which carries the JSON-RPC
/// stream). Claude Code captures an MCP server's stderr into its per-session
/// `mcp-logs-<server>/` files, so this line is the ground-truth record of which
/// `columnar` / structural behaviour a given trial actually ran with.
///
/// It exists specifically to catch the failure mode behind [REF-212]: an env
/// toggle that *was* forwarded to the process but was not honoured because the
/// running binary predated the code that reads it. The reported flags reflect
/// what THIS binary actually resolved, and `build=` names the commit it was
/// compiled from — so a benchmark run against an out-of-date rfx is obvious
/// rather than silently corrupting results.
///
/// REF-215 removed the `structuredContent` / `sc_stage2` flags along with the
/// env vars that drove them.
fn startup_flags_line(columnar: bool, listing: &ToolListing, grouped: bool) -> String {
    let unlisted: Vec<String> = tool_list()
        .iter()
        .filter_map(|t| t["name"].as_str())
        .filter(|name| !listing.lists(name))
        .map(str::to_string)
        .collect();
    format!(
        "reflex-mcp startup: version={} build={} columnar={} structural_tools={} grouped={} hidden_params={} unlisted={}",
        env!("CARGO_PKG_VERSION"),
        option_env!("REFLEX_GIT_SHA").unwrap_or("unknown"),
        onoff(columnar),
        onoff(listing.structural),
        onoff(grouped),
        onoff(listing.hidden_params),
        if unlisted.is_empty() {
            "none".to_string()
        } else {
            unlisted.join(",")
        },
    )
}

/// REF-209: reshape a search response's file-grouped `results` array into a
/// columnar `{ columns, rows }` pair to cut key-repetition token cost.
///
/// One row is emitted per match; `path`/`language` (and any file-level
/// `dependencies`) repeat per row so each row is self-contained and needs no
/// back-reference. Columns are emitted dynamically: the five always-present
/// fields (`path`, `language`, `start_line`, `end_line`, `preview`) plus any
/// optional field (`kind`, `symbol`, `context_before`, `context_after`,
/// `dependencies`) that at least one match/file actually carries — so the common
/// full-text case stays at five columns with no all-`null` padding.
///
/// Objects without a `results` array (count-mode `{count, pattern}`, error
/// shapes) are returned unchanged, so this is safe to call on any success value.
fn to_columnar(mut value: Value) -> Value {
    // Only transform success objects that carry a `results` array.
    if !value.get("results").map(Value::is_array).unwrap_or(false) {
        return value;
    }
    let obj = value
        .as_object_mut()
        .expect("value has a `results` member, so it is an object");
    let results = match obj.remove("results") {
        Some(Value::Array(results)) => results,
        // Unreachable given the guard above, but stay total rather than panic.
        other => {
            if let Some(other) = other {
                obj.insert("results".to_string(), other);
            }
            return value;
        }
    };

    // Pass 1: decide which optional columns any row needs.
    let mut has_kind = false;
    let mut has_symbol = false;
    let mut has_ctx_before = false;
    let mut has_ctx_after = false;
    let mut has_deps = false;
    for file in &results {
        if file.get("dependencies").is_some() {
            has_deps = true;
        }
        if let Some(matches) = file.get("matches").and_then(Value::as_array) {
            for m in matches {
                has_kind |= m.get("kind").is_some();
                has_symbol |= m.get("symbol").is_some();
                has_ctx_before |= m.get("context_before").is_some();
                has_ctx_after |= m.get("context_after").is_some();
            }
        }
    }

    // Fixed base columns; optional ones appended only when present, in a stable
    // order so `columns[i]` is deterministic for a given result set.
    let mut columns: Vec<&'static str> =
        vec!["path", "language", "start_line", "end_line", "preview"];
    if has_kind {
        columns.push("kind");
    }
    if has_symbol {
        columns.push("symbol");
    }
    if has_ctx_before {
        columns.push("context_before");
    }
    if has_ctx_after {
        columns.push("context_after");
    }
    if has_deps {
        columns.push("dependencies");
    }

    // Pass 2: project each match into a positional row aligned to `columns`.
    let mut rows: Vec<Value> = Vec::new();
    for file in &results {
        let path = file.get("path").cloned().unwrap_or(Value::Null);
        let language = file.get("language").cloned().unwrap_or(Value::Null);
        let deps = file.get("dependencies").cloned().unwrap_or(Value::Null);
        let Some(matches) = file.get("matches").and_then(Value::as_array) else {
            continue;
        };
        for m in matches {
            let span = m.get("span");
            let start_line = span
                .and_then(|s| s.get("start_line"))
                .cloned()
                .unwrap_or(Value::Null);
            let end_line = span
                .and_then(|s| s.get("end_line"))
                .cloned()
                .unwrap_or(Value::Null);
            let preview = m.get("preview").cloned().unwrap_or(Value::Null);

            let mut row: Vec<Value> = vec![
                path.clone(),
                language.clone(),
                start_line,
                end_line,
                preview,
            ];
            if has_kind {
                row.push(m.get("kind").cloned().unwrap_or(Value::Null));
            }
            if has_symbol {
                row.push(m.get("symbol").cloned().unwrap_or(Value::Null));
            }
            if has_ctx_before {
                row.push(m.get("context_before").cloned().unwrap_or(Value::Null));
            }
            if has_ctx_after {
                row.push(m.get("context_after").cloned().unwrap_or(Value::Null));
            }
            if has_deps {
                row.push(deps.clone());
            }
            rows.push(Value::Array(row));
        }
    }

    obj.insert("columns".to_string(), json!(columns));
    obj.insert("rows".to_string(), Value::Array(rows));
    value
}

/// Tools whose query engine updates the index itself, alongside the search.
const ENGINE_UPDATED_TOOLS: [&str; 6] = [
    "search_code",
    "search_regex",
    "list_locations",
    "count_occurrences",
    "find_references",
    "search_ast",
];

/// Tools that never update first: the explicit run, and the explicit probe (an
/// agent asking whether the index is current gets the answer, not a repair).
const NO_UPDATE_TOOLS: [&str; 2] = ["index_project", "check_index_status"];

/// Tools whose JSON-object answer carries `status` and `can_trust_results`, added
/// here when the tool's own answer lacks them (count mode, `list_locations`,
/// `find_references`, `analyze`). Array answers (`get_dependencies` in every form,
/// `search_ast`) have no place for them.
const FRESHNESS_FIELD_TOOLS: [&str; 11] = [
    "analyze",
    "search_code",
    "search_regex",
    "list_locations",
    "count_occurrences",
    "find_references",
    "find_hotspots",
    "find_circular",
    "find_unused",
    "find_islands",
    "analyze_summary",
];

/// Add the freshness verdict to a JSON-object answer that lacks
/// `can_trust_results` (memoised, so it is the verdict the call already saw).
fn add_freshness_fields(data: &mut Value, root: &Path) {
    let Some(obj) = data.as_object_mut() else {
        return;
    };
    if obj.contains_key("can_trust_results") {
        return;
    }
    let Ok((status, trusted, warning)) =
        QueryEngine::new(CacheManager::new(root)).get_index_status()
    else {
        return;
    };
    obj.insert("status".to_string(), json!(status));
    obj.insert("can_trust_results".to_string(), json!(trusted));
    if let Some(w) = warning
        && !obj.contains_key("warning")
        && let Ok(w) = serde_json::to_value(w)
    {
        obj.insert("warning".to_string(), w);
    }
}

/// The query engine a tool searches with: with this server's update, if any.
fn engine_in(cache: CacheManager, update: Option<UpdateOptions>) -> QueryEngine {
    match update {
        Some(opts) => QueryEngine::new(cache).with_update(opts),
        None => QueryEngine::new(cache),
    }
}

fn handle_call_tool(
    params: Option<Value>,
    root: &Path,
    update: Option<UpdateOptions>,
    listing: &ToolListing,
) -> Result<Value> {
    let params = params.ok_or_else(|| anyhow::anyhow!("Missing params for tools/call"))?;

    let name = params["name"]
        .as_str()
        .ok_or_else(|| anyhow::anyhow!("Missing tool name"))?;
    let index_tool = listing.lists("index_project");
    let (data, warnings) =
        call_tool_inner(name, params["arguments"].clone(), root, update, index_tool)?;
    Ok(finish_tool_result(data, warnings))
}

/// One tool call for the CLI (`rfx refs`, `rfx query --locations`): the tool's data
/// exactly as `tools/call` returns it in `content[0].text`, with the warnings in
/// `warnings[]`. A JSON-object answer only (the tools the CLI routes here). Error
/// advice names `rfx index`.
pub fn call_tool_data(
    name: &str,
    arguments: Value,
    root: &Path,
    update: Option<UpdateOptions>,
) -> Result<Value> {
    let (mut data, warnings) = call_tool_inner(name, arguments, root, update, false)?;
    merge_warnings(&mut data, warnings);
    Ok(data)
}

/// The body of `tools/call`: the tool's data and the warnings to attach to it.
/// `index_tool`: `tools/list` shows `index_project` (else advice names `rfx index`).
fn call_tool_inner(
    name: &str,
    raw_arguments: Value,
    root: &Path,
    update: Option<UpdateOptions>,
    index_tool: bool,
) -> Result<(Value, Vec<String>)> {
    let spec = tool_spec(name).ok_or_else(|| anyhow::anyhow!("Unknown tool: {}", name))?;
    let (arguments, warnings) = normalize_arguments(name, spec, raw_arguments)?;

    // Tools that read the index without the engine bring it up to date here.
    let mut warnings = warnings;
    if let Some(opts) = update
        && !ENGINE_UPDATED_TOOLS.contains(&name)
        && !NO_UPDATE_TOOLS.contains(&name)
        && let Updated::Skipped(reason) = update_if_stale(&CacheManager::new(root), &opts)
            .map_err(|e| anyhow::anyhow!("{}", mcp_facing_message(&e, index_tool)))?
    {
        warnings.push(format!("Index not updated: {reason}"));
    }

    // Merged tools run the handler of the form they name; removed names still run.
    let handler = handler_for(name, &arguments)?;
    if let Some((_, instead)) = LEGACY_TOOLS.iter().find(|(old, _)| *old == name) {
        warnings.push(format!("`{name}` is deprecated; use {instead}"));
    }

    let mut data = with_corruption_recovery(name, root, index_tool, || {
        dispatch_tool(handler, &arguments, root, update)
    })?;
    if FRESHNESS_FIELD_TOOLS.contains(&name) {
        add_freshness_fields(&mut data, root);
    }
    if !index_tool {
        cli_index_action(&mut data);
    }
    warnings.extend(graph_warnings(handler, &arguments, root));

    Ok((data, warnings))
}

/// Point `action_required` (top level, or in the stale `warning`) at `rfx index`
/// when `tools/list` does not show `index_project`: Claude Code cannot call it.
fn cli_index_action(data: &mut Value) {
    for pointer in ["/action_required", "/warning/action_required"] {
        if let Some(action) = data.pointer_mut(pointer)
            && action == "index_project"
        {
            *action = json!("rfx index");
        }
    }
}

/// Low import-resolution warnings for the import-graph handlers: every language's for
/// the whole-graph `analyze` kinds, the file's own language's for `get_dependencies`.
/// A failure to compute them never fails the call.
fn graph_warnings(handler: &str, arguments: &Value, root: &Path) -> Vec<String> {
    let deps = DependencyIndex::new(CacheManager::new(root));
    match handler {
        "find_hotspots" | "find_circular" | "find_unused" | "find_islands" | "analyze_summary" => {
            deps.low_resolution_warnings().unwrap_or_default()
        }
        "get_dependencies" | "get_dependents" | "get_transitive_deps" => arguments["path"]
            .as_str()
            .and_then(|path| deps.graph_warnings_for(path).ok())
            .unwrap_or_default(),
        _ => Vec::new(),
    }
}

/// Every `dispatch_tool` arm (listed tools and the ones merged into them).
const HANDLERS: &[&str] = &[
    "search_code",
    "search_regex",
    "list_locations",
    "count_occurrences",
    "find_references",
    "search_ast",
    "get_dependencies",
    "get_dependents",
    "get_transitive_deps",
    "find_hotspots",
    "find_circular",
    "find_unused",
    "find_islands",
    "analyze_summary",
    "gather_context",
    "index_project",
    "check_index_status",
];

/// The `dispatch_tool` arm a call runs: `analyze` by its `kind`, `get_dependencies`
/// by `reverse` / `depth`, everything else by its own name.
fn handler_for(name: &str, arguments: &Value) -> Result<&'static str> {
    Ok(match name {
        "analyze" => match arguments["kind"].as_str() {
            Some("summary") => "analyze_summary",
            Some("hotspots") => "find_hotspots",
            Some("circular") => "find_circular",
            Some("unused") => "find_unused",
            Some("islands") => "find_islands",
            other => {
                return Err(invalid_params(format!(
                    "analyze: kind must be one of summary, hotspots, circular, unused, islands (got {})",
                    other.map_or_else(|| "nothing".to_string(), |k| format!("\"{k}\""))
                )));
            }
        },
        "get_dependencies" => {
            let reverse = arguments["reverse"].as_bool().unwrap_or(false);
            match (reverse, arguments.get("depth").filter(|d| !d.is_null())) {
                (true, Some(_)) => {
                    return Err(invalid_params(
                        "get_dependencies: reverse and depth cannot be combined".to_string(),
                    ));
                }
                (true, None) => "get_dependents",
                (false, Some(_)) => "get_transitive_deps",
                (false, None) => "get_dependencies",
            }
        }
        other => HANDLERS
            .iter()
            .copied()
            .find(|h| *h == other)
            .ok_or_else(|| anyhow::anyhow!("Unknown tool: {}", other))?,
    })
}

/// Run one tool. Every arm returns the tool's *data* (a JSON object, or a
/// plain `Value::String` for prose tools such as `gather_context`);
/// `handle_call_tool` wraps it into the MCP `content` envelope.
fn dispatch_tool(
    name: &str,
    arguments: &Value,
    root: &Path,
    update: Option<UpdateOptions>,
) -> Result<Value> {
    match name {
        "list_locations" => {
            // Location discovery tool (minimal token usage)
            let pattern = arguments["pattern"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("Missing pattern"))?
                .to_string();

            let lang = arguments["lang"].as_str().map(|s| s.to_string());
            // Substring mode. Default false = whole-identifier match (see `contains` in the schema).
            let contains = arguments["contains"].as_bool().unwrap_or(false);
            let ignore_case = arguments["ignore_case"].as_bool().unwrap_or(false);
            let include_locks = arguments["include_locks"].as_bool().unwrap_or(false);
            let include_generated = arguments["include_generated"].as_bool().unwrap_or(false);
            let file = arguments["file"].as_str().map(|s| s.to_string());
            let glob_patterns = arguments["glob"]
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(|s| s.to_string()))
                        .collect()
                })
                .unwrap_or_default();
            let exclude_patterns = arguments["exclude"]
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(|s| s.to_string()))
                        .collect()
                })
                .unwrap_or_default();
            let force = arguments["force"].as_bool().unwrap_or(false);
            let dependencies = arguments["dependencies"].as_bool().unwrap_or(false);
            let with_preview = arguments["preview"].as_bool().unwrap_or(false);

            let language = parse_language(lang);

            let filter = QueryFilter {
                language,
                kind: None,
                use_ast: false,
                use_regex: false,
                limit: None, // The tool contract is "one per match, no limit"
                symbols_mode: false,
                expand: false,
                file_pattern: file,
                exact: false,
                use_contains: contains,
                ignore_case,
                include_locks,
                include_generated,
                timeout_secs: 30,
                glob_patterns,
                exclude_patterns,
                // NOT paths_only. That mode collapses each file to its first match, so
                // the flat_map below yielded one entry per FILE while the tool
                // description promised one per MATCH (a 20-match pattern returned 8
                // entries). The response still serialises only {path, line}, so this
                // stays the cheapest tool despite returning every match.
                paths_only: false,
                offset: None,
                force,
                suppress_output: true, // MCP always returns JSON
                include_dependencies: dependencies,
                ..Default::default()
            };

            let cache = CacheManager::new(root);
            let engine = engine_in(cache, update);
            let response = engine.search_with_metadata(&pattern, filter.clone())?;

            // Return compact response (just locations + count)
            let total: usize = response.results.iter().map(|g| g.matches.len()).sum();
            let mut compact_response = json!({
                "status": response.status,
                "total_locations": total,
                "locations": locations_json(
                    &response.results,
                    with_preview,
                    grouped_locations_enabled(),
                ),
            });
            // `{path: [import, ...]}` beside `locations`, so both shapes keep theirs.
            // The engine loaded them per file; a file with no imports has none.
            if dependencies {
                let imports: serde_json::Map<String, Value> = response
                    .results
                    .iter()
                    .filter_map(|group| {
                        let deps = group.dependencies.as_ref()?;
                        Some((group.path.clone(), serde_json::to_value(deps).ok()?))
                    })
                    .collect();
                compact_response["dependencies"] = Value::Object(imports);
            }
            annotate_literal_result(&mut compact_response, &response);

            Ok(compact_response)
        }
        "count_occurrences" => {
            // Quick stats tool (minimal token usage)
            let pattern = arguments["pattern"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("Missing pattern"))?
                .to_string();

            let lang = arguments["lang"].as_str().map(|s| s.to_string());
            // Substring mode. Default false = whole-identifier match (see `contains` in the schema).
            let contains = arguments["contains"].as_bool().unwrap_or(false);
            let ignore_case = arguments["ignore_case"].as_bool().unwrap_or(false);
            let include_locks = arguments["include_locks"].as_bool().unwrap_or(false);
            let include_generated = arguments["include_generated"].as_bool().unwrap_or(false);
            let kind = arguments["kind"].as_str().map(|s| s.to_string());
            let symbols = arguments["symbols"].as_bool();
            let file = arguments["file"].as_str().map(|s| s.to_string());
            let glob_patterns = arguments["glob"]
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(|s| s.to_string()))
                        .collect()
                })
                .unwrap_or_default();
            let exclude_patterns = arguments["exclude"]
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(|s| s.to_string()))
                        .collect()
                })
                .unwrap_or_default();
            let force = arguments["force"].as_bool().unwrap_or(false);
            let dependencies = arguments["dependencies"].as_bool().unwrap_or(false);

            let language = parse_language(lang);
            let parsed_kind = parse_symbol_kind(kind);
            let symbols_mode = symbols.unwrap_or(false) || parsed_kind.is_some();

            let filter = QueryFilter {
                language,
                kind: parsed_kind,
                use_ast: false,
                use_regex: false,
                limit: None, // No limit for counting
                count_only: true,
                symbols_mode,
                expand: false,
                file_pattern: file,
                exact: false,
                use_contains: contains,
                ignore_case,
                include_locks,
                include_generated,
                timeout_secs: 30,
                glob_patterns,
                exclude_patterns,
                paths_only: false, // Need to count all occurrences
                offset: None,
                force,
                suppress_output: true, // MCP always returns JSON
                include_dependencies: dependencies,
                ..Default::default()
            };

            let cache = CacheManager::new(root);
            let engine = engine_in(cache, update);
            let response = engine.search_with_metadata(&pattern, filter.clone())?;

            // Count unique files
            use std::collections::HashSet;
            let unique_files: HashSet<String> =
                response.results.iter().map(|fg| fg.path.clone()).collect();

            // Return minimal stats
            let mut stats = json!({
                "status": response.status,
                "pattern": pattern,
                "total": exact_total_or_count(&response),
                "files": response.file_count.unwrap_or(unique_files.len())
            });
            annotate_literal_result(&mut stats, &response);

            Ok(stats)
        }
        "search_code" => {
            let pattern = arguments["pattern"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("Missing pattern"))?
                .to_string();

            let lang = arguments["lang"].as_str().map(|s| s.to_string());
            // A regex is already a substring search, so `contains` adds nothing to it.
            let regex = arguments["regex"].as_bool().unwrap_or(false);
            // Substring mode. Default false = whole-identifier match (see `contains` in the schema).
            let contains = arguments["contains"].as_bool().unwrap_or(false) && !regex;
            let ignore_case = arguments["ignore_case"].as_bool().unwrap_or(false);
            let include_locks = arguments["include_locks"].as_bool().unwrap_or(false);
            let include_generated = arguments["include_generated"].as_bool().unwrap_or(false);
            let kind = arguments["kind"].as_str().map(|s| s.to_string());
            let symbols = arguments["symbols"].as_bool();
            let exact = arguments["exact"].as_bool();
            let file = arguments["file"].as_str().map(|s| s.to_string());
            let limit = arguments["limit"].as_u64().map(|n| n as usize);
            let expand = arguments["expand"].as_bool();
            let glob_patterns: Vec<String> = arguments["glob"]
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(|s| s.to_string()))
                        .collect()
                })
                .unwrap_or_default();
            let exclude_patterns = arguments["exclude"]
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(|s| s.to_string()))
                        .collect()
                })
                .unwrap_or_default();
            let paths_only = arguments["paths"].as_bool().unwrap_or(false);
            let force = arguments["force"].as_bool().unwrap_or(false);
            let dependencies = arguments["dependencies"].as_bool().unwrap_or(false);
            let preview_length = arguments["preview_length"]
                .as_u64()
                .map(|n| n as usize)
                .unwrap_or(DEFAULT_MCP_PREVIEW_LENGTH);

            let language = parse_language(lang.clone());

            let parsed_kind = parse_symbol_kind(kind);
            let symbols_mode = symbols.unwrap_or(false) || parsed_kind.is_some();

            let offset = arguments["offset"].as_u64().map(|n| n as usize);

            // Smart limit handling:
            // 1. If --paths is set and user didn't specify limit: no limit (None)
            // 2. If user specified limit: use that value, capped at 500
            // 3. Otherwise: use the agent-oriented default (REF-191) so find-all
            //    tasks come back in one call instead of paginating.
            let final_limit = if paths_only && limit.is_none() {
                None // --paths without explicit limit means no limit
            } else if let Some(user_limit) = limit {
                Some(user_limit.min(500)) // Use user-specified limit, capped at 500
            } else {
                Some(DEFAULT_MCP_RESULT_LIMIT)
            };

            let mode = arguments["mode"].as_str().unwrap_or("list");

            // Count mode: run query but return only the total match count.
            // Skips preview truncation and full result serialization for speed.
            if mode == "count" {
                let count_filter = QueryFilter {
                    language,
                    kind: parsed_kind,
                    use_ast: false,
                    use_regex: regex,
                    limit: None, // count everything
                    count_only: true,
                    symbols_mode,
                    expand: false,
                    file_pattern: file,
                    exact: exact.unwrap_or(false),
                    use_contains: contains,
                    ignore_case,
                    include_locks,
                    include_generated,
                    timeout_secs: 30,
                    glob_patterns,
                    exclude_patterns,
                    paths_only: false,
                    offset: None,
                    force,
                    suppress_output: true,
                    include_dependencies: false,
                    ..Default::default()
                };
                let cache = CacheManager::new(root);
                let engine = engine_in(cache, update);
                let response = engine.search_with_metadata(&pattern, count_filter.clone())?;
                let mut result =
                    json!({"count": exact_total_or_count(&response), "pattern": pattern});
                if let Some(files) = response.file_count {
                    result["files"] = json!(files);
                }
                annotate_literal_result(&mut result, &response);
                return Ok(result);
            }

            let filter = QueryFilter {
                language,
                kind: parsed_kind,
                use_ast: false,
                use_regex: regex,
                limit: final_limit,
                symbols_mode,
                expand: expand.unwrap_or(false),
                file_pattern: file,
                exact: exact.unwrap_or(false),
                use_contains: contains,
                ignore_case,
                include_locks,
                include_generated,
                timeout_secs: 30, // Default 30 second timeout for MCP queries
                glob_patterns: glob_patterns.clone(),
                exclude_patterns,
                paths_only,
                offset,
                force,
                suppress_output: true, // MCP always returns JSON
                include_dependencies: dependencies,
                collect_timings: timing_enabled(),
                ..Default::default()
            };

            let cache = CacheManager::new(root);
            let engine = engine_in(cache, update);
            let mut response = engine.search_with_metadata(&pattern, filter.clone())?;

            if paths_only {
                return Ok(paths_only_result(&response));
            }

            // Apply preview truncation for token efficiency
            for file_group in response.results.iter_mut() {
                for m in file_group.matches.iter_mut() {
                    m.preview = crate::cli::truncate_preview(&m.preview, preview_length);
                }
            }

            // Calculate result count for AI instruction
            let result_count: usize = response.results.iter().map(|fg| fg.matches.len()).sum();

            // Generate AI instruction (MCP always uses AI mode)
            response.ai_instruction = crate::query::generate_ai_instruction(
                result_count,
                response.pagination.best_total(),
                response.pagination.has_more,
                symbols_mode,
                paths_only,
                false, // use_ast
                regex,
                language.is_some(),
                !glob_patterns.is_empty(),
                exact.unwrap_or(false),
            );

            // Extract pagination scalars before consuming response (REF-185)
            let has_more = response.pagination.has_more;
            let total_count = response.pagination.total;
            let total_is_exact = response.pagination.total_is_exact;
            let approx_total = response.pagination.approx_total;
            let engine_warnings = response.warnings.clone();
            let engine_hint = response.hint.clone();
            let engine_reason = response.excluded_reason;
            let engine_excluded = response.excluded_by_default;

            let mut response_val = serde_json::to_value(response)?;
            if let serde_json::Value::Object(ref mut map) = response_val {
                map.insert("has_more".to_string(), json!(has_more));
                map.insert("total_count".to_string(), json!(total_count));
                map.insert("total_is_exact".to_string(), json!(total_is_exact));
                if let Some(approx) = approx_total {
                    map.insert("approx_total".to_string(), json!(approx));
                }
                map.insert("returned_count".to_string(), json!(result_count));
            }

            // REF-209: emit the token-efficient columnar shape by default; the
            // env toggle restores the legacy results[] array for compatibility.
            if columnar_enabled() {
                response_val = to_columnar(response_val);
            }

            // Applied after the columnar reshape so the hint survives both shapes.
            annotate_literal_fields(
                &mut response_val,
                &engine_warnings,
                engine_hint.as_deref(),
                engine_reason,
                engine_excluded,
            );

            Ok(response_val)
        }
        "search_regex" => {
            // Unlisted since 2026-10-30: the same search as search_code with regex:true.
            let mut arguments = arguments.clone();
            arguments["regex"] = json!(true);
            dispatch_tool("search_code", &arguments, root, update)
        }
        "search_ast" => {
            // AST pattern (Tree-sitter S-expression)
            let ast_pattern = arguments["pattern"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("Missing pattern (AST S-expression)"))?
                .to_string();

            let lang_str = arguments["lang"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("Missing lang (required for AST queries)"))?
                .to_string();

            let file = arguments["file"].as_str().map(|s| s.to_string());
            let limit = arguments["limit"].as_u64().map(|n| n as usize);
            let glob_patterns: Vec<String> = arguments["glob"]
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(|s| s.to_string()))
                        .collect()
                })
                .unwrap_or_default();
            let exclude_patterns: Vec<String> = arguments["exclude"]
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(|s| s.to_string()))
                        .collect()
                })
                .unwrap_or_default();
            let paths_only = arguments["paths"].as_bool().unwrap_or(false);
            let force = arguments["force"].as_bool().unwrap_or(false);
            let dependencies = arguments["dependencies"].as_bool().unwrap_or(false);

            let language = parse_language(Some(lang_str.clone())).ok_or_else(|| {
                anyhow::anyhow!("Invalid or unsupported language for AST queries")
            })?;

            // Reject the text tier explicitly rather than letting it fall through to
            // the grammar loader's generic error. There is no grammar, by design.
            if language.is_text() || language.is_excluded_by_default() {
                anyhow::bail!(
                    "lang \"{}\" is the plain-text tier (docs, config, templates, lock and \
                     generated files). These files are trigram-indexed only and have no AST. \
                     Use search_code on them instead.",
                    lang_str
                );
            }

            // Warn if glob patterns are not provided (performance issue)
            if glob_patterns.is_empty() && exclude_patterns.is_empty() {
                log::warn!(
                    "⚠️  AST query without glob patterns will scan the ENTIRE codebase. This may take 2-10+ seconds."
                );
                log::warn!(
                    "    Strongly recommend using glob patterns, e.g., glob=['src/**/*.rs']"
                );
            }

            let offset = arguments["offset"].as_u64().map(|n| n as usize);

            // Smart limit handling (same as search_code)
            let final_limit = if paths_only && limit.is_none() {
                None // --paths without explicit limit means no limit
            } else if let Some(user_limit) = limit {
                Some(user_limit) // Use user-specified limit
            } else {
                Some(100) // Default: limit to 100 results for token efficiency
            };

            let filter = QueryFilter {
                language: Some(language),
                kind: None,
                use_ast: true,
                use_regex: false,
                limit: final_limit,
                symbols_mode: false,
                expand: false,
                file_pattern: file,
                exact: false,
                use_contains: false,
                timeout_secs: 60, // Longer timeout for AST queries (they're slow)
                glob_patterns,
                exclude_patterns,
                paths_only,
                offset,
                force,
                suppress_output: true, // MCP always returns JSON
                include_dependencies: dependencies,
                ..Default::default()
            };

            let cache = CacheManager::new(root);
            let engine = engine_in(cache, update);

            // Use the new search_ast_all_files method (no trigram filtering)
            let mut results = engine.search_ast_all_files(&ast_pattern, filter)?;

            // Apply preview truncation for token efficiency
            for result in &mut results {
                result.preview =
                    crate::cli::truncate_preview(&result.preview, DEFAULT_MCP_PREVIEW_LENGTH);
            }

            Ok(serde_json::to_value(&results)?)
        }
        "index_project" => {
            let force = arguments["force"].as_bool().unwrap_or(false);
            let lang_filters: Vec<Language> = arguments["languages"]
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str())
                        .filter_map(|s| parse_language(Some(s.to_string())))
                        .collect()
                })
                .unwrap_or_default();

            let stats = rebuild_index(root, force, lang_filters)?;

            Ok(serde_json::to_value(&stats)?)
        }
        "get_dependencies" => {
            let path = arguments["path"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("Missing path"))?
                .to_string();

            let cache = CacheManager::new(root);
            let deps_index = DependencyIndex::new(cache);

            // Fuzzy path matching
            let file_id = deps_index
                .get_file_id_by_path(&path)?
                .ok_or_else(|| anyhow::anyhow!("File '{}' not found in index", path))?;

            let dependencies = deps_index.get_dependencies_info(file_id)?;

            Ok(serde_json::to_value(&dependencies)?)
        }
        "get_dependents" => {
            let path = arguments["path"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("Missing path"))?
                .to_string();

            let cache = CacheManager::new(root);
            let deps_index = DependencyIndex::new(cache);

            // Fuzzy path matching
            let file_id = deps_index
                .get_file_id_by_path(&path)?
                .ok_or_else(|| anyhow::anyhow!("File '{}' not found in index", path))?;

            let dependents = deps_index.get_dependents(file_id)?;
            let paths = deps_index.get_file_paths(&dependents)?;

            // Convert to array of paths
            let path_list: Vec<String> = dependents
                .iter()
                .filter_map(|id| paths.get(id).cloned())
                .collect();

            Ok(serde_json::to_value(&path_list)?)
        }
        "get_transitive_deps" => {
            let path = arguments["path"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("Missing path"))?
                .to_string();

            let depth = arguments["depth"].as_u64().map(|n| n as usize).unwrap_or(3); // Default depth of 3

            let cache = CacheManager::new(root);
            let deps_index = DependencyIndex::new(cache);

            // Fuzzy path matching
            let file_id = deps_index
                .get_file_id_by_path(&path)?
                .ok_or_else(|| anyhow::anyhow!("File '{}' not found in index", path))?;

            let transitive = deps_index.get_transitive_deps_ordered(file_id, depth)?;

            // Get paths for all file IDs
            let file_ids: Vec<i64> = transitive.iter().map(|&(id, _)| id).collect();
            let paths = deps_index.get_file_paths(&file_ids)?;

            // Build result with path → depth mapping, by depth then walk order
            let result: Vec<serde_json::Value> = transitive
                .iter()
                .filter_map(|(id, depth)| {
                    paths.get(id).map(|path| {
                        json!({
                            "path": path,
                            "depth": depth
                        })
                    })
                })
                .collect();

            Ok(serde_json::to_value(&result)?)
        }
        "find_hotspots" => {
            let limit = arguments["limit"].as_u64().map(|n| n as usize);
            let offset = arguments["offset"].as_u64().map(|n| n as usize);
            let min_dependents = arguments["min_dependents"]
                .as_u64()
                .map(|n| n as usize)
                .unwrap_or(2);
            let sort = arguments["sort"].as_str().map(|s| s.to_string());

            let cache = CacheManager::new(root);
            let deps_index = DependencyIndex::new(cache);

            // Get all hotspots first (without limit) to track total count
            let mut all_hotspots = deps_index.find_hotspots(None, min_dependents)?;

            // Apply sorting (default: descending - most imports first)
            let sort_order = sort.as_deref().unwrap_or("desc");
            match sort_order {
                "asc" => {
                    // Ascending: least imports first
                    all_hotspots.sort_by_key(|a| a.1);
                }
                "desc" => {
                    // Descending: most imports first (default)
                    all_hotspots.sort_by_key(|a| std::cmp::Reverse(a.1));
                }
                _ => {
                    return Err(anyhow::anyhow!(
                        "Invalid sort order '{}'. Supported: asc, desc",
                        sort_order
                    ));
                }
            }

            let total_count = all_hotspots.len();

            // Apply offset pagination
            let offset_val = offset.unwrap_or(0);
            let mut hotspots: Vec<_> = all_hotspots.into_iter().skip(offset_val).collect();

            // Apply limit (default 200)
            let limit_val = limit.unwrap_or(200);
            hotspots.truncate(limit_val);

            let count = hotspots.len();
            let has_more = offset_val + count < total_count;

            // Get paths for all file IDs
            let file_ids: Vec<i64> = hotspots.iter().map(|(id, _)| *id).collect();
            let paths = deps_index.get_file_paths(&file_ids)?;

            // Build result with path + import_count (no file_id)
            let results: Vec<serde_json::Value> = hotspots
                .iter()
                .filter_map(|(id, import_count)| {
                    paths.get(id).map(|path| {
                        json!({
                            "path": path,
                            "import_count": import_count,
                        })
                    })
                })
                .collect();

            let response = json!({
                "pagination": {
                    "total": total_count,
                    "count": count,
                    "offset": offset_val,
                    "limit": limit_val,
                    "has_more": has_more,
                },
                "results": results,
            });

            Ok(response)
        }
        "find_circular" => {
            let limit = arguments["limit"].as_u64().map(|n| n as usize);
            let offset = arguments["offset"].as_u64().map(|n| n as usize);
            let sort = arguments["sort"].as_str().map(|s| s.to_string());

            let cache = CacheManager::new(root);
            let deps_index = DependencyIndex::new(cache);

            let mut all_cycles = deps_index.detect_circular_dependencies()?;

            // Apply sorting (default: descending - longest cycles first)
            let sort_order = sort.as_deref().unwrap_or("desc");
            match sort_order {
                "asc" => {
                    // Ascending: shortest cycles first
                    all_cycles.sort_by_key(|cycle| cycle.len());
                }
                "desc" => {
                    // Descending: longest cycles first (default)
                    all_cycles.sort_by_key(|cycle| std::cmp::Reverse(cycle.len()));
                }
                _ => {
                    return Err(anyhow::anyhow!(
                        "Invalid sort order '{}'. Supported: asc, desc",
                        sort_order
                    ));
                }
            }

            let total_count = all_cycles.len();

            // Apply offset pagination
            let offset_val = offset.unwrap_or(0);
            let mut cycles: Vec<_> = all_cycles.into_iter().skip(offset_val).collect();

            // Apply limit (default 200)
            let limit_val = limit.unwrap_or(200);
            cycles.truncate(limit_val);

            let count = cycles.len();
            let has_more = offset_val + count < total_count;

            // Convert cycles to paths (without file_ids)
            let file_ids: Vec<i64> = cycles.iter().flat_map(|c| c.iter()).copied().collect();
            let paths = deps_index.get_file_paths(&file_ids)?;

            let results: Vec<serde_json::Value> = cycles
                .iter()
                .map(|cycle| {
                    let cycle_paths: Vec<_> = cycle
                        .iter()
                        .filter_map(|id| paths.get(id).cloned())
                        .collect();
                    json!({
                        "paths": cycle_paths,
                    })
                })
                .collect();

            let response = json!({
                "pagination": {
                    "total": total_count,
                    "count": count,
                    "offset": offset_val,
                    "limit": limit_val,
                    "has_more": has_more,
                },
                "results": results,
            });

            Ok(response)
        }
        "find_unused" => {
            let limit = arguments["limit"].as_u64().map(|n| n as usize);
            let offset = arguments["offset"].as_u64().map(|n| n as usize);

            let cache = CacheManager::new(root);
            let deps_index = DependencyIndex::new(cache);

            let all_unused = deps_index.find_unused_files()?;
            let total_count = all_unused.len();

            // Apply offset pagination
            let offset_val = offset.unwrap_or(0);
            let mut unused: Vec<_> = all_unused.into_iter().skip(offset_val).collect();

            // Apply limit (default 200)
            let limit_val = limit.unwrap_or(200);
            unused.truncate(limit_val);

            let count = unused.len();
            let has_more = offset_val + count < total_count;

            // Get paths for all unused file IDs
            let paths = deps_index.get_file_paths(&unused)?;

            // Build result (flat array of path strings)
            let results: Vec<String> = unused
                .iter()
                .filter_map(|id| paths.get(id).cloned())
                .collect();

            let response = json!({
                "pagination": {
                    "total": total_count,
                    "count": count,
                    "offset": offset_val,
                    "limit": limit_val,
                    "has_more": has_more,
                },
                "results": results,
            });

            Ok(response)
        }
        "find_islands" => {
            let limit = arguments["limit"].as_u64().map(|n| n as usize);
            let offset = arguments["offset"].as_u64().map(|n| n as usize);
            let min_island_size = arguments["min_island_size"]
                .as_u64()
                .map(|n| n as usize)
                .unwrap_or(2);
            let max_island_size = arguments["max_island_size"].as_u64().map(|n| n as usize);
            let sort = arguments["sort"].as_str().map(|s| s.to_string());

            let cache = CacheManager::new(root);
            let deps_index = DependencyIndex::new(cache);

            let all_islands = deps_index.find_islands()?;
            let total_components = all_islands.len();

            // Get total file count for percentage calculation
            let total_files = deps_index.get_cache().stats()?.total_files;

            // Calculate max_island_size default: min of 500 or 50% of total files
            let max_size = max_island_size.unwrap_or_else(|| {
                let fifty_percent = (total_files as f64 * 0.5) as usize;
                fifty_percent.min(500)
            });

            // Filter islands by size
            let mut islands: Vec<_> = all_islands
                .into_iter()
                .filter(|island| {
                    let size = island.len();
                    size >= min_island_size && size <= max_size
                })
                .collect();

            // Apply sorting (default: descending - largest islands first)
            let sort_order = sort.as_deref().unwrap_or("desc");
            match sort_order {
                "asc" => {
                    // Ascending: smallest islands first
                    islands.sort_by_key(|island| island.len());
                }
                "desc" => {
                    // Descending: largest islands first (default)
                    islands.sort_by_key(|island| std::cmp::Reverse(island.len()));
                }
                _ => {
                    return Err(anyhow::anyhow!(
                        "Invalid sort order '{}'. Supported: asc, desc",
                        sort_order
                    ));
                }
            }

            let _filtered_count = total_components - islands.len();
            let total_after_filter = islands.len();

            // Apply offset pagination
            let offset_val = offset.unwrap_or(0);
            if offset_val > 0 && offset_val < islands.len() {
                islands = islands.into_iter().skip(offset_val).collect();
            } else if offset_val >= islands.len() {
                islands.clear();
            }

            // Apply limit (default 200)
            let limit_val = limit.unwrap_or(200);
            islands.truncate(limit_val);

            let count = islands.len();
            let has_more = offset_val + count < total_after_filter;

            // Get all file IDs from all islands
            let file_ids: Vec<i64> = islands
                .iter()
                .flat_map(|island| island.iter())
                .copied()
                .collect();
            let paths = deps_index.get_file_paths(&file_ids)?;

            // Build result (array of islands with paths, no file_ids)
            let results: Vec<serde_json::Value> = islands
                .iter()
                .enumerate()
                .map(|(idx, island)| {
                    let island_paths: Vec<_> = island
                        .iter()
                        .filter_map(|id| paths.get(id).cloned())
                        .collect();
                    json!({
                        "island_id": idx + 1,
                        "size": island.len(),
                        "paths": island_paths,
                    })
                })
                .collect();

            let response = json!({
                "pagination": {
                    "total": total_after_filter,
                    "count": count,
                    "offset": offset_val,
                    "limit": limit_val,
                    "has_more": has_more,
                },
                "results": results,
            });

            Ok(response)
        }
        "analyze_summary" => {
            let min_dependents = arguments["min_dependents"]
                .as_u64()
                .map(|n| n as usize)
                .unwrap_or(2);

            let cache = CacheManager::new(root);
            let deps_index = DependencyIndex::new(cache);

            let cycles = deps_index.detect_circular_dependencies()?;
            let hotspots = deps_index.find_hotspots(None, min_dependents)?;
            let unused = deps_index.find_unused_files()?;
            let all_islands = deps_index.find_islands()?;

            let mut summary = json!({
                "circular_dependencies": cycles.len(),
                "hotspots": hotspots.len(),
                "unused_files": unused.len(),
                "islands": all_islands.len(),
                "min_dependents": min_dependents,
            });
            // Searchable, but left out of every count above (`crate::vendor`)
            let vendored = deps_index.vendored_file_count()?;
            if vendored > 0 {
                summary["vendored_files"] = json!(vendored);
            }

            Ok(summary)
        }
        "gather_context" => {
            // Parse optional parameters
            let structure = arguments["structure"].as_bool().unwrap_or(false);
            let file_types = arguments["file_types"].as_bool().unwrap_or(false);
            let project_type = arguments["project_type"].as_bool().unwrap_or(false);
            let framework = arguments["framework"].as_bool().unwrap_or(false);
            let entry_points = arguments["entry_points"].as_bool().unwrap_or(false);
            let test_layout = arguments["test_layout"].as_bool().unwrap_or(false);
            let config_files = arguments["config_files"].as_bool().unwrap_or(false);
            let depth = arguments["depth"].as_u64().map(|n| n as usize).unwrap_or(2);
            let path = arguments["path"].as_str().map(|s| s.to_string());

            // Build context options
            let mut opts = crate::context::ContextOptions {
                structure,
                path,
                file_types,
                project_type,
                framework,
                entry_points,
                test_layout,
                config_files,
                depth,
                json: false, // MCP always returns text format
            };

            // If no context flags specified, return minimal orientation context only.
            // Requesting all types by default floods agent context windows (2000-5000 tokens).
            let no_flags_set = opts.is_empty();
            if no_flags_set {
                opts.project_type = true;
                opts.entry_points = true;
            }

            let cache = CacheManager::new(root);
            let context = crate::context::generate_context(&cache, &opts)?;

            let hint = if no_flags_set {
                "\n\n---\nHint: this is the minimal orientation view. Pass any combination of these flags for more detail: structure, file_types, framework, test_layout, config_files."
            } else {
                ""
            };

            // gather_context returns human-readable prose, not JSON. Running it
            // through make_tool_result would JSON-encode (quote + escape) the text
            // and change content[text]; instead keep content[text] as the raw
            // string (REF-215: content[text] only, no structuredContent).
            let context_text = format!("{}{}", context, hint);
            Ok(Value::String(context_text))
        }
        "check_index_status" => {
            let cache = CacheManager::new(root);

            if !cache.exists() {
                let result = json!({
                    "status": "missing",
                    "action_required": "index_project"
                });
                return Ok(result);
            }

            let engine = engine_in(cache, update);
            // This is the explicit probe. An agent that asks whether the index is
            // current must never be answered from the freshness memo.
            let report = engine.fresh_index_report()?;

            let status_str = match report.status {
                IndexStatus::Fresh => "fresh",
                IndexStatus::Stale => "stale",
            };

            let mut result = if let Some(w) = report.warning {
                let mut obj = json!({
                    "status": status_str,
                    "can_trust_results": report.can_trust_results,
                    "reason": w.reason,
                    // Name the MCP tool, not the CLI. An agent cannot run `rfx index`.
                    "action_required": w.action_required
                });
                for (key, list) in [
                    ("files_modified", w.files_modified),
                    ("files_added", w.files_added),
                    ("files_deleted", w.files_deleted),
                ] {
                    if let Some(paths) = list {
                        obj[key] = json!(paths);
                    }
                }
                if let Some(n) = w.changed_count {
                    obj["changed_count"] = json!(n);
                }
                if w.truncated {
                    obj["truncated"] = json!(true);
                }
                obj
            } else {
                json!({ "status": status_str, "can_trust_results": report.can_trust_results })
            };
            // Branch and commit context for humans. Present even when fresh: since
            // 2.0.0 the indexed commit differing from HEAD is not staleness.
            if let Some(details) = report.details {
                result["details"] = serde_json::to_value(details)?;
            }

            Ok(result)
        }
        "find_references" => {
            let pattern = arguments["pattern"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("Missing pattern"))?
                .to_string();

            let lang = arguments["lang"].as_str().map(|s| s.to_string());
            // Substring mode. Default false = whole-identifier match (see `contains` in the schema).
            let contains = arguments["contains"].as_bool().unwrap_or(false);
            let ignore_case = arguments["ignore_case"].as_bool().unwrap_or(false);
            let kind = arguments["kind"].as_str().map(|s| s.to_string());
            let limit = arguments["limit"].as_u64().map(|n| n as usize);
            let offset = arguments["offset"].as_u64().map(|n| n as usize);
            let glob_patterns: Vec<String> = arguments["glob"]
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(|s| s.to_string()))
                        .collect()
                })
                .unwrap_or_default();
            let exclude_patterns: Vec<String> = arguments["exclude"]
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(|s| s.to_string()))
                        .collect()
                })
                .unwrap_or_default();
            // A 2-character name (`rt`, `ok`) is a whole-identifier scan: plain search
            // runs it with a warning, so the definition lookup must not refuse it.
            let force =
                arguments["force"].as_bool().unwrap_or(false) || pattern.chars().count() < 3;
            let include_strings = arguments["include_strings"].as_bool().unwrap_or(false);
            // `at: "path:line"`: keep only the uses of THE function defined there
            // (`bind.rs`); every use is checked, so paging does not apply.
            let at = arguments["at"].as_str().map(|s| s.to_string());
            // `tests: true`: the uses inside test functions; with `at`, the walk from
            // that function up to the tests (`walk_tests`).
            let tests = arguments["tests"].as_bool().unwrap_or(false);

            let language = parse_language(lang);
            let parsed_kind = parse_symbol_kind(kind);

            let mode = arguments["mode"].as_str().unwrap_or("list");

            // Count mode: skip the definition lookup and just count textual references.
            if mode == "count" && at.is_none() {
                let count_filter = QueryFilter {
                    language,
                    kind: None,
                    use_ast: false,
                    use_regex: false,
                    limit: None, // count everything
                    // The count-only fast path returns totals and NO rows. The
                    // string/comment filter below needs rows, so it may only run
                    // when that filter is off; otherwise every count was 0.
                    count_only: include_strings,
                    symbols_mode: false,
                    expand: false,
                    file_pattern: None,
                    exact: false,
                    use_contains: contains,
                    ignore_case,
                    // Code only. The reference search is a plain trigram scan, and
                    // `is_in_string_or_comment` returns false for the text tier (no line
                    // filter exists for markdown), so a mention in a changelog would
                    // otherwise be reported as a call site.
                    exclude_text: true,
                    timeout_secs: 30,
                    glob_patterns,
                    exclude_patterns,
                    paths_only: false,
                    offset: None,
                    force,
                    suppress_output: true,
                    include_dependencies: false,
                    ..Default::default()
                };
                let cache = CacheManager::new(root);
                let engine = engine_in(cache, update);
                let response = engine.search_with_metadata(&pattern, count_filter.clone())?;

                // `include_strings` must mean the same thing in count mode as in list
                // mode. It previously returned `pagination.total`, which is the raw
                // engine total, so include_strings:true and :false gave the SAME number
                // even when many hits were in string literals and doc comments.
                let count = if include_strings {
                    exact_total_or_count(&response)
                } else {
                    let pat = pattern.as_str();
                    response
                        .results
                        .iter()
                        .map(|fg| {
                            let file = file_regions(root, fg);
                            fg.matches
                                .iter()
                                .filter(|m| {
                                    !reference_is_non_code(
                                        file.as_ref(),
                                        fg.language,
                                        m,
                                        pat,
                                        !contains,
                                    )
                                })
                                .count()
                        })
                        .sum()
                };

                let mut result = json!({"count": count, "pattern": pattern});
                annotate_literal_result(&mut result, &response);
                return Ok(result);
            }

            // Search 1: Find symbol definition (symbols_mode=true, small cap)
            let def_filter = QueryFilter {
                language,
                kind: parsed_kind,
                use_ast: false,
                use_regex: false,
                // Room to see every function with this name (`definitions` below).
                limit: Some(20),
                symbols_mode: true,
                expand: false,
                file_pattern: None,
                exact: false,
                use_contains: contains,
                ignore_case,
                // Code only. The reference search is a plain trigram scan, and
                // `is_in_string_or_comment` returns false for the text tier (no line
                // filter exists for markdown), so a mention in a changelog would
                // otherwise be reported as a call site.
                exclude_text: true,
                timeout_secs: 30,
                glob_patterns: glob_patterns.clone(),
                exclude_patterns: exclude_patterns.clone(),
                paths_only: false,
                offset: None,
                force,
                suppress_output: true,
                include_dependencies: false,
                ..Default::default()
            };

            let cache = CacheManager::new(root);
            let engine = engine_in(cache, update);
            let def_response = engine.search_with_metadata(&pattern, def_filter)?;

            // Extract first definition as a compact object (reuse MatchResult's Serialize impl)
            let definition: Option<serde_json::Value> =
                def_response.results.first().and_then(|fg| {
                    fg.matches.first().map(|m| {
                        let mut def_obj = serde_json::to_value(m).unwrap_or(json!({}));
                        if let serde_json::Value::Object(ref mut map) = def_obj {
                            map.insert("path".to_string(), json!(fg.path.clone()));
                            // Truncate preview if present
                            if let Some(preview) = map.get("preview").and_then(|v| v.as_str()) {
                                let truncated = crate::cli::truncate_preview(
                                    preview,
                                    DEFAULT_MCP_PREVIEW_LENGTH,
                                );
                                map.insert("preview".to_string(), json!(truncated));
                            }
                        }
                        def_obj
                    })
                });

            // Every function or method with exactly this name. A name search mixes
            // their uses: tokio has three `waker_ref` functions.
            let mut definitions: Vec<serde_json::Value> = Vec::new();
            let mut rust_definitions = 0usize;
            for fg in &def_response.results {
                for m in &fg.matches {
                    if matches!(m.kind, SymbolKind::Function | SymbolKind::Method)
                        && m.symbol.as_deref() == Some(pattern.as_str())
                    {
                        if fg.language == Language::Rust {
                            rust_definitions += 1;
                        }
                        definitions.push(json!({
                            "path": fg.path,
                            "line": m.span.start_line,
                            "kind": m.kind,
                        }));
                    }
                }
            }

            // Search 2: Find all textual references (symbols_mode=false)
            let ref_filter = QueryFilter {
                language,
                kind: None,
                use_ast: false,
                use_regex: false,
                // REF-191: default to the one-call page size so "find all callers"
                // returns the full set instead of paginating at 50.
                limit: if at.is_some() || tests {
                    None
                } else {
                    limit.map(|l| l.min(500)).or(Some(DEFAULT_MCP_RESULT_LIMIT))
                },
                symbols_mode: false,
                expand: false,
                file_pattern: None,
                exact: false,
                use_contains: contains,
                ignore_case,
                // Code only. The reference search is a plain trigram scan, and
                // `is_in_string_or_comment` returns false for the text tier (no line
                // filter exists for markdown), so a mention in a changelog would
                // otherwise be reported as a call site.
                exclude_text: true,
                timeout_secs: 30,
                glob_patterns,
                exclude_patterns,
                paths_only: false,
                offset: if at.is_some() || tests { None } else { offset },
                force,
                suppress_output: true,
                include_dependencies: false,
                // `total_references` is documented as the full count of call sites,
                // so this search verifies every candidate even though it pages.
                require_exact_total: true,
                ..Default::default()
            };

            let ref_response = engine.search_with_metadata(&pattern, ref_filter.clone())?;

            // Flatten references to compact {path, line, preview} array,
            // excluding matches inside string literals or comments (unless include_strings).
            let mut references =
                code_rows(root, &ref_response, &pattern, include_strings, contains);

            if let Some(at) = &at
                && tests
            {
                let mut response =
                    walk_tests(root, at, &pattern, &engine, &ref_filter, include_strings)?;
                response["status"] = json!(ref_response.status);
                annotate_literal_fields(
                    &mut response,
                    &ref_response.warnings,
                    ref_response.hint.as_deref(),
                    ref_response.excluded_reason,
                    ref_response.excluded_by_default,
                );
                return Ok(response);
            }
            if let Some(at) = &at {
                let mut response = bind_references(root, at, &pattern, &references, &engine)?;
                response["status"] = json!(ref_response.status);
                if mode == "count" {
                    let count = response["references"].as_array().map_or(0, |r| r.len());
                    let mut result = json!({"count": count, "pattern": pattern, "at": at});
                    annotate_literal_result(&mut result, &ref_response);
                    return Ok(result);
                }
                annotate_literal_fields(
                    &mut response,
                    &ref_response.warnings,
                    ref_response.hint.as_deref(),
                    ref_response.excluded_reason,
                    ref_response.excluded_by_default,
                );
                return Ok(response);
            }

            // The function each use is in (Rust: the syntax tree), so an agent does not
            // read the file to find the caller.
            let lines: Vec<(String, usize)> = references
                .iter()
                .filter_map(|r| {
                    Some((
                        r["path"].as_str()?.to_string(),
                        r["line"].as_u64()? as usize,
                    ))
                })
                .collect();
            for (r, f) in references
                .iter_mut()
                .zip(crate::bind::enclosing_fns(root, &pattern, &lines))
            {
                if let Some(c) = f.caller {
                    r["in"] = json!(c);
                }
                if let Some(l) = f.caller_line {
                    r["in_line"] = json!(l);
                }
                if f.caller_test {
                    r["in_test"] = json!(true);
                }
                // A definition the symbol cache missed (inside `cfg_rt! { … }`).
                if let Some(kind) = f.defines {
                    let path = r["path"].clone();
                    let line = r["line"].as_u64().unwrap_or(0);
                    let known = definitions.iter().any(|d| {
                        d["path"] == path
                            && d["line"]
                                .as_u64()
                                .is_some_and(|l| l <= line && line <= l + 3)
                    });
                    if !known {
                        rust_definitions += 1;
                        definitions.push(json!({"path": path, "line": line, "kind": kind}));
                    }
                }
            }
            definitions.sort_by(|a, b| {
                (a["path"].as_str(), a["line"].as_u64())
                    .cmp(&(b["path"].as_str(), b["line"].as_u64()))
            });

            // Count consistency. These were three different numbers reported under
            // names that all read like "total", which looked like an off-by-one:
            // pagination.total 25 / total_references 24 / returned_count 24.
            //
            // One meaning each, and the gap is now named instead of implied:
            //   pagination.total  — raw engine total, BEFORE string/comment filtering.
            //                       This is the space `offset` indexes into, so it must
            //                       stay pre-filter or pagination breaks.
            //   returned_count    — references actually in this page, after filtering.
            //   filtered_out      — how many this page dropped. The missing number.
            //   total_references  — kept as an alias of pagination.total for callers
            //                       that already read it.
            let page_matches: usize = ref_response.results.iter().map(|fg| fg.matches.len()).sum();
            let filtered_out = page_matches.saturating_sub(references.len());
            // `tests`: keep the uses inside test functions; the rest are counted.
            let not_in_tests = if tests {
                let before = references.len();
                references.retain(|r| r["in_test"] == json!(true));
                Some(before - references.len())
            } else {
                None
            };
            let returned_count = references.len();
            let total_references = ref_response.pagination.total;
            let has_more = ref_response.pagination.has_more;
            // Plus what only the definition search knows (Swift has no symbols), once.
            let mut engine_warnings = ref_response.warnings.clone();
            for w in &def_response.warnings {
                if !engine_warnings.contains(w) {
                    engine_warnings.push(w.clone());
                }
            }
            let engine_hint = ref_response.hint.clone();
            let engine_reason = ref_response.excluded_reason;
            let engine_excluded = ref_response.excluded_by_default;

            let mut response = json!({
                "status": ref_response.status,
                "definition": definition,
                "references": references,
                "total_references": total_references,
                "total_count": total_references,
                "returned_count": returned_count,
                "filtered_out": filtered_out,
                "has_more": has_more,
                "pagination": ref_response.pagination,
            });
            if let Some(n) = not_in_tests {
                response["not_in_tests"] = json!(n);
            }
            annotate_literal_fields(
                &mut response,
                &engine_warnings,
                engine_hint.as_deref(),
                engine_reason,
                engine_excluded,
            );
            if definitions.len() > 1 {
                if rust_definitions > 1 {
                    let hint = format!(
                        "{} functions are named {pattern}; these references are uses of the \
                         NAME. For the uses of one, pass at: \"path:line\" (CLI: rfx refs \
                         {pattern} --at path:line).",
                        definitions.len()
                    );
                    match response.get("hint") {
                        None => response["hint"] = json!(hint),
                        Some(_) => {
                            if let Some(w) = response["warnings"].as_array_mut() {
                                w.push(json!(hint));
                            } else {
                                response["warnings"] = json!([hint]);
                            }
                        }
                    }
                }
                response["definitions"] = json!(definitions);
            }

            Ok(response)
        }
        _ => Err(anyhow::anyhow!("Unknown tool: {}", name)),
    }
}

/// `find_references` with `at`: the code lines that name `pattern`, sorted by
/// `bind::bind` into the uses of the function at `at` (`references`), the lines it
/// cannot place (`possible`), and a count of lines that name other items.
fn bind_references(
    root: &Path,
    at: &str,
    pattern: &str,
    references: &[serde_json::Value],
    engine: &QueryEngine,
) -> Result<serde_json::Value> {
    let lines: Vec<(String, usize)> = references
        .iter()
        .filter_map(|r| {
            Some((
                r["path"].as_str()?.to_string(),
                r["line"].as_u64()? as usize,
            ))
        })
        .collect();
    let type_defs = |t: &str| type_defs_in(engine, t);
    let binding = crate::bind::bind(root, at, pattern, &lines, &type_defs)?;
    let preview: std::collections::HashMap<(String, usize), &serde_json::Value> = references
        .iter()
        .filter_map(|r| {
            Some((
                (
                    r["path"].as_str()?.to_string(),
                    r["line"].as_u64()? as usize,
                ),
                &r["preview"],
            ))
        })
        .collect();
    let mut bound = Vec::new();
    let mut possible = Vec::new();
    // The lines that name other items, with their text: an agent checks what was
    // left out, and fetched these with a second search when only the count was given.
    let mut left_out = Vec::new();
    for l in &binding.lines {
        let mut row = json!({
            "path": l.path,
            "line": l.line,
            "preview": preview.get(&(l.path.clone(), l.line)).copied().cloned().unwrap_or(json!("")),
        });
        if let Some(c) = &l.caller {
            row["in"] = json!(c);
        }
        if let Some(n) = l.caller_line {
            row["in_line"] = json!(n);
        }
        if l.caller_test {
            row["in_test"] = json!(true);
        }
        if l.import {
            row["import"] = json!(true);
        }
        match l.verdict {
            crate::bind::Verdict::This => bound.push(row),
            crate::bind::Verdict::Possible => possible.push(row),
            crate::bind::Verdict::Other => left_out.push(row),
        }
    }
    let elsewhere = left_out.len();
    // A common name (`spawn`, `new`) leaves out 1,000+ lines: 84 KB of rows, which
    // Claude Code saves to a file and shows as a 2 KB preview. Haiku 5.5 then gave up
    // walking callers (haiku55-explain-tests, 2026-11-13). Past the cap, the lines
    // are grouped by file with no text (9 KB for `spawn`).
    let left_out_by_file = (elsewhere > LEFT_OUT_ROWS).then(|| {
        let mut by_file = serde_json::Map::new();
        for r in left_out.drain(..) {
            let path = r["path"].as_str().unwrap_or("").to_string();
            let lines = by_file.entry(path).or_insert_with(|| json!([]));
            if let Some(a) = lines.as_array_mut() {
                a.push(r["line"].clone());
            }
        }
        serde_json::Value::Object(by_file)
    });
    let definition = definition_of(&binding.target, pattern);
    let mut out = json!({
        "definition": definition,
        "references": bound,
        "returned_count": bound.len(),
        "possible": possible,
        "elsewhere": elsewhere,
        "has_more": false,
    });
    match left_out_by_file {
        Some(g) => out["left_out_by_file"] = g,
        None => out["left_out"] = json!(left_out),
    }
    Ok(out)
}

/// The code lines that name `pattern` in a search answer, as `{path, line, preview}`
/// rows: lines where it is only in a comment or a string are dropped (unless
/// `include_strings`).
fn code_rows(
    root: &Path,
    response: &crate::models::QueryResponse,
    pattern: &str,
    include_strings: bool,
    contains: bool,
) -> Vec<Value> {
    response
        .results
        .iter()
        .flat_map(|fg| {
            let file = if include_strings { None } else { file_regions(root, fg) };
            fg.matches
                .iter()
                .filter(move |m| {
                    include_strings
                        || !reference_is_non_code(file.as_ref(), fg.language, m, pattern, !contains)
                })
                .map(move |m| {
                    json!({
                        "path": fg.path,
                        "line": m.span.start_line,
                        "preview": crate::cli::truncate_preview(&m.preview, DEFAULT_MCP_PREVIEW_LENGTH)
                    })
                })
        })
        .collect()
}

/// Every line that defines a type of a given name (the binder resolves a receiver's
/// type path when two types share the target's `impl` type name).
fn type_defs_in(engine: &QueryEngine, t: &str) -> Vec<(String, usize)> {
    let filter = QueryFilter {
        language: Some(Language::Rust),
        use_regex: true,
        limit: None,
        exclude_text: true,
        suppress_output: true,
        timeout_secs: 10,
        ..Default::default()
    };
    let pat = format!(r"\b(struct|enum|union|type|trait)\s+{}\b", regex::escape(t));
    engine
        .search_with_metadata(&pat, filter)
        .map(|r| {
            r.results
                .iter()
                .flat_map(|fg| {
                    fg.matches
                        .iter()
                        .map(|m| (fg.path.clone(), m.span.start_line))
                })
                .collect()
        })
        .unwrap_or_default()
}

/// The `definition` object of an `at` answer.
fn definition_of(t: &crate::bind::Def, pattern: &str) -> Value {
    let mut definition = json!({
        "path": t.path,
        "line": t.line,
        "symbol": pattern,
        "kind": if t.has_self || !t.free { "Method" } else { "Function" },
    });
    if let Some(ty) = &t.impl_type {
        definition["impl"] = json!(ty);
    }
    if let Some(tr) = &t.trait_impl {
        definition["trait"] = json!(tr);
    }
    definition
}

/// Deepest caller level a `tests` walk goes to.
const WALK_DEPTH: usize = 8;
/// Most forwarders (`forwards`) a `tests` walk takes without a level.
const WALK_FREE_HOPS: usize = 64;
/// Levels past [`WALK_DEPTH`] that record calls for `unset_tests` and list nothing.
const WALK_SHADOW_DEPTH: usize = 4;
/// Most functions those levels take; the rest are cut (any test may reach them).
const WALK_SHADOW_FUNCTIONS: usize = 300;
/// Most lines of a forwarder's body.
const FORWARD_LINES: usize = 12;

/// Whether the function named on `path:line` only forwards to `callee`: each line of its
/// body calls it, or is a `let`, an `if`, a `match` or a brace (`Runtime::block_on`
/// boxes a large future, then calls `block_on_inner` either way).
fn forwards(root: &Path, path: &str, line: usize, callee: &str) -> bool {
    let Ok(src) = std::fs::read_to_string(root.join(path)) else {
        return false;
    };
    let call = format!("{callee}(");
    let mut depth = 0i32;
    let mut opened = false;
    let mut calls = 0;
    for (k, raw) in src.lines().skip(line.saturating_sub(1)).enumerate() {
        let t = raw.split("//").next().unwrap_or("").trim();
        if !opened {
            // The signature: up to the line that opens the body.
            if let Some(i) = t.find('{') {
                opened = true;
                depth = 1 + t[i + 1..].matches('{').count() as i32
                    - t[i + 1..].matches('}').count() as i32;
                let rest = t[i + 1..].trim().trim_end_matches('}').trim();
                if !rest.is_empty() {
                    if !rest.contains(&call) {
                        return false;
                    }
                    calls += 1;
                }
                if depth <= 0 {
                    return calls > 0;
                }
            } else if t.ends_with(';') || k > 6 {
                return false;
            }
            continue;
        }
        if k > FORWARD_LINES + 6 {
            return false;
        }
        depth += t.matches('{').count() as i32 - t.matches('}').count() as i32;
        let structural = t.is_empty()
            || t.starts_with("#[")
            || t.trim_matches(|c| c == '{' || c == '}' || c == ')' || c == ';' || c == ',')
                .is_empty()
            || t.starts_with("let ")
            || t.starts_with("if ")
            || t.starts_with("} else")
            || t.starts_with("match ")
            || t.starts_with("else");
        if t.contains(&call) {
            calls += 1;
        } else if !structural {
            return false;
        }
        if depth <= 0 {
            return calls > 0;
        }
    }
    false
}

/// Most functions a `tests` walk visits (tests not counted).
const WALK_FUNCTIONS: usize = 300;
/// A function with more uses outside tests than this is a hub (runtime setup,
/// `block_on`): the walk keeps its uses inside tests and goes past only its callers in
/// test code (`bind::in_test_code`). ripgrep's `search_reader` (116 uses, 109 in tests) is not one: its 7 other
/// callers lead to the `SearcherTester` tests. Without a stop,
/// a tokio walk reached every runtime test and Haiku 5.5 gave up (2026-11-13).
const HUB_USES: usize = 40;
/// A walk that reaches more tests than this marks the likely ones (`likely`). Under it
/// the walk list is the better answer: `likely` named 1–6 tests of a 22–45 test list
/// and missed most of the key (ripgrep `build_global` 45 tests, F1 0.85 → 0.00 with
/// `likely`). Offline likely-first F1 at 20 → 50 (2026-11-22): tuned 0.790 → 0.822,
/// ripgrep held-out 0.557 → 0.648, set 2 ripgrep 0.492 → 0.605, delta 0.248 → 0.275,
/// set 2 tokio 0.592 same; old tokio held-out 0.554 → 0.483 (`push_back`, 16 tests, and
/// `from_histogram`, 25, lose a right shortlist). The same from 50 to 60.
const WALK_LIKELY_MIN: usize = 50;
/// Words of a guard that say nothing about what a test sets up.
const GUARD_STOP_WORDS: &[&str] = &[
    "self", "Some", "None", "let", "match", "else", "while", "true", "false", "unwrap", "is_some",
    "is_none", "is_ok", "is_err", "is_empty", "len", "as_ref", "clone", "into", "get", "new",
    "iter", "map", "and_then", "mut", "ref", "move", "return", "break", "continue", "for", "loop",
    "as", "dyn", "impl", "await", "async", "unsafe", "unless",
];

/// The words of a guard that a test can set up: not a name the caller binds
/// (`bound`), not a module path segment (`hir::`), not a method called on a bound name
/// (`stepper.next`), not a [`GUARD_STOP_WORDS`] word. Offline (24 questions, 2026-11-17):
/// likely-first recall 0.802 → 0.912, F1 0.702 → 0.681; the lists lost were ones that hit
/// by chance (`offset`), the ones removed sent agents to 0 (`stepper`, `min`, `max`).
/// Following `let NAME = VALUE` to VALUE's words was tried: recall 0.870 (it pulled in
/// `Match`, `TSeq`, `trim_ascii` from locals no test sets).
fn guard_words(g: &str, bound: &std::collections::HashSet<String>) -> Vec<String> {
    let b = g.as_bytes();
    let is_word = |c: char| c.is_alphanumeric() || c == '_';
    let mut out = Vec::new();
    let mut i = 0;
    while i < g.len() {
        let rest = &g[i..];
        let len = rest.find(|c: char| !is_word(c)).unwrap_or(rest.len());
        if len == 0 {
            i += rest.chars().next().map_or(1, char::len_utf8);
            continue;
        }
        let w = &rest[..len];
        let path = rest[len..].starts_with("::") && !w.starts_with(|c: char| c.is_uppercase());
        // `x.w` with `x` bound: the receiver is a local.
        let on_local = i > 0 && b[i - 1] == b'.' && {
            let before = &g[..i - 1];
            let r = before.trim_end_matches(is_word);
            bound.contains(&before[r.len()..])
        };
        if w.len() > 2
            && !w.starts_with(|c: char| c.is_ascii_digit())
            && !GUARD_STOP_WORDS.contains(&w)
            && !bound.contains(w)
            && !path
            && !on_local
        {
            out.push(w.to_string());
        }
        i += len;
    }
    out
}

/// Whether a line parses a string into `ty`: `parse::<ty>`, `parse::<path::ty>`, or
/// `: ty = ….parse()`.
fn names_parse_of(row: &str, ty: &str) -> bool {
    let word_end = |s: &str| !s.starts_with(|c: char| c.is_alphanumeric() || c == '_');
    let turbofish = row.match_indices("parse::<").any(|(i, m)| {
        let rest = &row[i + m.len()..];
        let end = rest.find(['>', ',']).unwrap_or(rest.len());
        let arg = rest[..end].trim();
        arg.rsplit("::").next() == Some(ty)
    });
    let annotated = row.contains(".parse()")
        && row
            .match_indices(&format!(": {ty}"))
            .any(|(i, m)| word_end(&row[i + m.len()..]));
    turbofish || annotated
}

/// The names a guard needs on (`Some`, `true`): `if x.w`, `if x.w()`, `while x.w`,
/// `let Some(p) = x.w`, `unless x.w.is_none()`, `else of if !x.w`, each part of `a && b`.
/// A part with `||`, a comparison or a `!` needs nothing a test can name. A setting is
/// off by default (`line_terminator: None`), so a test that never sets it does not pass.
/// Each name comes with whether it stands alone (`enabled`: only such a name can be a
/// local of the function, not `path` in `let Some(path) = self.std.path()`) and whether
/// it is a call with arguments (`exceeds_max_columns(line)`: a computation, which a test
/// does not set; what it reads may be a setting).
fn set_words(g: &str) -> Vec<(String, bool, bool)> {
    let (negated, c) = if let Some(c) = g.strip_prefix("else of if ") {
        (true, c)
    } else if let Some(c) = g.strip_prefix("unless ") {
        (true, c)
    } else if let Some(c) = g.strip_prefix("if ").or_else(|| g.strip_prefix("while ")) {
        (false, c)
    } else if g.starts_with("let ") {
        (false, g)
    } else {
        return Vec::new();
    };
    if let Some(rest) = c.strip_prefix("let ") {
        if negated || !rest.starts_with("Some(") {
            return Vec::new();
        }
        return rest
            .split_once(" = ")
            .and_then(|(_, x)| last_name(x))
            .into_iter()
            .collect();
    }
    let (join, other) = if negated { ("||", "&&") } else { ("&&", "||") };
    if c.contains(other) {
        return Vec::new();
    }
    let compares = |p: &str| {
        ["==", "!=", "<", ">", " % ", " + ", " - ", " * ", " / "]
            .iter()
            .any(|o| p.contains(o))
    };
    c.split(join)
        .filter_map(|p| {
            let p = p.trim();
            if compares(p) {
                return None;
            }
            // A collection that must not be empty (`else of if x.matches().is_empty()`):
            // what fills it is the setting (`unset_tests`).
            if negated {
                let x = p
                    .strip_prefix('!')
                    .or_else(|| p.strip_suffix(".is_none()"))
                    .or_else(|| p.strip_suffix(".is_empty()"))?;
                last_name(x)
            } else {
                if let Some(x) = p
                    .strip_prefix('!')
                    .and_then(|x| x.strip_suffix(".is_empty()"))
                {
                    return last_name(x);
                }
                if p.starts_with('!') || p.ends_with(".is_none()") {
                    return None;
                }
                last_name(p.strip_suffix(".is_some()").unwrap_or(p))
            }
        })
        .collect()
}

/// The last name of `x.y.w`, `x.w()`, `x.w(a)?`: `w`, whether it stands alone, and
/// whether it is a call with arguments.
fn last_name(x: &str) -> Option<(String, bool, bool)> {
    let mut x = x.trim().trim_end_matches('?');
    let mut args = false;
    if x.ends_with(')') {
        let mut depth = 0i32;
        let mut open = None;
        for (i, c) in x.char_indices().rev() {
            match c {
                ')' => depth += 1,
                '(' => {
                    depth -= 1;
                    if depth == 0 {
                        open = Some(i);
                        break;
                    }
                }
                _ => {}
            }
        }
        let open = open?;
        args = !x[open + 1..x.len() - 1].trim().is_empty();
        x = &x[..open];
    }
    // The byte after the last non-name char: that char can be wider than one byte (`…`).
    let start = x
        .char_indices()
        .rfind(|&(_, c)| !(c.is_alphanumeric() || c == '_'))
        .map_or(0, |(i, c)| i + c.len_utf8());
    let w = &x[start..];
    (!w.is_empty() && !w.starts_with(|c: char| c.is_ascii_digit()))
        .then(|| (w.to_string(), start == 0, args))
}

fn snake_case(camel: &str) -> String {
    let mut out = String::new();
    for (i, c) in camel.chars().enumerate() {
        if c.is_uppercase() && i > 0 {
            out.push('_');
        }
        out.extend(c.to_lowercase());
    }
    out
}

/// A function with no sure use is followed through its possible lines (a receiver with
/// no written type) when there are this many or fewer; more means a common name.
const WALK_POSSIBLE_FOLLOW: usize = 24;
/// Most `possible` rows (uses the binder could not place) a walk lists.
const WALK_POSSIBLE_ROWS: usize = 40;

/// One call of a function on the walk.
#[derive(Clone)]
struct WalkEdge {
    caller: String,
    caller_line: usize,
    caller_test: bool,
    path: String,
    line: usize,
}

/// `find_references` with `at` and `tests`: from the function at `at`, walk its
/// callers (`bind::bind` at each level) up to the test functions that reach it.
///
/// - Each function on the walk carries the call that put it there and the condition
///   that call runs under (`guard`, `bind::guards`): a static walk says which tests
///   MAY run the function; the guard says what a test must set for it to run.
/// - Trait hop: a method of `impl Trait for Type` with no direct use (it is called
///   through the trait) goes on from every function that names `Type`
///   (AGENT_EDGE_RESEARCH.md "Tests design": reach recall 0.615 → 0.740 offline).
/// - Hubs: past [`HUB_USES`] uses, only the uses inside tests are taken.
fn walk_tests(
    root: &Path,
    at: &str,
    pattern: &str,
    engine: &QueryEngine,
    base: &QueryFilter,
    include_strings: bool,
) -> Result<Value> {
    use std::collections::{BTreeMap, HashMap, HashSet};
    let rows_of = |name: &str| -> Result<Vec<(String, usize)>> {
        let filter = QueryFilter {
            language: Some(Language::Rust),
            use_contains: false,
            ignore_case: false,
            limit: None,
            offset: None,
            force: true,
            ..base.clone()
        };
        let r = engine.search_with_metadata(name, filter)?;
        Ok(code_rows(root, &r, name, include_strings, false)
            .iter()
            .filter_map(|r| {
                Some((
                    r["path"].as_str()?.to_string(),
                    r["line"].as_u64()? as usize,
                ))
            })
            .collect())
    };
    let type_defs = |t: &str| type_defs_in(engine, t);
    let (at_path, at_line) = crate::bind::parse_at(at)?;
    let target = at.to_string();
    let mut seen: HashSet<String> = HashSet::from([format!("{at_path}:{at_line}")]);
    let mut seen_tests: HashSet<String> = HashSet::new();
    // The callers of each hopped type, kept for its other trait methods: each method is
    // a path (ripgrep's `matched` and `context` both call `replace`; a second hop
    // skipped gave `matched` no callers, and the setting check judged `context`'s guard
    // alone: held-out check, 2026-11-22).
    let mut hopped: HashMap<String, Vec<WalkEdge>> = HashMap::new();
    let mut frontier = vec![(pattern.to_string(), at.to_string())];
    let mut definition = Value::Null;
    let mut functions = Vec::new();
    let mut tests: BTreeMap<String, Vec<Value>> = BTreeMap::new();
    let mut hubs = Vec::new();
    let mut possible = Vec::new();
    let mut possible_count = 0usize;
    let mut warnings: Vec<String> = Vec::new();
    let mut stopped: Option<&str> = None;
    // The names from each function on the walk down to the target. An agent shown only
    // `sync_all` cannot see that it reaches `async_trace_leaf`, and drops the test
    // (sonnet55-tests-walk, 2026-11-16).
    let mut chain_of: HashMap<String, Vec<String>> =
        HashMap::from([(at.to_string(), vec![pattern.to_string()])]);
    let mut chains: BTreeMap<String, Vec<String>> = BTreeMap::new();
    // The guards on each chain, from the function at the top down to the target, as
    // `(depth, "FN LINE: GUARD")`. ripgrep's `cross` is reached from 100 tests through
    // `RegexMatcher::new`, and only the 3rd call up says they need a line terminator.
    let mut guards_of: HashMap<String, Vec<(usize, String)>> = HashMap::new();
    let mut chain_guards: BTreeMap<String, Vec<(usize, String)>> = BTreeMap::new();
    // The condition around each call, without its early exits: those read internal
    // state (`self.sink.match_count`), and as `likely` words took ripgrep's
    // `quit_byte` from 9 to 86 tests (offline, 2026-11-18).
    let mut cond_of: HashMap<String, String> = HashMap::new();
    // Every call on the walk, also into a function seen before (`unset` needs each path):
    // caller loc → (callee loc, the guard parts of the call).
    let mut calls_of: HashMap<String, Vec<WalkCall>> = HashMap::new();
    // Each function on the walk: (name, path, line).
    let mut fn_at: HashMap<String, (String, String, usize)> = HashMap::new();
    // Each test → every function on the walk it calls.
    let mut test_calls: BTreeMap<(String, usize), Vec<String>> = BTreeMap::new();
    // Functions with callers the walk did not follow (past the depth or the function
    // limit): any test can reach them, so `unset_tests` starts every test there too.
    // delta's `ansi_term_color_equality_key` lost 3 key tests to `map_styles`: only
    // its `parse_styles_map` path reached a test; the `parse_style_sections` path,
    // which needs no setting, was cut at depth (set 3, 2026-11-23).
    let mut cut: HashSet<String> = HashSet::new();
    // Forwarders taken at the level of their callee (`free_hops`).
    let mut free_hops = 0usize;
    // Functions on a chain with a possible hop: their forwarders cost a level. In
    // ripgrep, untyped `new` calls reach `Walk::new`, and free hops over
    // `build` → `build_many` took `add_child_path` from 41 to 153 tests (2026-11-21).
    let mut doubtful: HashSet<String> = HashSet::new();
    // Past [`WALK_DEPTH`], [`WALK_SHADOW_DEPTH`] more levels record calls, guards and
    // the calls of tests, for `unset_tests`, and list nothing. Without them a test seen
    // on only some of its paths is judged on those: delta's `test_word_diff` calls
    // `with_input` (depth 8) and `with_args`; only the `with_args` path, which needs
    // `map_styles`, was seen. They list no new tests: listing them took ripgrep's
    // `matched_dir_entry` from 20 to 41 tests, most wrong (2026-11-22). One level was
    // not enough for `ansi_term_color_equality_key`, one call further down (set 3,
    // 2026-11-23). A function still cut after them goes to `cut`.
    let mut shadow_seen = 0usize;
    for depth in 0..=WALK_DEPTH + WALK_SHADOW_DEPTH {
        let last = depth >= WALK_DEPTH;
        let end = depth == WALK_DEPTH + WALK_SHADOW_DEPTH;
        let mut next = Vec::new();
        let mut level = std::mem::take(&mut frontier);
        while let Some((name, at)) = level.pop() {
            let lines = rows_of(&name)?;
            let binding = match crate::bind::bind(root, &at, &name, &lines, &type_defs) {
                Ok(b) => b,
                Err(e) if depth > 0 => {
                    if depth <= WALK_DEPTH {
                        warnings.push(format!("{name} at {at}: {e}"));
                    }
                    continue;
                }
                Err(e) => return Err(e),
            };
            // The target only: forwarders taken at its level (`free_hops`) are bound
            // here too, and named `replace` as the definition of `leaf`.
            if at == target {
                definition = definition_of(&binding.target, pattern);
            }
            let mut named = name.clone();
            let mut via: Option<String> = None;
            let mut edges: Vec<WalkEdge> = Vec::new();
            let mut maybe: Vec<WalkEdge> = Vec::new();
            for l in &binding.lines {
                if l.import {
                    continue;
                }
                match l.verdict {
                    crate::bind::Verdict::This => {
                        if let (Some(c), Some(cl)) = (&l.caller, l.caller_line) {
                            edges.push(WalkEdge {
                                caller: c.clone(),
                                caller_line: cl,
                                caller_test: l.caller_test,
                                path: l.path.clone(),
                                line: l.line,
                            });
                        }
                    }
                    crate::bind::Verdict::Possible => {
                        if let (Some(c), Some(cl)) = (&l.caller, l.caller_line) {
                            maybe.push(WalkEdge {
                                caller: c.clone(),
                                caller_line: cl,
                                caller_test: l.caller_test,
                                path: l.path.clone(),
                                line: l.line,
                            });
                        }
                        if depth > WALK_DEPTH {
                            continue;
                        }
                        possible_count += 1;
                        if possible.len() < WALK_POSSIBLE_ROWS {
                            let mut row = json!({"path": l.path, "line": l.line, "calls": name});
                            if let Some(c) = &l.caller {
                                row["in"] = json!(c);
                            }
                            possible.push(row);
                        }
                    }
                    crate::bind::Verdict::Other => {}
                }
            }
            let t = &binding.target;
            // `str::parse` runs `FromStr::from_str` and never names it: a line that
            // names the type next to `parse` calls it (`s.parse::<T>()`,
            // `let x: T = s.parse()`). ripgrep's `append_char` lost 2 of its 6 tests to
            // `definition.parse::<HyperlinkFormat>()` (live round 5, 2026-11-17).
            if name == "from_str"
                && t.trait_impl
                    .as_deref()
                    .and_then(|tr| tr.rsplit("::").next())
                    == Some("FromStr")
                && let Some(ty) = &t.impl_type
            {
                let parse_lines: Vec<(String, usize)> = rows_of(ty)?
                    .into_iter()
                    .filter(|(p, l)| {
                        std::fs::read_to_string(root.join(p))
                            .ok()
                            .and_then(|s| s.lines().nth(l - 1).map(str::to_string))
                            .is_some_and(|row| names_parse_of(&row, ty))
                    })
                    .collect();
                for ((p, l), f) in
                    parse_lines
                        .iter()
                        .zip(crate::bind::enclosing_fns(root, ty, &parse_lines))
                {
                    if let (Some(c), Some(cl), None) = (f.caller, f.caller_line, f.defines) {
                        edges.push(WalkEdge {
                            caller: c,
                            caller_line: cl,
                            caller_test: f.caller_test,
                            path: p.clone(),
                            line: *l,
                        });
                    }
                }
            }
            // Called only through its trait (a method of `impl Trait for Type` with no
            // direct use): go on from the functions that name the type. Before the
            // possible lines: those are the trait's other callers (`sink.matched(…)`).
            // A type hopped before: the same callers, so its functions are not walked
            // again (`seen`), but the calls record this method's path (`calls_of`).
            let mut hopped_again = false;
            if edges.is_empty()
                && let (Some(tr), Some(ty)) = (&t.trait_impl, &t.impl_type)
            {
                if let Some(known) = hopped.get(ty) {
                    edges = known.clone();
                    hopped_again = true;
                } else {
                    let tl = rows_of(ty)?;
                    for ((p, l), f) in tl.iter().zip(crate::bind::enclosing_fns(root, ty, &tl)) {
                        if let (Some(c), Some(cl), None) = (f.caller, f.caller_line, f.defines) {
                            edges.push(WalkEdge {
                                caller: c,
                                caller_line: cl,
                                caller_test: f.caller_test,
                                path: p.clone(),
                                line: *l,
                            });
                        }
                    }
                    hopped.insert(ty.clone(), edges.clone());
                }
                via = Some(format!("{name} is in impl {tr} for {ty}"));
                named = ty.clone();
            }
            // No sure use: go on from the lines the binder could not place (a receiver
            // with no written type: ripgrep's `config.search_reader(…)` in
            // `SearcherTester::test`). Recall first; a guard and the setter's tests
            // narrow it down.
            // Not for a trait method (its type was hopped already), and not past
            // [`WALK_POSSIBLE_FOLLOW`] lines: ripgrep's `SummarySink::finish` took every
            // `debug_struct(…).finish()` in the tree.
            let mut maybe_hop = false;
            if edges.is_empty()
                && t.trait_impl.is_none()
                && !maybe.is_empty()
                && maybe.len() <= WALK_POSSIBLE_FOLLOW
            {
                edges = std::mem::take(&mut maybe);
                maybe_hop = true;
            }
            // Tests calling it directly are listed, not walked, so they do not count.
            let hub = edges.iter().filter(|e| !e.caller_test).count() > HUB_USES;
            if hub && !hopped_again && !last {
                hubs.push(json!({
                    "fn": name,
                    "at": at,
                    "uses": edges.len(),
                    "uses_in_tests": edges.iter().filter(|e| e.caller_test).count(),
                }));
            }
            // Past a hub, only helpers in test code (`run_test` calling `block_on`), sure
            // or possible: `create_runtime().block_on(…)` has no written receiver type.
            if hub {
                edges.extend(maybe.into_iter().filter(|e| !e.caller_test));
            }
            let mut down = chain_of
                .get(&at)
                .cloned()
                .unwrap_or_else(|| vec![name.clone()]);
            if named != name {
                down.insert(0, named.clone());
            }
            let guards = crate::bind::guard_parts_outer(
                root,
                &named,
                &edges
                    .iter()
                    .map(|e| (e.path.clone(), e.line))
                    .collect::<Vec<_>>(),
            );
            let test_code = if hub {
                crate::bind::in_test_code(
                    root,
                    &edges
                        .iter()
                        .map(|e| (e.path.clone(), e.line))
                        .collect::<Vec<_>>(),
                )
            } else {
                vec![true; edges.len()]
            };
            for ((e, (g, outer)), helper) in edges.into_iter().zip(guards).zip(test_code) {
                let loc = format!("{}:{}", e.path, e.caller_line);
                if e.caller_test {
                    let calls = test_calls
                        .entry((e.path.clone(), e.caller_line))
                        .or_default();
                    if !calls.contains(&at) {
                        calls.push(at.clone());
                    }
                    if last {
                        continue;
                    }
                    if seen_tests.insert(loc) {
                        tests.entry(e.path.clone()).or_default().push(json!([
                            e.caller_line,
                            e.caller,
                            named,
                            at
                        ]));
                        if down.len() > 1 {
                            chains.entry(at.clone()).or_insert_with(|| down.clone());
                        }
                        if let Some(g) = guards_of.get(&at).filter(|g| !g.is_empty()) {
                            chain_guards.entry(at.clone()).or_insert_with(|| g.clone());
                        }
                    }
                    continue;
                }
                if !helper {
                    continue;
                }
                // A path with a possible hop is a guess. Past the depth the walk takes
                // only sure calls, and a guess is never cut: as a cut end,
                // `spawn_blocking` (reached through `shutdown` by name) kept 10 more
                // tests on tokio's `fire`, none right; as a path, 8 → 15 tests.
                let doubt = maybe_hop || doubtful.contains(&at);
                if last && doubt {
                    continue;
                }
                if end {
                    if !doubt {
                        cut.insert(at.clone());
                    }
                    continue;
                }
                calls_of.entry(loc.clone()).or_default().push(WalkCall {
                    callee: at.clone(),
                    use_line: e.line,
                    // The conditions around the innermost one count too: they are
                    // not shown (the row names the nearest), but a test must pass them.
                    guards: g.0.iter().chain(&g.1).chain(&outer).cloned().collect(),
                });
                fn_at
                    .entry(loc.clone())
                    .or_insert_with(|| (e.caller.clone(), e.path.clone(), e.caller_line));
                if seen.contains(&loc) {
                    continue;
                }
                if last {
                    if shadow_seen >= WALK_SHADOW_FUNCTIONS {
                        if !doubt {
                            cut.insert(loc);
                        }
                        continue;
                    }
                    shadow_seen += 1;
                    seen.insert(loc.clone());
                    if doubt {
                        doubtful.insert(loc.clone());
                    }
                    next.push((e.caller, loc));
                    continue;
                }
                if seen.len() > WALK_FUNCTIONS {
                    stopped = Some("functions");
                    if !doubt {
                        cut.insert(loc.clone());
                    }
                    continue;
                }
                seen.insert(loc.clone());
                let mut row = json!({
                    "fn": e.caller,
                    "path": e.path,
                    "line": e.caller_line,
                    "calls": named,
                    "use_line": e.line,
                    "depth": depth,
                });
                let (cond, exits) = g;
                if let Some((_, c)) = &cond {
                    cond_of.insert(loc.clone(), c.clone());
                }
                let mut on_way = guards_of.get(&at).cloned().unwrap_or_default();
                let mut all = cond.into_iter().chain(exits);
                if let Some((gl, mut gt)) = all.next() {
                    for (l, t) in all {
                        gt.push_str(&format!("; {l}: {t}"));
                    }
                    row["guard"] = json!(format!("{gl}: {gt}"));
                    on_way.insert(0, (depth, format!("{} {gl}: {gt}", e.caller)));
                }
                guards_of.insert(loc.clone(), on_way);
                if let Some(v) = &via {
                    row["via"] = json!(v);
                }
                if maybe_hop {
                    row["possible"] = json!(true);
                }
                functions.push(row);
                let mut up = down.clone();
                up.insert(0, e.caller.clone());
                chain_of.insert(loc.clone(), up);
                // A forwarder (`fn park(&mut self, h: &Handle) { self.inner.park(h) }`)
                // costs no level: tokio's typed path from `smoke` to `instant_to_tick`
                // is 11 calls, 4 of them forwarders (2026-11-21).
                if doubt {
                    doubtful.insert(loc.clone());
                }
                if free_hops < WALK_FREE_HOPS
                    && !doubt
                    && forwards(root, &e.path, e.caller_line, &named)
                {
                    free_hops += 1;
                    level.push((e.caller, loc));
                } else {
                    next.push((e.caller, loc));
                }
            }
        }
        frontier = next;
        if frontier.is_empty() {
            break;
        }
        if depth + 1 == WALK_DEPTH {
            stopped = Some("depth");
        }
    }
    for rows in tests.values_mut() {
        rows.sort_by_key(|r| r[0].as_u64());
    }
    // Tests that pass no path's guards: each needs a setting they never set.
    let rows = |w: &str| rows_of(w).unwrap_or_default();
    let unset = unset_tests(root, &target, &calls_of, &fn_at, &test_calls, &cut, &rows);
    let mut unset_out: BTreeMap<(String, String), BTreeMap<String, Vec<usize>>> = BTreeMap::new();
    if !unset.is_empty() {
        for (path, rows) in tests.iter_mut() {
            rows.retain(|r| {
                let line = r[0].as_u64().unwrap_or(0) as usize;
                match unset.get(&(path.clone(), line)) {
                    Some(why) => {
                        unset_out
                            .entry(why.clone())
                            .or_default()
                            .entry(path.clone())
                            .or_default()
                            .push(line);
                        false
                    }
                    None => true,
                }
            });
        }
        tests.retain(|_, rows| !rows.is_empty());
        let kept: HashSet<String> = tests
            .values()
            .flatten()
            .filter_map(|r| r[3].as_str().map(str::to_string))
            .collect();
        chains.retain(|at, _| kept.contains(at));
        chain_guards.retain(|at, _| kept.contains(at));
    }
    let test_count: usize = tests.values().map(Vec::len).sum();
    // Past [`WALK_LIKELY_MIN`] tests, mark the ones whose body names the target, its
    // type, or a word of a guard next to it: those set up what the guard reads. Offline
    // (16 questions, 2026-11-16) F1 0.655 → 0.82; below the limit the walk is already
    // close and marking cut recall (`set_thread_id` 18 → 9).
    // (the words, the marked tests by file)
    type Likely = (Vec<String>, BTreeMap<String, Vec<u64>>);
    let mut likely: Option<Likely> = None;
    if test_count > WALK_LIKELY_MIN {
        let mut words: Vec<String> = vec![pattern.to_string()];
        if let Some(t) = definition["impl"].as_str() {
            words.push(t.to_string());
            words.push(snake_case(t));
        }
        // Depth 0 only: depth 1 too was tried (recall 0.861, F1 0.659).
        for f in &functions {
            if f["depth"] != json!(0) {
                continue;
            }
            let loc = format!("{}:{}", f["path"].as_str().unwrap_or_default(), f["line"]);
            let Some(g) = cond_of.get(&loc) else {
                continue;
            };
            let bound = match (f["path"].as_str(), f["line"].as_u64()) {
                (Some(p), Some(l)) => crate::bind::bound_names(root, p, l as usize),
                _ => Default::default(),
            };
            words.extend(guard_words(g, &bound));
        }
        words.sort();
        words.dedup();
        let lines: Vec<(String, usize)> = tests
            .iter()
            .flat_map(|(p, rows)| {
                rows.iter()
                    .filter_map(|r| Some((p.clone(), r[0].as_u64()? as usize)))
            })
            .collect();
        let mut marked: BTreeMap<String, Vec<u64>> = BTreeMap::new();
        for ((p, l), m) in lines
            .iter()
            .zip(crate::bind::bodies_name(root, &lines, &words))
        {
            if m {
                marked.entry(p.clone()).or_default().push(*l as u64);
            }
        }
        // A mark on every test says nothing, and read as "all checked": with the setter
        // check, `sink_slow_multi_line` showed "likely: 26 of the 26", and Sonnet
        // returned the 26 unchecked (live round 8, 2026-11-19; key 11).
        let n: usize = marked.values().map(Vec::len).sum();
        if n > 0 && n < test_count {
            likely = Some((words, marked));
        }
    }
    let mut out = json!({
        "definition": definition,
        "tests": tests,
        "test_count": test_count,
        "chains": chains,
        "functions": functions,
        "hubs": hubs,
        "possible": possible,
        "possible_count": possible_count,
        "has_more": false,
    });
    if let Some((words, marked)) = likely {
        out["likely_count"] = json!(marked.values().map(Vec::len).sum::<usize>());
        out["likely"] = json!(marked);
        out["likely_words"] = json!(words);
    }
    // The rule the text output ends with. Haiku read only `--json` in 2 of 3 tokio
    // sessions, never saw it, and returned every test the walk listed (live round 6,
    // 2026-11-18: `globals` 52 tests for a key of 4).
    if test_count > 0 {
        out["note"] = json!(WALK_NOTE);
    }
    if !chain_guards.is_empty() {
        // `{calls_at: [[depth, "FN LINE: GUARD"], ...]}`, the top of the chain first.
        out["chain_guards"] = json!(chain_guards);
    }
    if !unset_out.is_empty() {
        let mut rows: Vec<Value> = unset_out
            .into_iter()
            .map(|((w, g), t)| {
                let n: usize = t.values().map(Vec::len).sum();
                json!({"needs": w, "guard": g, "count": n, "tests": t})
            })
            .collect();
        rows.sort_by_key(|r| std::cmp::Reverse(r["count"].as_u64()));
        out["unset_count"] = json!(unset.len());
        out["unset"] = json!(rows);
    }
    if let Some(s) = stopped {
        out["stopped"] = json!(s);
    }
    if !warnings.is_empty() {
        out["walk_warnings"] = json!(warnings);
    }
    Ok(out)
}

/// One call on the walk, from the function it is in.
struct WalkCall {
    callee: String,
    use_line: usize,
    guards: Vec<crate::bind::Guard>,
}

/// Why a test cannot run the target: (the setting it never sets, "FN LINE: GUARD").
type Unset = (String, String);

/// The tests of a walk that pass no path's guards: on every path to the target, a call
/// needs a setting on (`set_words`) that neither the test nor a function above that call
/// sets (`bind::bodies_set`). A name is a setting only when a test of the walk, or a
/// function on it other than the guard's own, sets it: `binary_byte_offset` is state
/// `detect_binary` keeps, not a setting.
///
/// - A guard on a parameter (`if enabled`) needs what the callers on the walk pass:
///   `create_io_stack(cfg.enable_io, …)` needs `enable_io`; a literal `true`, or an
///   argument that is not a field, needs nothing. A parameter passed on is followed
///   up to [`PARAM_DEPTH`] callers.
/// - A function that sets a word (`self.enable_io = true`), or calls one that does
///   (`enable_all`), is its setter: a call of it sets the word (`rows` finds the lines).
fn unset_tests(
    root: &Path,
    target: &str,
    calls_of: &std::collections::HashMap<String, Vec<WalkCall>>,
    fn_at: &std::collections::HashMap<String, (String, String, usize)>,
    test_calls: &std::collections::BTreeMap<(String, usize), Vec<String>>,
    cut: &std::collections::HashSet<String>,
    rows: &dyn Fn(&str) -> Vec<(String, usize)>,
) -> std::collections::HashMap<(String, usize), Unset> {
    use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
    let usable = |x: &str| x.len() > 2 && !GUARD_STOP_WORDS.contains(&x);
    // Who calls each function on the walk: callee → [(caller, call)].
    let mut callers: HashMap<&str, Vec<(&str, &WalkCall)>> = HashMap::new();
    for (caller, calls) in calls_of {
        for call in calls {
            callers
                .entry(call.callee.as_str())
                .or_default()
                .push((caller.as_str(), call));
        }
    }
    // The fields the callers of `f` pass as its parameter `i`; None when one passes
    // something else (`true`, a local, a computation).
    #[allow(clippy::too_many_arguments)]
    fn passed(
        root: &Path,
        (name, path, line): (&str, &str, usize),
        i: usize,
        depth: usize,
        callers: &HashMap<&str, Vec<(&str, &WalkCall)>>,
        fn_at: &HashMap<String, (String, String, usize)>,
        rows: &dyn Fn(&str) -> Vec<(String, usize)>,
    ) -> Option<Vec<String>> {
        let (has_self, _) = crate::bind::fn_params(root, path, line)?;
        // Its calls: (caller, its path, its line, the call's line). On the walk, its
        // callers there; else every line that calls it by name (`create_io_stack` is
        // off the walk when the arm it builds the variant for is on it).
        let key = format!("{path}:{line}");
        let sites: Vec<(String, String, usize, usize)> = match callers.get(key.as_str()) {
            Some(cs) => cs
                .iter()
                .map(|(c, call)| {
                    let (n, p, l) = fn_at.get(*c)?;
                    Some((n.clone(), p.clone(), *l, call.use_line))
                })
                .collect::<Option<_>>()?,
            None => {
                let lines: Vec<(String, usize)> = rows(name)
                    .into_iter()
                    .filter(|(p, l)| {
                        std::fs::read_to_string(root.join(p))
                            .ok()
                            .and_then(|s| {
                                s.lines().nth(l - 1).map(|t| crate::bind::calls_fn(t, name))
                            })
                            .unwrap_or(false)
                    })
                    .collect();
                if lines.is_empty() || lines.len() > PARAM_SITES {
                    return None;
                }
                let fns = crate::bind::enclosing_fns(root, name, &lines);
                lines
                    .iter()
                    .zip(fns)
                    .map(|((p, l), lf)| Some((lf.caller?, p.clone(), lf.caller_line?, *l)))
                    .collect::<Option<_>>()?
            }
        };
        let mut out = Vec::new();
        for (cname, cpath, cline, use_line) in &sites {
            let (path_call, args) = crate::bind::call_args(root, cpath, *use_line, name)?;
            let arg = args.get(i + usize::from(path_call && has_self))?;
            let (x, alone, computed) = last_name(arg.trim_start_matches(['&', '*']))?;
            if computed || arg.starts_with('!') || arg.contains("==") {
                return None;
            }
            if !alone {
                out.push(x);
                continue;
            }
            // A parameter of the caller, passed on.
            let (_, ps) = crate::bind::fn_params(root, cpath, *cline)?;
            let j = ps.iter().position(|p| *p == x)?;
            if depth + 1 >= PARAM_DEPTH {
                return None;
            }
            out.extend(passed(
                root,
                (cname, cpath, *cline),
                j,
                depth + 1,
                callers,
                fn_at,
                rows,
            )?);
        }
        out.sort();
        out.dedup();
        (!out.is_empty()).then_some(out)
    }
    // The parameters of each function: (takes self, names).
    let mut params_of: HashMap<String, Option<(bool, Vec<String>)>> = HashMap::new();
    // When `w` is a parameter of the function at `f`: Some(the fields its callers pass),
    // or Some(None) when one passes something else.
    let param_need = |(name, path, line): (&str, &str, usize),
                      w: &str,
                      params_of: &mut HashMap<String, Option<(bool, Vec<String>)>>|
     -> Option<Option<Vec<String>>> {
        let ps = params_of
            .entry(format!("{path}:{line}"))
            .or_insert_with(|| crate::bind::fn_params(root, path, line));
        let i = ps.as_ref()?.1.iter().position(|p| p == w)?;
        Some(
            passed(root, (name, path, line), i, 0, &callers, fn_at, rows)
                .map(|a| a.into_iter().filter(|x| usable(x)).collect::<Vec<_>>())
                .filter(|a| !a.is_empty()),
        )
    };
    // What a variant's constructions need: each runs under a condition with a setting
    // (`if enabled { IoStack::Enabled(..) }`). A construction with no such condition
    // (`new_multi_thread` builds `Kind::MultiThread`) needs nothing, so neither does
    // the arm: the functions that call it can be many levels above the test.
    // A variant built only in match arms (`bits if bits == BOX | UL => BoxWithUnderline`)
    // is set by the string the code spells it with on one line, outside the tests:
    // `BoxWithUnderline(style) => (style, "box ul")`. A test needs that string; it is no
    // need when it is also a default (`default_value = "box"`): delta, 2026-11-22.
    let variant_strings = |var: &str| -> Option<Vec<String>> {
        let text = |p: &str, l: usize| {
            std::fs::read_to_string(root.join(p))
                .ok()
                .and_then(|s| s.lines().nth(l.wrapping_sub(1)).map(str::to_string))
                .unwrap_or_default()
        };
        let lines = rows(var);
        let fns = crate::bind::enclosing_fns(root, var, &lines);
        let mut out = Vec::new();
        for ((p, l), lf) in lines.iter().zip(fns) {
            let t = text(p, *l);
            if lf.caller_test || !t.contains("=>") || !crate::bind::names_word(&t, var) {
                continue;
            }
            let lits: Vec<&str> = t.split('"').skip(1).step_by(2).collect();
            let [lit] = lits[..] else { continue };
            if lit.len() >= 3
                && lit
                    .bytes()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || b" -_".contains(&c))
            {
                out.push(format!("\"{lit}\""));
            }
        }
        out.sort();
        out.dedup();
        let defaults = rows("default_value");
        let default = |q: &str| defaults.iter().any(|(p, l)| text(p, *l).contains(q));
        (!out.is_empty() && !out.iter().any(|q| default(q))).then_some(out)
    };
    let variant_need = |v: &str,
                        params_of: &mut HashMap<String, Option<(bool, Vec<String>)>>|
     -> Option<Vec<String>> {
        let var = v.rsplit("::").next()?;
        let lines: Vec<(String, usize)> = rows(var)
            .into_iter()
            .filter(|(p, l)| {
                let t = std::fs::read_to_string(root.join(p))
                    .ok()
                    .and_then(|s| s.lines().nth(l - 1).map(str::to_string))
                    .unwrap_or_default();
                t.contains(v)
                    && !t.contains("=>")
                    && !t.contains("let ")
                    && !t.contains("matches!")
                    && !t.trim_start().starts_with('|')
            })
            .collect();
        if lines.is_empty() {
            return variant_strings(var);
        }
        if lines.len() > VARIANT_BUILDS {
            return None;
        }
        let parts = crate::bind::guard_parts(root, var, &lines);
        let fns = crate::bind::enclosing_fns(root, var, &lines);
        let mut out = Vec::new();
        for (((p, _), (cond, _)), lf) in lines.iter().zip(parts).zip(fns) {
            let (Some(fl), Some(fname), false) = (lf.caller_line, lf.caller, lf.caller_test) else {
                return None;
            };
            let (_, gt) = cond?;
            let mut got = false;
            for (w, alone, computed) in set_words(&gt) {
                if alone {
                    out.extend(param_need((&fname, p, fl), &w, params_of)??);
                    got = true;
                } else if !computed && usable(&w) {
                    out.push(w);
                    got = true;
                }
            }
            if !got {
                return None;
            }
        }
        out.sort();
        out.dedup();
        Some(out)
    };
    let mut variants: HashMap<String, Option<Vec<String>>> = HashMap::new();
    // The files of the walk: setters and fillers in other files are not followed.
    let files: HashSet<&str> = fn_at
        .values()
        .map(|(_, p, _)| p.as_str())
        .chain(test_calls.keys().map(|(p, _)| p.as_str()))
        .collect();
    let mut filled: HashMap<String, Option<Vec<Vec<String>>>> = HashMap::new();
    let mut locals: HashMap<String, Option<Vec<Vec<String>>>> = HashMap::new();
    // The words each call needs: (caller, call, [(any of these words, "FN LINE: GUARD")]).
    let mut words: BTreeSet<String> = BTreeSet::new();
    type Want<'a> = (&'a str, &'a WalkCall, Vec<(Vec<String>, String)>);
    let mut wants: Vec<Want> = Vec::new();
    for (caller, calls) in calls_of {
        let Some((name, path, line)) = fn_at.get(caller) else {
            continue;
        };
        let mut bound: Option<HashSet<String>> = None;
        for call in calls {
            let mut need = Vec::new();
            for (gl, gt) in &call.guards {
                for (w, alone, computed) in set_words(gt) {
                    if !usable(&w) {
                        continue;
                    }
                    let label = format!("{name} {gl}: {gt}");
                    // A collection that must not be empty: what its fillers run under.
                    if !alone
                        && [format!("{w}().is_empty()"), format!("{w}.is_empty()")]
                            .iter()
                            .any(|x| gt.contains(x.as_str()))
                    {
                        let clauses = filled
                            .entry(w.clone())
                            .or_insert_with(|| fill_need(root, &w, rows, &files))
                            .clone();
                        // A clause with a word that is no setting is left out: dropping
                        // the word would make the clause harder to pass.
                        for c in clauses.into_iter().flatten() {
                            if c.iter().all(|x| usable(x)) {
                                words.extend(c.iter().cloned());
                                need.push((c, label.clone()));
                            }
                        }
                        continue;
                    }
                    // A parameter (`if enabled`): what the callers pass.
                    if alone && let Some(r) = param_need((name, path, *line), &w, &mut params_of) {
                        if let Some(alts) = r {
                            words.extend(alts.iter().cloned());
                            need.push((alts, label));
                        }
                        continue;
                    }
                    if alone
                        && bound
                            .get_or_insert_with(|| crate::bind::bound_names(root, path, *line))
                            .contains(&w)
                    {
                        // A local read from the settings (`let spec =
                        // self.config().colors.matched()`) needs the last field it
                        // reads: `colors`, which `color_specs` sets.
                        let fields: Vec<String> =
                            crate::bind::let_value(root, path, *line, *gl, &w)
                                .and_then(|v| self_field(&v))
                                .filter(|x| usable(x))
                                .into_iter()
                                .collect();
                        if !fields.is_empty() {
                            words.extend(fields.iter().cloned());
                            need.push((fields, label));
                        }
                        continue;
                    }
                    // A field built from a conditional local: what the condition
                    // needs (`local_need`).
                    if !alone
                        && let Some(clauses) = locals
                            .entry(format!("{path}\0{w}"))
                            .or_insert_with(|| local_need(root, &w, path, rows, &files))
                            .clone()
                    {
                        // A clause with a word that is no setting counts for nothing
                        // later (the setting filter below); one that is no word at all
                        // is left out here.
                        for c in clauses {
                            if c.iter().all(|x| usable(x)) {
                                words.extend(c.iter().cloned());
                                need.push((c, label.clone()));
                            }
                        }
                        continue;
                    }
                    // A call of a one-expression function needs what it reads: the
                    // setting is `max_columns`, not `exceeds_max_columns`.
                    if !alone && let Some(e) = crate::bind::fn_expr(root, path, &w) {
                        let e = e.split(".map_or(false,").next().unwrap_or(&e);
                        for (x, x_alone, x_computed) in set_words(&format!("if {e}")) {
                            if !x_alone && !x_computed && usable(&x) {
                                need.push((vec![x.clone()], label.clone()));
                                words.insert(x);
                            }
                        }
                    }
                    if !computed {
                        need.push((vec![w.clone()], label));
                        words.insert(w);
                    }
                }
                // A match arm on a variant (`IoStack::Enabled(v)`) needs what the
                // conditions its constructions run under need.
                if let Some(v) = variant_of(gt) {
                    let alts = variants
                        .entry(v.clone())
                        .or_insert_with(|| variant_need(&v, &mut params_of))
                        .clone();
                    if let Some(alts) = alts {
                        words.extend(alts.iter().cloned());
                        need.push((alts, format!("{name} {gl}: {gt}")));
                    }
                }
            }
            wants.push((caller.as_str(), call, need));
        }
    }
    if words.is_empty() {
        return HashMap::new();
    }
    let words: Vec<String> = words.into_iter().take(64).collect();
    let setters: Vec<Vec<crate::bind::Setter>> = words
        .iter()
        .map(|w| {
            if w.starts_with('"') {
                Vec::new()
            } else {
                let mut s = setters_of(root, w, rows, &files);
                s.extend(short_flag(root, w, rows).map(|c| (format!("\"-{c}\""), false, None)));
                s
            }
        })
        .collect();
    let mask = |sets: &[bool]| {
        sets.iter()
            .enumerate()
            .filter(|(_, s)| **s)
            .fold(0u64, |m, (i, _)| m | 1 << i)
    };
    let tests: Vec<(String, usize)> = test_calls.keys().cloned().collect();
    let test_masks: Vec<u64> = crate::bind::bodies_set(root, &tests, &[], &words, &setters)
        .iter()
        .map(|s| mask(s))
        .collect();
    // What each function sets anywhere (is the word a setting?), and before each call.
    let fns: Vec<&String> = fn_at.keys().collect();
    let fn_lines: Vec<(String, usize)> = fns
        .iter()
        .map(|l| (fn_at[*l].1.clone(), fn_at[*l].2))
        .collect();
    let fn_masks: HashMap<&str, u64> = fns
        .iter()
        .zip(crate::bind::bodies_set(
            root,
            &fn_lines,
            &[],
            &words,
            &setters,
        ))
        .map(|(l, s)| (l.as_str(), mask(&s)))
        .collect();
    let call_lines: Vec<(String, usize)> = wants
        .iter()
        .map(|(c, _, _)| (fn_at[*c].1.clone(), fn_at[*c].2))
        .collect();
    let until: Vec<Option<usize>> = wants.iter().map(|(_, w, _)| Some(w.use_line)).collect();
    let before = crate::bind::bodies_set(root, &call_lines, &until, &words, &setters);
    let by_tests = test_masks.iter().fold(0, |m, x| m | x);
    // caller → [(callee, [(bit, word, guard)], what the caller sets before the call)],
    // only the words that are settings there.
    type Edge<'a> = (&'a str, Vec<(u64, String, String)>, u64);
    let mut edges: HashMap<&str, Vec<Edge>> = HashMap::new();
    for ((caller, call, need), sets) in wants.into_iter().zip(before) {
        // A need of several words (callers pass different fields) passes when any is
        // set; it counts only when every word is a setting.
        let need = need
            .into_iter()
            .filter_map(|(ws, g)| {
                let mut b = 0u64;
                for w in &ws {
                    let bit = 1u64 << words.iter().position(|x| x == w)?;
                    let setting = by_tests & bit != 0
                        || fn_masks.iter().any(|(l, m)| *l != caller && m & bit != 0);
                    if !setting {
                        return None;
                    }
                    b |= bit;
                }
                Some((b, ws.join(" or "), g))
            })
            .collect();
        edges
            .entry(caller)
            .or_default()
            .push((call.callee.as_str(), need, mask(&sets)));
    }
    // From (function the test calls, the settings the test sets): whether a path passes
    // every guard, else the first guard that stopped one.
    let mut memo: HashMap<(&str, u64), Option<Unset>> = HashMap::new();
    let mut out = HashMap::new();
    // Sorted, so the guard named first does not depend on hash order.
    let mut cut: Vec<&String> = cut.iter().collect();
    cut.sort();
    for ((t, calls), have) in tests.iter().zip(test_calls.values()).zip(test_masks) {
        let mut why: Option<Unset> = None;
        let mut runs = false;
        for start in calls.iter().chain(cut.iter().copied()) {
            let r = memo.entry((start.as_str(), have)).or_insert_with(|| {
                let mut first: Option<Unset> = None;
                let mut seen: HashSet<(&str, u64)> = HashSet::new();
                let mut queue = VecDeque::from([(start.as_str(), have)]);
                while let Some((node, set)) = queue.pop_front() {
                    if !seen.insert((node, set)) {
                        continue;
                    }
                    // The target, or a function whose calls the walk did not record:
                    // runs, as far as the walk knows.
                    let calls = edges.get(node).filter(|_| node != target)?;
                    for (callee, need, sets) in calls {
                        let below = set | sets;
                        match need.iter().find(|(b, _, _)| below & b == 0) {
                            Some((_, w, g)) => {
                                first.get_or_insert_with(|| (w.clone(), g.clone()));
                            }
                            None => queue.push_back((callee, below)),
                        }
                    }
                }
                // No path, and no guard to name: keep the test.
                Some(first.unwrap_or_default())
            });
            match r {
                None => runs = true,
                Some(w) if w.0.is_empty() => runs = true,
                Some(w) => {
                    why.get_or_insert_with(|| w.clone());
                }
            }
            if runs {
                break;
            }
        }
        if let (false, Some(w)) = (runs, why) {
            out.insert(t.clone(), w);
        }
    }
    out
}

/// The last field a chain on `self` reads, when every step is a field or a call with
/// no arguments: `self.config().colors.matched()` → `colors`. The last is the setting:
/// `self.config.colors` reads `config` too, which every build copies.
fn self_field(v: &str) -> Option<String> {
    let rest = v.trim().trim_start_matches('&').strip_prefix("self.")?;
    let mut out = None;
    for step in rest.split('.') {
        let name = step.strip_suffix("()").unwrap_or(step);
        if name.is_empty() || !name.chars().all(|c| c.is_alphanumeric() || c == '_') {
            return None;
        }
        if name.len() == step.len() {
            out = Some(name.to_string());
        }
    }
    out
}

/// `e` split on `op` outside brackets.
fn split_top<'a>(e: &'a str, op: &str) -> Vec<&'a str> {
    let mut out = Vec::new();
    let (mut depth, mut start) = (0i32, 0usize);
    let b = e.as_bytes();
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth -= 1,
            _ if depth == 0 && e[i..].starts_with(op) => {
                out.push(&e[start..i]);
                i += op.len();
                start = i;
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    out.push(&e[start..]);
    out
}

/// `(x)` → `x`, when the brackets hold all of it.
fn unwrap_parens(e: &str) -> &str {
    let e = e.trim();
    if e.starts_with('(') && e.ends_with(')') && split_top(&e[1..e.len() - 1], ")").len() == 1 {
        let inner = &e[1..e.len() - 1];
        let mut depth = 0i32;
        if inner.chars().all(|c| {
            match c {
                '(' => depth += 1,
                ')' => depth -= 1,
                _ => {}
            }
            depth >= 0
        }) {
            return unwrap_parens(inner);
        }
    }
    e
}

/// The setting one part of a condition needs on: `self.config.column` → `column`,
/// `!self.config.colors.matched().is_none()` → `colors`; None for a negation or a
/// comparison.
fn factor_word(f: &str) -> Option<String> {
    let f = unwrap_parens(f);
    if ["==", "!=", "<", ">"].iter().any(|o| f.contains(o)) {
        return None;
    }
    // A presence test (`is_none`, `is_some`) needs the last field read; any other part
    // needs its last name, as in `set_words`: `self.wtr.borrow().supports_color()` needs
    // `supports_color`, which no test sets.
    let presence = if let Some(x) = f.strip_prefix('!') {
        Some(unwrap_parens(x).strip_suffix(".is_none()")?)
    } else if f.ends_with(".is_none()") {
        return None;
    } else {
        f.strip_suffix(".is_some()")
    };
    if let Some(base) = presence
        && base.starts_with("self.")
    {
        return self_field(base);
    }
    let (w, alone, computed) = last_name(presence.unwrap_or(f))?;
    (!alone && !computed).then_some(w)
}

/// Most clauses [`or_clauses`] makes.
const OR_CLAUSES: usize = 8;

/// What an `a || (b && c) || d` needs, as clauses that each need one of their words:
/// `[a, b, d]` and `[a, c, d]`. A part of an `&&` with no setting is left out (the
/// need is then weaker); a part of the `||` with none means it needs nothing (None).
fn or_clauses(e: &str) -> Option<Vec<Vec<String>>> {
    let terms = split_top(e, "||");
    if terms.len() < 2 {
        return None;
    }
    let mut cnf: Vec<Vec<String>> = vec![Vec::new()];
    for t in terms {
        let ws: Vec<String> = split_top(unwrap_parens(t), "&&")
            .into_iter()
            .filter_map(factor_word)
            .collect();
        if ws.is_empty() {
            return None;
        }
        cnf = cnf
            .iter()
            .flat_map(|c| {
                ws.iter().map(move |w| {
                    let mut c = c.clone();
                    if !c.contains(w) {
                        c.push(w.clone());
                    }
                    c
                })
            })
            .collect();
        if cnf.len() > OR_CLAUSES {
            return None;
        }
    }
    Some(cnf)
}

/// Most lines that fill a collection [`fill_need`] reads.
const FILL_SITES: usize = 4;

/// What a collection that must not be empty needs (`else of if self.sunk.matches()
/// .is_empty()`): the conditions of the lines in the walk's files that fill it
/// (`matches.push(…)` in ripgrep's `record_matches`, under `if
/// !self.needs_match_granularity { return }`). A field named like a method of its file
/// (`needs_match_granularity`) holds what the method returns, so it needs what the
/// method's `||` needs. None: no filler, or one with no condition.
fn fill_need(
    root: &Path,
    w: &str,
    rows: &dyn Fn(&str) -> Vec<(String, usize)>,
    files: &std::collections::HashSet<&str>,
) -> Option<Vec<Vec<String>>> {
    let fills = [".push(", ".extend(", ".insert("].map(|f| format!("{w}{f}"));
    let lines: Vec<(String, usize)> = rows(w)
        .into_iter()
        .filter(|(p, l)| {
            files.contains(p.as_str())
                && std::fs::read_to_string(root.join(p))
                    .ok()
                    .and_then(|s| {
                        s.lines()
                            .nth(l - 1)
                            .map(|t| fills.iter().any(|f| t.contains(f.as_str())))
                    })
                    .unwrap_or(false)
        })
        .collect();
    if lines.is_empty() || lines.len() > FILL_SITES {
        return None;
    }
    // One filler or another: the clauses of each, joined pairwise.
    let mut cnf: Option<Vec<Vec<String>>> = None;
    for ((p, _), ((cond, exits), outer)) in lines
        .iter()
        .zip(crate::bind::guard_parts_outer(root, w, &lines))
    {
        let mut mine: Vec<Vec<String>> = Vec::new();
        for (_, gt) in cond.iter().chain(&exits).chain(&outer) {
            for (x, alone, computed) in set_words(gt) {
                if alone || computed {
                    continue;
                }
                match crate::bind::fn_tail(root, p, &x).and_then(|e| or_clauses(&e)) {
                    Some(cs) => mine.extend(cs),
                    None => mine.push(vec![x]),
                }
            }
        }
        if mine.is_empty() {
            return None;
        }
        cnf = Some(match cnf {
            None => mine,
            Some(prev) => or_join(&prev, &mine)?,
        });
    }
    cnf
}

/// One need or another, as clauses: each clause of `a` joined with each of `b`. None
/// past [`OR_CLAUSES`].
fn or_join(a: &[Vec<String>], b: &[Vec<String>]) -> Option<Vec<Vec<String>>> {
    let mut out = Vec::new();
    for x in a {
        for y in b {
            let mut c = x.clone();
            c.extend(y.iter().filter(|w| !x.contains(w)).cloned());
            out.push(c);
        }
    }
    (out.len() <= OR_CLAUSES).then_some(out)
}

/// Most `let w = if …` lines [`local_need`] reads.
const LOCAL_SITES: usize = 4;

/// What a field needs when the walk's files build it from a local that is on only
/// under a condition: `let stats = if self.config.stats ||
/// self.config.kind.requires_stats() { Some(Stats::new()) } else { None };` in
/// ripgrep's `SummaryBuilder::sink_with_path` needs `stats` or `requires_stats`.
/// `requires_stats` is no setting, so the need counts for nothing, and
/// `count_matches` (`SummaryKind::CountMatches`) is kept; a `let` sets nothing
/// (`bind::sets_word`), so it was left out (held-out check, 2026-11-22). The lines in
/// the guard's own file, else in the walk's files: `StandardSink::finish` reads the
/// `stats` that `StandardBuilder` builds, not the summary printer's. Several such lines:
/// one or another. None: no such line, or one this cannot read.
fn local_need(
    root: &Path,
    w: &str,
    here: &str,
    rows: &dyn Fn(&str) -> Vec<(String, usize)>,
    files: &std::collections::HashSet<&str>,
) -> Option<Vec<Vec<String>>> {
    let off = |b: &str| {
        let b = b.trim().trim_start_matches('{').trim();
        b.starts_with("None") || b.starts_with("false")
    };
    // The lines that are the `let` itself: `let_value` reads the last one before its
    // end, so a line above it would read it again.
    let is_let = |p: &str, l: usize| {
        std::fs::read_to_string(root.join(p))
            .ok()
            .and_then(|s| s.lines().nth(l - 1).map(str::to_string))
            .is_some_and(|t| {
                let t = t.trim_start().strip_prefix("let ").unwrap_or("");
                let t = t.strip_prefix("mut ").unwrap_or(t);
                t.strip_prefix(w)
                    .is_some_and(|r| r.starts_with([' ', ':', '=']))
            })
    };
    let mut lets: Vec<(String, String)> = rows(w)
        .into_iter()
        .filter(|(p, l)| files.contains(p.as_str()) && is_let(p, *l))
        .filter_map(|(p, l)| {
            let v = crate::bind::let_value(root, &p, l, l + LET_LINES, w)?;
            Some((p, v.strip_prefix("if ")?.to_string()))
        })
        .collect();
    // The same condition twice (`sink` and `sink_with_path`) is one.
    lets.sort();
    lets.dedup();
    let mine_only = lets.iter().any(|(p, _)| p == here);
    let mut cnf: Option<Vec<Vec<String>>> = None;
    let mut sites = 0;
    for (p, rest) in &lets {
        if mine_only && p != here {
            continue;
        }
        // The condition ends at the first `{` outside brackets.
        let mut depth = 0i32;
        let open = rest.char_indices().find_map(|(i, c)| {
            match c {
                '(' | '[' => depth += 1,
                ')' | ']' => depth -= 1,
                '{' if depth == 0 => return Some(i),
                _ => {}
            }
            None
        })?;
        let (cond, branches) = rest.split_at(open);
        let (then_, else_) = branches.rsplit_once("else")?;
        if off(then_) || !off(else_) {
            return None;
        }
        sites += 1;
        if sites > LOCAL_SITES {
            return None;
        }
        let cond = cond.trim();
        let mut mine = or_clauses(cond).or_else(|| factor_word(cond).map(|x| vec![vec![x]]))?;
        // A method true for some variants only (`kind.requires_stats()`) needs one of
        // them: a test names the variant it builds with (`SummaryKind::CountMatches`).
        for c in &mut mine {
            *c = c
                .iter()
                .flat_map(|x| {
                    std::iter::once(here)
                        .chain(files.iter().copied())
                        .find_map(|f| crate::bind::true_variants(root, f, x))
                        .unwrap_or_else(|| vec![x.clone()])
                })
                .collect();
            c.dedup();
        }
        cnf = Some(match cnf {
            None => mine,
            Some(prev) => or_join(&prev, &mine)?,
        });
    }
    cnf
}

/// Most lines a `let … = if …` value [`local_need`] joins.
const LET_LINES: usize = 12;

/// A word that more functions than this set directly is followed no further.
const SETTERS_DIRECT: usize = 6;

/// A variant built on more lines than this is common state; its arms need nothing.
const VARIANT_BUILDS: usize = 8;

/// The variant a match arm or `if let` guard tests (`match self => IoStack::Enabled(v)`:
/// `IoStack::Enabled`), when it is a project enum's: not `Some`, `Ok`, `Poll::Ready`.
fn variant_of(g: &str) -> Option<String> {
    let pat = if let Some((_, p)) = g.split_once(" => ") {
        p
    } else {
        let r = g
            .strip_prefix("if let ")
            .or_else(|| g.strip_prefix("while let "))?;
        r.split(" = ").next()?
    };
    if pat.contains('|') {
        return None;
    }
    let (ty, rest) = pat.trim_start_matches('&').split_once("::")?;
    let var: String = rest
        .chars()
        .take_while(|c| c.is_alphanumeric() || *c == '_')
        .collect();
    let named = |s: &str| {
        s.starts_with(|c: char| c.is_ascii_uppercase())
            && s.chars().all(|c| c.is_alphanumeric() || c == '_')
    };
    let std = [
        "Poll", "Option", "Result", "Ordering", "Cow", "Self", "Bound", "Entry",
    ];
    (named(ty) && named(&var) && !std.contains(&ty)).then(|| format!("{ty}::{var}"))
}

/// A function off the walk with more call sites than this: its parameter guards need
/// nothing (`passed`).
const PARAM_SITES: usize = 8;

/// How many callers up a guard on a parameter is followed (`if enabled`).
const PARAM_DEPTH: usize = 3;
/// Most setters a word gets; past it the rest are not looked for.
const SETTERS_MAX: usize = 64;

/// The functions that set `w` (`self.enable_io = true`, `.multi_line(yes)`), and the
/// functions that call one of them (`enable_all` calls `enable_io()`), up to 3 rounds,
/// each with whether it takes an argument. Test functions are left out: a test's own
/// body is read for what it sets.
fn setters_of(
    root: &Path,
    w: &str,
    rows: &dyn Fn(&str) -> Vec<(String, usize)>,
    files: &std::collections::HashSet<&str>,
) -> Vec<crate::bind::Setter> {
    let mut out: Vec<crate::bind::Setter> = Vec::new();
    let mut texts: std::collections::HashMap<String, Vec<String>> = Default::default();
    let mut line_of = |p: &str, l: usize| -> String {
        texts
            .entry(p.to_string())
            .or_insert_with(|| {
                std::fs::read_to_string(root.join(p))
                    .map(|s| s.lines().map(str::to_string).collect())
                    .unwrap_or_default()
            })
            .get(l.wrapping_sub(1))
            .cloned()
            .unwrap_or_default()
    };
    // The name to look for: a value given to `w` itself, else a call of a setter (only
    // in its file for a free function).
    let mut round: Vec<crate::bind::Setter> = vec![(w.to_string(), true, None)];
    // Direct setters left out as off the walk: they still say the word is common.
    let mut elsewhere = 0usize;
    for step in 0..3 {
        let mut next = Vec::new();
        for (name, args, file) in &round {
            let lines: Vec<(String, usize)> = rows(name)
                .into_iter()
                .filter(|(p, l)| {
                    if file.as_ref().is_some_and(|f| f != p) {
                        return false;
                    }
                    let t = line_of(p, *l);
                    // A parameter or field declared (`path: &Path,`) sets nothing, but
                    // says the word is common: it counts toward `SETTERS_DIRECT`.
                    if step == 0 && files.contains(p.as_str()) && crate::bind::declares(&t, name) {
                        elsewhere += 1;
                        return false;
                    }
                    if step == 0 || *args {
                        crate::bind::line_sets(&t, name)
                    } else {
                        crate::bind::calls_fn(&t, name)
                    }
                })
                .collect();
            for (lf, (p, at)) in crate::bind::enclosing_fns(root, name, &lines)
                .into_iter()
                .zip(&lines)
            {
                // A one-line function that sets it (`fn on(&mut self) { self.w = true; }`):
                // the line defines the setter.
                let (f, l) = match (lf.caller, lf.caller_line, lf.defines) {
                    (_, _, Some(_)) => (name.rsplit("::").next().unwrap_or(name).to_string(), *at),
                    (Some(f), Some(l), None) => (f, l),
                    _ => continue,
                };
                let owner = crate::bind::impl_of(root, p, l);
                let file = owner.is_none().then(|| p.clone());
                // A free function counts only in its file: one with no test and no
                // function of the walk (a bench, an example) credits nothing.
                if file.as_ref().is_some_and(|x| !files.contains(x.as_str())) {
                    continue;
                }
                if lf.caller_test
                    || out.iter().any(|(x, _, y)| *x == f && *y == file)
                    || out.len() >= SETTERS_MAX
                {
                    continue;
                }
                let (has_self, ps) = crate::bind::fn_params(root, p, l).unwrap_or_default();
                // A method sets the word on its own object only: `self.config.w = ..`,
                // `self.enable_io()`. `builder.w(..)` inside `matcher_rust(&self)` sets
                // it on another value, and every caller of `matcher_rust` is no setter.
                let bare = name.rsplit("::").next().unwrap_or(name);
                if has_self && owner.is_some() {
                    let t = line_of(p, *at);
                    let on_self = if step == 0 {
                        self_path_before(&t, bare)
                    } else {
                        t.contains(&format!("self.{bare}("))
                            || t.contains(&format!("Self::{bare}("))
                    };
                    if !on_self {
                        continue;
                    }
                }
                // An associated function (`RegexMatcher::new`) is called by its type's
                // name, which another crate's type can share (ripgrep's test-only
                // `RegexMatcher` in `searcher/testutil.rs`): it too counts only where
                // the walk is.
                if !has_self && owner.is_some() && !files.contains(p.as_str()) {
                    elsewhere += 1;
                    continue;
                }
                // It takes the value as an argument when the setting reads a parameter
                // (`self.config.multi_line = yes`); a constant (`.multi_line(true)`)
                // makes every call a setting.
                let t = line_of(p, *at);
                let value = t.find(bare).map_or("", |i| &t[i + bare.len()..]);
                let args = ps.iter().any(|q| crate::bind::names_word(value, q));
                let f = match owner.as_deref() {
                    Some(t) if !t.is_empty() && !has_self => format!("{t}::{f}"),
                    _ => f,
                };
                if out.iter().any(|(x, _, y)| *x == f && *y == file) {
                    continue;
                }
                out.push((f.clone(), args, file.clone()));
                next.push((f, args, file));
            }
        }
        // A word that many functions set (`path`) names fields of many types: their
        // callers would credit every test. Only a value given to it directly counts.
        if step == 0 && out.len() + elsewhere > SETTERS_DIRECT {
            return vec![(w.to_string(), true, None)];
        }
        if next.is_empty() {
            break;
        }
        round = next;
    }
    out
}

/// The short flag clap gives the field `w` (`#[arg(short = 's', long = "side-by-side")]`
/// above `pub side_by_side: SideBySide`). A test that passes `"-s"` sets `w`: delta's
/// `test_diff_header_relative_paths`.
fn short_flag(root: &Path, w: &str, rows: &dyn Fn(&str) -> Vec<(String, usize)>) -> Option<char> {
    for (p, l) in rows(w) {
        let Ok(text) = std::fs::read_to_string(root.join(&p)) else {
            continue;
        };
        let lines: Vec<&str> = text.lines().collect();
        if !lines
            .get(l.wrapping_sub(1))
            .is_some_and(|t| crate::bind::declares(t, w))
        {
            continue;
        }
        // The attribute lines right above the field, up to the previous item.
        for t in lines[..l - 1].iter().rev().take(20) {
            let t = t.trim();
            if t.is_empty() || (t.ends_with(',') && t.starts_with("pub ")) || t.ends_with(';') {
                break;
            }
            if let Some(r) = t.split_once("short = '").map(|(_, r)| r) {
                let mut cs = r.chars();
                if let (Some(c), Some('\'')) = (cs.next(), cs.next())
                    && c.is_ascii_alphanumeric()
                {
                    return Some(c);
                }
            }
        }
    }
    None
}

/// Whether `w` on `line` is reached through `self`: `self.config.w = ..`, `self.w(..)`.
fn self_path_before(line: &str, w: &str) -> bool {
    let word = |c: char| c.is_alphanumeric() || c == '_';
    line.match_indices(w).any(|(i, _)| {
        let before = &line[..i];
        if !before.ends_with('.') || line[i + w.len()..].starts_with(word) {
            return false;
        }
        let start = before
            .rfind(|c: char| !(word(c) || c == '.'))
            .map_or(0, |k| k + 1);
        before[start..].starts_with("self.")
    })
}

/// The guard rule of the walk, in its JSON answer.
const WALK_NOTE: &str = "tests may run it; a test runs it only if it makes every guard on its way true (functions[].guard, chain_guards); it runs even if it returns at once. Keep the tests that set what a guard reads: rfx refs NAME --tests. unset: tests left out, as each path needs a setting they never set; the walk checks no other guard, so check the rest for the kept tests";

/// The most lines `find_references` with `at` lists as rows (path, line, text) under
/// `left_out`; past it they are `left_out_by_file` (`{path: [line, ...]}`).
const LEFT_OUT_ROWS: usize = 40;

/// Process a single JSON-RPC request
fn process_request(
    request: JsonRpcRequest,
    listing: &ToolListing,
    root: &Path,
    update: Option<UpdateOptions>,
) -> JsonRpcResponse {
    log::debug!("MCP request: method={}", request.method);

    let result = match request.method.as_str() {
        "initialize" => handle_initialize(request.params, listing),
        "tools/list" => handle_list_tools(request.params, listing),
        "tools/call" => handle_call_tool(request.params, root, update, listing),
        _ => Err(anyhow::anyhow!("Unknown method: {}", request.method)),
    };

    match result {
        Ok(value) => JsonRpcResponse {
            jsonrpc: "2.0".to_string(),
            id: request.id,
            result: Some(value),
            error: None,
        },
        Err(e) => {
            log::error!("MCP error: {}", e);
            let msg = e.to_string();
            // REF-67: map to the correct JSON-RPC error code instead of always using -32603.
            let (code, kind, message) =
                if let Some(re) = e.downcast_ref::<crate::errors::ReflexError>() {
                    let code = match re {
                        crate::errors::ReflexError::QuerySyntaxError(_)
                        | crate::errors::ReflexError::InvalidParams(_) => -32602, // Invalid params
                        _ => -32603, // Internal error
                    };
                    // Name index_project when it is listed, else the CLI.
                    let index_tool = listing.lists("index_project");
                    (
                        code,
                        re.kind().to_string(),
                        mcp_facing_message(&e, index_tool),
                    )
                } else if msg.starts_with("Unknown method:") {
                    (-32601, "MethodNotFound".to_string(), msg)
                } else if msg.starts_with("Missing")
                    || msg.starts_with("Unknown tool:")
                    || msg.starts_with("Invalid or unsupported")
                {
                    (-32602, "InvalidParams".to_string(), msg)
                } else {
                    (-32603, "InternalError".to_string(), msg)
                };
            JsonRpcResponse {
                jsonrpc: "2.0".to_string(),
                id: request.id,
                result: None,
                error: Some(JsonRpcError {
                    code,
                    message: message.clone(),
                    data: Some(json!({ "kind": kind })),
                }),
            }
        }
    }
}

/// Handle a JSON-RPC Notification. Notifications never receive a response.
fn handle_notification(method: &str, _params: Option<Value>) {
    match method {
        "notifications/initialized" | "notifications/cancelled" => {
            log::debug!("MCP notification: {}", method);
        }
        other => {
            log::debug!("MCP unknown notification: {}", other);
        }
    }
}

/// Run the MCP server on stdio.
/// `rfx mcp`: every tool that reads the index updates a stale one first, unless
/// `no_update`.
pub fn run_mcp_server(no_update: bool) -> Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let listing = ToolListing::from_config(&load_mcp_config(), !no_update);
    run_mcp_server_io_impl(
        stdin.lock(),
        stdout.lock(),
        listing,
        Path::new("."),
        (!no_update).then(UpdateOptions::server),
    )
}

/// Run the MCP server reading JSON-RPC messages from `reader` and writing
/// responses to `writer`. Exposed at crate-level for integration tests.
pub fn run_mcp_server_io<R: BufRead, W: Write>(reader: R, writer: W) -> Result<()> {
    let listing = ToolListing::from_config(&load_mcp_config(), false);
    run_mcp_server_io_impl(reader, writer, listing, Path::new("."), None)
}

/// The listing of a server with no `[mcp] extra_tools` (the test entry points).
fn listing_for(enable_structural: bool, update: Option<UpdateOptions>) -> ToolListing {
    ToolListing {
        structural: enable_structural,
        extra: Vec::new(),
        auto_update: update.is_some(),
        hidden_params: true,
    }
}

/// Like [`run_mcp_server_io`] but every tool operates on `root` instead of the
/// process working directory. Exposed for integration tests so they can point
/// the server at a temp workspace without `set_current_dir` (process-global,
/// unsafe with parallel tests).
pub fn run_mcp_server_io_in<R: BufRead, W: Write>(
    root: &Path,
    reader: R,
    writer: W,
    enable_structural: bool,
) -> Result<()> {
    let listing = listing_for(enable_structural, None);
    run_mcp_server_io_impl(reader, writer, listing, root, None)
}

/// Like [`run_mcp_server_io_in`], with the automatic update `rfx mcp` runs
/// (`update`; use [`UpdateOptions::library`] in tests: no process is started).
pub fn run_mcp_server_io_with<R: BufRead, W: Write>(
    root: &Path,
    reader: R,
    writer: W,
    enable_structural: bool,
    update: Option<UpdateOptions>,
) -> Result<()> {
    let listing = listing_for(enable_structural, update);
    run_mcp_server_io_impl(reader, writer, listing, root, update)
}

/// Inner server loop. Accepts the `listing` so tests can drive it without
/// touching the filesystem, and `root` so tools resolve `.reflex/` relative to a
/// chosen workspace.
fn run_mcp_server_io_impl<R: BufRead, W: Write>(
    reader: R,
    mut writer: W,
    listing: ToolListing,
    root: &Path,
    update: Option<UpdateOptions>,
) -> Result<()> {
    log::info!("Starting Reflex MCP server on stdio");

    // REF-212: unconditional stderr diagnostic (NOT gated behind RUST_LOG) so the
    // resolved runtime flags are always captured in Claude Code's mcp-logs. This
    // is the verification hook for efficacy trials: it proves which behaviour the
    // running binary actually honoured and pins the exact build it came from.
    eprintln!(
        "{}",
        startup_flags_line(columnar_enabled(), &listing, grouped_locations_enabled())
    );
    // Which version wrote the index, and what this binary will do about it: an `rfx`
    // older than the index shows up here, not only as `stale` answers.
    eprintln!(
        "{}",
        crate::auto_update::startup_index_line("reflex-mcp", &CacheManager::new(root), update)
    );

    for line in reader.lines() {
        let line = line?;

        // Skip empty lines
        if line.trim().is_empty() {
            continue;
        }

        log::debug!("MCP input: {}", line);

        // Parse JSON-RPC message
        let request: JsonRpcRequest = match serde_json::from_str(&line) {
            Ok(req) => req,
            Err(e) => {
                log::error!("Failed to parse JSON-RPC request: {}", e);
                // REF-61: send -32700 Parse error instead of silently dropping.
                // Per JSON-RPC 2.0, use null id when the id cannot be determined.
                let error_response = JsonRpcResponse {
                    jsonrpc: "2.0".to_string(),
                    id: Some(Value::Null),
                    result: None,
                    error: Some(JsonRpcError {
                        code: -32700,
                        message: format!("Parse error: {}", e),
                        data: None,
                    }),
                };
                let response_json = serde_json::to_string(&error_response)?;
                writeln!(writer, "{}", response_json)?;
                writer.flush()?;
                continue;
            }
        };

        // Notifications (no `id`) must not receive a response per JSON-RPC 2.0.
        if request.id.is_none() {
            handle_notification(&request.method, request.params);
            continue;
        }

        // Process request and write response
        let response = process_request(request, &listing, root, update);
        let response_json = serde_json::to_string(&response)?;
        writeln!(writer, "{}", response_json)?;
        writer.flush()?;

        log::debug!("MCP output: {}", response_json);
    }

    log::info!("Reflex MCP server stopped");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn call_server(input: &str) -> String {
        call_server_with_structural(input, true)
    }

    #[test]
    fn last_name_takes_the_name_after_a_wide_char() {
        // delta's `process.rs` has `…` in a guard; a byte slice inside it panicked.
        assert_eq!(
            last_name("x…args"),
            Some(("args".to_string(), false, false))
        );
        assert_eq!(last_name("…len(a)"), Some(("len".to_string(), false, true)));
        assert_eq!(
            last_name("self.flag"),
            Some(("flag".to_string(), false, false))
        );
    }

    fn call_server_with_structural(input: &str, enable_structural: bool) -> String {
        let reader = Cursor::new(input.as_bytes());
        let mut output = Vec::new();
        let listing = listing_for(enable_structural, None);
        run_mcp_server_io_impl(reader, &mut output, listing, Path::new("."), None).unwrap();
        String::from_utf8(output).unwrap()
    }

    fn parse_first_response(raw: &str) -> serde_json::Value {
        let line = raw.lines().next().expect("no response line");
        serde_json::from_str(line).expect("invalid JSON response")
    }

    // REF-61: malformed JSON must return -32700 Parse error (not silence)
    #[test]
    fn parse_lines_name_the_type() {
        assert!(names_parse_of(
            "s.parse::<HyperlinkFormat>().unwrap()",
            "HyperlinkFormat"
        ));
        assert!(names_parse_of(
            "format.parse::<grep::printer::HyperlinkFormat>()",
            "HyperlinkFormat"
        ));
        assert!(names_parse_of(
            "let f: HyperlinkFormat = s.parse()?;",
            "HyperlinkFormat"
        ));
        assert!(!names_parse_of(
            "let f: HyperlinkFormatError = s.parse()?;",
            "HyperlinkFormat"
        ));
        assert!(!names_parse_of(
            "s.parse::<HyperlinkFormatError>()",
            "HyperlinkFormat"
        ));
        assert!(!names_parse_of(
            "HyperlinkFormat::default()",
            "HyperlinkFormat"
        ));
    }

    #[test]
    fn set_words_are_the_settings_a_guard_needs_on() {
        let w = |g: &str| -> Vec<String> { set_words(g).into_iter().map(|(w, ..)| w).collect() };
        assert_eq!(
            w("unless chir.config().line_terminator.is_none()"),
            ["line_terminator"]
        );
        assert_eq!(
            w("if self.multi_line() && !self.is_context()"),
            ["multi_line"]
        );
        assert_eq!(w("else of if !self.config().trim_ascii"), ["trim_ascii"]);
        assert_eq!(w("let Some(path) = self.std.path()"), ["path"]);
        assert_eq!(w("if let Some(i) = self.config.quit_byte()"), ["quit_byte"]);
        assert_eq!(
            w("if self.exceeds_max_columns(&bytes[line])"),
            ["exceeds_max_columns"]
        );
        assert_eq!(
            set_words("if enabled"),
            [("enabled".to_string(), true, false)]
        );
        assert_eq!(
            set_words("if self.include(&label)"),
            [("include".to_string(), false, true)]
        );
        // Nothing a test can name: either side, a comparison, the negation of a part.
        assert!(w("else of if self.multi_line() && !self.is_context()").is_empty());
        assert!(w("unless signal < 0 || FORBIDDEN.contains(&signal)").is_empty());
        assert!(w("if !buf.is_empty() || dst.remaining() == 0").is_empty());
        assert!(w("if fut_size > BOX_FUTURE_THRESHOLD").is_empty());
        assert!(w("unless self.binary_byte_offset.is_some()").is_empty());
        assert!(w("match &self.kind => Kind::MultiThread").is_empty());
        // A collection that must not be empty: what fills it decides (`fill_need`).
        assert_eq!(w("else of if self.sunk.matches().is_empty()"), ["matches"]);
        assert_eq!(w("if !self.patterns.is_empty()"), ["patterns"]);
    }

    #[test]
    fn an_or_needs_one_word_of_each_clause() {
        let e = "((self.wtr.borrow().supports_color()) && (!self.config.colors.matched().is_none())) \
                 || self.config.column || self.config.replacement.is_some() || self.config.stats";
        assert_eq!(
            or_clauses(e).unwrap(),
            [
                ["supports_color", "column", "replacement", "stats"],
                ["colors", "column", "replacement", "stats"]
            ]
        );
        // A part with no setting: the `||` needs nothing.
        assert_eq!(or_clauses("self.config.column || !self.quiet"), None);
        assert_eq!(or_clauses("self.config.column || n > 1"), None);
        assert_eq!(or_clauses("self.config.column"), None);
        assert_eq!(
            self_field("self.config().colors.matched()").as_deref(),
            Some("colors")
        );
        assert_eq!(self_field("self.wtr.borrow()").as_deref(), Some("wtr"));
        assert_eq!(self_field("self.find(x).colors"), None);
        assert_eq!(self_field("other.colors"), None);
    }

    #[test]
    fn a_match_arm_on_a_project_variant_names_it() {
        assert_eq!(
            variant_of("match self => IoStack::Enabled(v)").as_deref(),
            Some("IoStack::Enabled")
        );
        assert_eq!(
            variant_of("match &self.kind => Kind::MultiThread").as_deref(),
            Some("Kind::MultiThread")
        );
        assert_eq!(
            variant_of("if let TimeDriver::Enabled { driver } = d").as_deref(),
            Some("TimeDriver::Enabled")
        );
        assert_eq!(variant_of("match x => Poll::Ready(v)"), None);
        assert_eq!(variant_of("match x => Some(v)"), None);
        assert_eq!(variant_of("match x => A::B | A::C"), None);
        assert_eq!(variant_of("unless x.is_none()"), None);
    }

    #[test]
    fn a_forwarder_only_calls_on() {
        let dir = tempfile::tempdir().unwrap();
        let src = "fn park(&mut self, h: &Handle) {\n    self.inner.park(h)\n}\n\
            fn block_on(&self, f: F) -> F::Output {\n    let n = size_of::<F>();\n    if n > 9 {\n        self.block_on_inner(Box::pin(f))\n    } else {\n        self.block_on_inner(f)\n    }\n}\n\
            fn deadline(&self, t: u64) -> u64 { self.to_tick(t + 1) }\n\
            fn work(&self) {\n    self.log();\n    self.to_tick(1);\n}\n";
        std::fs::write(dir.path().join("a.rs"), src).unwrap();
        let r = dir.path();
        assert!(forwards(r, "a.rs", 1, "park"));
        assert!(forwards(r, "a.rs", 4, "block_on_inner"));
        assert!(forwards(r, "a.rs", 12, "to_tick"));
        assert!(!forwards(r, "a.rs", 13, "to_tick"), "it also logs");
        assert!(!forwards(r, "a.rs", 1, "other"));
    }

    #[test]
    fn a_method_sets_a_word_only_on_its_own_object() {
        assert!(self_path_before(
            "        self.config.line_terminator = Some(t);",
            "line_terminator"
        ));
        assert!(self_path_before("        self.enable_io();", "enable_io"));
        assert!(!self_path_before(
            "    builder.line_terminator(Some(b'\\n'));",
            "line_terminator"
        ));
        assert!(!self_path_before(
            "    b.line_terminator(self.config.line_term);",
            "line_terminator"
        ));
        assert!(!self_path_before(
            "    self.line_terminator_x = 1;",
            "line_terminator"
        ));
    }

    #[test]
    fn guard_words_keep_what_a_test_can_set() {
        let bound: std::collections::HashSet<String> =
            ["start", "end", "stepper", "bytes", "rep", "min", "max"]
                .iter()
                .map(|w| w.to_string())
                .collect();
        assert!(
            guard_words("while let Some((start, end)) = stepper.next(bytes)", &bound).is_empty()
        );
        assert_eq!(
            guard_words(
                "match *rep => hir::Repetition { min, max: Some(max), .. } if min == max",
                &bound
            ),
            ["Repetition"]
        );
        assert_eq!(
            guard_words("if let Some(i) = self.config.binary.quit_byte()", &bound),
            ["config", "binary", "quit_byte"]
        );
        assert_eq!(
            guard_words("BinaryDetection::Quit(b) => return", &bound),
            ["BinaryDetection", "Quit"]
        );
    }

    #[test]
    fn test_parse_error_returns_32700() {
        let raw = call_server("not-valid-json\n");
        let resp = parse_first_response(&raw);
        assert_eq!(resp["jsonrpc"], "2.0");
        assert_eq!(resp["error"]["code"], -32700);
        // Per JSON-RPC 2.0, id must be null when id cannot be determined
        assert!(resp["id"].is_null(), "id must be null for parse errors");
    }

    // REF-67: unknown method returns -32601 (Method not found)
    #[test]
    fn test_unknown_method_returns_32601() {
        let req = r#"{"jsonrpc":"2.0","id":1,"method":"no_such_method","params":null}"#;
        let raw = call_server(&format!("{}\n", req));
        let resp = parse_first_response(&raw);
        assert_eq!(resp["error"]["code"], -32601);
    }

    // REF-67: missing required param returns -32602 (Invalid params), not -32603
    #[test]
    fn test_missing_param_returns_32602() {
        // search_code requires "pattern" — omit it
        let req = r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"search_code","arguments":{}}}"#;
        let raw = call_server(&format!("{}\n", req));
        let resp = parse_first_response(&raw);
        assert_eq!(resp["error"]["code"], -32602);
    }

    // Notification (no id) must produce no response
    #[test]
    fn test_notification_produces_no_response() {
        let notif = r#"{"jsonrpc":"2.0","method":"notifications/initialized","params":null}"#;
        let raw = call_server(&format!("{}\n", notif));
        assert!(
            raw.trim().is_empty(),
            "notification must not get a response"
        );
    }

    // REF-197 introduced the `instructions` field; 1.7.0 reversed its Stage-1
    // "no Claude-Code-isms" policy after field data showed 14 of 16 sessions
    // opened with a wrong argument name because deferred schemas were never
    // loaded. The text must now carry the ToolSearch hint (the call shapes left on
    // 2026-10-31: see MCP_INSTRUCTIONS).
    #[test]
    fn test_initialize_includes_instructions() {
        let req = r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"test","version":"1"}}}"#;
        let raw = call_server(&format!("{}\n", req));
        let resp = parse_first_response(&raw);

        let instructions = resp["result"]["instructions"]
            .as_str()
            .expect("instructions must be a string");
        assert!(!instructions.is_empty(), "instructions must be non-empty");
        assert!(
            instructions.contains("index_project"),
            "instructions must mention the index_project recovery step"
        );
        assert!(
            instructions.to_lowercase().contains("prefer"),
            "instructions must carry the prefer-Reflex directive"
        );
        assert!(
            instructions.to_lowercase().contains("grep"),
            "instructions must name the native tools Reflex replaces (grep/glob/ripgrep)"
        );
        assert!(
            instructions.contains(
                "ToolSearch(\"select:mcp__reflex__search_code,mcp__reflex__find_references\")"
            ),
            "instructions must tell deferred-schema harnesses how to load the tools"
        );

        // Pre-existing handshake fields must be unchanged.
        assert_eq!(resp["result"]["protocolVersion"], "2025-11-25");
        assert_eq!(resp["result"]["serverInfo"]["name"], "reflex");
    }

    /// The sentences that measurements tied to adoption and cost (CLAUDE.md, "MCP
    /// efficiency"): each one is here because removing it was tried or measured.
    #[test]
    fn test_instructions_keep_the_routing_rules() {
        assert!(
            !MCP_INSTRUCTIONS.contains("do NOT call ToolSearch"),
            "the false 'pre-loaded' claim must never come back"
        );
        assert!(
            !MCP_INSTRUCTIONS.contains("pre-loaded"),
            "the false 'pre-loaded' claim must never come back"
        );
        assert!(MCP_INSTRUCTIONS.contains("search_code regex:true"));
        assert!(
            !MCP_INSTRUCTIONS.contains("search_regex"),
            "search_regex is not listed"
        );
        assert!(MCP_INSTRUCTIONS.contains("not natural language"));
        for needle in [
            // Without it agents returned 1.3–1.9K-char previews per lookup.
            "To list where something occurs, use list_locations",
            // Code-only questions: Reflex wins only with this routing (0.64–0.69× cost).
            "use find_references; it drops those lines exactly, so do not re-check",
            // Adoption: other fallback wordings took it from 8/12 to 4/12 or 2/72.
            "If a Reflex tool fails, retry it once; only fall back to Grep/Glob after the retry also fails.",
        ] {
            assert!(MCP_INSTRUCTIONS.contains(needle), "lost: {needle}");
        }
    }

    /// The instructions no longer name the canonical arguments: the server rewrites
    /// the habitual wrong ones instead (see `MCP_INSTRUCTIONS`).
    #[test]
    fn test_wrong_argument_names_are_aliases() {
        for (wrong, right) in [
            ("query", "pattern"),
            ("symbol", "pattern"),
            ("text", "pattern"),
            ("max_results", "limit"),
            ("path", "file"),
        ] {
            assert!(
                ARG_ALIASES.contains(&(wrong, right)),
                "{wrong} must be an alias of {right}"
            );
        }
    }

    /// The coverage text must say what is true: ripgrep's defaults, which skip
    /// dot-directories. "Every tracked file" made an agent trust a false zero.
    #[test]
    fn test_coverage_text_matches_ripgrep_defaults() {
        // The coverage rule is stated once, in the instructions (2026-09-30); no tool
        // description may contradict it.
        assert!(MCP_INSTRUCTIONS.contains("dot-director"));
        let mut texts: Vec<String> = vec![MCP_INSTRUCTIONS.to_string()];
        for t in &tool_list() {
            texts.push(t["description"].as_str().unwrap().to_string());
        }
        for text in &texts {
            for bad in [
                "every tracked file",
                "every non-binary tracked file",
                "every file git tracks",
            ] {
                assert!(
                    !text.contains(bad),
                    "{bad:?} in {}",
                    &text[..text.len().min(120)]
                );
            }
        }
    }

    #[test]
    fn test_instructions_size_budget() {
        assert!(
            // 1900 (was 2400): the call shapes and argument rules left on 2026-10-31.
            // Claude Code puts the instructions in the prompt of every API call.
            MCP_INSTRUCTIONS.len() <= INSTRUCTIONS_BUDGET,
            "every API call carries the instructions; keep them under {INSTRUCTIONS_BUDGET} bytes (got {})",
            MCP_INSTRUCTIONS.len()
        );
    }

    const INSTRUCTIONS_BUDGET: usize = 1900;

    // ---- 1.7.0 argument validation -------------------------------------------

    fn call_tool(name: &str, args: &str) -> serde_json::Value {
        let req = format!(
            r#"{{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{{"name":"{}","arguments":{}}}}}"#,
            name, args
        );
        let raw = call_server(&format!("{}\n", req));
        parse_first_response(&raw)
    }

    fn spec(name: &str) -> &'static ToolSpec {
        tool_spec(name).expect("tool has a spec")
    }

    #[test]
    fn test_every_listed_tool_has_spec() {
        for tool in &tool_list() {
            let name = tool["name"].as_str().unwrap();
            let s = tool_spec(name).unwrap_or_else(|| panic!("no spec for {name}"));
            for req in &s.required {
                assert!(
                    s.valid.contains(req),
                    "{name}: required {req} not in properties"
                );
            }
        }
        assert!(tool_spec("no_such_tool").is_none());
    }

    #[test]
    fn test_alias_query_rewritten_to_pattern_with_warning() {
        let (args, warnings) = normalize_arguments(
            "search_code",
            spec("search_code"),
            json!({"query": "fn main"}),
        )
        .unwrap();
        assert_eq!(args["pattern"], "fn main");
        assert!(args.get("query").is_none());
        assert_eq!(
            warnings,
            vec!["argument \"query\" is deprecated; use \"pattern\""]
        );
    }

    #[test]
    fn test_alias_symbol_on_find_references() {
        let (args, warnings) = normalize_arguments(
            "find_references",
            spec("find_references"),
            json!({"symbol": "start_webauthn_registration"}),
        )
        .unwrap();
        assert_eq!(args["pattern"], "start_webauthn_registration");
        assert_eq!(warnings.len(), 1);
    }

    #[test]
    fn test_alias_max_results_to_limit_and_path_to_file() {
        let (args, warnings) = normalize_arguments(
            "search_code",
            spec("search_code"),
            json!({"pattern": "x", "max_results": "40", "path": "src/protocol/scim"}),
        )
        .unwrap();
        assert_eq!(args["limit"], 40, "alias then numeric-string coercion");
        assert_eq!(args["file"], "src/protocol/scim");
        assert!(args.get("max_results").is_none());
        assert!(args.get("path").is_none());
        assert_eq!(warnings.len(), 2);
    }

    #[test]
    fn test_alias_ignored_when_canonical_present() {
        let (args, warnings) = normalize_arguments(
            "search_code",
            spec("search_code"),
            json!({"pattern": "real", "query": "ignored"}),
        )
        .unwrap();
        assert_eq!(args["pattern"], "real");
        assert!(warnings[0].contains("ignored \"query\""));
    }

    #[test]
    fn test_path_is_real_key_on_get_dependencies_no_warning() {
        let (args, warnings) = normalize_arguments(
            "get_dependencies",
            spec("get_dependencies"),
            json!({"path": "src/main.rs"}),
        )
        .unwrap();
        assert_eq!(args["path"], "src/main.rs");
        assert!(warnings.is_empty());
    }

    #[test]
    fn test_unknown_argument_returns_32602_with_suggestion() {
        let resp = call_tool("search_code", r#"{"pattern":"x","max_resultz":5}"#);
        assert_eq!(resp["error"]["code"], -32602);
        assert_eq!(resp["error"]["data"]["kind"], "InvalidParams");
        let msg = resp["error"]["message"].as_str().unwrap();
        assert!(
            msg.starts_with("Unknown argument \"max_resultz\" for search_code"),
            "{msg}"
        );
        assert!(msg.contains("did you mean \"limit\""), "{msg}");
        assert!(
            msg.contains("Received: [\"max_resultz\",\"pattern\"]"),
            "{msg}"
        );
        assert!(msg.contains("Valid: [\"pattern\""), "{msg}");
    }

    #[test]
    fn test_unknown_argument_without_close_match_has_no_hint() {
        let resp = call_tool("search_code", r#"{"pattern":"x","zzzzzzzzzz":1}"#);
        assert_eq!(resp["error"]["code"], -32602);
        let msg = resp["error"]["message"].as_str().unwrap();
        assert!(!msg.contains("did you mean"), "{msg}");
    }

    #[test]
    fn test_missing_pattern_lists_received_and_valid() {
        let resp = call_tool("search_code", r#"{"limit": 5}"#);
        assert_eq!(resp["error"]["code"], -32602);
        let msg = resp["error"]["message"].as_str().unwrap();
        assert!(
            msg.starts_with("Missing required argument \"pattern\" for search_code"),
            "{msg}"
        );
        assert!(msg.contains("Received: [\"limit\"]"), "{msg}");
        assert!(msg.contains("Valid: ["), "{msg}");
    }

    #[test]
    fn test_numeric_string_limit_coerced_to_40() {
        let (args, _) = normalize_arguments(
            "search_code",
            spec("search_code"),
            json!({"pattern": "x", "limit": "40", "offset": " 3 "}),
        )
        .unwrap();
        assert_eq!(args["limit"].as_u64(), Some(40));
        assert_eq!(args["offset"].as_u64(), Some(3));
    }

    #[test]
    fn test_negative_and_non_numeric_limit_rejected() {
        for bad in [json!(-1), json!("abc"), json!(1.5), json!(true)] {
            let err = normalize_arguments(
                "search_code",
                spec("search_code"),
                json!({"pattern": "x", "limit": bad}),
            )
            .expect_err("must reject");
            let msg = err.to_string();
            assert!(
                msg.starts_with("Invalid value for \"limit\": expected a non-negative integer"),
                "{msg}"
            );
            let re = err.downcast_ref::<crate::errors::ReflexError>().unwrap();
            assert_eq!(re.kind(), "InvalidParams");
        }
    }

    #[test]
    fn test_bool_string_coerced() {
        let (args, _) = normalize_arguments(
            "search_code",
            spec("search_code"),
            json!({"pattern": "x", "paths": "true", "exact": "False"}),
        )
        .unwrap();
        assert_eq!(args["paths"], true);
        assert_eq!(args["exact"], false);
        let err = normalize_arguments(
            "search_code",
            spec("search_code"),
            json!({"pattern": "x", "paths": "yes"}),
        )
        .expect_err("must reject");
        assert!(err.to_string().contains("expected a boolean"));
    }

    #[test]
    fn test_pattern_non_string_typed_error() {
        let resp = call_tool("search_code", r#"{"pattern": 42}"#);
        assert_eq!(resp["error"]["code"], -32602);
        let msg = resp["error"]["message"].as_str().unwrap();
        assert_eq!(
            msg,
            "Invalid value for \"pattern\": expected a string, got 42"
        );
    }

    #[test]
    fn test_glob_string_promoted_to_array() {
        let (args, _) = normalize_arguments(
            "search_code",
            spec("search_code"),
            json!({"pattern": "x", "glob": "src/**/*.rs"}),
        )
        .unwrap();
        assert_eq!(args["glob"], json!(["src/**/*.rs"]));
    }

    #[test]
    fn test_non_object_arguments_rejected() {
        let resp = call_tool("search_code", r#""just a string""#);
        assert_eq!(resp["error"]["code"], -32602);
        let (args, _) = normalize_arguments(
            "check_index_status",
            spec("check_index_status"),
            Value::Null,
        )
        .unwrap();
        assert_eq!(args, json!({}));
    }

    #[test]
    fn test_warnings_survive_columnar_and_prose() {
        let data = to_columnar(sample_search_response());
        let out = finish_tool_result(data, vec!["w1".to_string()]);
        let text: Value =
            serde_json::from_str(out["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(text["warnings"], json!(["w1"]));
        assert!(text["rows"].is_array());

        let out = finish_tool_result(Value::String("prose".into()), vec!["w1".to_string()]);
        assert_eq!(out["content"][0]["text"], "prose\n\nwarnings: w1");
        let out = finish_tool_result(json!({"a": 1}), vec![]);
        assert_eq!(out["content"][0]["text"], r#"{"a":1}"#);
    }

    #[test]
    fn test_index_not_found_message_names_index_project() {
        let e: anyhow::Error = crate::errors::ReflexError::IndexNotFound.into();
        let msg = mcp_facing_message(&e, true);
        assert!(msg.contains("index_project"), "{msg}");
        assert!(!msg.contains("rfx index"), "{msg}");
        let e: anyhow::Error =
            crate::errors::ReflexError::CacheCorrupted("content.bin is too small".into()).into();
        let msg = mcp_facing_message(&e, true);
        assert!(msg.contains("content.bin is too small"), "{msg}");
        assert!(msg.contains("index_project"), "{msg}");
        assert!(!msg.contains("rfx "), "{msg}");
    }

    /// Claude Code cannot call a tool `tools/list` does not show: with
    /// `index_project` unlisted, the advice and `action_required` name the CLI.
    #[test]
    fn test_unlisted_index_tool_advice_names_the_cli() {
        let e: anyhow::Error = crate::errors::ReflexError::IndexNotFound.into();
        let msg = mcp_facing_message(&e, false);
        assert!(msg.contains("Run `rfx index`"), "{msg}");
        assert!(!msg.contains("index_project"), "{msg}");
        let e: anyhow::Error =
            crate::errors::ReflexError::CacheCorrupted("content.bin is too small".into()).into();
        let msg = mcp_facing_message(&e, false);
        assert!(msg.contains("Run `rfx index --force`"), "{msg}");
        assert!(!msg.contains("index_project"), "{msg}");

        let mut data = json!({"status": "stale", "warning": {"action_required": "index_project"}});
        cli_index_action(&mut data);
        assert_eq!(data["warning"]["action_required"], "rfx index");
        let mut data = json!({"status": "missing", "action_required": "index_project"});
        cli_index_action(&mut data);
        assert_eq!(data["action_required"], "rfx index");
        let mut data = json!("gather_context prose");
        cli_index_action(&mut data);
        assert_eq!(data, "gather_context prose");
    }

    fn listed_names(listing: &ToolListing) -> Vec<String> {
        handle_list_tools(None, listing).unwrap()["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["name"].as_str().unwrap().to_string())
            .collect()
    }

    /// 2026-10-27: four tools are unlisted by default; `[mcp] extra_tools` lists them,
    /// and `--no-update` lists the two index tools (the only way to refresh then).
    #[test]
    fn test_hidden_tools_are_listed_on_request() {
        let default = ToolListing {
            structural: true,
            extra: Vec::new(),
            auto_update: true,
            hidden_params: true,
        };
        assert_eq!(
            listed_names(&default),
            [
                "search_code",
                "list_locations",
                "find_references",
                "get_dependencies",
                "analyze",
            ]
        );
        let extra = ToolListing {
            extra: vec!["search_ast".into(), "check_index_status".into()],
            ..default.clone()
        };
        let names = listed_names(&extra);
        assert!(names.contains(&"search_ast".to_string()), "{names:?}");
        assert!(
            names.contains(&"check_index_status".to_string()),
            "{names:?}"
        );
        assert!(!names.contains(&"index_project".to_string()), "{names:?}");
        assert!(!names.contains(&"gather_context".to_string()), "{names:?}");

        let no_update = ToolListing {
            auto_update: false,
            ..default.clone()
        };
        let names = listed_names(&no_update);
        assert!(names.contains(&"index_project".to_string()), "{names:?}");
        assert!(
            names.contains(&"check_index_status".to_string()),
            "{names:?}"
        );
        assert!(!names.contains(&"search_ast".to_string()), "{names:?}");
        assert_eq!(names.len(), 7, "{names:?}");

        let config = crate::semantic::config::McpConfig {
            enable_structural_tools: false,
            extra_tools: vec!["gather_context".into(), "no_such_tool".into()],
        };
        let names = listed_names(&ToolListing::from_config(&config, true));
        assert!(names.contains(&"gather_context".to_string()), "{names:?}");
        assert!(!names.contains(&"analyze".to_string()), "{names:?}");
        assert_eq!(names.len(), 5, "{names:?}");
    }

    /// 2026-10-28: the listed search schemas drop `HIDDEN_PARAMS`, the server still
    /// accepts them, and `search_ast` keeps its `force`.
    #[test]
    fn test_hidden_params_are_unlisted_but_accepted() {
        let listing = ToolListing {
            structural: true,
            extra: vec!["search_ast".into()],
            auto_update: true,
            hidden_params: true,
        };
        let listed = handle_list_tools(None, &listing).unwrap();
        for tool in listed["tools"].as_array().unwrap() {
            let name = tool["name"].as_str().unwrap();
            let props = tool["inputSchema"]["properties"].as_object().unwrap();
            if SEARCH_TOOLS.contains(&name) {
                for param in HIDDEN_PARAMS {
                    assert!(!props.contains_key(param), "{name} lists {param}");
                }
                assert!(props.contains_key("glob"), "{name}");
            }
            if name == "search_ast" {
                assert!(props.contains_key("force"));
            }
        }
        let (args, warnings) = normalize_arguments(
            "search_code",
            spec("search_code"),
            json!({"pattern": "x", "exclude": ["vendor/"], "force": true, "expand": true,
                   "exact": true, "dependencies": true, "preview_length": 40}),
        )
        .expect("hidden parameters are accepted");
        assert!(warnings.is_empty(), "{warnings:?}");
        assert_eq!(args["exclude"], json!(["vendor/"]));

        // REFLEX_MCP_HIDDEN_PARAMS=0 lists them again (the benchmark's A/B arm).
        let all = ToolListing {
            hidden_params: false,
            ..listing
        };
        let listed = handle_list_tools(None, &all).unwrap();
        let search_code = &listed["tools"][0]["inputSchema"]["properties"];
        assert!(search_code.get("exclude").is_some(), "{search_code}");

        let e = anyhow::anyhow!("Query too broad - would be expensive to execute");
        assert!(mcp_facing_message(&e, false).contains("\"force\": true"));
    }

    /// A plugin's server has another tool prefix; the ToolSearch line follows it.
    #[test]
    fn test_tool_prefix_renames_the_tool_search_line() {
        let base = || std::borrow::Cow::Borrowed(MCP_INSTRUCTIONS);
        assert_eq!(with_tool_prefix(base(), None), MCP_INSTRUCTIONS);
        assert_eq!(with_tool_prefix(base(), Some("  ")), MCP_INSTRUCTIONS);
        assert_eq!(
            with_tool_prefix(base(), Some(DEFAULT_TOOL_PREFIX)),
            MCP_INSTRUCTIONS
        );
        let text = with_tool_prefix(base(), Some("mcp__plugin_reflex-mcp_reflex__"));
        assert!(text.contains(
            "ToolSearch(\"select:mcp__plugin_reflex-mcp_reflex__search_code,mcp__plugin_reflex-mcp_reflex__find_references\")"
        ));
        assert!(!text.contains("select:mcp__reflex__"), "{text}");
    }

    /// The freshness paragraph names the index tools only when they are listed.
    #[test]
    fn test_instructions_follow_the_listing() {
        assert!(MCP_INSTRUCTIONS.contains(FRESHNESS_TEXT));
        let default = ToolListing {
            structural: true,
            extra: Vec::new(),
            auto_update: true,
            hidden_params: true,
        };
        let text = instructions(&default);
        assert!(!text.contains("index_project"), "{text}");
        assert!(!text.contains("check_index_status"), "{text}");

        let listed = ToolListing {
            extra: vec!["index_project".into()],
            ..default.clone()
        };
        let text = instructions(&listed);
        assert!(
            text.contains("never call index_project or check_index_status after edits"),
            "{text}"
        );

        let no_update = ToolListing {
            auto_update: false,
            ..default
        };
        let text = instructions(&no_update);
        assert!(
            text.contains("after edits, call index_project before you search"),
            "{text}"
        );
        assert!(!text.contains("updates itself"), "{text}");
        assert!(text.len() <= INSTRUCTIONS_BUDGET, "{}", text.len());
    }

    #[test]
    fn test_levenshtein_and_nearest_key() {
        assert_eq!(levenshtein("kitten", "sitting"), 3);
        assert_eq!(levenshtein("", "abc"), 3);
        let valid: Vec<String> = ["pattern", "limit", "offset"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert_eq!(nearest_key("limt", &valid), Some("limit"));
        assert_eq!(nearest_key("zzzzzzzz", &valid), None);
    }

    // REF-215: make_tool_result must emit ONLY the spec-guaranteed content[text]
    // JSON string — no structuredContent key. Dropped per the REF-196 board
    // decision so no client can consume both fields and double-count tokens.
    #[test]
    fn test_make_tool_result_content_text_only() {
        let data = json!({"status": "fresh", "count": 3});
        let result = super::make_tool_result(data.clone());

        // No structuredContent key anywhere in the result.
        assert!(
            result.get("structuredContent").is_none(),
            "make_tool_result must not emit structuredContent (REF-215): {result}"
        );

        // content[text] is the data serialized as a JSON string and round-trips
        // back to the original object.
        assert_eq!(result["content"][0]["type"], "text");
        let text = result["content"][0]["text"]
            .as_str()
            .expect("content[0].text must be a string");
        let roundtrip: serde_json::Value =
            serde_json::from_str(text).expect("content[text] must be valid JSON");
        assert_eq!(roundtrip, data);

        // The result object carries exactly the `content` key and nothing else,
        // so the tool-result shape is strictly content[text]-only.
        assert_eq!(
            result.as_object().map(|o| o.len()),
            Some(1),
            "result must contain only the `content` key: {result}"
        );
    }

    // REF-209: columnar output is the shipped default unless a caller opts out.
    #[test]
    fn test_columnar_enabled_default_on() {
        // Relies on REFLEX_MCP_COLUMNAR being unset in the harness environment.
        assert!(super::columnar_enabled());
    }

    // REF-212: the startup diagnostic must faithfully report every resolved flag
    // plus build provenance, so a stale binary or an un-honoured env toggle is
    // visible in Claude Code's mcp-logs for any trial.
    #[test]
    fn test_startup_flags_line_reports_resolved_flags() {
        // REF-215: only columnar + structural_tools remain (structuredContent /
        // sc_stage2 were removed along with the env vars that drove them).
        let line = super::startup_flags_line(false, &listing_for(true, None), false);
        assert!(line.starts_with("reflex-mcp startup:"), "line: {line}");
        assert!(line.contains("columnar=off"), "line: {line}");
        assert!(line.contains("structural_tools=on"), "line: {line}");
        assert!(line.contains("grouped=off"), "line: {line}");
        assert!(line.contains("hidden_params=on"), "line: {line}");
        // Build provenance present so an out-of-date rfx is identifiable.
        assert!(line.contains("build="), "line: {line}");
        // The removed flags must not reappear in the diagnostic.
        assert!(!line.contains("structuredContent"), "line: {line}");
        assert!(!line.contains("sc_stage2"), "line: {line}");

        // Inverting every flag flips exactly the on/off tokens.
        let off = super::startup_flags_line(true, &listing_for(false, None), true);
        assert!(off.contains("columnar=on"), "line: {off}");
        assert!(off.contains("structural_tools=off"), "line: {off}");
        assert!(off.contains("grouped=on"), "line: {off}");

        // The tools the listing leaves out, so a benchmark arm shows its surface.
        let listing = listing_for(true, Some(UpdateOptions::library()));
        let line = super::startup_flags_line(true, &listing, true);
        assert!(
            line.contains("unlisted=search_ast,gather_context,index_project,check_index_status"),
            "line: {line}"
        );
        let all = ToolListing {
            extra: HIDDEN_TOOLS.iter().map(|t| t.to_string()).collect(),
            ..listing
        };
        let line = super::startup_flags_line(true, &all, true);
        assert!(line.contains("unlisted=none"), "line: {line}");
    }

    #[test]
    fn grouped_locations_enabled_default_on() {
        // Relies on REFLEX_MCP_GROUPED being unset in the harness environment.
        assert!(super::grouped_locations_enabled());
    }

    fn location_groups() -> Vec<crate::models::FileGroupedResult> {
        let m = |line: usize, preview: &str| crate::models::MatchResult {
            kind: crate::models::SymbolKind::Unknown(String::new()),
            symbol: None,
            span: crate::models::Span {
                start_line: line,
                end_line: line,
            },
            preview: preview.to_string(),
            context_before: Vec::new(),
            context_after: Vec::new(),
        };
        let g = |path: &str, matches| crate::models::FileGroupedResult {
            path: path.to_string(),
            language: crate::models::Language::Rust,
            dependencies: None,
            matches,
        };
        vec![
            g("src/a.rs", vec![m(3, "  fn a() {\n}"), m(40, "a();")]),
            g("src/b/c.rs", vec![m(7, &format!("x{}", "y".repeat(130)))]),
        ]
    }

    #[test]
    fn locations_are_grouped_by_file() {
        let groups = location_groups();
        assert_eq!(
            super::locations_json(&groups, false, true),
            json!({"src/a.rs": [3, 40], "src/b/c.rs": [7]})
        );
        let with = super::locations_json(&groups, true, true);
        assert_eq!(with["src/a.rs"], json!([[3, "fn a() {"], [40, "a();"]]));
        let long = with["src/b/c.rs"][0][1].as_str().unwrap();
        assert_eq!(long.chars().count(), super::LOCATION_PREVIEW_CHARS + 1);
        assert!(long.ends_with('…'));
    }

    #[test]
    fn flat_locations_keep_the_old_shape() {
        let groups = location_groups();
        assert_eq!(
            super::locations_json(&groups, false, false),
            json!([
                {"path": "src/a.rs", "line": 3},
                {"path": "src/a.rs", "line": 40},
                {"path": "src/b/c.rs", "line": 7}
            ])
        );
        let with = super::locations_json(&groups, true, false);
        assert_eq!(
            with[1],
            json!({"path": "src/a.rs", "line": 40, "preview": "a();"})
        );
    }

    /// A representative two-file list-mode search response (post-flattening),
    /// mixing a symbol match and a plain-text match.
    fn sample_search_response() -> serde_json::Value {
        json!({
            "status": "fresh",
            "pagination": {"total": 2, "count": 2, "offset": 0, "limit": 200, "has_more": false},
            "results": [
                {
                    "path": "src/mcp.rs",
                    "language": "rust",
                    "matches": [
                        {"kind": "Function", "symbol": "make_tool_result",
                         "span": {"start_line": 955, "end_line": 957}, "preview": "fn make_tool_result"}
                    ]
                },
                {
                    "path": "src/query.rs",
                    "language": "rust",
                    "matches": [
                        {"span": {"start_line": 10, "end_line": 10}, "preview": "let x = 1;"},
                        {"span": {"start_line": 20, "end_line": 20}, "preview": "let y = 2;"}
                    ]
                }
            ],
            "total_count": 2,
            "returned_count": 2,
            "has_more": false
        })
    }

    // REF-209: `results` array is replaced by columns/rows; one row per match.
    #[test]
    fn test_to_columnar_reshapes_results() {
        let out = super::to_columnar(sample_search_response());

        // `results` is gone, replaced by `columns` + `rows`.
        assert!(out.get("results").is_none(), "results must be removed");
        let columns = out["columns"].as_array().expect("columns array");
        let rows = out["rows"].as_array().expect("rows array");

        // The five base columns always lead; kind/symbol appended because one
        // match carries them. No context columns (none present).
        let col_names: Vec<&str> = columns.iter().filter_map(|c| c.as_str()).collect();
        assert_eq!(
            col_names,
            vec![
                "path",
                "language",
                "start_line",
                "end_line",
                "preview",
                "kind",
                "symbol"
            ]
        );

        // One row per match across all files (1 + 2 = 3).
        assert_eq!(rows.len(), 3);

        // Symbol row is fully populated and positionally aligned to columns.
        assert_eq!(
            rows[0],
            json!([
                "src/mcp.rs",
                "rust",
                955,
                957,
                "fn make_tool_result",
                "Function",
                "make_tool_result"
            ])
        );
        // Plain-text rows carry null in the trailing optional columns.
        assert_eq!(
            rows[1],
            json!(["src/query.rs", "rust", 10, 10, "let x = 1;", null, null])
        );
        assert_eq!(
            rows[2],
            json!(["src/query.rs", "rust", 20, 20, "let y = 2;", null, null])
        );
    }

    // REF-209: top-level metadata (status/pagination/scalars) survives the reshape.
    #[test]
    fn test_to_columnar_preserves_metadata() {
        let out = super::to_columnar(sample_search_response());
        assert_eq!(out["status"], "fresh");
        assert_eq!(out["total_count"], 2);
        assert_eq!(out["returned_count"], 2);
        assert_eq!(out["has_more"], false);
        assert_eq!(out["pagination"]["total"], 2);
        assert_eq!(out["pagination"]["limit"], 200);
    }

    // REF-209: a pure full-text result (no kind/symbol/context) stays at the five
    // base columns — no all-null padding claws back the token saving.
    #[test]
    fn test_to_columnar_omits_absent_optional_columns() {
        let data = json!({
            "status": "fresh",
            "pagination": {"total": 1, "count": 1, "offset": 0, "limit": 200, "has_more": false},
            "results": [{
                "path": "a.rs", "language": "rust",
                "matches": [{"span": {"start_line": 1, "end_line": 1}, "preview": "struct X"}]
            }],
            "total_count": 1, "returned_count": 1, "has_more": false
        });
        let out = super::to_columnar(data);
        let col_names: Vec<&str> = out["columns"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|c| c.as_str())
            .collect();
        assert_eq!(
            col_names,
            vec!["path", "language", "start_line", "end_line", "preview"]
        );
        assert_eq!(out["rows"][0], json!(["a.rs", "rust", 1, 1, "struct X"]));
    }

    // REF-209: context columns appear only when a match carries context lines.
    #[test]
    fn test_to_columnar_includes_context_columns_when_present() {
        let data = json!({
            "status": "fresh",
            "pagination": {"total": 1, "count": 1, "offset": 0, "limit": 200, "has_more": false},
            "results": [{
                "path": "a.rs", "language": "rust",
                "matches": [{
                    "span": {"start_line": 5, "end_line": 5}, "preview": "hit",
                    "context_before": ["above"], "context_after": ["below"]
                }]
            }],
            "total_count": 1, "returned_count": 1, "has_more": false
        });
        let out = super::to_columnar(data);
        let col_names: Vec<&str> = out["columns"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|c| c.as_str())
            .collect();
        assert_eq!(
            col_names,
            vec![
                "path",
                "language",
                "start_line",
                "end_line",
                "preview",
                "context_before",
                "context_after"
            ]
        );
        assert_eq!(
            out["rows"][0],
            json!(["a.rs", "rust", 5, 5, "hit", ["above"], ["below"]])
        );
    }

    // REF-209: count-mode / non-results shapes pass through untouched, so
    // `to_columnar` is safe to call on any success value.
    #[test]
    fn test_to_columnar_passthrough_non_results() {
        let count = json!({"count": 7, "pattern": "foo"});
        assert_eq!(super::to_columnar(count.clone()), count);

        let scalar = json!("not an object");
        assert_eq!(super::to_columnar(scalar.clone()), scalar);
    }

    // REF-200: tool schemas must advertise the correct default limit (200, raised from 50 in REF-191) and max cap (500)
    #[test]
    fn test_tool_schema_limit_defaults() {
        let req = r#"{"jsonrpc":"2.0","id":5,"method":"tools/list","params":null}"#;
        let raw = call_server(&format!("{}\n", req));
        let resp = parse_first_response(&raw);
        let tools = resp["result"]["tools"].as_array().expect("tools array");

        let find_tool = |name: &str| {
            tools
                .iter()
                .find(|t| t["name"] == name)
                .unwrap_or_else(|| panic!("tool '{}' not found", name))
        };

        for tool_name in &["search_code", "find_references"] {
            let tool = find_tool(tool_name);
            let limit_desc = tool["inputSchema"]["properties"]["limit"]["description"]
                .as_str()
                .unwrap_or_else(|| panic!("{}: missing limit description", tool_name));
            assert!(
                limit_desc.contains("200"),
                "{}: limit description should mention default 200, got: {}",
                tool_name,
                limit_desc
            );
            assert!(
                limit_desc.contains("500"),
                "{}: limit description should mention max 500, got: {}",
                tool_name,
                limit_desc
            );
        }
    }

    // REF-189: structural tools absent when enable_structural_tools = false
    #[test]
    fn test_structural_tools_gated_by_flag() {
        // Since 2026-09-30 the structural analyses are one tool, `analyze`.
        const STRUCTURAL: &[&str] = &["analyze"];
        const ALWAYS_ON: &[&str] = &["search_code", "list_locations", "get_dependencies"];

        let req = r#"{"jsonrpc":"2.0","id":10,"method":"tools/list","params":null}"#;

        // Default (structural enabled): all 5 structural tools present
        let raw_on = call_server_with_structural(&format!("{}\n", req), true);
        let resp_on = parse_first_response(&raw_on);
        let tools_on = resp_on["result"]["tools"].as_array().expect("tools array");
        let names_on: Vec<&str> = tools_on.iter().filter_map(|t| t["name"].as_str()).collect();
        for name in STRUCTURAL {
            assert!(
                names_on.contains(name),
                "structural tool '{}' should appear when flag=true",
                name
            );
        }

        // Disabled: structural tools absent, day-to-day tools still present
        let raw_off = call_server_with_structural(&format!("{}\n", req), false);
        let resp_off = parse_first_response(&raw_off);
        let tools_off = resp_off["result"]["tools"].as_array().expect("tools array");
        let names_off: Vec<&str> = tools_off
            .iter()
            .filter_map(|t| t["name"].as_str())
            .collect();
        for name in STRUCTURAL {
            assert!(
                !names_off.contains(name),
                "structural tool '{}' must be absent when flag=false",
                name
            );
        }
        for name in ALWAYS_ON {
            assert!(
                names_off.contains(name),
                "always-on tool '{}' must remain when flag=false",
                name
            );
        }
    }

    // REF-186: find_references should filter string/comment matches by default
    #[test]
    fn test_is_in_string_or_comment_filters_comment() {
        // Pattern inside a Rust single-line comment should be filtered
        let line = "let x = 5; // extract_symbols here";
        assert!(
            super::is_in_string_or_comment(crate::models::Language::Rust, line, "extract_symbols"),
            "pattern in comment should be classified as non-code"
        );
    }

    #[test]
    fn test_is_in_string_or_comment_filters_string_literal() {
        // Pattern inside a string literal should be filtered
        let line = r#"let s = "extract_symbols";"#;
        assert!(
            super::is_in_string_or_comment(crate::models::Language::Rust, line, "extract_symbols"),
            "pattern in string literal should be classified as non-code"
        );
    }

    #[test]
    fn test_is_in_string_or_comment_keeps_real_code() {
        // Pattern in real code should NOT be filtered
        let line = "fn extract_symbols(source: &str) -> Vec<SearchResult> {";
        assert!(
            !super::is_in_string_or_comment(crate::models::Language::Rust, line, "extract_symbols"),
            "real function name should not be classified as non-code"
        );
    }

    #[test]
    fn test_is_in_string_or_comment_mixed_line_keeps_match() {
        // When a line has the pattern both in a string AND in real code, the match
        // should be kept (conservative: real code occurrence wins)
        let line = r#"let _s = "extract_symbols"; extract_symbols(data);"#;
        assert!(
            !super::is_in_string_or_comment(crate::models::Language::Rust, line, "extract_symbols"),
            "when pattern appears in code on the same line, match should be kept"
        );
    }

    #[test]
    fn test_is_in_string_or_comment_unknown_language_keeps_match() {
        // Unknown language has no filter — always keep the match (conservative)
        let line = "extract_symbols in some unknown syntax";
        assert!(
            !super::is_in_string_or_comment(
                crate::models::Language::Unknown,
                line,
                "extract_symbols"
            ),
            "unknown language should never filter matches"
        );
    }

    #[test]
    fn test_find_references_schema_has_include_strings() {
        let tools_json =
            call_server(r#"{"jsonrpc":"2.0","id":1,"method":"tools/list","params":null}"#);
        let resp = parse_first_response(&tools_json);
        let tools = resp["result"]["tools"].as_array().expect("tools array");
        let find_refs = tools
            .iter()
            .find(|t| t["name"] == "find_references")
            .expect("find_references tool");
        let props = &find_refs["inputSchema"]["properties"];
        assert!(
            !props["include_strings"].is_null(),
            "find_references inputSchema must expose include_strings parameter"
        );
    }

    // REF-187: search_code and find_references must expose mode parameter
    #[test]
    fn test_count_mode_schema_exposed_on_search_tools() {
        let raw = call_server(r#"{"jsonrpc":"2.0","id":1,"method":"tools/list","params":null}"#);
        let resp = parse_first_response(&raw);
        let tools = resp["result"]["tools"].as_array().expect("tools array");

        for tool_name in &["search_code", "find_references"] {
            let tool = tools
                .iter()
                .find(|t| t["name"] == *tool_name)
                .unwrap_or_else(|| panic!("tool '{}' not found", tool_name));
            let props = &tool["inputSchema"]["properties"];
            assert!(
                !props["mode"].is_null(),
                "'{}' inputSchema must expose 'mode' parameter (REF-187)",
                tool_name
            );
            let enum_vals = props["mode"]["enum"]
                .as_array()
                .unwrap_or_else(|| panic!("'{}' mode must have enum values", tool_name));
            let vals: Vec<&str> = enum_vals.iter().filter_map(|v| v.as_str()).collect();
            assert!(
                vals.contains(&"count") && vals.contains(&"list"),
                "'{}' mode enum must contain 'count' and 'list', got {:?}",
                tool_name,
                vals
            );
        }
    }

    // REF-187: count mode must return {count, pattern} without match bodies
    // This test verifies the handler shape via a missing-index path (schema-level only,
    // since integration tests with a real index live in tests/).
    #[test]
    fn test_count_mode_missing_required_param_still_returns_32602() {
        // Ensure count mode parsing doesn't interfere with required param validation.
        let req = r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"search_code","arguments":{"mode":"count"}}}"#;
        let raw = call_server(&format!("{}\n", req));
        let resp = parse_first_response(&raw);
        // Missing pattern → must still return InvalidParams (-32602), not a crash
        assert_eq!(
            resp["error"]["code"], -32602,
            "count mode must not bypass required-param validation"
        );
    }
}
