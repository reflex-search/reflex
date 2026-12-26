//! Query filter types and stateless filtering helpers

use regex::Regex;

use crate::models::SymbolKind;

/// The time a query may take (`QueryFilter::timeout_secs`), counted from `start`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TimeLimit {
    secs: u64,
    /// `None`: no limit (0, or a time past the clock's end).
    end: Option<std::time::Instant>,
}

impl TimeLimit {
    pub(crate) fn start(secs: u64) -> Self {
        let end = std::time::Instant::now().checked_add(std::time::Duration::from_secs(secs));
        Self {
            secs,
            end: end.filter(|_| secs > 0),
        }
    }

    /// A limit shorter than the whole seconds a user can give.
    #[cfg(test)]
    pub(crate) fn ending_in(time: std::time::Duration) -> Self {
        Self {
            secs: 1,
            end: Some(std::time::Instant::now() + time),
        }
    }

    pub(crate) fn is_over(&self) -> bool {
        self.end.is_some_and(|end| std::time::Instant::now() > end)
    }

    /// An error once the time is over; `advice` says how to make the query faster.
    pub(crate) fn check(&self, advice: &str) -> anyhow::Result<()> {
        anyhow::ensure!(
            !self.is_over(),
            "Query timeout exceeded ({} seconds).\n\n{advice}",
            self.secs
        );
        Ok(())
    }
}

/// Query filter options
#[derive(Debug, Clone)]
pub struct QueryFilter {
    /// Language filter (None = all languages)
    pub language: Option<crate::models::Language>,
    /// Symbol kind filter (None = all kinds)
    pub kind: Option<SymbolKind>,
    /// Use AST pattern matching (vs lexical search)
    pub use_ast: bool,
    /// Use regex pattern matching
    pub use_regex: bool,
    /// Maximum number of results
    pub limit: Option<usize>,
    /// Search symbol definitions only (vs full-text)
    pub symbols_mode: bool,
    /// Show full symbol body (from span.start_line to span.end_line)
    pub expand: bool,
    /// File path filter (substring match)
    pub file_pattern: Option<String>,
    /// Exact symbol name match (no substring matching)
    pub exact: bool,
    /// Use substring matching instead of word-boundary matching (opt-in, expansive)
    pub use_contains: bool,
    /// Match letters regardless of case (`rg -i`). Applies to whole-identifier,
    /// substring and regex line searches alike; the engine runs the query as a
    /// `(?i)` regex whose literals are looked up under every case variant.
    pub ignore_case: bool,
    /// Set by the engine when it rewrote a literal pattern into a regex (brackets,
    /// `ignore_case`): the original literal. Drives the broad-query guard (which
    /// must judge the literal's length, not the regex's) and the result `kind`.
    #[doc(hidden)]
    pub rewritten_from: Option<String>,
    /// Drop plain-text-tier results (docs, config, templates) from this query.
    ///
    /// The tier is included by default, because an agent searching for a config key
    /// wants the YAML as well as the struct. It is excluded for questions that are
    /// only meaningful about code — `find_references` in particular, whose reference
    /// search is a plain trigram scan and would otherwise return the name in a
    /// changelog entry as a "call site".
    pub exclude_text: bool,
    /// Search lock files too (`Cargo.lock`, `package-lock.json`, …). They are
    /// indexed but left out of every search by default; `lang: "lock"` selects
    /// them alone.
    pub include_locks: bool,
    /// Search generated files too (`*.pb.go`, `*.min.js`, `*.map`, …). Same
    /// default as lock files; `lang: "generated"` selects them alone.
    pub include_generated: bool,
    /// Count matches without materialising them: no previews, no grouping, no
    /// result rows. `total_count` / `pagination.total` carry the exact line count
    /// and `QueryResponse.file_count` the files with a match. Honoured only by the
    /// full-text line searches (trigram and regex) with no `limit`; symbol and AST
    /// searches ignore it. Set by `--count`, `mode: "count"` and `count_occurrences`.
    pub count_only: bool,
    /// Query timeout in seconds (0 = no timeout)
    pub timeout_secs: u64,
    /// Glob patterns to include (empty = all files)
    pub glob_patterns: Vec<String>,
    /// Glob patterns to exclude (applied after includes)
    pub exclude_patterns: Vec<String>,
    /// Return only unique file paths (deduplicated)
    pub paths_only: bool,
    /// Pagination offset (skip first N results after sorting)
    pub offset: Option<usize>,
    /// Force execution of potentially expensive queries (bypass broad query detection)
    pub force: bool,
    /// Suppress warning/info output (for --json mode to ensure pure JSON output)
    pub suppress_output: bool,
    /// Include dependency information in results
    pub include_dependencies: bool,
    /// Number of context lines to show before and after each match (default: 0 = disabled)
    pub context_lines: usize,
    /// Record per-phase timings into `QueryResponse.timings`.
    pub collect_timings: bool,
    /// Verify every candidate even with a `limit`, so `pagination.total` is exact.
    /// Set by callers whose contract promises an exact total for a page
    /// (`find_references`). Without it, a list-mode search stops once the page is
    /// full and reports `total_is_exact: false`.
    pub require_exact_total: bool,
    /// Test-only: Override large index threshold (None = use default of 20,000)
    #[doc(hidden)]
    pub test_large_index_threshold: Option<usize>,
    /// Test-only: Override short pattern threshold (None = use default of 4)
    #[doc(hidden)]
    pub test_short_pattern_threshold: Option<usize>,
}

/// The page size of a search when the caller gives no `limit`: `rfx query`, `rfx serve`
/// `/query`, MCP `search_code`, `find_references` and `search_ast` (the front-end table,
/// `src/front_ends.rs`). Raised from 50 to 200 for MCP (REF-191), and for the CLI and
/// serve from 100 (2026-12-14).
///
/// Rationale: the efficacy benchmark's residual gap was **turn count** — Reflex
/// reached parity only when it answered in the same number of turns as `grep`.
/// `grep -rn` returns every occurrence in one shot; a 50-result default forces
/// an agent doing a find-all task (e.g. 122 occurrences of `extract_symbols`)
/// to paginate, spending an extra call for the same answer. 200 covers the
/// overwhelming majority of find-all result sets in a single "decisive" call
/// while still bounding token cost (MCP caps an explicit limit at 500). Callers
/// who want a cheap cardinality probe should use a count.
pub const DEFAULT_PAGE: usize = 200;

impl Default for QueryFilter {
    fn default() -> Self {
        Self {
            language: None,
            kind: None,
            use_ast: false,
            use_regex: false,
            limit: Some(DEFAULT_PAGE),
            symbols_mode: false,
            expand: false,
            file_pattern: None,
            exact: false,
            use_contains: false, // Default: word-boundary matching
            ignore_case: false,  // Default: case-sensitive
            rewritten_from: None,
            exclude_text: false,      // Default: docs and config are searched too
            include_locks: false,     // Default: lock files stay out
            include_generated: false, // Default: generated files stay out
            count_only: false,        // Default: materialise results
            timeout_secs: 30,         // 30 seconds default timeout
            glob_patterns: Vec::new(),
            exclude_patterns: Vec::new(),
            paths_only: false,
            offset: None,
            force: false,                       // Default: enable broad query detection
            suppress_output: false,             // Default: show warnings/info
            include_dependencies: false,        // Default: don't load dependencies for performance
            context_lines: 0,                   // Default: no context lines shown
            collect_timings: false,             // Default: no per-phase timings
            require_exact_total: false,         // Default: list mode may stop early
            test_large_index_threshold: None,   // Default: use production threshold (20,000)
            test_short_pattern_threshold: None, // Default: use production threshold (4)
        }
    }
}

impl QueryFilter {
    /// Whether the first matching line of a file is enough: a line search with
    /// `paths_only`. A symbol search reads every matching line: a file whose first one
    /// is a comment was dropped as "only in comments" and left out of the paths.
    pub(crate) fn first_line_only(&self) -> bool {
        self.paths_only && !(self.symbols_mode || self.kind.is_some() || self.use_ast)
    }

    /// Whether this query is a count-only full-text LINE search: the one shape
    /// the verifier can answer with two numbers instead of result rows.
    pub fn count_only_line_search(&self) -> bool {
        self.count_only
            && self.limit.is_none()
            && !self.symbols_mode
            && !self.use_ast
            && self.kind.is_none()
    }
}

/// Whether a file of language `lang` belongs in this query's results.
///
/// An explicit `want` selects exactly that language (so `lang: "lock"` is how a
/// caller asks for lock files alone). Otherwise the text tier is in unless
/// `exclude_text`, and the lock / generated tiers are out unless asked for.
pub fn tier_admits(
    lang: crate::models::Language,
    want: Option<crate::models::Language>,
    exclude_text: bool,
    include_locks: bool,
    include_generated: bool,
) -> bool {
    use crate::models::Language;
    if let Some(want) = want {
        return lang == want;
    }
    match lang {
        Language::Text => !exclude_text,
        Language::Lock => include_locks,
        Language::Generated => include_generated,
        _ => true,
    }
}

/// Whether `lang` was left out only because nothing asked for it: the count of
/// such candidate files explains a zero result.
pub fn excluded_by_default(
    lang: crate::models::Language,
    want: Option<crate::models::Language>,
    include_locks: bool,
    include_generated: bool,
) -> bool {
    use crate::models::Language;
    want.is_none()
        && match lang {
            Language::Lock => !include_locks,
            Language::Generated => !include_generated,
            _ => false,
        }
}

/// Explain a zero result when the only candidate files were excluded by default.
///
/// A symbol search finds nothing in them either way ([`no_symbol_parser_warning`]).
/// Its hint said to pass `include_generated`, and with that the zero had no hint.
pub fn excluded_by_default_hint_text(files: usize, symbol_search: bool) -> String {
    if symbol_search {
        return format!(
            "{files} candidate file(s) were lock or generated files, which have no \
             symbols. Search without symbols / kind, with include_locks:true / \
             include_generated:true (--include-locks / --include-generated on the CLI), \
             to find text in them."
        );
    }
    format!(
        "{} candidate file(s) were lock or generated files, which every search leaves \
         out by default — pass include_locks:true / include_generated:true \
         (--include-locks / --include-generated on the CLI), or lang:\"lock\" / \
         lang:\"generated\", to search them.",
        files
    )
}

/// Map a language keyword to its corresponding SymbolKind.
///
/// When users search for keywords like "class" or "function" with --symbols,
/// automatically infer the kind filter to return only symbols of that type.
pub fn keyword_to_kind(keyword: &str) -> Option<SymbolKind> {
    match keyword {
        "class" => Some(SymbolKind::Class),
        "struct" => Some(SymbolKind::Struct),
        "enum" => Some(SymbolKind::Enum),
        "interface" => Some(SymbolKind::Interface),
        "trait" => Some(SymbolKind::Trait),
        "type" => Some(SymbolKind::Type),
        "record" => Some(SymbolKind::Struct), // C# record types
        "function" | "fn" | "def" | "func" => Some(SymbolKind::Function),
        "const" | "static" => Some(SymbolKind::Constant),
        "var" | "let" => Some(SymbolKind::Variable),
        "mod" | "module" | "namespace" => Some(SymbolKind::Module),
        "impl" | "async" => None,
        _ => None,
    }
}

/// Check if pattern appears at word boundaries in a line.
///
/// Used for default (restrictive) matching to find complete identifiers
/// rather than substrings.
pub fn has_word_boundary_match(line: &str, pattern: &str) -> bool {
    if let Ok(re) = Regex::new(&whole_word_regex(pattern)) {
        re.is_match(line)
    } else {
        log::debug!(
            "Word boundary regex failed for pattern '{}', falling back to substring",
            pattern
        );
        line.contains(pattern)
    }
}

/// The whole-identifier regex for `pattern`: `\b` at an edge that is a word character,
/// nothing at one that is not. `\b` after a `?` or `!` never matches before a space or
/// `)`, so Ruby's `blank?` found 0 of its 32 lines on liquid (2026-11-28); a pattern
/// that starts with `::` or `.` keeps matching `Foo::new` and `x.unwrap`.
pub fn whole_word_regex(pattern: &str) -> String {
    let edge = |c: Option<char>| match c {
        Some(c) if c.is_alphanumeric() || c == '_' => r"\b",
        _ => "",
    };
    format!(
        "{}{}{}",
        edge(pattern.chars().next()),
        regex::escape(pattern),
        edge(pattern.chars().next_back())
    )
}

/// Bracket characters that make a whole-token literal search structurally unmatchable.
///
/// Whole-token matching wraps the pattern as `\b<pattern>\b`. A pattern ending in `)`
/// or `>` can never satisfy the trailing `\b`, because the next character is almost
/// never a word character. So `unwrap()`, `#[derive(` and `-> Result<` all returned a
/// silent `0` in the 1.7.0 field test, against ripgrep counts of 1221, 1141 and 2139.
/// The 1.7.2 fix lived only in the MCP layer; the CLI and HTTP surfaces kept
/// returning the confident zero until 2.0.0, when the rewrite moved here.
pub const REGEX_ONLY_CHARS: &[char] = &['(', ')', '[', ']', '{', '}', '<', '>'];

/// A literal pattern rewritten so it cannot silently return zero.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiteralPattern {
    /// What to actually search for (regex-escaped when `use_regex` is set).
    pub effective: String,
    /// Whether the query must run down the regex path.
    pub use_regex: bool,
    /// Explanation for the caller when the pattern was rewritten.
    pub warning: Option<String>,
}

/// Make a literal pattern searchable, rather than letting it return a confident zero.
///
/// A pattern containing brackets cannot match under whole-token rules, so it is
/// escaped and routed to the regex path, which is substring-based. The caller is told
/// in `QueryResponse::warnings` — the rewrite is never silent.
///
/// `ignore_case` is also a rewrite: the query becomes a `(?i)` regex (the caller's
/// own regex verbatim; a substring search escaped; a whole-identifier search
/// escaped and wrapped in `\b…\b`, the same wrap the literal matcher applies).
/// The regex path then looks the literals up under every case variant, so
/// `ignore_case` costs about what the case-sensitive query costs. This rewrite
/// carries no warning. The zero-result substring hint is not produced under
/// `ignore_case`, because the regex path does not count substring-only lines.
///
/// A symbol search is rewritten for `ignore_case` too: the regex finds the candidate
/// lines, and [`SymbolNames`] compares the names. It is never bracket-rewritten (a
/// symbol name holds no bracket), nor is a regex or substring query. An AST pattern is
/// an S-expression whose parens are the syntax: no rewrite at all.
pub fn prepare_literal_pattern(pattern: &str, filter: &QueryFilter) -> LiteralPattern {
    let not_a_line_search = filter.use_ast || filter.symbols_mode || filter.kind.is_some();
    let not_a_literal_line_search = filter.use_regex || filter.use_contains || not_a_line_search;

    let mut out = if not_a_literal_line_search || !pattern.contains(REGEX_ONLY_CHARS) {
        LiteralPattern {
            effective: pattern.to_string(),
            use_regex: filter.use_regex,
            warning: None,
        }
    } else {
        LiteralPattern {
            effective: regex::escape(pattern),
            use_regex: true,
            warning: Some(format!(
                "Pattern {:?} contains brackets, which a whole-identifier search can never \
                 match. Searched it as an escaped regex instead (substring semantics). For \
                 explicit control use a regex search (search_code with regex:true / --regex) \
                 or substring mode (contains:true / --contains).",
                pattern
            )),
        }
    };

    if filter.ignore_case && !filter.use_ast {
        let body = if filter.use_regex {
            pattern.to_string()
        } else if filter.use_contains || out.use_regex {
            regex::escape(pattern)
        } else {
            whole_word_regex(pattern)
        };
        out.effective = format!("(?i){}", body);
        out.use_regex = true;
    }

    out
}

/// Which symbol names a symbol search keeps.
pub enum SymbolNames {
    Is(String),
    Contains(String),
    /// Under `ignore_case`, and `exact` with a regex.
    Matches(Regex),
}

impl SymbolNames {
    /// `pattern` is what the engine searches for, `(?i)` rewrite included; `filter`
    /// says what the caller typed (`rewritten_from`) and how to compare it.
    pub fn new(pattern: &str, filter: &QueryFilter) -> anyhow::Result<Self> {
        let whole = filter.exact || !filter.use_contains;
        let body = match &filter.rewritten_from {
            Some(typed) => format!("(?i){}", regex::escape(typed)),
            None if filter.use_regex => pattern.to_string(),
            None if whole => return Ok(Self::Is(pattern.to_string())),
            None => return Ok(Self::Contains(pattern.to_string())),
        };
        let body = if whole { format!("^(?:{body})$") } else { body };
        Ok(Self::Matches(Regex::new(&body)?))
    }

    pub fn admits(&self, name: &str) -> bool {
        match self {
            Self::Is(typed) => name == typed,
            Self::Contains(typed) => name.contains(typed.as_str()),
            Self::Matches(re) => re.is_match(name),
        }
    }
}

/// Explain a zero-result whole-identifier search by naming the substring count.
///
/// This is the single line that would have prevented every wrong conclusion in the
/// 1.7.0 field test: an agent that sees `0` for `verify_csrf` concludes "no callers"
/// and acts on it, when 89 lines contain `verify_csrf_form_field`.
pub fn substring_hint_text(count: usize, pattern: &str) -> String {
    format!(
        "0 whole-identifier matches; {} substring matches — pass contains:true \
         (--contains on the CLI) to see them. Reflex matches whole identifiers by \
         default, so {:?} does not match longer names that merely contain it.",
        count, pattern
    )
}

/// Explain a symbol search over files that have no symbols: `language` has no symbol
/// parser (Swift, the text tiers), so a confident zero would read as "no definitions";
/// or the search asked for lock or generated files too.
pub fn no_symbol_parser_warning(filter: &QueryFilter) -> Option<String> {
    if !(filter.symbols_mode || filter.kind.is_some()) {
        return None;
    }
    let Some(language) = filter.language else {
        return (filter.include_locks || filter.include_generated).then(|| {
            "Lock and generated files have no symbols, so a symbol search leaves them out \
             with include_locks / include_generated too. Full-text search (without \
             symbols / kind) finds text in them."
                .to_string()
        });
    };
    (!crate::parsers::ParserFactory::has_symbol_parser(language)).then(|| {
        format!(
            "{0:?} has no symbol parser, so a symbol search finds no {0:?} definitions. \
             Full-text search (without symbols / kind) still finds them.",
            language
        )
    })
}

/// Warn when a literal line search looks like a regular expression: a class escape
/// (`\w`, `\s`, `\d`, `\b`), an escaped regex character (`\.`, `\(`, `\|`, …) or
/// `.*` / `.+`. It runs as literal text, so it finds the text itself, or nothing.
/// Since 2026-10-30 a regex is `search_code` with `regex:true`, not a tool of its own,
/// and `impl\s+\w+\s+for` without the flag counted 1 line instead of 58. A pattern
/// with brackets already carries the rewrite warning, which names `regex:true`.
/// The text names `search_code`: `list_locations` and `find_references` take no
/// `regex` key, and "pass regex:true" there sent an agent to Grep (2026-10-31).
pub fn regex_syntax_warning(pattern: &str, filter: &QueryFilter) -> Option<String> {
    if filter.use_regex || filter.use_ast || pattern.contains(REGEX_ONLY_CHARS) {
        return None;
    }
    let escape = pattern
        .as_bytes()
        .windows(2)
        .any(|w| w[0] == b'\\' && b"wWsSdDbB.()[]{}|+*?^$".contains(&w[1]));
    (escape || pattern.contains(".*") || pattern.contains(".+")).then(|| {
        format!(
            "Pattern {:?} looks like a regular expression, but it was searched as literal \
             text. Use search_code with regex:true (--regex on the CLI) to search it as a \
             regex.",
            pattern
        )
    })
}

#[cfg(test)]
mod literal_pattern_tests {
    use super::*;

    fn plain() -> QueryFilter {
        QueryFilter::default()
    }

    #[test]
    fn a_name_ending_in_a_question_or_bang_matches_whole() {
        for (line, pattern, hit) in [
            ("if x.blank?", "blank?", true),
            ("  return if blank? && y", "blank?", true),
            ("x.blank?)", "blank?", true),
            ("x.notblank?", "blank?", false),
            ("record.save!", "save!", true),
            ("record.save", "save!", false),
            ("Foo::new(1)", "::new", true),
            ("x.unwrap()", ".unwrap", true),
            ("x.unwrap_or(1)", ".unwrap", false),
            ("$foo = 1", "$foo", true),
            ("$foobar = 1", "$foo", false),
            ("verify_csrf_form_field", "verify_csrf", false),
        ] {
            assert_eq!(
                has_word_boundary_match(line, pattern),
                hit,
                "{pattern} in {line}"
            );
        }
    }

    #[test]
    fn regex_syntax_in_a_literal_search_warns() {
        for p in [r"impl\s+\w+\s+for", r"foo\.bar", r"get_.*_id", r"^\d+"] {
            let w = regex_syntax_warning(p, &plain()).unwrap_or_else(|| panic!("{p}"));
            assert!(w.contains("search_code with regex:true"), "{w}");
        }
        let contains = QueryFilter {
            use_contains: true,
            ..plain()
        };
        assert!(regex_syntax_warning(r"\w+_id", &contains).is_some());
        // A regex search, a bracket pattern (it has its own warning) and plain code
        // with string escapes do not warn.
        let regex = QueryFilter {
            use_regex: true,
            ..plain()
        };
        assert!(regex_syntax_warning(r"impl\s+\w+", &regex).is_none());
        for p in [
            r"fn (get|set)_\w+",
            "verify_csrf",
            r#"\"name\""#,
            r"C:\\temp",
            "a.b",
            r"\n",
        ] {
            assert!(regex_syntax_warning(p, &plain()).is_none(), "{p}");
        }
    }

    #[test]
    fn bracket_patterns_are_escaped_and_routed_to_regex() {
        for p in [
            "unwrap()",
            "#[derive(",
            "-> Result<",
            "RealmId::nil()",
            "vec![]",
        ] {
            let got = prepare_literal_pattern(p, &plain());
            assert!(got.use_regex, "{p} must run as a regex");
            assert_eq!(got.effective, regex::escape(p));
            let w = got.warning.expect("rewrite must be reported");
            assert!(w.contains("bracket"), "{w}");
            assert!(w.contains(p), "warning names the original pattern: {w}");
        }
    }

    #[test]
    fn plain_identifiers_are_untouched() {
        let got = prepare_literal_pattern("verify_csrf", &plain());
        assert_eq!(
            got,
            LiteralPattern {
                effective: "verify_csrf".into(),
                use_regex: false,
                warning: None
            }
        );
    }

    #[test]
    fn ignore_case_becomes_a_case_insensitive_regex() {
        let ic = QueryFilter {
            ignore_case: true,
            ..plain()
        };
        // Whole identifier: escaped and word-bounded, no warning.
        let got = prepare_literal_pattern("realm.id", &ic);
        assert_eq!(got.effective, r"(?i)\brealm\.id\b");
        assert!(got.use_regex);
        assert!(got.warning.is_none());

        // Substring: escaped only.
        let got = prepare_literal_pattern(
            "realm.id",
            &QueryFilter {
                use_contains: true,
                ..ic.clone()
            },
        );
        assert_eq!(got.effective, r"(?i)realm\.id");
        assert!(got.warning.is_none());

        // The caller's own regex is kept verbatim.
        let got = prepare_literal_pattern(
            r"realm_?id\b",
            &QueryFilter {
                use_regex: true,
                ..ic.clone()
            },
        );
        assert_eq!(got.effective, r"(?i)realm_?id\b");

        // Brackets: the bracket rewrite (substring + warning) happens first.
        let got = prepare_literal_pattern("unwrap()", &ic);
        assert_eq!(got.effective, r"(?i)unwrap\(\)");
        assert!(got.warning.is_some());

        // A symbol search too: the regex finds the candidate lines, by name.
        for f in [
            QueryFilter {
                symbols_mode: true,
                ..ic.clone()
            },
            QueryFilter {
                kind: Some(SymbolKind::Function),
                ..ic.clone()
            },
        ] {
            let got = prepare_literal_pattern("RealmId", &f);
            assert_eq!(got.effective, r"(?i)\bRealmId\b");
            assert!(got.use_regex);
        }

        // An AST pattern is not text: untouched.
        let ast = QueryFilter {
            use_ast: true,
            ..ic.clone()
        };
        let got = prepare_literal_pattern("RealmId", &ast);
        assert_eq!(got.effective, "RealmId");
        assert!(!got.use_regex);
    }

    #[test]
    fn non_literal_modes_are_never_rewritten() {
        let cases: Vec<(&str, QueryFilter)> = vec![
            (
                "contains",
                QueryFilter {
                    use_contains: true,
                    ..plain()
                },
            ),
            (
                "regex",
                QueryFilter {
                    use_regex: true,
                    ..plain()
                },
            ),
            (
                "symbols",
                QueryFilter {
                    symbols_mode: true,
                    ..plain()
                },
            ),
            (
                "kind",
                QueryFilter {
                    kind: Some(SymbolKind::Function),
                    ..plain()
                },
            ),
            (
                "ast",
                QueryFilter {
                    use_ast: true,
                    ..plain()
                },
            ),
        ];
        for (name, f) in cases {
            let got = prepare_literal_pattern("unwrap()", &f);
            assert_eq!(
                got.effective, "unwrap()",
                "{name}: pattern must be verbatim"
            );
            assert_eq!(
                got.use_regex, f.use_regex,
                "{name}: regex flag passes through"
            );
            assert!(got.warning.is_none(), "{name}: no warning");
        }
    }

    #[test]
    fn hint_names_the_count_and_both_switches() {
        let h = substring_hint_text(89, "verify_csrf");
        assert!(h.contains("89 substring match"));
        assert!(h.contains("contains:true"));
        assert!(h.contains("--contains"));
        assert!(h.contains("verify_csrf"));
    }
}
