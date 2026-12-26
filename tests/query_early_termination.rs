//! Early termination for list-mode searches must never change WHAT a page
//! contains — only how much work it takes to produce it.
//!
//! A search with a `limit` stops verifying candidates once `offset + limit`
//! results exist. Because candidate files are verified in path order and lines
//! within a file ascend, the page is identical to the same slice of a full run.
//! Count mode, no-limit searches and `find_references` still verify everything
//! and keep an exact total.

mod test_helpers;

use reflex::mcp::run_mcp_server_io_in;
use reflex::query::{QueryEngine, QueryFilter};
use reflex::{CacheManager, SearchResult};
use serde_json::{Value, json};
use std::io::Cursor;
use std::path::Path;
use test_helpers::setup_corpus;

/// Patterns with plenty of hits in `tests/corpus`, plus a few narrow ones.
const PATTERNS: &[(&str, bool)] = &[
    ("main", false),
    ("return", false),
    ("self", false),
    ("import", false),
    ("class", false),
    ("test", false),
    ("Controller", false),
    ("zzqx_no_such_token", false),
    (r"fn \w+\(", true),
    (r"(get|set)_\w+", true),
    (r"class \w+", true),
    (r"import .*", true),
];

fn engine() -> QueryEngine {
    QueryEngine::new(CacheManager::new(setup_corpus()))
}

fn key(r: &SearchResult) -> (String, usize, String) {
    (r.path.clone(), r.span.start_line, r.preview.clone())
}

fn full_run(pattern: &str, base: &QueryFilter) -> Vec<SearchResult> {
    let mut filter = base.clone();
    filter.limit = None;
    filter.offset = None;
    engine()
        .search_with_metadata(pattern, filter)
        .expect("full run")
        .results
        .into_iter()
        .flat_map(|fg| {
            let path = fg.path.clone();
            let lang = fg.language;
            fg.matches.into_iter().map(move |m| SearchResult {
                path: path.clone(),
                lang,
                kind: m.kind,
                symbol: m.symbol,
                span: m.span,
                preview: m.preview,
                dependencies: None,
            })
        })
        .collect()
}

fn page(
    pattern: &str,
    base: &QueryFilter,
    offset: usize,
    limit: usize,
) -> (Vec<SearchResult>, reflex::models::PaginationInfo) {
    let mut filter = base.clone();
    filter.limit = Some(limit);
    filter.offset = Some(offset);
    let response = engine()
        .search_with_metadata(pattern, filter)
        .expect("page run");
    let flat: Vec<SearchResult> = response
        .results
        .iter()
        .flat_map(|fg| {
            fg.matches.iter().map(move |m| SearchResult {
                path: fg.path.clone(),
                lang: fg.language,
                kind: m.kind.clone(),
                symbol: m.symbol.clone(),
                span: m.span.clone(),
                preview: m.preview.clone(),
                dependencies: None,
            })
        })
        .collect();
    (flat, response.pagination)
}

fn base_filter(use_regex: bool) -> QueryFilter {
    QueryFilter {
        use_regex,
        suppress_output: true,
        ..Default::default()
    }
}

fn assert_pages_match(pattern: &str, base: &QueryFilter) {
    let full = full_run(pattern, base);
    let full_keys: Vec<_> = full.iter().map(key).collect();

    for &(offset, limit) in &[
        (0usize, 1usize),
        (0, 5),
        (3, 4),
        (0, 100),
        (7, 1),
        (10_000, 5),
    ] {
        let (got, pagination) = page(pattern, base, offset, limit);
        let want: Vec<_> = full_keys.iter().skip(offset).take(limit).cloned().collect();
        let got_keys: Vec<_> = got.iter().map(key).collect();
        assert_eq!(
            got_keys, want,
            "pattern {pattern:?} offset {offset} limit {limit}: page differs from full run"
        );

        // The reported total is exact, or absent (never the verified-so-far
        // number) with an estimate that is in the right neighbourhood.
        if pagination.total_is_exact {
            assert_eq!(
                pagination.total,
                Some(full.len()),
                "{pattern:?} exact total"
            );
            assert_eq!(
                pagination.has_more,
                full.len() > offset + got.len(),
                "{pattern:?} has_more (exact)"
            );
            assert!(pagination.approx_total.is_none());
        } else {
            assert!(
                pagination.total.is_none(),
                "{pattern:?}: an inexact total must be null, got {:?}",
                pagination.total
            );
            assert!(
                pagination.has_more,
                "{pattern:?}: inexact total must set has_more"
            );
            if let Some(approx) = pagination.approx_total {
                assert!(
                    approx >= offset + got.len(),
                    "{pattern:?}: estimate {approx} < page end {}",
                    offset + got.len()
                );
                let band = (full.len() / 2).max(8);
                assert!(
                    approx.abs_diff(full.len()) <= band,
                    "{pattern:?}: estimate {approx} vs true {} (band ±{band})",
                    full.len()
                );
            }
        }
    }
}

#[test]
fn every_page_equals_the_same_slice_of_a_full_run() {
    for &(pattern, use_regex) in PATTERNS {
        assert_pages_match(pattern, &base_filter(use_regex));
    }
}

#[test]
fn pages_match_under_language_glob_file_and_text_filters() {
    let variants: Vec<QueryFilter> = vec![
        QueryFilter {
            language: Some(reflex::Language::Rust),
            ..base_filter(false)
        },
        QueryFilter {
            glob_patterns: vec!["**/*.py".to_string()],
            ..base_filter(false)
        },
        QueryFilter {
            exclude_patterns: vec!["**/rust/**".to_string(), "**/*.md".to_string()],
            ..base_filter(false)
        },
        QueryFilter {
            file_pattern: Some("edge_cases".to_string()),
            ..base_filter(false)
        },
        QueryFilter {
            exclude_text: true,
            ..base_filter(false)
        },
        QueryFilter {
            paths_only: true,
            ..base_filter(false)
        },
        QueryFilter {
            use_contains: true,
            ..base_filter(false)
        },
        QueryFilter {
            language: Some(reflex::Language::Python),
            paths_only: true,
            ..base_filter(true)
        },
    ];
    for base in &variants {
        for pattern in ["main", "return", "self", "test", r"def \w+"] {
            if base.use_regex != pattern.contains('\\') {
                continue;
            }
            assert_pages_match(pattern, base);
        }
    }
}

#[test]
fn count_mode_and_no_limit_totals_are_exact() {
    for &(pattern, use_regex) in PATTERNS {
        let mut filter = base_filter(use_regex);
        filter.limit = None;
        let r = engine().search_with_metadata(pattern, filter).unwrap();
        assert!(r.pagination.total_is_exact, "{pattern:?}");
        assert!(r.pagination.approx_total.is_none(), "{pattern:?}");
        let flat: usize = r.results.iter().map(|fg| fg.matches.len()).sum();
        assert_eq!(r.pagination.total, Some(flat), "{pattern:?}");
        assert!(!r.pagination.has_more, "{pattern:?}");
    }
}

#[test]
fn require_exact_total_verifies_everything_even_with_a_limit() {
    for &(pattern, use_regex) in PATTERNS {
        let full = full_run(pattern, &base_filter(use_regex));
        let mut filter = base_filter(use_regex);
        filter.limit = Some(1);
        filter.require_exact_total = true;
        let r = engine().search_with_metadata(pattern, filter).unwrap();
        assert!(r.pagination.total_is_exact, "{pattern:?}");
        assert_eq!(r.pagination.total, Some(full.len()), "{pattern:?}");
        assert_eq!(r.pagination.has_more, full.len() > 1, "{pattern:?}");
    }
}

#[test]
fn symbol_mode_keeps_exact_totals() {
    let mut filter = base_filter(false);
    filter.symbols_mode = true;
    filter.limit = Some(2);
    let r = engine().search_with_metadata("main", filter).unwrap();
    assert!(r.pagination.total_is_exact);
}

// ---- MCP-level contract -------------------------------------------------------

fn call_tool(root: &Path, tool: &str, args: Value) -> Value {
    let req = json!({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": { "name": tool, "arguments": args }
    });
    let mut out: Vec<u8> = Vec::new();
    run_mcp_server_io_in(
        root,
        Cursor::new(format!("{req}\n").into_bytes()),
        &mut out,
        false,
    )
    .unwrap();
    let text = String::from_utf8(out).unwrap();
    let line = text.lines().find(|l| !l.is_empty()).unwrap();
    let v: Value = serde_json::from_str(line).unwrap();
    assert!(v.get("error").is_none(), "{tool} errored: {}", v["error"]);
    let payload = v["result"]["content"][0]["text"].as_str().unwrap();
    serde_json::from_str(payload).unwrap()
}

/// Matches in a `list_locations` reply (`{path: [line, ...]}`).
fn location_count(reply: &Value) -> u64 {
    reply["locations"]
        .as_object()
        .unwrap()
        .values()
        .map(|lines| lines.as_array().unwrap().len() as u64)
        .sum()
}

#[test]
fn mcp_count_mode_matches_list_locations_and_a_full_page() {
    let root = setup_corpus();
    for pattern in ["main", "return", "self", "Controller"] {
        let count = call_tool(
            root,
            "search_code",
            json!({"pattern": pattern, "mode": "count"}),
        );
        let locations = call_tool(root, "list_locations", json!({"pattern": pattern}));
        let page = call_tool(root, "search_code", json!({"pattern": pattern, "limit": 1}));

        let n = count["count"].as_u64().unwrap();
        assert_eq!(
            locations["total_locations"].as_u64().unwrap(),
            n,
            "{pattern}: list_locations"
        );
        assert_eq!(location_count(&locations), n, "{pattern}");

        // The one-result page reports exactness honestly.
        assert_eq!(
            page["returned_count"].as_u64().unwrap(),
            n.min(1),
            "{pattern}"
        );
        if page["total_is_exact"].as_bool().unwrap() {
            assert_eq!(
                page["total_count"].as_u64().unwrap(),
                n,
                "{pattern}: exact total"
            );
        } else {
            assert!(
                page["total_count"].is_null(),
                "{pattern}: inexact total_count must be null: {}",
                page["total_count"]
            );
            assert!(
                page["pagination"]["total"].is_null(),
                "{pattern}: inexact pagination.total must be null"
            );
            if let Some(approx) = page["approx_total"].as_u64() {
                assert!(
                    approx.abs_diff(n) <= (n / 2).max(8),
                    "{pattern}: estimate {approx} vs exact {n}"
                );
            }
            assert_eq!(page["has_more"], true, "{pattern}");
        }
    }
}

/// The 2.0.0 field test: `realm --limit 1` reported `total: 851` (the number
/// verified before the page filled) and `approx_total: 36178` (candidate lines)
/// for a term with 18,752 matches. An agent that read either number was wrong.
/// The synthetic corpus is large enough (2000 files) that a one-result page for a
/// common word cannot be finished cheaply, so it exercises the sampled estimate.
#[test]
#[ignore = "builds and indexes the 30 MB synthetic corpus; weekly-tests.yml runs it"]
fn estimate_is_within_band_on_synthetic_corpus() {
    use test_helpers::synthetic_corpus as corpus;
    let root = corpus::indexed(corpus::DEFAULT_SEED);
    let engine = QueryEngine::new(CacheManager::new(&root));

    let exact = |pattern: &str| {
        let f = QueryFilter {
            limit: None,
            ..Default::default()
        };
        let r = engine.search_with_metadata(pattern, f).unwrap();
        assert!(r.pagination.total_is_exact);
        r.pagination.total.unwrap()
    };

    for pattern in [corpus::COMMON_WORD, corpus::COMMON_IDENT] {
        let truth = exact(pattern);
        let f = QueryFilter {
            limit: Some(1),
            ..Default::default()
        };
        let r = engine.search_with_metadata(pattern, f).unwrap();
        assert!(
            !r.pagination.total_is_exact,
            "{pattern}: a 1-page must be inexact"
        );
        assert!(
            r.pagination.total.is_none(),
            "{pattern}: {:?}",
            r.pagination.total
        );
        assert!(r.pagination.has_more);
        let est = r.pagination.approx_total.expect("estimate for a literal");
        let err = est.abs_diff(truth) as f64 / truth as f64;
        eprintln!(
            "{pattern}: exact {truth}, estimate {est}, error {:.1}%",
            err * 100.0
        );
        assert!(
            err <= 0.40,
            "{pattern}: estimate {est} is {:.0}% off the exact {truth}",
            err * 100.0
        );
    }

    // Few remaining candidates: the search finishes instead of sampling.
    let f = QueryFilter {
        limit: Some(1),
        ..Default::default()
    };
    let r = engine.search_with_metadata(corpus::RARE_MARKER, f).unwrap();
    assert!(r.pagination.total_is_exact);
    assert_eq!(r.pagination.total, Some(corpus::RARE_MARKER_LINES));
    assert!(r.pagination.approx_total.is_none());
}

/// Count mode, `list_locations` and a no-limit list must all agree, and none of
/// them may be affected by early termination.
#[test]
fn count_mode_equals_no_limit_list_total_and_list_locations() {
    let root = setup_corpus();
    for pattern in ["main", "return", "self", "import"] {
        let f = QueryFilter {
            limit: None,
            ..Default::default()
        };
        let full = engine().search_with_metadata(pattern, f).unwrap();
        let n = full.pagination.total.expect("no-limit search is exact") as u64;

        let count = call_tool(
            root,
            "search_code",
            json!({"pattern": pattern, "mode": "count"}),
        );
        assert_eq!(count["count"].as_u64().unwrap(), n, "{pattern}: count mode");

        let count2 = call_tool(root, "count_occurrences", json!({"pattern": pattern}));
        assert_eq!(
            count2["total"].as_u64().unwrap(),
            n,
            "{pattern}: count_occurrences"
        );

        let locations = call_tool(root, "list_locations", json!({"pattern": pattern}));
        assert_eq!(
            location_count(&locations),
            n,
            "{pattern}: list_locations must stay exhaustive"
        );
    }
}

/// The JSON contract: an inexact `total` serialises as `null`, not as a number.
#[test]
fn inexact_total_serialises_as_null() {
    let p = reflex::models::PaginationInfo {
        total: None,
        count: 1,
        offset: 0,
        limit: Some(1),
        has_more: true,
        total_is_exact: false,
        approx_total: Some(1234),
    };
    let v = serde_json::to_value(&p).unwrap();
    assert!(v["total"].is_null(), "{v}");
    assert_eq!(v["approx_total"], 1234);
    let back: reflex::models::PaginationInfo = serde_json::from_value(v).unwrap();
    assert_eq!(back.total, None);
    assert_eq!(back.best_total(), 1234);
    assert_eq!(back.exact_total(), None);
}

#[test]
fn mcp_find_references_total_is_exact_and_matches_a_full_run() {
    let root = setup_corpus();
    let full = call_tool(
        root,
        "find_references",
        json!({"pattern": "main", "limit": 500, "include_strings": true}),
    );
    let paged = call_tool(
        root,
        "find_references",
        json!({"pattern": "main", "limit": 1, "include_strings": true}),
    );
    assert_eq!(paged["total_references"], full["total_references"]);
    assert_eq!(paged["pagination"]["total_is_exact"], true);
    assert_eq!(paged["returned_count"], 1);
}
