//! Speed tests on small projects: a first index, a second one after an edit, and the first
//! query of a new engine. `latency_budget.rs` has the query shapes on a large corpus.
//!
//! Each limit is relative to a fixed job timed on the same machine
//! (`test_helpers::machine`), and fails only with `REFLEX_LATENCY_BUDGET=1`. One at a time,
//! or they measure each other:
//!
//! ```text
//! cargo test --release --test performance_test -- --ignored --nocapture --test-threads=1
//! ```

mod test_helpers;

use reflex::{CacheManager, IndexConfig, Indexer, QueryEngine, QueryFilter, SearchResult};
use std::fs;
use std::path::Path;
use std::time::Instant;
use tempfile::TempDir;
use test_helpers::machine::{self, ms};

/// Repeats per test.
const RUNS: usize = 7;

/// Fail when the median of [`RUNS`] runs is too slow for a job that usually takes `usual`
/// reference jobs (the last number this prints in a CI run). `run` returns its own time.
fn assert_speed(what: &str, usual: f64, mut run: impl FnMut() -> f64) {
    let mut references: Vec<f64> = (0..RUNS).map(|_| machine::reference_ms()).collect();
    let samples: Vec<f64> = (0..RUNS).map(|_| run()).collect();
    references.extend((0..RUNS).map(|_| machine::reference_ms()));
    let (median, reference) = (machine::median(&samples), machine::median(&references));
    println!(
        "{what}: {median:.2} ms, reference {reference:.2} ms, {:.3}",
        median / reference
    );
    let why = machine::too_slow(median, usual, reference).filter(|_| machine::enforced());
    assert_eq!(why, None, "{what}");
}

/// A project of `count` files named and filled by `file`. In memory where Linux offers it:
/// an index run waits for the disk (fsync), and a runner's busy disk made one of 36 runs
/// take 255 ms instead of 15.
fn project(count: usize, file: impl Fn(usize) -> (String, String)) -> TempDir {
    let memory = Path::new("/dev/shm");
    let temp = if memory.is_dir() {
        TempDir::new_in(memory).unwrap()
    } else {
        TempDir::new().unwrap()
    };
    for i in 0..count {
        let (name, content) = file(i);
        fs::write(temp.path().join(name), content).unwrap();
    }
    temp
}

/// Index `project`; returns the number of files and the time.
fn index(project: &Path) -> (usize, f64) {
    let indexer = Indexer::new(CacheManager::new(project), IndexConfig::default());
    let start = Instant::now();
    let stats = indexer.index(project, false).unwrap();
    (stats.total_files, ms(start))
}

/// The first query of a new engine, ten times per sample (one takes under 1 ms); `check`
/// reads its results.
fn assert_query_speed(
    what: &str,
    usual: f64,
    project: &TempDir,
    pattern: &str,
    filter: QueryFilter,
    check: impl Fn(&[SearchResult]) -> bool,
) {
    index(project.path());
    assert_speed(what, usual, || {
        (0..10)
            .map(|_| {
                let engine = QueryEngine::new(CacheManager::new(project.path()));
                let start = Instant::now();
                let results = engine.search(pattern, filter.clone()).unwrap();
                let elapsed = ms(start);
                assert!(check(&results), "{what}: wrong results: {results:?}");
                elapsed
            })
            .sum()
    });
}

/// Time the first index of a new project of `count` files, a new one per run.
fn assert_index_speed(
    what: &str,
    usual: f64,
    count: usize,
    file: impl Fn(usize) -> (String, String),
) {
    assert_speed(what, usual, || {
        let project = project(count, &file);
        let (files, elapsed) = index(project.path());
        assert_eq!(files, count, "{what}");
        elapsed
    });
}

// ==================== Indexing ====================

#[test]
#[ignore = "speed test; run alone with --release"]
fn test_index_small_codebase_performance() {
    assert_index_speed("index 100 files", 1.2, 100, |i| {
        let content = format!("fn function_{i}() {{\n    println!(\"test\");\n}}");
        (format!("file_{i}.rs"), content)
    });
}

#[test]
#[ignore = "speed test; run alone with --release"]
fn test_index_medium_codebase_performance() {
    assert_index_speed("index 500 files", 2.6, 500, |i| {
        let content = format!(
            "fn function_{i}() {{\n    let x = {i};\n    let y = x + 1;\n    println!(\"{{}} {{}}\", x, y);\n}}"
        );
        (format!("file_{i}.rs"), content)
    });
}

#[test]
#[ignore = "speed test; run alone with --release"]
fn test_large_file_handling() {
    assert_index_speed("index a 1000-line file", 1.6, 1, |_| {
        let lines: Vec<String> = (0..1000)
            .map(|i| format!("fn function_{i}() {{}}"))
            .collect();
        ("large.rs".into(), lines.join("\n"))
    });
}

#[test]
#[ignore = "speed test; run alone with --release"]
fn test_many_small_files_handling() {
    assert_index_speed("index 1000 tiny files", 2.6, 1000, |i| {
        (format!("tiny_{i}.rs"), "fn f() {}".into())
    });
}

#[test]
#[ignore = "speed test; run alone with --release"]
fn test_incremental_reindex_performance() {
    let project = project(100, |i| {
        (format!("file_{i}.rs"), format!("fn test_{i}() {{}}"))
    });
    index(project.path());
    let mut run = 0;
    assert_speed("index again, 10 of 100 files changed", 0.93, || {
        run += 1;
        for i in 0..10 {
            let content = format!("fn modified_{i}_{run}() {{}}");
            fs::write(project.path().join(format!("file_{i}.rs")), content).unwrap();
        }
        index(project.path()).1
    });
}

// ==================== Queries ====================

#[test]
#[ignore = "speed test; run alone with --release"]
fn test_fulltext_query_performance() {
    let project = project(200, |i| {
        let content = format!("fn function_{i}() {{\n    println!(\"hello world\");\n}}");
        (format!("file_{i}.rs"), content)
    });
    let filter = QueryFilter::default();
    assert_query_speed(
        "10 full-text queries",
        0.22,
        &project,
        "hello",
        filter,
        |r| r.len() >= 200,
    );
}

#[test]
#[ignore = "speed test; run alone with --release"]
fn test_symbol_query_performance() {
    let filter = QueryFilter {
        symbols_mode: true,
        use_contains: true, // "gre" is a substring of "greet"
        ..Default::default()
    };
    assert_speed("symbol query", 0.64, || {
        // A new project per run: the first query parses each candidate file and fills the
        // symbol cache, which the next one reads.
        let project = project(100, |i| {
            let content = format!(
                "fn greet_{i}() {{}}\nstruct Point_{i} {{}}\nimpl Point_{i} {{\n    fn new() -> Self {{ Point_{i} {{}} }}\n}}"
            );
            (format!("file_{i}.rs"), content)
        });
        index(project.path());
        let engine = QueryEngine::new(CacheManager::new(project.path()));
        let start = Instant::now();
        let results = engine.search("gre", filter.clone()).unwrap();
        let elapsed = ms(start);
        assert_eq!(results.len(), 100, "symbol query");
        elapsed
    });
}

#[test]
#[ignore = "speed test; run alone with --release"]
fn test_regex_query_performance() {
    let project = project(150, |i| {
        let content = format!("fn test_{i}() {{}}\nfn helper_{i}() {{}}");
        (format!("file_{i}.rs"), content)
    });
    let filter = QueryFilter {
        use_regex: true,
        ..Default::default()
    };
    assert_query_speed(
        "10 regex queries",
        0.24,
        &project,
        r"fn test_\d+",
        filter,
        |r| r.len() >= 150,
    );
}

#[test]
#[ignore = "speed test; run alone with --release"]
fn test_filtered_query_performance() {
    let project = project(200, |i| {
        if i % 2 == 0 {
            (format!("file_{i}.rs"), "fn test() {}".into())
        } else {
            (format!("file_{i}.py"), "def test(): pass".into())
        }
    });
    let filter = QueryFilter {
        language: Some(reflex::Language::Rust),
        ..Default::default()
    };
    assert_query_speed("10 filtered queries", 0.18, &project, "test", filter, |r| {
        !r.is_empty() && r.iter().all(|m| m.path.ends_with(".rs"))
    });
}

#[test]
#[ignore = "speed test; run alone with --release"]
fn test_repeated_queries_use_cached_index() {
    let project = project(100, |i| (format!("file_{i}.rs"), "fn test() {}".into()));
    index(project.path());
    let engine = QueryEngine::new(CacheManager::new(project.path()));
    assert_speed("10 queries of one engine", 0.16, || {
        let start = Instant::now();
        for _ in 0..10 {
            engine.search("test", QueryFilter::default()).unwrap();
        }
        ms(start)
    });
}

// ==================== Always on: the limit itself ====================

#[test]
fn a_limit_follows_the_machine() {
    // `find_references` on three CI runners of December 2026: 14, 18 and 31 ms.
    for reference in [5.4, 7.0, 12.0] {
        let usual = 2.6 * reference;
        assert_eq!(machine::too_slow(usual, 2.6, reference), None);
        assert!(machine::too_slow(2.3 * usual, 2.6, reference).is_some());
    }
}

/// A comparison of a measured time with a number of milliseconds passes or fails with the
/// runner. A time limit that only stops a hang (`Duration::from_secs(60)`) is fine.
#[test]
fn no_test_holds_a_time_in_milliseconds() {
    let fixed = regex::Regex::new(r"(as_millis\(\)|_ms)\s*<=?\s*[0-9]").unwrap();
    assert!(fixed.is_match("duration.as_millis() < 150") && fixed.is_match("avg_ms < 75"));
    let mut found = Vec::new();
    for entry in reflex::walk_order::read_dir(Path::new("tests")).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|e| e != "rs") {
            continue;
        }
        for (i, line) in fs::read_to_string(&path).unwrap().lines().enumerate() {
            if fixed.is_match(line) && !line.contains("fixed.is_match") {
                found.push(format!("{}:{}: {}", path.display(), i + 1, line.trim()));
            }
        }
    }
    assert!(
        found.is_empty(),
        "judge a time against `test_helpers::machine` instead:\n{}",
        found.join("\n")
    );
}
