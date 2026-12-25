//! Test Helper Functions for Corpus-Based Testing
//!
//! This module provides utilities for testing Reflex against the test corpus.
#![allow(dead_code)] // helper functions used selectively across test files

use reflex::{
    CacheManager, IndexConfig, Indexer, QueryEngine, QueryFilter, SearchResult, SymbolKind,
};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

static CORPUS_PATH: OnceLock<PathBuf> = OnceLock::new();

/// Whether another Reflex version wrote the cache under `cache`. `Indexer::index`
/// refuses such a cache (the CLI rebuilds it; the library does not), so a fixture
/// index left by an older build would fail every test after a version bump.
pub fn written_by_other_version(cache: &CacheManager) -> bool {
    cache
        .cache_owner()
        .is_some_and(|(version, _)| version != env!("CARGO_PKG_VERSION"))
}

/// Initialize and index the test corpus once
/// Returns the path to the indexed corpus
pub fn setup_corpus() -> &'static Path {
    CORPUS_PATH
        .get_or_init(|| {
            let corpus = PathBuf::from("tests/corpus");

            // Index the corpus
            let cache = CacheManager::new(&corpus);
            if written_by_other_version(&cache) {
                cache
                    .clear()
                    .expect("clear another version's tests/corpus/.reflex");
            }
            let indexer = Indexer::new(cache, IndexConfig::default());
            indexer
                .index(&corpus, false)
                .expect("Failed to index corpus");

            corpus
        })
        .as_path()
}

/// Create a query engine for the corpus
pub fn query_engine() -> QueryEngine {
    let corpus = setup_corpus();
    let cache = CacheManager::new(corpus);
    QueryEngine::new(cache)
}

/// Execute a query on the corpus
pub fn query_corpus(pattern: &str, filter: QueryFilter) -> Vec<SearchResult> {
    query_engine()
        .search(pattern, filter)
        .expect("Query failed")
}

/// Assert that a symbol with the given name and kind was found
pub fn assert_symbol_found(results: &[SearchResult], name: &str, kind: SymbolKind) {
    assert!(
        results
            .iter()
            .any(|r| { r.symbol.as_deref() == Some(name) && r.kind == kind }),
        "Expected to find symbol '{}' of kind {:?}, but it was not in results",
        name,
        kind
    );
}

/// Assert that results contain a file matching the path pattern
pub fn assert_file_match(results: &[SearchResult], path_contains: &str) {
    assert!(
        results.iter().any(|r| r.path.contains(path_contains)),
        "Expected to find result in file containing '{}', but no match found",
        path_contains
    );
}

/// Assert exact result count
pub fn assert_result_count(results: &[SearchResult], expected: usize) {
    assert_eq!(
        results.len(),
        expected,
        "Expected {} results, but got {}",
        expected,
        results.len()
    );
}

/// Assert result count is at least the given value
pub fn assert_result_count_at_least(results: &[SearchResult], min: usize) {
    assert!(
        results.len() >= min,
        "Expected at least {} results, but got {}",
        min,
        results.len()
    );
}

/// Assert result count is at most the given value
pub fn assert_result_count_at_most(results: &[SearchResult], max: usize) {
    assert!(
        results.len() <= max,
        "Expected at most {} results, but got {}",
        max,
        results.len()
    );
}

/// Assert all results are of the specified kind
pub fn assert_all_kind(results: &[SearchResult], kind: SymbolKind) {
    for result in results {
        assert_eq!(
            result.kind, kind,
            "Expected all results to be {:?}, but found {:?}",
            kind, result.kind
        );
    }
}

/// Assert all results are from files with the given language
pub fn assert_all_language(results: &[SearchResult], lang: reflex::Language) {
    for result in results {
        assert_eq!(
            result.lang, lang,
            "Expected all results from {:?}, but found {:?}",
            lang, result.lang
        );
    }
}

/// Assert results are sorted deterministically (by path, then line)
pub fn assert_sorted(results: &[SearchResult]) {
    for i in 0..results.len().saturating_sub(1) {
        let curr = &results[i];
        let next = &results[i + 1];

        assert!(
            curr.path < next.path
                || (curr.path == next.path && curr.span.start_line <= next.span.start_line),
            "Results are not sorted correctly at index {}",
            i
        );
    }
}

/// Assert that the preview contains the pattern
pub fn assert_preview_contains(results: &[SearchResult], pattern: &str) {
    assert!(
        results.iter().any(|r| r.preview.contains(pattern)),
        "Expected at least one preview to contain '{}'",
        pattern
    );
}

/// Count results by kind
pub fn count_by_kind(results: &[SearchResult], kind: SymbolKind) -> usize {
    results.iter().filter(|r| r.kind == kind).count()
}

/// Count results by file pattern
pub fn count_by_file_pattern(results: &[SearchResult], pattern: &str) -> usize {
    results.iter().filter(|r| r.path.contains(pattern)).count()
}

/// Get all unique file paths from results
pub fn unique_files(results: &[SearchResult]) -> Vec<String> {
    use std::collections::HashSet;
    let mut files: HashSet<String> = results.iter().map(|r| r.path.clone()).collect();
    let mut vec: Vec<String> = files.drain().collect();
    vec.sort();
    vec
}

/// Assert no duplicates (same file and line)
pub fn assert_no_duplicates(results: &[SearchResult]) {
    use std::collections::HashSet;
    let mut seen = HashSet::new();

    for result in results {
        let key = (result.path.clone(), result.span.start_line);
        assert!(
            seen.insert(key.clone()),
            "Duplicate result found: {:?}",
            key
        );
    }
}

// ==================== Glob/Exclude/Paths Helper Functions ====================

/// Assert all results match at least one of the glob patterns
pub fn assert_all_match_glob(results: &[SearchResult], patterns: &[String]) {
    use globset::{Glob, GlobSetBuilder};

    let mut builder = GlobSetBuilder::new();
    for pattern in patterns {
        builder.add(Glob::new(pattern).unwrap());
    }
    let matcher = builder.build().unwrap();

    for result in results {
        assert!(
            matcher.is_match(&result.path),
            "Result path '{}' does not match any glob pattern: {:?}",
            result.path,
            patterns
        );
    }
}

/// Assert no results match any of the exclude patterns
pub fn assert_none_match_exclude(results: &[SearchResult], patterns: &[String]) {
    use globset::{Glob, GlobSetBuilder};

    let mut builder = GlobSetBuilder::new();
    for pattern in patterns {
        builder.add(Glob::new(pattern).unwrap());
    }
    let matcher = builder.build().unwrap();

    for result in results {
        assert!(
            !matcher.is_match(&result.path),
            "Result path '{}' matches excluded pattern: {:?}",
            result.path,
            patterns
        );
    }
}

/// Assert all results are from paths containing the given substring
pub fn assert_all_paths_contain(results: &[SearchResult], substring: &str) {
    for result in results {
        assert!(
            result.path.contains(substring),
            "Expected path to contain '{}', but got '{}'",
            substring,
            result.path
        );
    }
}

/// Assert no results are from paths containing the given substring
pub fn assert_no_paths_contain(results: &[SearchResult], substring: &str) {
    for result in results {
        assert!(
            !result.path.contains(substring),
            "Expected path to not contain '{}', but got '{}'",
            substring,
            result.path
        );
    }
}

/// Assert all paths are unique (for paths-only mode)
pub fn assert_all_paths_unique(results: &[SearchResult]) {
    let files = unique_files(results);
    assert_eq!(
        results.len(),
        files.len(),
        "Expected all paths to be unique, but found {} results with only {} unique paths",
        results.len(),
        files.len()
    );
}

/// Assert results contain paths from a specific directory
pub fn assert_has_paths_from_dir(results: &[SearchResult], dir: &str) {
    assert!(
        results.iter().any(|r| r.path.contains(dir)),
        "Expected at least one result from directory '{}', but found none",
        dir
    );
}

/// Assert results do not contain paths from a specific directory
pub fn assert_no_paths_from_dir(results: &[SearchResult], dir: &str) {
    assert!(
        results.iter().all(|r| !r.path.contains(dir)),
        "Expected no results from directory '{}', but found some",
        dir
    );
}

/// Assert all paths match a specific file extension
pub fn assert_all_paths_extension(results: &[SearchResult], extension: &str) {
    let ext = if extension.starts_with('.') {
        extension.to_string()
    } else {
        format!(".{}", extension)
    };

    for result in results {
        assert!(
            result.path.ends_with(&ext),
            "Expected path to end with '{}', but got '{}'",
            ext,
            result.path
        );
    }
}

/// Count results from a specific directory
pub fn count_from_dir(results: &[SearchResult], dir: &str) -> usize {
    results.iter().filter(|r| r.path.contains(dir)).count()
}

/// Count unique paths in results
pub fn count_unique_paths(results: &[SearchResult]) -> usize {
    unique_files(results).len()
}

// ==================== Speed Limits Relative to the Machine ====================

/// Speed limits that follow the machine.
///
/// A fixed limit in milliseconds measures the CI runner: over 200 runs in December 2026
/// the same search took 13 to 31 ms. So a test also times a fixed job
/// ([`reference_ms`]), and a limit is a number of those jobs. The job calls nothing of
/// Reflex: a change that slows a search cannot slow it too.
///
/// The usual shares are those of GitHub's Linux runners, where they hold over six CPU
/// models. Another kind of machine has others (in one container a small query cost four
/// times the share), so only CI enforces them: elsewhere compare two builds.
pub mod machine {
    use std::collections::HashMap;
    use std::hint::black_box;
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Instant;

    /// A median this many times its usual share of the reference job fails.
    pub const MAX_SLOWDOWN: f64 = 2.0;
    /// Added to each limit: timer and scheduler noise, for medians far below 1 ms.
    pub const NOISE_MS: f64 = 1.0;

    /// Whether a limit fails the test: `REFLEX_LATENCY_BUDGET=1`, which CI sets.
    #[expect(clippy::disallowed_methods, reason = "CI turns the budgets on")]
    pub fn enforced() -> bool {
        std::env::var("REFLEX_LATENCY_BUDGET").is_ok_and(|v| v == "1")
    }

    pub fn ms(start: Instant) -> f64 {
        start.elapsed().as_secs_f64() * 1000.0
    }

    /// Run the fixed job once: file stats, a line scan and a word count, the kinds of work
    /// a search does, in 16 parts over all cores, as a search is. (On one core it stayed at
    /// 4 ms on a busy machine where the searches took 3 times as long.) Standard library only.
    pub fn reference_ms() -> f64 {
        static TEXT: OnceLock<String> = OnceLock::new();
        let text = TEXT.get_or_init(|| {
            (0..4_000u32)
                .map(|i| {
                    let word = i.wrapping_mul(2_654_435_761) >> 20;
                    format!("    let ident_{word} = config.call_{}({i});\n", word % 97)
                })
                .collect()
        });
        let part = || {
            for _ in 0..300 {
                black_box(std::fs::metadata(env!("CARGO_MANIFEST_DIR")).expect("stat"));
            }
            black_box(text.lines().filter(|l| l.contains("ident_77")).count());
            let mut words: HashMap<&str, u32> = HashMap::new();
            for word in text.split(|c: char| !c.is_alphanumeric()) {
                *words.entry(word).or_default() += 1;
            }
            black_box(words.len());
        };
        let next = AtomicUsize::new(0);
        let start = Instant::now();
        std::thread::scope(|scope| {
            for _ in 0..std::thread::available_parallelism().map_or(1, |n| n.get()) {
                scope.spawn(|| {
                    while next.fetch_add(1, Ordering::Relaxed) < 16 {
                        part();
                    }
                });
            }
        });
        ms(start)
    }

    pub fn median(samples: &[f64]) -> f64 {
        let mut sorted = samples.to_vec();
        sorted.sort_by(f64::total_cmp);
        let n = sorted.len();
        (sorted[(n - 1) / 2] + sorted[n / 2]) / 2.0
    }

    /// Why a median of `median_ms` is too slow for a job that usually takes `usual`
    /// reference jobs, on a machine that does one in `reference_ms`; `None` when it is not.
    pub fn too_slow(median_ms: f64, usual: f64, reference_ms: f64) -> Option<String> {
        let limit = MAX_SLOWDOWN * usual * reference_ms + NOISE_MS;
        (median_ms > limit).then(|| {
            format!(
                "median {median_ms:.2} ms > limit {limit:.2} ms ({:.2} reference jobs of \
                 {reference_ms:.2} ms, usually {usual})",
                median_ms / reference_ms
            )
        })
    }
}

// ==================== Synthetic Latency Corpus ====================

/// Deterministic synthetic Rust corpus for the latency harness
/// (`tests/latency_budget.rs`).
///
/// The corpus reproduces the query shapes of a field test on a ~30 MiB,
/// ~2000-file workspace without checking a large fixture into git:
///
/// | planted token      | where                                        |
/// |--------------------|----------------------------------------------|
/// | `config`           | ~1 in 10 body lines (common *word*)          |
/// | `ident_7`          | rank-8 identifier of a Zipf(s=1) vocabulary  |
/// | `rare_marker_q7`   | exactly [`RARE_MARKER_LINES`] lines          |
/// | `zzqx_absent`      | never                                        |
/// | `fn get_<x>()` / `fn set_<x>()` | exactly one of each per file    |
///
/// Identifier slots are sampled from 20 000 `ident_N` tokens by binary search
/// on a precomputed Zipf CDF, so `ident_N` has rank `N + 1`. Rust keywords
/// (`fn`, `let`, `mut`, `pub`, `struct`, `if`, …) enter the token stream through
/// the line templates rather than the sampled slots, so the output stays
/// syntactically shaped like Rust and tree-sitter parses it without error
/// cascades.
///
/// Generation is cached: a `.generated-<seed>` marker at the root short-circuits
/// a rerun, and [`indexed`] additionally skips indexing when `.reflex/meta.db`
/// exists. Delete the directory to force a rebuild.
pub mod synthetic_corpus {
    use reflex::{CacheManager, IndexConfig, Indexer};
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::Mutex;

    /// Seed used by the latency harness.
    pub const DEFAULT_SEED: u64 = 7;
    /// File count used by the latency harness.
    pub const DEFAULT_FILES: usize = 2000;
    /// Byte target used by the latency harness (30 MiB).
    pub const DEFAULT_BYTES: usize = 30 * 1024 * 1024;

    /// Common word planted on ~1 in 10 body lines.
    pub const COMMON_WORD: &str = "config";
    /// Common identifier (rank 8 of the Zipf vocabulary).
    pub const COMMON_IDENT: &str = "ident_7";
    /// Rare identifier planted on exactly [`RARE_MARKER_LINES`] lines.
    pub const RARE_MARKER: &str = "rare_marker_q7";
    /// Number of lines carrying [`RARE_MARKER`].
    pub const RARE_MARKER_LINES: usize = 3;
    /// A function defined exactly once in the corpus (`pub fn get_<file_no>()` is
    /// planted per file), for the symbol-lookup and find-references shapes.
    pub const RARE_FN: &str = "get_1234";
    /// Token that never appears in the corpus.
    pub const ABSENT: &str = "zzqx_absent";
    /// Regex that hits every file (two lines per file).
    pub const GETSET_REGEX: &str = r"fn (get|set)_\w+";
    /// Case-insensitive regex over [`RARE_MARKER`]: its literal must still reach
    /// the trigram index (looked up under every case variant), not a full scan.
    pub const CI_REGEX: &str = "(?i)RARE_MARKER_Q7";

    const VOCAB_SIZE: usize = 20_000;
    const CONFIG_LINE_PROBABILITY: f64 = 0.10;

    /// xorshift64 — deterministic, dependency-free.
    struct XorShift64(u64);

    impl XorShift64 {
        fn new(seed: u64) -> Self {
            // xorshift has a fixed point at 0; a splitmix step avoids it
            // and decorrelates small seeds.
            let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            Self((z ^ (z >> 31)) | 1)
        }

        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }

        /// Uniform in `[0, 1)`.
        fn next_f64(&mut self) -> f64 {
            (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
        }

        fn below(&mut self, n: usize) -> usize {
            (self.next_u64() % n as u64) as usize
        }
    }

    /// Zipf(s = 1.0) vocabulary: `tokens[i]` has probability ∝ 1 / (i + 1).
    struct Vocab {
        tokens: Vec<String>,
        cdf: Vec<f64>,
    }

    impl Vocab {
        fn new() -> Self {
            let tokens: Vec<String> = (0..VOCAB_SIZE).map(|i| format!("ident_{i}")).collect();
            let weights: Vec<f64> = (1..=VOCAB_SIZE).map(|r| 1.0 / r as f64).collect();
            let norm: f64 = weights.iter().sum();
            let mut acc = 0.0;
            let cdf = weights
                .iter()
                .map(|w| {
                    acc += w / norm;
                    acc
                })
                .collect();
            Self { tokens, cdf }
        }

        fn sample(&self, rng: &mut XorShift64) -> &str {
            let u = rng.next_f64();
            let idx = self
                .cdf
                .partition_point(|&c| c < u)
                .min(self.tokens.len() - 1);
            &self.tokens[idx]
        }
    }

    /// One Rust-shaped body line of 3–12 tokens. `config_line` forces the
    /// common-word plant onto this line.
    fn body_line(v: &Vocab, rng: &mut XorShift64, config_line: bool) -> String {
        let t = |rng: &mut XorShift64| v.sample(rng).to_string();
        if config_line {
            return match rng.below(4) {
                0 => format!("    let config = {}({}, {});", t(rng), t(rng), t(rng)),
                1 => format!("    {}.config = {} + {};", t(rng), t(rng), t(rng)),
                2 => format!("    // config {} {} {}", t(rng), t(rng), t(rng)),
                _ => format!(
                    "    let {} = config.{}({}, {}, {});",
                    t(rng),
                    t(rng),
                    t(rng),
                    t(rng),
                    t(rng)
                ),
            };
        }
        match rng.below(8) {
            0 => format!("    let {} = {};", t(rng), t(rng)),
            1 => format!("    let mut {} = {} + {};", t(rng), t(rng), t(rng)),
            2 => format!(
                "    if {} > {} {{ {} = {}; }}",
                t(rng),
                t(rng),
                t(rng),
                t(rng)
            ),
            3 => format!(
                "    {} = {}({}, {}, {});",
                t(rng),
                t(rng),
                t(rng),
                t(rng),
                t(rng)
            ),
            4 => format!("    // {} {} {} {}", t(rng), t(rng), t(rng), t(rng)),
            5 => format!(
                "    let {} = {}.{}({}).{}({}, {});",
                t(rng),
                t(rng),
                t(rng),
                t(rng),
                t(rng),
                t(rng),
                t(rng)
            ),
            6 => format!(
                "    while {} < {} {{ {} += {}; {} = {}; }}",
                t(rng),
                t(rng),
                t(rng),
                t(rng),
                t(rng),
                t(rng)
            ),
            _ => format!(
                "    match {} {{ 0 => {}, _ => {} }};",
                t(rng),
                t(rng),
                t(rng)
            ),
        }
    }

    /// Generate one file of roughly `target_len` bytes. `rare_lines` is how many
    /// [`RARE_MARKER`] lines to plant in this file.
    fn file_content(
        v: &Vocab,
        rng: &mut XorShift64,
        file_no: usize,
        target_len: usize,
        rare_lines: usize,
    ) -> String {
        let mut s = String::with_capacity(target_len + 512);
        s.push_str(&format!("//! synthetic corpus file {file_no}\n\n"));
        s.push_str(&format!(
            "pub struct S{file_no} {{\n    pub {}: u64,\n    pub {}: String,\n}}\n\n",
            v.sample(rng),
            v.sample(rng)
        ));
        s.push_str(&format!(
            "pub fn get_{file_no}() -> u64 {{\n    {file_no}\n}}\n\n"
        ));
        s.push_str(&format!(
            "pub fn set_{file_no}(v: u64) {{\n    let _ = v;\n}}\n\n"
        ));

        let mut planted = 0;
        let mut fn_no = 0;
        while s.len() < target_len {
            s.push_str(&format!(
                "pub fn body_{fn_no}({}: u64, {}: u64) -> u64 {{\n",
                v.sample(rng),
                v.sample(rng)
            ));
            let lines = 5 + rng.below(16);
            for _ in 0..lines {
                let config_line = rng.next_f64() < CONFIG_LINE_PROBABILITY;
                s.push_str(&body_line(v, rng, config_line));
                s.push('\n');
            }
            if planted < rare_lines {
                s.push_str(&format!("    let {RARE_MARKER} = {};\n", v.sample(rng)));
                planted += 1;
            }
            s.push_str(&format!("    {}\n}}\n\n", v.sample(rng)));
            fn_no += 1;
        }
        s
    }

    /// Generate the corpus under `root` (skipped when `<root>/.generated-<seed>`
    /// exists). Files land at `src/mod_<i>/file_<j>.rs`, 50 per module.
    pub fn generate(root: &Path, seed: u64, files: usize, target_bytes: usize) {
        let marker = root.join(format!(".generated-{seed}"));
        if marker.exists() {
            return;
        }
        // No marker: any partial tree (or a stale index of one) is untrustworthy.
        if root.exists() {
            fs::remove_dir_all(root).expect("remove partial corpus");
        }

        let vocab = Vocab::new();
        let mut rng = XorShift64::new(seed);
        let per_file = target_bytes / files.max(1);
        let per_mod = 50;

        // Spread the rare marker over three distinct files.
        let rare_files: Vec<usize> = (1..=RARE_MARKER_LINES)
            .map(|k| k * files / (RARE_MARKER_LINES + 1))
            .collect();

        for file_no in 0..files {
            let dir = root.join(format!("src/mod_{}", file_no / per_mod));
            fs::create_dir_all(&dir).expect("create corpus dir");
            let rare = rare_files.iter().filter(|&&f| f == file_no).count();
            let content = file_content(&vocab, &mut rng, file_no, per_file, rare);
            fs::write(dir.join(format!("file_{}.rs", file_no % per_mod)), content)
                .expect("write corpus file");
        }

        fs::write(
            &marker,
            format!("seed={seed} files={files} bytes={target_bytes}\n"),
        )
        .expect("write corpus marker");
    }

    /// Root of the cached corpus for `seed`: `$CARGO_TARGET_DIR/latency_corpus/<seed>`,
    /// else `<temp dir>/reflex-latency-corpus/<seed>`.
    ///
    /// Never the default `./target`: it is gitignored, and the indexer follows
    /// ripgrep's rules (parent `.gitignore` files included), so a corpus there
    /// indexes 0 files and every query returns 0 hits.
    pub fn root_for(seed: u64) -> PathBuf {
        #[expect(
            clippy::disallowed_methods,
            reason = "the corpus goes under Cargo's target directory"
        )]
        let base = match std::env::var_os("CARGO_TARGET_DIR") {
            Some(t) => PathBuf::from(t).join("latency_corpus"),
            None => std::env::temp_dir().join("reflex-latency-corpus"),
        };
        base.join(seed.to_string())
    }

    /// Generate (if needed) and index (if `.reflex/meta.db` is absent) the
    /// default-sized corpus for `seed`, returning its root. Serialised across
    /// threads so parallel tests in one binary share a single build.
    pub fn indexed(seed: u64) -> PathBuf {
        static BUILD: Mutex<()> = Mutex::new(());
        let _guard = BUILD.lock().unwrap_or_else(|e| e.into_inner());

        let root = root_for(seed);
        generate(&root, seed, DEFAULT_FILES, DEFAULT_BYTES);

        // Always run the indexer: it is a no-op-fast incremental pass when the
        // cached index is current, and a full rebuild when a cached index was
        // written by a binary with a different cache schema (otherwise every
        // query would pay the in-memory format fallback and the harness would
        // measure that instead of the on-disk path) or by another version (which
        // `Indexer::index` refuses).
        let cache = CacheManager::new(&root);
        if !cache.check_schema_hash().unwrap_or(false) || super::written_by_other_version(&cache) {
            let _ = cache.clear();
        }
        let stats = Indexer::new(CacheManager::new(&root), IndexConfig::default())
            .index(&root, false)
            .expect("index synthetic corpus");
        assert!(
            stats.total_files >= DEFAULT_FILES,
            "the synthetic corpus at {} indexed {} of {} files; is it under a gitignored \
             directory? Set CARGO_TARGET_DIR outside the repository",
            root.display(),
            stats.total_files,
            DEFAULT_FILES
        );
        root
    }
}

/// A real `rfx serve`.
pub mod serve {
    use std::io::{Read, Write};
    use std::net::TcpStream;
    use std::path::Path;
    use std::process::{Child, Command, Stdio};
    use std::time::{Duration, Instant};

    /// `rfx serve` on a free port, stopped on drop.
    pub struct Server {
        child: Child,
        port: u16,
    }

    impl Drop for Server {
        fn drop(&mut self) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }

    impl Server {
        pub fn start(root: &Path, flags: &[&str]) -> Server {
            let port = std::net::TcpListener::bind("127.0.0.1:0")
                .unwrap()
                .local_addr()
                .unwrap()
                .port();
            let child = Command::new(env!("CARGO_BIN_EXE_rfx"))
                .current_dir(root)
                .args(["serve", "--port", &port.to_string()])
                .args(flags)
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .unwrap();
            let server = Server { child, port };
            let deadline = Instant::now() + Duration::from_secs(30);
            while server.try_send("GET", "/health", "").is_none() {
                assert!(Instant::now() < deadline, "rfx serve did not start in 30 s");
                std::thread::sleep(Duration::from_millis(50));
            }
            server
        }

        /// The status and body of one request, or `None` when the server does not answer.
        pub fn try_send(&self, method: &str, path: &str, body: &str) -> Option<(u16, String)> {
            let mut stream = TcpStream::connect(("127.0.0.1", self.port)).ok()?;
            stream
                .set_read_timeout(Some(Duration::from_secs(60)))
                .unwrap();
            let request = format!(
                "{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\
                 Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            );
            stream.write_all(request.as_bytes()).ok()?;
            let mut reply = String::new();
            stream.read_to_string(&mut reply).ok()?;
            let (head, body) = reply.split_once("\r\n\r\n")?;
            let status = head.split(' ').nth(1)?.parse().ok()?;
            Some((status, body.to_string()))
        }
    }
}
