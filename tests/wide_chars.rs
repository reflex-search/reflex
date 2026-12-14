//! Text with multi-byte characters never panics (c034367: `last_name` sliced at
//! `rfind(..) + 1`, inside a `…`, and the whole tests walk failed).
//!
//! The test corpus, plus one sample per language it lacks, is written again with
//! wide characters (`é`, `…`, `😀`, `中`) before identifiers, after them, after
//! punctuation and at line ends. The tree is indexed, the symbol pass runs in this
//! process, and each read tool runs over names taken from the text. A panic on any
//! thread fails the test and names the call that was running.

use std::collections::BTreeMap;
use std::panic::{self, AssertUnwindSafe};
use std::path::Path;
use std::sync::{Mutex, Once};

use reflex::background_indexer::BackgroundIndexer;
use reflex::{CacheManager, IndexConfig, Indexer};
use serde_json::{Value, json};
use tempfile::TempDir;

/// Languages `tests/corpus` has no file for: a function, a call, a test with a guard.
const SAMPLES: &[(&str, &str)] = &[
    (
        "kotlin/Shop.kt",
        "package shop\n\nfun priceOf(item: String): Int {\n    if (item.isEmpty()) return 0\n    return item.length\n}\n\nclass ShopTest {\n    @Test\n    fun pricesItems() {\n        if (ready) { priceOf(\"apple\") }\n    }\n}\n",
    ),
    (
        "csharp/Shop.cs",
        "namespace Shop {\n  public class Prices {\n    public static int PriceOf(string item) { return item.Length; }\n  }\n  public class PricesTests {\n    [Fact]\n    public void PricesItems() {\n      if (Ready) { Prices.PriceOf(\"apple\"); }\n    }\n  }\n}\n",
    ),
    (
        "ruby/shop.rb",
        "module Shop\n  def self.price_of(item)\n    return 0 if item.empty?\n    item.length\n  end\nend\n\nRSpec.describe Shop do\n  it \"prices items\" do\n    Shop.price_of(\"apple\") unless ENV[\"SKIP\"]\n  end\nend\n",
    ),
    (
        "cpp/shop.cpp",
        "#include \"shop.h\"\n\nnamespace shop {\nint price_of(const std::string& item) {\n  if (item.empty()) return 0;\n  return item.size();\n}\n}\n\nTEST(Shop, PricesItems) {\n  if (ready) { shop::price_of(\"apple\"); }\n}\n",
    ),
    (
        "zig/shop.zig",
        "const std = @import(\"std\");\n\npub fn priceOf(item: []const u8) usize {\n    if (item.len == 0) return 0;\n    return item.len;\n}\n\ntest \"prices items\" {\n    if (ready) _ = priceOf(\"apple\");\n}\n",
    ),
    (
        "swift/Shop.swift",
        "import Foundation\n\nfunc priceOf(_ item: String) -> Int {\n    guard !item.isEmpty else { return 0 }\n    return item.count\n}\n\nfinal class ShopTests: XCTestCase {\n    func testPricesItems() {\n        if ready { _ = priceOf(\"apple\") }\n    }\n}\n",
    ),
];

/// Rust crates whose tests reach `leaf` only through guards on settings (the
/// fixtures of `refs_tests_*` in `tests/cli_tools.rs`): the walk reads each guard's
/// words, where c034367 panicked.
const WALK: &[&str] = &[
    "pub struct Builder { enable_io: bool }\n\
     impl Builder {\n\
     \x20   pub fn new() -> Self { Builder { enable_io: false } }\n\
     \x20   pub fn enable_io(&mut self) -> &mut Self { self.enable_io = true; self }\n\
     \x20   pub fn enable_all(&mut self) -> &mut Self { self.enable_io(); self }\n\
     \x20   pub fn build(&self) -> Stack { create_stack(self.enable_io) }\n\
     }\n\
     pub enum Stack { Enabled(u8), Disabled(u8) }\n\
     fn create_stack(enabled: bool) -> Stack {\n\
     \x20   if enabled { Stack::Enabled(1) } else { Stack::Disabled(0) }\n\
     }\n\
     pub fn leaf() -> u32 { 1 }\n\
     impl Stack {\n\
     \x20   pub fn park(&self) -> u32 {\n\
     \x20       match self {\n\
     \x20           Stack::Enabled(_) => leaf(),\n\
     \x20           Stack::Disabled(_) => 0,\n\
     \x20       }\n\
     \x20   }\n\
     }\n\
     #[cfg(test)]\n\
     mod tests {\n\
     \x20   use super::*;\n\
     \x20   #[test]\n\
     \x20   fn io() { Builder::new().enable_io().build().park(); }\n\
     \x20   #[test]\n\
     \x20   fn all() { Builder::new().enable_all().build().park(); }\n\
     \x20   #[test]\n\
     \x20   fn none() { Builder::new().build().park(); }\n\
     }\n",
    "pub struct Config { colors: Option<u8>, column: bool, stats: bool }\n\
     pub struct Printer { config: Config, matches: Vec<u8>, needs: bool }\n\
     pub fn leaf() -> u32 { 1 }\n\
     impl Printer {\n\
     \x20   pub fn new() -> Printer {\n\
     \x20       let config = Config { colors: None, column: false, stats: false };\n\
     \x20       Printer { config, matches: Vec::new(), needs: false }\n\
     \x20   }\n\
     \x20   pub fn colors(&mut self, c: u8) -> &mut Printer { self.config.colors = Some(c); self }\n\
     \x20   pub fn column(&mut self, yes: bool) -> &mut Printer { self.config.column = yes; self }\n\
     \x20   pub fn stats(&mut self, yes: bool) -> &mut Printer { self.config.stats = yes; self }\n\
     \x20   fn needs(&self) -> bool {\n\
     \x20       let colored = !self.config.colors.is_none();\n\
     \x20       colored || self.config.column\n\
     \x20   }\n\
     \x20   fn record(&mut self) {\n\
     \x20       if !self.needs {\n\
     \x20           return;\n\
     \x20       }\n\
     \x20       self.matches.push(1);\n\
     \x20   }\n\
     \x20   pub fn print(&mut self) -> u32 {\n\
     \x20       self.needs = self.needs();\n\
     \x20       self.record();\n\
     \x20       if !self.matches.is_empty() {\n\
     \x20           if self.config.stats {\n\
     \x20               return leaf();\n\
     \x20           }\n\
     \x20       }\n\
     \x20       0\n\
     \x20   }\n\
     \x20   pub fn paint(&self) -> u32 {\n\
     \x20       let spec = self.config.colors;\n\
     \x20       if spec.is_none() {\n\
     \x20           return 0;\n\
     \x20       }\n\
     \x20       leaf()\n\
     \x20   }\n\
     }\n\
     #[cfg(test)]\n\
     mod tests {\n\
     \x20   use super::*;\n\
     \x20   #[test]\n\
     \x20   fn plain() { Printer::new().print(); }\n\
     \x20   #[test]\n\
     \x20   fn stats() { Printer::new().stats(true).print(); }\n\
     \x20   #[test]\n\
     \x20   fn column_stats() { Printer::new().column(true).stats(true).print(); }\n\
     \x20   #[test]\n\
     \x20   fn paint_plain() { Printer::new().paint(); }\n\
     \x20   #[test]\n\
     \x20   fn paint_color() { Printer::new().colors(1).paint(); }\n\
     }\n",
];

/// Variants of each [`WALK`] crate: few wide characters, so the walk still finds
/// its way from `leaf` to the tests and reads the guards on the way.
const WALK_VARIANTS: u64 = 96;

const WIDE: [&str; 4] = ["é", "…", "😀", "中"];

/// The places a variant puts wide characters.
#[derive(Clone, Copy, Debug)]
enum Place {
    BeforeIdent,
    AfterIdent,
    AfterPunct,
    LineEnd,
}

const PLACES: [Place; 4] = [
    Place::BeforeIdent,
    Place::AfterIdent,
    Place::AfterPunct,
    Place::LineEnd,
];

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as usize
    }
}

fn is_ident(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// `text` with a wide character at about one in `every` of the places `place` names.
fn mutate(text: &str, place: Place, seed: u64, every: usize) -> String {
    let mut rng = Rng(seed);
    let mut out = String::with_capacity(text.len() * 2);
    let mut prev: Option<char> = None;
    for c in text.chars() {
        let here = match place {
            Place::BeforeIdent => is_ident(c) && !prev.is_some_and(is_ident),
            Place::AfterIdent => !is_ident(c) && prev.is_some_and(is_ident),
            Place::AfterPunct => prev.is_some_and(|p| "(.:\"'#/{,<[".contains(p)),
            Place::LineEnd => c == '\n',
        };
        if here && rng.next().is_multiple_of(every) {
            out.push_str(WIDE[rng.next() % WIDE.len()]);
        }
        out.push(c);
        prev = Some(c);
    }
    out
}

/// The corpus files and the samples, by path.
fn sources() -> BTreeMap<String, String> {
    let corpus = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/corpus");
    let mut files = BTreeMap::new();
    for entry in reflex::walk_order::walk_builder(&corpus)
        .hidden(false)
        .build()
        .flatten()
    {
        if !entry.file_type().is_some_and(|t| t.is_file()) {
            continue;
        }
        if let Ok(text) = std::fs::read_to_string(entry.path()) {
            files.insert(reflex::index_path::rel_slash(&corpus, entry.path()), text);
        }
    }
    for (rel, text) in SAMPLES {
        files.insert(rel.to_string(), text.to_string());
    }
    files
}

/// Names to search: identifiers of 4 to 30 ASCII characters that occur in 3 or
/// more places, every 4th of them, plus 12 of them with a wide character added.
fn names(sources: &BTreeMap<String, String>) -> Vec<String> {
    let mut count: BTreeMap<&str, usize> = BTreeMap::new();
    for text in sources.values() {
        for word in text.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')) {
            if (4..=30).contains(&word.len()) && !word.starts_with(|c: char| c.is_ascii_digit()) {
                *count.entry(word).or_default() += 1;
            }
        }
    }
    let common: Vec<&str> = count
        .into_iter()
        .filter(|(_, n)| *n >= 3)
        .map(|(w, _)| w)
        .collect();
    let mut out: Vec<String> = common.iter().step_by(4).map(|w| w.to_string()).collect();
    out.extend(
        common
            .iter()
            .step_by(common.len() / 12 + 1)
            .enumerate()
            .map(|(i, w)| format!("{w}{}", WIDE[i % WIDE.len()])),
    );
    out
}

static PANICS: Mutex<Vec<String>> = Mutex::new(Vec::new());
static RUNNING: Mutex<String> = Mutex::new(String::new());

/// Record every panic, on any thread, with the call that was running.
fn record_panics() {
    static HOOK: Once = Once::new();
    HOOK.call_once(|| {
        let previous = panic::take_hook();
        panic::set_hook(Box::new(move |info| {
            let running = RUNNING.lock().map(|r| r.clone()).unwrap_or_default();
            if let Ok(mut panics) = PANICS.lock() {
                panics.push(format!("{running}: {info}"));
            }
            previous(info);
        }));
    });
}

fn run(what: String, f: impl FnOnce()) {
    *RUNNING.lock().unwrap() = what;
    let _ = panic::catch_unwind(AssertUnwindSafe(f));
}

fn call(root: &Path, tool: &str, args: Value) -> Option<Value> {
    let mut out = None;
    run(format!("{tool} {args}"), || {
        out = reflex::mcp::call_tool_data(tool, args.clone(), root, None).ok();
    });
    out
}

/// `path:line` of each definition a `find_references` answer names.
fn definitions(answer: &Value) -> Vec<String> {
    let mut out: Vec<String> = answer["definitions"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|d| Some(format!("{}:{}", d["path"].as_str()?, d["line"].as_u64()?)))
        .collect();
    let one = &answer["definition"];
    if let (Some(path), Some(line)) = (one["path"].as_str(), one["span"]["start_line"].as_u64()) {
        out.push(format!("{path}:{line}"));
    }
    out
}

#[test]
fn wide_characters_never_panic() {
    record_panics();
    let temp = TempDir::new().unwrap();
    let root = temp.path();
    let sources = sources();
    let mut seed = 1;
    for (rel, text) in &sources {
        let write = |dir: &str, text: &str| {
            let path = root.join(dir).join(rel);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        };
        write("orig", text);
        for place in PLACES {
            for round in 0..2 {
                seed += 1;
                write(&format!("{place:?}{round}"), &mutate(text, place, seed, 3));
            }
        }
    }

    // The walk: each group of 8 variants is its own index. A walk reads every crate
    // that names `leaf` and its callers, so one index of all 192 took 5 minutes.
    let (mut walks, mut reached) = (0, 0);
    for (k, text) in WALK.iter().enumerate() {
        for group in 0..WALK_VARIANTS / 8 {
            let tree = TempDir::new().unwrap();
            let mut ats = Vec::new();
            for v in group * 8..group * 8 + 8 {
                let place = PLACES[v as usize % PLACES.len()];
                let text = mutate(text, place, 1000 + v, 12);
                let dir = tree.path().join(format!("w{k}_{v}"));
                std::fs::create_dir_all(dir.join("src")).unwrap();
                std::fs::write(
                    dir.join("Cargo.toml"),
                    format!("[package]\nname = \"w{k}_{v}\"\n"),
                )
                .unwrap();
                std::fs::write(dir.join("src/lib.rs"), "pub mod a;\n").unwrap();
                if let Some(line) = text.lines().position(|l| l.contains("pub fn leaf()")) {
                    ats.push(format!("w{k}_{v}/src/a.rs:{}", line + 1));
                }
                std::fs::write(dir.join("src/a.rs"), text).unwrap();
            }
            run(format!("index walk group {k}/{group}"), || {
                Indexer::new(CacheManager::new(tree.path()), IndexConfig::default())
                    .index(tree.path(), false)
                    .expect("index");
            });
            for at in ats {
                let walk = call(
                    tree.path(),
                    "find_references",
                    json!({"pattern": "leaf", "at": at, "tests": true}),
                );
                walks += 1;
                reached += usize::from(walk.is_some_and(|w| w["test_count"].as_u64() > Some(0)));
            }
        }
    }
    // The walk reads a guard only on its way to a test.
    assert!(
        reached * 2 >= walks,
        "the walk reached the tests in {reached} of {walks} variants"
    );

    run("index".into(), || {
        Indexer::new(CacheManager::new(root), IndexConfig::default())
            .index(root, false)
            .expect("index");
    });
    run("symbol pass".into(), || {
        BackgroundIndexer::new(root).unwrap().run().unwrap();
    });

    let names = names(&sources);
    for name in &names {
        let refs = call(root, "find_references", json!({"pattern": name}));
        call(
            root,
            "find_references",
            json!({"pattern": name, "tests": true}),
        );
        for at in refs
            .as_ref()
            .map(definitions)
            .unwrap_or_default()
            .iter()
            .take(3)
        {
            call(
                root,
                "find_references",
                json!({"pattern": name, "at": at, "tests": true}),
            );
        }
        call(
            root,
            "list_locations",
            json!({"pattern": name, "preview": true}),
        );
        call(
            root,
            "search_code",
            json!({"pattern": name, "symbols": true}),
        );
        call(
            root,
            "search_code",
            json!({"pattern": name, "contains": true, "ignore_case": true, "limit": 20}),
        );
    }
    for rel in sources.keys().step_by(9) {
        for dir in ["orig", "AfterIdent0", "BeforeIdent1"] {
            let path = format!("{dir}/{rel}");
            call(root, "get_dependencies", json!({"path": path}));
            call(
                root,
                "get_dependencies",
                json!({"path": path, "reverse": true, "depth": 2}),
            );
        }
    }
    for kind in ["summary", "hotspots", "circular", "unused", "islands"] {
        call(root, "analyze", json!({"kind": kind}));
    }

    // A copy: the panic hook takes this lock, and a failed assert runs the hook.
    let panics = PANICS.lock().unwrap().clone();
    assert!(
        panics.is_empty(),
        "{} panics over {} names; the first:\n{}",
        panics.len(),
        names.len(),
        panics
            .iter()
            .take(10)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n\n")
    );
}

/// Per language with `at`: the definition of `target` and a call of it (`path`, text,
/// line of the definition, line of the call). Zig is left out: its names are ASCII.
const AT_FILES: &[(&str, &str, usize, usize)] = &[
    (
        "a.rs",
        "pub fn target() -> i32 { 1 }\npub fn caller() -> i32 { target() }\n",
        1,
        2,
    ),
    (
        "a.go",
        "package p\n\nfunc target() int { return 1 }\n\nfunc caller() int { return target() }\n",
        3,
        5,
    ),
    (
        "a.py",
        "def target():\n    return 1\n\ndef caller():\n    return target()\n",
        1,
        5,
    ),
    (
        "a.ts",
        "export function target() { return 1; }\nexport function caller() { return target(); }\n",
        1,
        2,
    ),
    (
        "a.js",
        "export function target() { return 1; }\nexport function caller() { return target(); }\n",
        1,
        2,
    ),
    (
        "A.java",
        "class A {\n    static int target() { return 1; }\n    int caller() { return target(); }\n}\n",
        2,
        3,
    ),
    (
        "a.kt",
        "fun target(): Int = 1\nfun caller(): Int = target()\n",
        1,
        2,
    ),
    (
        "A.cs",
        "class A {\n    public static int target() { return 1; }\n    int Caller() { return target(); }\n}\n",
        2,
        3,
    ),
    (
        "a.php",
        "<?php\nfunction target() { return 1; }\nfunction caller() { return target(); }\n",
        2,
        3,
    ),
    (
        "a.rb",
        "def target\n  1\nend\n\ndef caller\n  target()\nend\n",
        1,
        6,
    ),
    (
        "a.c",
        "int target(void) { return 1; }\nint caller(void) { return target(); }\n",
        1,
        2,
    ),
    (
        "a.cpp",
        "int target() { return 1; }\nint caller() { return target(); }\n",
        1,
        2,
    ),
];

/// A wide letter next to a name is part of it: `中target()` and `target中()` call
/// other functions, as a whole-identifier search reads them (`\b`). The binders read
/// the edge by byte, so C and C++ `--at` took both as calls of `target` (2.8.0). A
/// substring search (`contains`) hands the binder those lines.
#[test]
fn at_reads_a_wide_letter_next_to_a_name_as_part_of_it() {
    let temp = TempDir::new().unwrap();
    let root = temp.path();
    for (path, text, ..) in AT_FILES {
        std::fs::write(root.join(path), text).unwrap();
        for (side, wide) in [("before", "中target"), ("after", "target中")] {
            std::fs::write(
                root.join(format!("{side}_{path}")),
                text.replace("target", wide),
            )
            .unwrap();
        }
    }
    Indexer::new(CacheManager::new(root), IndexConfig::default())
        .index(root, false)
        .unwrap();
    for (path, _, def, call) in AT_FILES {
        let at = format!("{path}:{def}");
        let answer = reflex::mcp::call_tool_data(
            "find_references",
            json!({"pattern": "target", "at": at, "contains": true}),
            root,
            None,
        )
        .unwrap();
        let rows = |k: &str| -> Vec<(String, u64)> {
            answer[k]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|r| Some((r["path"].as_str()?.to_string(), r["line"].as_u64()?)))
                .collect()
        };
        let uses = rows("references");
        assert!(
            uses.contains(&(path.to_string(), *call as u64)),
            "--at {at}: the call on line {call} is a use: {answer}"
        );
        for (p, line) in uses.iter().chain(&rows("possible")) {
            assert!(
                !p.starts_with("before_") && !p.starts_with("after_"),
                "--at {at}: {p}:{line} names another function: {answer}"
            );
        }
    }
}
