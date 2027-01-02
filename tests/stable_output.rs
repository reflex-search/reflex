//! The same query prints the same bytes.
//!
//! A HashMap visits its entries in an order that changes in each process, so a test
//! that runs a command twice in one process cannot see output built from one. Here
//! every read command runs in three processes, then once more over a second build of
//! the same tree. Found this way (2026-12-09): `rfx context` printed its config
//! groups in HashMap order; a tsconfig alias resolved to either of two files from one
//! build to the next (5 graphs in 12 builds); `query --count --json` printed its run
//! time. Earlier: 826ccde (six outputs). `clippy::iter_over_hash_type` (Cargo.toml)
//! refuses the `for` loop that caused most of them.
//!
//! The answers do not depend on what git says about the tree either: the same cases run
//! in each repository state (`STATES`), and each answer is the one of the same files
//! with no repository. Three readers judged the index by git's branch or commit, or by
//! `config.toml` alone (#130), and `--ast --no-update` warned on a fresh index.
//!
//! Every rfx command is run here (`CASES`, `MCP_CASES`, the snapshot test) or named
//! in `NOT_RUN` with the reason; `every_command_is_run_or_named` holds the lists to
//! clap and to `tools/list`.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Output, Stdio};
use std::sync::LazyLock;
use std::time::{Duration, Instant};

use clap::CommandFactory;
use reflex::background_indexer::BackgroundIndexer;
use tempfile::TempDir;

/// A tree with several languages, an import cycle, ties among hotspots, tests, two
/// tsconfig aliases that both match one import, and seven groups of config files.
const FILES: &[(&str, &str)] = &[
    (
        "src/lib.rs",
        "pub mod a;\npub mod b;\npub mod c;\n\npub fn alpha() -> u32 {\n    1\n}\n\n\
         pub fn beta() -> u32 {\n    alpha() + a::helper()\n}\n",
    ),
    (
        "src/a.rs",
        "use crate::b::bravo;\n\npub fn helper() -> u32 {\n    bravo() + crate::alpha()\n}\n\n\
         #[cfg(test)]\nmod tests {\n    #[test]\n    fn helper_works() {\n        \
         assert_eq!(super::helper(), 3);\n    }\n    #[test]\n    fn alpha_works() {\n        \
         assert_eq!(crate::alpha(), 1);\n    }\n}\n",
    ),
    (
        "src/b.rs",
        "use crate::a::helper;\n\npub fn bravo() -> u32 {\n    if false { helper() } else { 2 }\n}\n\n\
         pub fn alpha() -> u32 {\n    7\n}\n",
    ),
    (
        "src/c.rs",
        "use crate::a::helper;\nuse crate::b::bravo;\n\npub fn charlie() -> u32 {\n    \
         helper() + bravo() + crate::alpha()\n}\n",
    ),
    (
        "src/main.rs",
        "fn main() {\n    println!(\"{}\", demo::alpha());\n}\n",
    ),
    (
        "src/fmt.rs",
        "pub struct Format {\n    parts: Vec<u8>,\n}\n\nimpl Format {\n    \
         pub fn is_empty(&self) -> bool {\n        self.parts.is_empty()\n    }\n}\n\n\
         #[cfg(test)]\nmod tests {\n    #[test]\n    fn empty_format() {\n        \
         let f = super::Format { parts: Vec::new() };\n        assert!(f.is_empty());\n    \
         }\n}\n",
    ),
    // A second crate root in the package, as ripgrep's `rg` binary in `crates/core/`:
    // the tests walk on `Format::is_empty` read `crate::config` under the root of the
    // first file in hash order, `src/` or `cli/`, and listed `a.is_empty()` as possible
    // in 4 of 10 runs (2026-12-13). Five runs show one answer with odds of 1 in 16.
    (
        "cli/main.rs",
        "mod config;\nmod run;\n\nfn main() {\n    run::run();\n}\n",
    ),
    (
        "cli/config.rs",
        "pub fn args() -> Vec<String> {\n    Vec::new()\n}\n",
    ),
    (
        "cli/run.rs",
        "pub fn run() -> bool {\n    let a = crate::config::args();\n    a.is_empty()\n}\n",
    ),
    (
        "py/app.py",
        "from . import helpers\nfrom .models import Model\nfrom .util import alpha\n\n\n\
         def run():\n    return alpha() + helpers.go(Model())\n",
    ),
    (
        "py/helpers.py",
        "from . import models\n\n\ndef go(m):\n    return models.size(m)\n",
    ),
    (
        "py/models.py",
        "from . import helpers\n\n\nclass Model:\n    pass\n\n\ndef size(m):\n    return 1\n",
    ),
    ("py/__init__.py", ""),
    ("py/util.py", "def alpha():\n    return 1\n"),
    ("py/orphan.py", "def lonely():\n    return 0\n"),
    (
        "py/test_app.py",
        "from .app import run\n\n\ndef test_run():\n    assert run() == 2\n",
    ),
    (
        "web/tsconfig.json",
        "{\"compilerOptions\": {\"baseUrl\": \".\", \"paths\": {\"@/*\": [\"src/*\"], \
         \"@/components/*\": [\"src/ui/components/*\"], \"@lib/*\": [\"src/lib/*\"], \
         \"@lib/core/*\": [\"src/core/*\"], \"~/*\": [\"src/*\"]}}}\n",
    ),
    (
        "web/src/app.ts",
        "import { Button } from '@/components/Button';\nimport { core } from '@lib/core/index';\n\
         import { useQuery } from '@tanstack/query';\nimport { alpha } from './util';\n\
         export const app = () => Button() + core() + useQuery() + alpha();\n",
    ),
    (
        "web/src/util.ts",
        "export function alpha(): number {\n  return 1;\n}\n",
    ),
    (
        "web/src/api.ts",
        "import { alpha } from './util';\nexport function api(): number {\n  return alpha();\n}\n",
    ),
    (
        "web/src/widget.js",
        "import { alpha } from './util';\nexport const widget = () => alpha();\n",
    ),
    (
        "web/src/components/Button.ts",
        "export const Button = () => 1;\n",
    ),
    (
        "web/src/ui/components/Button.ts",
        "export const Button = () => 2;\n",
    ),
    (
        "web/src/lib/core/index.ts",
        "export const core = () => 3;\n",
    ),
    ("web/src/core/index.ts", "export const core = () => 4;\n"),
    ("go/go.mod", "module example.com/demo\n\ngo 1.22\n"),
    (
        "go/main.go",
        "package main\n\nimport \"example.com/demo/pkg\"\n\nfunc main() {\n\tpkg.Alpha()\n}\n",
    ),
    (
        "go/pkg/alpha.go",
        "package pkg\n\nfunc Alpha() int {\n\treturn 1\n}\n",
    ),
    (
        "go/pkg/beta.go",
        "package pkg\n\nfunc Beta() int {\n\treturn Alpha()\n}\n",
    ),
    (
        "java/com/acme/A.java",
        "package com.acme;\n\nimport com.acme.B;\n\npublic class A {\n    \
         public int alpha() { return new B().beta(); }\n}\n",
    ),
    (
        "java/com/acme/B.java",
        "package com.acme;\n\npublic class B {\n    public int beta() { return 2; }\n}\n",
    ),
    ("README.md", "# Demo\n\nCall alpha first. Then beta.\n"),
    ("LICENSE", "MIT\n"),
    ("docs/guide.md", "alpha and beta and charlie.\n"),
    ("config.yaml", "alpha: 1\nbeta: 2\n"),
    ("data.json", "{\"alpha\": 1}\n"),
    (
        "Cargo.toml",
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    ),
    ("package.json", "{\"name\": \"demo\"}\n"),
    ("tsconfig.json", "{}\n"),
    ("rustfmt.toml", "edition = \"2021\"\n"),
    (".eslintrc", "{}\n"),
    (".gitignore", "target/\n"),
    ("notes.txt", "alpha beta gamma\n"),
    ("Makefile", "all:\n\techo alpha\n"),
];

/// The read commands, each run as written. Text output may print a run time
/// (`Found 3 results in 8ms`); that is masked in text, never in JSON.
const CASES: &[&[&str]] = &[
    &["query", "alpha", "--json"],
    &["query", "alpha", "--symbols", "--json"],
    &["query", "alpha", "--kind", "function", "--json"],
    &["query", "ALPHA", "-i", "--json"],
    &["query", "alph", "--contains", "--json"],
    &["query", "a.p", "--regex", "--json"],
    &["query", "alpha", "--paths", "--json"],
    &["query", "alpha", "--count", "--json"],
    &["query", "alpha", "--json", "--limit", "3"],
    &[
        "query",
        "(function_item) @fn",
        "--ast",
        "--lang",
        "rust",
        "--glob",
        "src/**/*.rs",
        "--json",
    ],
    &[
        "query",
        "(function_item) @fn",
        "--ast",
        "--lang",
        "rust",
        "--glob",
        "src/**/*.rs",
    ],
    &["query", "alpha"],
    &["locations", "alpha", "--json"],
    &["locations", "alpha", "--preview", "--json"],
    &["locations", "alpha"],
    &["refs", "alpha", "--json"],
    &["refs", "alpha", "--count"],
    &["refs", "alpha", "--tests", "--json"],
    &["refs", "alpha", "--at", "src/lib.rs:5", "--json"],
    &["refs", "alpha", "--at", "src/lib.rs:5", "--tests", "--json"],
    &["refs", "helper", "--at", "src/a.rs:3", "--tests"],
    &[
        "refs",
        "is_empty",
        "--at",
        "src/fmt.rs:6",
        "--tests",
        "--json",
    ],
    &["refs", "alpha"],
    &["impact", "src/a.rs:3"],
    &["impact", "src/lib.rs:5", "--json"],
    &["deps", "src/a.rs", "--json"],
    &["deps", "src/a.rs", "--reverse", "--json"],
    &["deps", "src/a.rs", "--depth", "3", "--json"],
    &["deps", "src/a.rs", "--reverse", "--format", "tree"],
    &["deps", "src/c.rs", "--depth", "3", "--format", "tree"],
    &["deps", "py/app.py", "--depth", "3", "--json"],
    &["deps", "web/src/app.ts", "--json"],
    &["deps", "web/src/util.ts", "--reverse", "--json"],
    &[
        "deps",
        "web/src/ui/components/Button.ts",
        "--reverse",
        "--json",
    ],
    &["deps", "web/src/core/index.ts", "--reverse", "--json"],
    &["analyze", "--json"],
    &["analyze", "--hotspots", "--json"],
    &["analyze", "--circular", "--json"],
    &["analyze", "--unused", "--json"],
    &["analyze", "--islands", "--json"],
    &["analyze", "--hotspots"],
    &["analyze", "--circular"],
    &["analyze"],
    &["stats", "--json"],
    &["stats"],
    &["list-files", "--json"],
    &["list-files"],
    &["context", "--json"],
    &["context"],
    &["pulse", "map"],
    &["pulse", "map", "--format", "d2"],
    &["pulse", "map", "--zoom", "src"],
    &["pulse", "model", "--json"],
    &["pulse", "glossary", "--no-llm", "--json"],
    &["pulse", "runtime", "key"],
];

/// MCP tool calls, sent to `rfx mcp` one per line: (tool, arguments).
const MCP_CASES: &[(&str, &str)] = &[
    ("search_code", r#"{"pattern":"alpha"}"#),
    ("search_code", r#"{"pattern":"alpha","mode":"count"}"#),
    ("search_code", r#"{"pattern":"alpha","symbols":true}"#),
    ("search_code", r#"{"pattern":"a.p","regex":true}"#),
    ("search_code", r#"{"pattern":"alpha","paths":true}"#),
    ("search_code", r#"{"pattern":"alpha","limit":3}"#),
    ("list_locations", r#"{"pattern":"alpha"}"#),
    ("list_locations", r#"{"pattern":"alpha","preview":true}"#),
    ("find_references", r#"{"pattern":"alpha"}"#),
    ("find_references", r#"{"pattern":"alpha","tests":true}"#),
    (
        "find_references",
        r#"{"pattern":"alpha","at":"src/lib.rs:5"}"#,
    ),
    (
        "find_references",
        r#"{"pattern":"helper","at":"src/a.rs:3","tests":true}"#,
    ),
    ("get_dependencies", r#"{"path":"src/a.rs"}"#),
    ("get_dependencies", r#"{"path":"src/a.rs","reverse":true}"#),
    ("get_dependencies", r#"{"path":"py/app.py","depth":3}"#),
    ("get_dependencies", r#"{"path":"web/src/app.ts"}"#),
    ("analyze", r#"{"kind":"summary"}"#),
    ("analyze", r#"{"kind":"hotspots"}"#),
    ("analyze", r#"{"kind":"circular"}"#),
    ("analyze", r#"{"kind":"unused"}"#),
    ("analyze", r#"{"kind":"islands"}"#),
    (
        "search_ast",
        r#"{"pattern":"(function_item) @fn","lang":"rust","glob":["src/**/*.rs"]}"#,
    ),
    ("gather_context", r#"{}"#),
];

/// The commands this test does not run, and why. The snapshot commands run in
/// `snapshots_print_the_same_bytes`.
const NOT_RUN: &[(&str, &str)] = &[
    ("index", "builds the index: the test builds with it twice"),
    (
        "index status",
        "reports when the symbol pass started and last wrote",
    ),
    ("index compact", "rewrites the index"),
    ("serve", "an HTTP server over the engine the CLI cases run"),
    ("clear", "deletes the index"),
    ("watch", "runs until stopped"),
    ("mcp", "a server: its tools run in MCP_CASES"),
    ("ask", "asks an LLM"),
    ("setup", "configures the coding agents of this machine"),
    ("llm config", "edits the LLM settings"),
    ("llm status", "reports the LLM settings of this machine"),
    ("snapshot", "run by snapshots_print_the_same_bytes"),
    ("snapshot diff", "run by snapshots_print_the_same_bytes"),
    ("snapshot list", "run by snapshots_print_the_same_bytes"),
    ("snapshot gc", "deletes snapshots"),
    ("pulse changelog", "reads commits: the fixture has none"),
    ("pulse generate", "writes a site"),
    ("pulse serve", "a server"),
    (
        "pulse runtime status",
        "reports this machine's Node and runtime directory",
    ),
    ("pulse runtime install", "installs the site runtime"),
    (
        "index-symbols-internal",
        "the background symbol pass `rfx index` starts",
    ),
];

/// MCP tools not in MCP_CASES, and why.
const MCP_NOT_RUN: &[(&str, &str)] = &[
    ("index_project", "rebuilds the index"),
    (
        "check_index_status",
        "reports the index's commit and times (`details`)",
    ),
];

fn rfx(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_rfx"))
        .current_dir(dir)
        .args(args)
        .env_remove("RUST_LOG")
        .output()
        .expect("rfx runs")
}

/// The fixture's files, in the order `write_fixture` writes them.
fn fixture_files() -> Vec<(String, String)> {
    let mut files: Vec<(String, String)> = FILES
        .iter()
        .map(|(rel, text)| (rel.to_string(), text.to_string()))
        .collect();
    let mut add = |rel: String, text: &str| files.push((rel, text.to_string()));
    // Three modules, each with a file six others import: `pulse map` marks a
    // module a hotspot at five importers, so three can come out in any order.
    for m in ["shared", "common", "infra"] {
        add(
            format!("{m}/core.ts"),
            &format!("export const {m} = () => 1;\n"),
        );
    }
    for i in 1..=6 {
        add(
            format!("web/src/feature{i}.ts"),
            "import { shared } from '../../shared/core';\n\
             import { common } from '../../common/core';\n\
             import { infra } from '../../infra/core';\n\
             export const f = () => shared() + common() + infra();\n",
        );
    }
    // Five packages, each with two aliases that match one import. Each package's
    // tsconfig is its own map: an alias chosen in map order gives the same graph in
    // two builds with odds of 1 in 32.
    for i in 1..=5 {
        let p = format!("pkgs/p{i}");
        add(
            format!("{p}/tsconfig.json"),
            "{\"compilerOptions\": {\"paths\": {\"@/*\": [\"./src/*\"], \
             \"@/components/*\": [\"./src/ui/components/*\"]}}}\n",
        );
        add(
            format!("{p}/src/app.ts"),
            "import { Button } from '@/components/Button';\nexport const app = () => Button();\n",
        );
        add(
            format!("{p}/src/components/Button.ts"),
            "export const Button = () => 1;\n",
        );
        add(
            format!("{p}/src/ui/components/Button.ts"),
            "export const Button = () => 2;\n",
        );
    }
    files
}

/// No `.git`: git commands would fail in an empty one, and log it with the time.
/// `reversed` writes the files (and so creates the directories) in reverse order:
/// on xfs, btrfs and tmpfs a directory then lists its entries in another order.
fn write_fixture(root: &Path, reversed: bool) {
    let mut files = fixture_files();
    if reversed {
        files.reverse();
    }
    for (rel, text) in files {
        let path = root.join(rel);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }
}

/// `rfx index`, which warns about nothing here, then wait (up to 2 minutes) for the
/// symbol pass it starts.
fn build(root: &Path) {
    let out = rfx(root, &["index", "--quiet"]);
    assert!(
        out.status.success() && out.stderr.is_empty(),
        "rfx index: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let cache = root.join(".reflex");
    let deadline = Instant::now() + Duration::from_secs(120);
    while BackgroundIndexer::is_running(&cache) {
        assert!(
            Instant::now() < deadline,
            "the symbol pass did not end in 2 minutes"
        );
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// A run time (`8ms`, `1.2s`), which text output prints for people.
static DURATION: LazyLock<regex::Regex> =
    LazyLock::new(|| regex::Regex::new(r"\b\d+(\.\d+)?\s?(ms|µs|s)\b").unwrap());
/// A date and time: a log line's (`[2026-12-09T22:00:00Z WARN …]`), or the index's
/// own (`last_updated`), which a second build changes.
static TIME: LazyLock<regex::Regex> = LazyLock::new(|| {
    regex::Regex::new(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:?\d{2})?")
        .unwrap()
});
/// The index's size on disk: `meta.db`'s write-ahead log grows with the commands
/// run since the build, so two builds differ.
static SIZE: LazyLock<regex::Regex> = LazyLock::new(|| {
    regex::Regex::new(r#"("index_size_bytes":\s*|Index size:\s+)[\d.]+( [KMG]?B)?"#).unwrap()
});

/// A key that holds a run time. A JSON answer carries none unless asked
/// (`--timing`): three quick runs may print the same milliseconds, so the byte
/// comparison alone would miss one (`--count --json` printed `timing_ms`).
fn no_run_time(what: &str, text: &str) {
    fn keys(v: &serde_json::Value, out: &mut Vec<String>) {
        match v {
            serde_json::Value::Object(m) => {
                for (k, v) in m {
                    out.push(k.clone());
                    keys(v, out);
                }
            }
            serde_json::Value::Array(a) => a.iter().for_each(|v| keys(v, out)),
            _ => {}
        }
    }
    let Ok(v) = serde_json::from_str::<serde_json::Value>(text) else {
        return;
    };
    let mut all = Vec::new();
    keys(&v, &mut all);
    let time =
        regex::Regex::new(r"(?i)(^|_)(ms|us|ns|secs?|timings?|elapsed|duration)(_|$)").unwrap();
    let found: Vec<&String> = all.iter().filter(|k| time.is_match(k)).collect();
    assert!(
        found.is_empty(),
        "{what} prints a run time ({found:?}): the same query must print the same bytes"
    );
}

/// What a run printed: exit code, stdout, stderr. Run times are masked in text and
/// in stderr, log times in stderr; JSON is compared as printed.
fn printed(out: &Output, text: bool) -> String {
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stdout = if text {
        DURATION.replace_all(&stdout, "<time>")
    } else {
        stdout
    };
    let stderr = String::from_utf8_lossy(&out.stderr);
    let stderr = DURATION.replace_all(&stderr, "<time>");
    format!(
        "exit {:?}\n--- stdout\n{stdout}\n--- stderr\n{}",
        out.status.code(),
        TIME.replace_all(&stderr, "<time>")
    )
}

fn run_case(root: &Path, args: &[&str]) -> String {
    printed(&rfx(root, args), !args.contains(&"--json"))
}

/// Each MCP case's response line from one `rfx mcp` process, by case.
fn run_mcp(root: &Path, flags: &[&str]) -> Vec<String> {
    let mut child = Command::new(env!("CARGO_BIN_EXE_rfx"))
        .current_dir(root)
        .arg("mcp")
        .args(flags)
        .env_remove("RUST_LOG")
        .env("REFLEX_MCP_TIMING", "0")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("rfx mcp starts");
    let mut stdin = child.stdin.take().unwrap();
    for (i, (tool, args)) in MCP_CASES.iter().enumerate() {
        writeln!(
            stdin,
            r#"{{"jsonrpc":"2.0","id":{i},"method":"tools/call","params":{{"name":"{tool}","arguments":{args}}}}}"#
        )
        .unwrap();
    }
    drop(stdin);
    let out = child.wait_with_output().unwrap();
    let mut by_id: BTreeMap<u64, String> = BTreeMap::new();
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        let v: serde_json::Value = serde_json::from_str(line).expect("one JSON value per line");
        if let Some(id) = v["id"].as_u64() {
            by_id.insert(id, line.to_string());
        }
    }
    (0..MCP_CASES.len() as u64)
        .map(|i| {
            by_id
                .remove(&i)
                .unwrap_or_else(|| panic!("no answer to {:?}", MCP_CASES[i as usize]))
        })
        .collect()
}

/// The first line where `a` and `b` differ, for the failure message.
fn first_difference(a: &str, b: &str) -> String {
    let (al, bl): (Vec<_>, Vec<_>) = (a.lines().collect(), b.lines().collect());
    let i = (0..al.len().max(bl.len()))
        .find(|&i| al.get(i) != bl.get(i))
        .unwrap_or(0);
    let cut = |s: Option<&&str>| s.map(|s| s.chars().take(300).collect::<String>());
    format!(
        "line {}:\n  {:?}\n  {:?}",
        i + 1,
        cut(al.get(i)),
        cut(bl.get(i))
    )
}

/// Each command and MCP call, run in three processes and then over a second build
/// of the same tree, prints the same bytes. Times are masked only between the two
/// builds, where the index's own time (`last_updated`) differs.
#[test]
fn every_read_command_prints_the_same_bytes() {
    // Both trees are named `repo`: `pulse model` titles the site with the root's name.
    let temp = TempDir::new().unwrap();
    let root = &temp.path().join("repo");
    write_fixture(root, false);
    build(root);

    let mut first = Vec::new();
    for args in CASES {
        let runs: Vec<String> = (0..3).map(|_| run_case(root, args)).collect();
        assert!(
            !runs[0].starts_with("exit Some(2)"),
            "rfx {args:?} is not a valid command:\n{}",
            runs[0]
        );
        for run in &runs[1..] {
            assert!(
                *run == runs[0],
                "rfx {args:?} printed different bytes in two processes; {}",
                first_difference(&runs[0], run)
            );
        }
        if args.contains(&"--json") {
            let stdout = runs[0].split("\n--- stdout\n").nth(1).unwrap_or("");
            let stdout = stdout.split("\n--- stderr\n").next().unwrap_or("");
            no_run_time(&format!("rfx {args:?}"), stdout);
        }
        first.push(runs[0].clone());
    }
    let mcp: Vec<Vec<String>> = (0..3).map(|_| run_mcp(root, &[])).collect();
    for (i, case) in MCP_CASES.iter().enumerate() {
        assert!(
            !mcp[0][i].contains(r#""isError":true"#) && !mcp[0][i].contains(r#""error":"#),
            "MCP {case:?} failed: {}",
            mcp[0][i]
        );
        let reply: serde_json::Value = serde_json::from_str(&mcp[0][i]).unwrap();
        no_run_time(
            &format!("MCP {case:?}"),
            reply["result"]["content"][0]["text"].as_str().unwrap_or(""),
        );
        for run in &mcp[1..] {
            assert!(
                run[i] == mcp[0][i],
                "MCP {case:?} answered different bytes in two processes; {}",
                first_difference(&mcp[0][i], &run[i])
            );
        }
    }

    // The same tree, built again.
    std::fs::remove_dir_all(root.join(".reflex")).unwrap();
    build(root);
    let mask = |s: &str| {
        let s = TIME.replace_all(s, "<time>");
        SIZE.replace_all(&s, "${1}<size>").into_owned()
    };
    for (args, before) in CASES.iter().zip(&first) {
        let again = run_case(root, args);
        assert!(
            mask(&again) == mask(before),
            "rfx {args:?} printed different bytes over a second build of the same tree; {}",
            first_difference(&mask(before), &mask(&again))
        );
    }
    for (i, again) in run_mcp(root, &[]).iter().enumerate() {
        assert!(
            mask(again) == mask(&mcp[0][i]),
            "MCP {:?} answered different bytes over a second build of the same tree; {}",
            MCP_CASES[i],
            first_difference(&mask(&mcp[0][i]), &mask(again))
        );
    }

    // The walk is in name order on every file system (ext4 lists a directory in
    // hash order, xfs in creation order): `walk_seq` records it.
    let db = rusqlite::Connection::open(root.join(".reflex/meta.db")).unwrap();
    let walked: Vec<String> = db
        .prepare("SELECT path FROM files ORDER BY walk_seq")
        .unwrap()
        .query_map([], |r| r.get(0))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    let mut by_name = walked.clone();
    by_name.sort_by(|a, b| reflex::walk_order::cmp(a, b));
    assert_eq!(walked, by_name, "the walk must visit entries by name");

    // The same tree written in reverse order in another directory, which xfs,
    // btrfs and tmpfs then list in another order (7a5dbf5: ext4 on CI).
    let other_temp = TempDir::new().unwrap();
    let other = &other_temp.path().join("repo");
    write_fixture(other, true);
    build(other);
    let in_root = |s: &str, root: &Path| mask(&s.replace(&root.display().to_string(), "<root>"));
    for (args, before) in CASES.iter().zip(&first) {
        let again = run_case(other, args);
        assert!(
            in_root(&again, other) == in_root(before, root),
            "rfx {args:?} printed different bytes for the same tree written in another order; {}",
            first_difference(&in_root(before, root), &in_root(&again, other))
        );
    }
    for (i, again) in run_mcp(other, &[]).iter().enumerate() {
        assert!(
            in_root(again, other) == in_root(&mcp[0][i], root),
            "MCP {:?} answered different bytes for the same tree written in another order; {}",
            MCP_CASES[i],
            first_difference(&in_root(&mcp[0][i], root), &in_root(again, other))
        );
    }
}

/// `rfx snapshot diff` and `snapshot list` over two snapshots with changes between
/// them (826ccde: hotspot changes and cycles came out in HashMap order).
#[test]
fn snapshots_print_the_same_bytes() {
    let temp = TempDir::new().unwrap();
    let root = temp.path();
    write_fixture(root, false);
    build(root);
    let take = |root: &Path| {
        let out = rfx(root, &["snapshot"]);
        assert!(
            out.status.success(),
            "rfx snapshot: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    };
    take(root);
    // New importers of src/a.rs and py/util.py, and a new cycle.
    std::fs::write(
        root.join("src/d.rs"),
        "use crate::a::helper;\nuse crate::c::charlie;\n\npub fn delta() -> u32 {\n    \
         helper() + charlie()\n}\n",
    )
    .unwrap();
    std::fs::write(
        root.join("py/util.py"),
        "from . import app\n\n\ndef alpha():\n    return 1\n",
    )
    .unwrap();
    std::fs::write(
        root.join("py/extra.py"),
        "from . import util\nfrom . import helpers\n",
    )
    .unwrap();
    // Snapshot ids carry a time to the second.
    std::thread::sleep(Duration::from_millis(1100));
    take(root);
    for args in [
        &["snapshot", "diff", "--json"][..],
        &["snapshot", "diff"],
        &["snapshot", "list", "--json"],
    ] {
        let runs: Vec<String> = (0..3).map(|_| run_case(root, args)).collect();
        assert!(
            runs[0].starts_with("exit Some(0)"),
            "rfx {args:?}:\n{}",
            runs[0]
        );
        for run in &runs[1..] {
            assert!(
                *run == runs[0],
                "rfx {args:?} printed different bytes in two processes; {}",
                first_difference(&runs[0], run)
            );
        }
    }
}

/// The command path a case runs: its leading words that name subcommands.
fn command_path(args: &[&str]) -> String {
    let mut cmd = reflex::cli::Cli::command();
    let mut path = Vec::new();
    for arg in args {
        match cmd.find_subcommand(arg) {
            Some(sub) => {
                path.push(sub.get_name().to_string());
                cmd = sub.clone();
            }
            None => break,
        }
    }
    path.join(" ")
}

/// Every command a user can run: a subcommand that needs a subcommand of its own
/// is not one (`rfx pulse`); `rfx snapshot` and `rfx index` are.
fn command_paths(cmd: &clap::Command, prefix: &str, out: &mut Vec<String>) {
    for sub in cmd.get_subcommands() {
        if sub.get_name() == "help" {
            continue;
        }
        let path = format!("{prefix}{}", sub.get_name());
        if !sub.has_subcommands() || !sub.is_subcommand_required_set() {
            out.push(path.clone());
        }
        command_paths(sub, &format!("{path} "), out);
    }
}

/// A new command, or a new MCP tool, is run by this test or named in `NOT_RUN` /
/// `MCP_NOT_RUN` with the reason.
#[test]
fn every_command_is_run_or_named() {
    let mut all = Vec::new();
    command_paths(&reflex::cli::Cli::command(), "", &mut all);
    let run: Vec<String> = CASES.iter().map(|a| command_path(a)).collect();
    for path in &all {
        let named = NOT_RUN.iter().any(|(p, _)| p == path);
        let ran = run.contains(path);
        assert!(
            ran || named,
            "`rfx {path}` is not run by tests/stable_output.rs: add a case to CASES, or \
             name it in NOT_RUN with the reason"
        );
        assert!(
            !(ran && named),
            "`rfx {path}` is in CASES and in NOT_RUN: remove it from NOT_RUN"
        );
    }
    for (path, _) in NOT_RUN {
        assert!(
            all.iter().any(|p| p == path),
            "NOT_RUN names `rfx {path}`, which is no command"
        );
    }

    // Every listed MCP tool, and every tool a config can list.
    let temp = TempDir::new().unwrap();
    std::fs::create_dir_all(temp.path().join(".git")).unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_rfx"))
        .current_dir(temp.path())
        .args(["mcp", "--no-update"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    writeln!(
        child.stdin.take().unwrap(),
        r#"{{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{{}}}}"#
    )
    .unwrap();
    let out = child.wait_with_output().unwrap();
    let list: serde_json::Value =
        serde_json::from_str(String::from_utf8_lossy(&out.stdout).lines().next().unwrap()).unwrap();
    let mut tools: Vec<String> = list["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap().to_string())
        .collect();
    tools.extend(["search_ast", "gather_context"].map(String::from));
    for tool in &tools {
        let ran = MCP_CASES.iter().any(|(t, _)| t == tool);
        let named = MCP_NOT_RUN.iter().any(|(t, _)| t == tool);
        assert!(
            ran || named,
            "MCP tool `{tool}` is not run by tests/stable_output.rs: add a case to \
             MCP_CASES, or name it in MCP_NOT_RUN with the reason"
        );
    }
}

fn git(root: &Path, args: &[&str]) {
    let out = Command::new("git")
        .arg("-C")
        .arg(root)
        .args(["-c", "user.name=t", "-c", "user.email=t@example.com"])
        .args(["-c", "commit.gpgsign=false", "-c", "core.autocrlf=false"])
        .args(args)
        .output()
        .expect("git runs");
    assert!(
        out.status.success(),
        "git {args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn commit_all(root: &Path) {
    git(root, &["init", "-q"]);
    git(root, &["add", "-A"]);
    git(root, &["commit", "-qm", "first"]);
}

/// What git says about a tree that holds the fixture: (name, before the index is
/// built, after it).
type State = (&'static str, fn(&Path), fn(&Path));

const STATES: &[State] = &[
    ("no commit", |r| git(r, &["init", "-q"]), |_| {}),
    ("first commit", |r| git(r, &["init", "-q"]), commit_all),
    ("committed", commit_all, |_| {}),
    ("new branch", commit_all, |r| {
        git(r, &["checkout", "-qb", "other"])
    }),
    ("renamed branch", commit_all, |r| {
        git(r, &["branch", "-m", "trunk"])
    }),
    ("moved HEAD", commit_all, |r| {
        git(r, &["commit", "-q", "--allow-empty", "-m", "second"])
    }),
    ("detached HEAD", commit_all, |r| {
        git(r, &["checkout", "-q", "--detach"])
    }),
    ("subdirectory", |r| commit_all(r.parent().unwrap()), |_| {}),
    (
        "worktree",
        |r| {
            let main = r.with_file_name("main");
            std::fs::rename(r, &main).unwrap();
            commit_all(&main);
            git(&main, &["worktree", "add", "-q", "-b", "wt", "../repo"]);
        },
        |_| {},
    ),
];

/// The line of `rfx stats` that names git's branch and commit.
static BRANCH: LazyLock<regex::Regex> =
    LazyLock::new(|| regex::Regex::new(r"Branch:  .*").unwrap());

/// Every case's answer over the fixture in one state: over the fresh index as it is
/// (`--no-update`), then with the update after an edit, an add and a delete. Without
/// `pulse model`, which prints the last commit's date.
fn answers_in(before: fn(&Path), after: fn(&Path)) -> Vec<(String, String)> {
    let temp = TempDir::new().unwrap();
    let root = &temp.path().join("repo");
    write_fixture(root, false);
    before(root);
    build(root);
    after(root);

    let mut answers = Vec::new();
    let mut run = |when: &str, flags: &[&str]| {
        for case in CASES.iter().filter(|c| !c.starts_with(&["pulse", "model"])) {
            let text = run_case(root, &[*case, flags].concat());
            answers.push((format!("{when}: rfx {case:?}"), text));
        }
        for (case, text) in MCP_CASES.iter().zip(run_mcp(root, flags)) {
            answers.push((format!("{when}: MCP {case:?}"), text));
        }
    };
    run("fresh, --no-update", &["--no-update"]);
    std::fs::write(root.join("src/a.rs"), "pub fn helper() {} // alpha\n").unwrap();
    std::fs::write(root.join("src/new.rs"), "pub fn alpha() {}\n").unwrap();
    std::fs::remove_file(root.join("src/c.rs")).unwrap();
    run("after an edit", &[]);
    for (_, text) in &mut answers {
        let masked = TIME.replace_all(text, "<time>");
        let masked = BRANCH.replace(&masked, "Branch: <branch>");
        *text = SIZE.replace_all(&masked, "${1}<size>").into_owned();
    }
    answers
}

/// Each command and MCP call answers from the files: what git says about the same tree
/// changes no byte of an answer, and prints no warning.
#[test]
fn each_repository_state_gives_the_same_answers() {
    let plain = answers_in(|_| {}, |_| {});
    std::thread::scope(|scope| {
        let runs: Vec<_> = STATES
            .iter()
            .map(|(name, before, after)| (name, scope.spawn(|| answers_in(*before, *after))))
            .collect();
        let mut wrong = Vec::new();
        for (name, run) in runs {
            for ((what, want), (_, got)) in plain.iter().zip(&run.join().unwrap()) {
                if want != got {
                    wrong.push(format!("{name}, {what}; {}", first_difference(want, got)));
                }
            }
        }
        assert!(
            wrong.is_empty(),
            "{} differ:\n{}",
            wrong.len(),
            wrong.join("\n")
        );
    });
}
