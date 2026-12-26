//! Every input a read command accepts changes its answer, is refused, or has a reason
//! here why it does neither (class K of `.context/ORGANIC_ARCHITECTURE_RESEARCH.md`).
//!
//! An input that a mode drops without a word gives a wrong answer that looks right:
//! `search_ast` with `file` answered from every file, and a symbol search with
//! `ignore_case` said "0, trusted" for a name that differs in case only (2026-12-23).
//!
//! The inputs are read from the tool schemas, from clap and from the parameters of
//! `GET /query`, so a new one, or a new
//! mode, fails here until it changes the answer or has a row in [`NO_EFFECT`]. A row
//! whose input does change the answer fails too. The test asks *whether* the answer
//! changes; that it is the right one is the job of the test of that input.

use clap::CommandFactory;
use reflex::cache::CacheManager;
use reflex::indexer::Indexer;
use reflex::models::IndexConfig;
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};
use test_helpers::serve::Server;

mod test_helpers;

/// `(path, text)`: small, and every input has something to change.
const FILES: &[(&str, &str)] = &[
    (
        "src/a.rs",
        "//! alpha in a doc\nuse crate::util::helper;\n\n/// Doubles.\npub fn alpha(n: u32) -> u32 {\n    \
         let s = \"alpha text\";\n    helper(n) + s.len() as u32\n}\n\npub fn beta() -> u32 {\n    \
         alpha(1) + alpha(2) + 1000000 + 2000000 + 3000000 + 4000000 + 5000000 + 6000000 + 7000000 + 8000000\n}\n\n\
         pub fn alphabet() {}\n#[cfg(test)]\nmod tests {\n    use super::*;\n    #[test]\n    fn t_one() {\n        \
         assert_eq!(alpha(1), 1);\n    }\n    #[test]\n    fn t_two() {\n        beta();\n        alpha(2);\n    }\n    \
         #[test]\n    fn t_text() {\n        println!(\"alpha\");\n    }\n}\n",
    ),
    (
        "src/up.rs",
        "pub fn ALPHA() {}\npub fn call() {\n    ALPHA();\n}\n",
    ),
    (
        "src/util.rs",
        "pub fn helper(n: u32) -> u32 {\n    n\n}\npub fn gamma() {\n    crate::a::alpha(9);\n}\n",
    ),
    (
        "src/lib.rs",
        "pub mod a;\npub mod up;\npub mod util;\npub fn other() {\n    a::alpha(3);\n}\n",
    ),
    ("src/bet.rs", "pub fn alphabets() {}\n"),
    ("src/shape.rs", "pub struct alpha;\n"),
    (
        "Cargo.toml",
        "[package]\nname = \"fx\"\nversion = \"0.1.0\"\n",
    ),
    ("README.md", "alpha is here\nalphabet\n"),
    (
        "z_generated.rs",
        "pub fn alpha() {}\npub fn zebra() { alpha(); }\n",
    ),
    ("Cargo.lock", "name = \"alpha\"\n"),
    (
        "lib/m.py",
        "import os\n\n\ndef alpha():\n    return 1\n\n\ndef use():\n    return alpha()\n",
    ),
    ("lib/n.py", "from lib.m import alpha\n\nx = alpha()\n"),
    (
        "web/a.ts",
        "import { b } from './b';\nexport const a = b;\n",
    ),
    (
        "web/b.ts",
        "import { a } from './a';\nexport const b = a;\n",
    ),
    (
        "web/c.ts",
        "import { d } from './d';\nimport { e } from './e';\nexport const c = d + e;\n",
    ),
    (
        "web/d.ts",
        "import { e } from './e';\nimport { c } from './c';\nexport const d = e + c;\n",
    ),
    (
        "web/e.ts",
        "import { c } from './c';\nexport const e = c;\n",
    ),
    ("web/in/ner/er.txt", "deep\n"),
    ("web/lost.ts", "export const lost = () => 1;\n"),
];

/// Where `alpha` is defined.
const AT: &str = "src/a.rs:5";

#[derive(Clone, Copy)]
enum Front {
    /// The tool and its arguments.
    Mcp(&'static str),
    /// `rfx` and its words; the inputs are the flags of the first word's command.
    Cli,
    /// `GET /query` of `rfx serve`; the inputs are its parameters.
    Serve,
}

struct Mode {
    name: &'static str,
    front: Front,
    /// MCP: a JSON object. CLI: the words, split at spaces (`~` is a space in one).
    /// Serve: a query string.
    base: &'static str,
}

const fn mcp(name: &'static str, tool: &'static str, base: &'static str) -> Mode {
    Mode {
        name,
        front: Front::Mcp(tool),
        base,
    }
}
const fn cli(name: &'static str, base: &'static str) -> Mode {
    Mode {
        name,
        front: Front::Cli,
        base,
    }
}

const fn serve(name: &'static str, base: &'static str) -> Mode {
    Mode {
        name,
        front: Front::Serve,
        base,
    }
}

/// `rfx refs`, `locations` and `deps` print the MCP tool's answer: no mode of their own.
const MODES: &[Mode] = &[
    mcp("search", "search_code", r#"{"pattern":"alpha"}"#),
    mcp(
        "search regex",
        "search_code",
        r#"{"pattern":"alph[a-z]+","regex":true}"#,
    ),
    mcp(
        "search symbols",
        "search_code",
        r#"{"pattern":"alpha","symbols":true}"#,
    ),
    mcp(
        "search count",
        "search_code",
        r#"{"pattern":"alpha","mode":"count"}"#,
    ),
    mcp(
        "search paths",
        "search_code",
        r#"{"pattern":"alpha","paths":true}"#,
    ),
    mcp("locations", "list_locations", r#"{"pattern":"alpha"}"#),
    mcp("refs", "find_references", r#"{"pattern":"alpha"}"#),
    mcp(
        "refs count",
        "find_references",
        r#"{"pattern":"alpha","mode":"count"}"#,
    ),
    mcp(
        "refs tests",
        "find_references",
        r#"{"pattern":"alpha","tests":true}"#,
    ),
    mcp(
        "refs at",
        "find_references",
        r#"{"pattern":"alpha","at":"src/a.rs:5"}"#,
    ),
    mcp(
        "refs walk",
        "find_references",
        r#"{"pattern":"alpha","at":"src/a.rs:5","tests":true}"#,
    ),
    mcp(
        "ast",
        "search_ast",
        r#"{"pattern":"(function_item) @fn","lang":"rust"}"#,
    ),
    mcp("deps", "get_dependencies", r#"{"path":"src/a.rs"}"#),
    mcp(
        "deps reverse",
        "get_dependencies",
        r#"{"path":"src/util.rs","reverse":true}"#,
    ),
    mcp(
        "deps depth",
        "get_dependencies",
        r#"{"path":"web/c.ts","depth":2}"#,
    ),
    mcp("summary", "analyze", r#"{"kind":"summary"}"#),
    mcp(
        "hotspots",
        "analyze",
        r#"{"kind":"hotspots","min_dependents":1}"#,
    ),
    mcp("circular", "analyze", r#"{"kind":"circular"}"#),
    mcp("unused", "analyze", r#"{"kind":"unused"}"#),
    mcp("islands", "analyze", r#"{"kind":"islands"}"#),
    mcp("context", "gather_context", "{}"),
    mcp("context tree", "gather_context", r#"{"structure":true}"#),
    cli("cli search", "query alpha --json"),
    cli("cli regex", "query alph[a-z]+ --regex --json"),
    cli("cli symbols", "query alpha --symbols --json"),
    cli("cli count", "query alpha --count --json"),
    cli("cli paths", "query alpha --paths --json"),
    cli(
        "cli ast",
        "query (function_item)~@fn --ast --lang rust --json",
    ),
    cli("cli summary", "analyze --json"),
    cli(
        "cli hotspots",
        "analyze --hotspots --min-dependents 1 --json",
    ),
    cli("cli circular", "analyze --circular --json"),
    cli("cli unused", "analyze --unused --json"),
    cli("cli islands", "analyze --islands --json"),
    serve("serve search", "q=alpha"),
    serve("serve regex", "q=alph%5Ba-z%5D%2B&regex=true"),
    serve("serve symbols", "q=alpha&symbols=true"),
    serve("serve paths", "q=alpha&paths=true"),
];

/// The lists of the import graph: `web/` holds the cycles.
const GRAPH: &[&str] = &["hotspots", "circular", "unused", "islands"];

/// Rows of [`NO_EFFECT`]: `(modes, inputs, why)`. The input is accepted there and leaves
/// the answer as it is. A mode that ends in `*` is every mode that starts so.
type Why = (
    &'static [&'static str],
    &'static [&'static str],
    &'static str,
);

const NO_EFFECT: &[Why] = &[
    // Matching
    (
        &[
            "search",
            "search count",
            "search paths",
            "cli search",
            "cli count",
            "cli paths",
            "serve search",
            "serve paths",
        ],
        &["exact", "expand"],
        "for a symbol search: a line search matches whole names, and its spans are one line",
    ),
    (
        &["search regex", "cli regex", "serve regex"],
        &["exact", "expand"],
        "for a symbol search",
    ),
    (
        &["search symbols", "cli symbols", "serve symbols"],
        &["exact"],
        "a symbol search is exact without contains",
    ),
    (
        &["search regex", "cli regex", "serve regex"],
        &["contains"],
        "a regex finds substrings already",
    ),
    (
        &["refs count", "refs at", "refs walk"],
        &["kind"],
        "narrows `definition`: not in a count, given by at",
    ),
    (
        &["refs walk"],
        &[
            "contains",
            "ignore_case",
            "lang",
            "include_locks",
            "include_generated",
        ],
        "a walk follows the function defined at `at`, by its exact name, in files of its language",
    ),
    (
        &["refs walk"],
        &["include_strings"],
        "a string calls nothing",
    ),
    (
        &["cli ast"],
        &["include_locks", "include_generated"],
        "--ast needs --lang, and a language leaves the tiers out",
    ),
    (
        &["serve symbols"],
        &["exclude_text"],
        "a text file has no symbols",
    ),
    // Guards: the fixture is small and fast
    (
        &[
            "search*",
            "locations",
            "refs*",
            "ast",
            "cli search",
            "cli regex",
            "cli symbols",
            "cli count",
            "cli paths",
            "cli ast",
            "serve*",
        ],
        &["force"],
        "runs a query too broad for a large index",
    ),
    (
        &[
            "cli search",
            "cli regex",
            "cli symbols",
            "cli count",
            "cli paths",
            "cli ast",
            "serve*",
        ],
        &["timeout"],
        "the search stops (`an_ast_search_…`, `a_symbol_search_stops_at_its_time_limit`)",
    ),
    // Counts and paths have no rows
    (
        &["search count", "refs count", "cli count"],
        &[
            "limit",
            "offset",
            "dependencies",
            "preview_length",
            "no_truncate",
            "context",
            "all",
        ],
        "a count covers every match and has no rows",
    ),
    (
        &["search paths", "cli paths", "serve paths"],
        &["dependencies", "preview_length", "no_truncate", "context"],
        "a path list has no rows",
    ),
    (
        &["cli paths", "cli ast"],
        &["all"],
        "the fixture fits in one page",
    ),
    (
        &["search count"],
        &["paths"],
        "a count holds the number of files already",
    ),
    // The import graph
    (
        &["summary", "cli summary"],
        &["limit", "offset", "all", "sort", "count"],
        "a summary is five counts: no list to cut or sort",
    ),
    (
        &["unused", "cli unused"],
        &["sort"],
        "a list of paths has no number to sort by",
    ),
    (
        &["summary", "hotspots", "circular", "unused"],
        &["min_island_size", "max_island_size"],
        "for islands",
    ),
    (
        &["circular", "unused", "islands"],
        &["min_dependents"],
        "for hotspots and summary",
    ),
    (
        &["context"],
        &["depth"],
        "the depth of the tree that `structure` adds",
    ),
    // Output
    (&["cli*"], &["plain", "format"], "--json decides the form"),
    (&["cli paths", "cli ast"], &["timing"], "printed on stderr"),
    (
        &["cli search", "cli regex", "cli count"],
        &["ai"],
        "adds advice only to an answer that calls for some",
    ),
];

/// `(modes, inputs)`: refused there, with an error that says why.
const REFUSED: &[(&[&str], &[&str])] = &[
    (
        &["cli ast"],
        &["symbols", "regex", "contains", "ignore_case", "exact"],
    ),
    // `--ast` needs `--lang`
    (
        &[
            "cli search",
            "cli regex",
            "cli symbols",
            "cli count",
            "cli paths",
        ],
        &["ast"],
    ),
    (
        &["cli summary", "cli circular", "cli unused", "cli islands"],
        &["min_dependents"],
    ),
    (
        &["cli summary", "cli hotspots", "cli circular", "cli unused"],
        &["min_island_size", "max_island_size"],
    ),
    (&["cli summary"], &["glob", "exclude"]),
    (&["deps depth"], &["reverse"]),
    (&["deps reverse"], &["depth"]),
];

/// The value each input is tried with; a flag needs none.
fn value(input: &str, mode: &str) -> Value {
    match input {
        "lang" => json!("python"),
        "kind" => json!("struct"),
        "limit" | "offset" | "context" => json!(1),
        "glob" => json!(["lib/**"]),
        "exclude" if GRAPH.iter().any(|g| mode.ends_with(g)) => json!(["web/**"]),
        "exclude" => json!(["src/**"]),
        "file" => json!("util"),
        "at" => json!(AT),
        "depth" => json!(3),
        "sort" => json!("asc"),
        "min_dependents" | "min_island_size" => json!(3),
        "max_island_size" => json!(2),
        "mode" => json!("count"),
        "path" => json!("lib"),
        "preview_length" => json!(20),
        "timeout" => json!(1),
        "format" => json!("table"),
        _ => json!(true),
    }
}

fn index(root: &Path) {
    for (path, text) in FILES {
        let path = root.join(path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }
    Indexer::new(CacheManager::new(root), IndexConfig::default())
        .index(root, false)
        .unwrap();
}

/// The inputs of a mode that its base does not hold already.
fn inputs(mode: &Mode) -> Vec<String> {
    match mode.front {
        Front::Mcp(tool) => {
            let base: Value = serde_json::from_str(mode.base).unwrap();
            let all = reflex::mcp::tool_arguments(tool);
            assert!(!all.is_empty(), "{tool} is no tool");
            all.into_iter().filter(|k| base.get(k).is_none()).collect()
        }
        Front::Cli => {
            let words: Vec<&str> = mode.base.split(' ').collect();
            let root = reflex::cli::Cli::command();
            let command = root.find_subcommand(words[0]).expect("a command");
            command
                .get_arguments()
                .filter(|a| !a.is_positional())
                .filter_map(|a| a.get_long())
                .filter(|l| !["help", "pattern"].contains(l))
                .filter(|l| !words.contains(&format!("--{l}").as_str()))
                .map(|l| l.replace('-', "_"))
                .collect()
        }
        Front::Serve => {
            let held = |k: &str| {
                let mut pairs = mode.base.split('&').filter_map(|p| p.split_once('='));
                pairs.any(|(key, _)| key == k)
            };
            let all = reflex::cli::SERVE_QUERY_PARAMS.iter();
            all.filter(|k| !held(k)).map(|k| k.to_string()).collect()
        }
    }
}

/// The answer of `mode`, with one input more: `Err` when it is refused.
fn answer(
    root: &Path,
    server: &Server,
    mode: &Mode,
    input: Option<&str>,
) -> Result<String, String> {
    let extra = input.map(|i| (i, value(i, mode.name)));
    match mode.front {
        Front::Mcp(tool) => {
            let mut args: Value = serde_json::from_str(mode.base).unwrap();
            if let Some((key, v)) = extra {
                args[key] = v;
            }
            reflex::mcp::call_tool_data(tool, args, root, None)
                .map(|v| v.to_string())
                .map_err(|e| e.to_string())
        }
        Front::Cli => {
            let mut cmd = Command::new(env!("CARGO_BIN_EXE_rfx"));
            cmd.current_dir(root).arg("--no-update");
            cmd.args(mode.base.split(' ').map(|w| w.replace('~', " ")));
            if let Some((key, v)) = extra {
                cmd.arg(format!("--{}", key.replace('_', "-")));
                match v {
                    Value::Bool(_) => {}
                    Value::Array(a) => drop(cmd.arg(a[0].as_str().unwrap())),
                    Value::String(s) => drop(cmd.arg(s)),
                    n => drop(cmd.arg(n.to_string())),
                }
            }
            let out = cmd.output().unwrap();
            let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
            if out.status.success() {
                Ok(text(&out.stdout))
            } else {
                Err(text(&out.stdout) + &text(&out.stderr))
            }
        }
        Front::Serve => {
            let mut path = format!("/query?{}", mode.base);
            if let Some((key, v)) = extra {
                let v = v.get(0).unwrap_or(&v).clone();
                let v = v.as_str().map_or(v.to_string(), str::to_string);
                path += &format!("&{key}={v}");
            }
            match server.try_send("GET", &path, "").expect("an answer") {
                (200, body) => Ok(body),
                (_, body) => Err(body),
            }
        }
    }
}

#[test]
fn every_input_changes_the_answer_is_refused_or_says_why_not() {
    let tmp = tempfile::TempDir::new().unwrap();
    let root = tmp.path();
    index(root);

    let listed = |modes: &[&str], inputs: &[&str], mode: &str, input: &str| {
        inputs.contains(&input)
            && modes.iter().any(|m| match m.strip_suffix('*') {
                Some(start) => mode.starts_with(start),
                None => *m == mode,
            })
    };
    let server = Server::start(root, &["--no-update"]);
    let judge = |mode: &Mode| -> Vec<String> {
        let base =
            answer(root, &server, mode, None).unwrap_or_else(|e| panic!("{}: {e}", mode.name));
        let mut wrong = Vec::new();
        for input in inputs(mode) {
            let row = NO_EFFECT
                .iter()
                .any(|(m, i, _)| listed(m, i, mode.name, &input));
            let refused = REFUSED.iter().any(|(m, i)| listed(m, i, mode.name, &input));
            let says = match (answer(root, &server, mode, Some(&input)), row, refused) {
                (Err(_), false, true) => continue,
                (Err(e), ..) => format!("is refused: {}", e.lines().next().unwrap_or("")),
                (Ok(a), row, false) if (a == base) == row => continue,
                (Ok(a), false, false) if a == base => "is accepted and changes nothing".into(),
                (Ok(_), ..) => "does not do what its row says".to_string(),
            };
            wrong.push(format!("{}: {input} {says}", mode.name));
        }
        wrong
    };
    // Threads with their own stack: a debug build's tool call and clap's command tree are
    // too deep for rayon's 2 MiB, and the tools run on rayon's pool themselves.
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut wrong: Vec<String> = std::thread::scope(|s| {
        let work = || {
            let mut wrong = Vec::new();
            while let Some(mode) =
                MODES.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
            {
                wrong.extend(judge(mode));
            }
            wrong
        };
        let threads: Vec<_> = (0..4)
            .map(|_| {
                std::thread::Builder::new()
                    .stack_size(16 << 20)
                    .spawn_scoped(s, work)
                    .unwrap()
            })
            .collect();
        threads
            .into_iter()
            .flat_map(|t| t.join().unwrap())
            .collect()
    });
    wrong.sort();
    assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));

    // A row that names no mode or input is a typo, or outlived what it was about.
    let modes: BTreeSet<&str> = MODES.iter().map(|m| m.name).collect();
    let known: BTreeSet<String> = MODES.iter().flat_map(inputs).collect();
    let rows = NO_EFFECT.iter().map(|(m, i, _)| (m, i));
    for (m, i) in rows.chain(REFUSED.iter().map(|(m, i)| (m, i))) {
        for mode in *m {
            let start = mode.trim_end_matches('*');
            assert!(modes.iter().any(|k| k.starts_with(start)), "no mode {mode}");
        }
        for input in *i {
            assert!(known.contains(*input), "no input {input}");
        }
    }
}

/// The `[path, line]` of each row of a columnar `search_code` answer.
fn rows(v: &Value) -> Vec<String> {
    let mut rows: Vec<String> = v["rows"]
        .as_array()
        .unwrap_or_else(|| panic!("{v}"))
        .iter()
        .map(|r| format!("{}:{}", r[0].as_str().unwrap(), r[2]))
        .collect();
    rows.sort();
    rows
}

/// The inputs that were dropped until 2026-12-23 give the right answer, not only
/// another one.
#[test]
fn the_dropped_inputs_give_the_right_answer() {
    let tmp = tempfile::TempDir::new().unwrap();
    let root = tmp.path();
    index(root);
    let call = |tool: &str, args: Value| {
        reflex::mcp::call_tool_data(tool, args.clone(), root, None)
            .unwrap_or_else(|e| panic!("{args}: {e}"))
    };
    let search = |args: Value| call("search_code", args);

    // A symbol search in any case: whole names, unless `contains`.
    let any_case = ["lib/m.py:4", "src/a.rs:5", "src/shape.rs:1", "src/up.rs:1"];
    for pattern in ["alpha", "Alpha"] {
        let v = search(json!({"pattern": pattern, "symbols": true, "ignore_case": true}));
        assert_eq!(rows(&v), any_case, "{v}");
    }
    let v = search(
        json!({"pattern": "ALPHAB", "symbols": true, "ignore_case": true, "contains": true}),
    );
    assert_eq!(rows(&v), ["src/a.rs:14", "src/bet.rs:1"], "{v}");
    let v = search(json!({"pattern": "ALPHAB", "symbols": true, "ignore_case": true}));
    assert_eq!(v["total_count"], 0, "{v}");
    // A keyword still lists its kind, also in a file without the word (an arrow function).
    for (word, found) in [("struct", "src/shape.rs:1"), ("function", "web/lost.ts:1")] {
        let list = |i: bool| {
            rows(&search(
                json!({"pattern": word, "symbols": true, "ignore_case": i}),
            ))
        };
        assert!(list(true).iter().any(|r| r == found), "{:?}", list(true));
        assert_eq!(list(true), list(false));
    }

    // Files that have no symbols: the zero says so, and does not name a way that fails.
    for args in [
        json!({"pattern": "zebra", "symbols": true, "include_generated": true}),
        json!({"pattern": "alpha", "symbols": true, "lang": "generated"}),
    ] {
        let v = search(args);
        assert!(v["warnings"].to_string().contains("symbols"), "{v}");
    }
    let v = search(json!({"pattern": "zebra", "symbols": true}));
    let hint = v["hint"].as_str().unwrap_or_default();
    assert!(hint.contains("Search without symbols"), "{v}");

    // An AST search reads only the files that `file` names.
    let v = call(
        "search_ast",
        json!({"pattern": "(function_item) @fn", "lang": "rust", "file": "up.rs"}),
    );
    let found = v["results"].to_string();
    assert!(
        found.contains("src/up.rs") && !found.contains("src/a.rs"),
        "{v}"
    );

    // `tests` and `at` with a count, and in pages.
    let refs = |mut args: Value| {
        args["pattern"] = json!("alpha");
        call("find_references", args)
    };
    let in_tests = refs(json!({"tests": true}));
    let n = in_tests["references"].as_array().unwrap().len();
    assert_eq!(n, 2, "{in_tests}");
    let v = refs(json!({"tests": true, "mode": "count"}));
    assert_eq!(v["count"], n, "{v}");
    let v = refs(json!({"at": AT, "tests": true, "mode": "count"}));
    assert_eq!(
        v["count"],
        refs(json!({"at": AT, "tests": true}))["test_count"],
        "{v}"
    );
    assert_eq!(v["count"], 2, "{v}");
    for base in [json!({"tests": true}), json!({"at": AT})] {
        let all = refs(base.clone())["references"].as_array().unwrap().clone();
        assert!(all.len() > 1);
        let mut paged = Vec::new();
        for offset in 0..all.len() {
            let mut args = base.clone();
            args["limit"] = json!(1);
            args["offset"] = json!(offset);
            let page = refs(args);
            assert_eq!(page["has_more"], offset + 1 < all.len(), "{page}");
            assert_eq!(page["pagination"]["total"], all.len(), "{page}");
            paged.extend(page["references"].as_array().unwrap().clone());
        }
        assert_eq!(paged, all);
    }
    let v = refs(json!({"at": AT, "tests": true, "limit": 1}));
    assert!(
        v["warnings"].to_string().contains("do not apply to a walk"),
        "{v}"
    );
}

/// The paths and the count of a search are those of its rows. A symbol search with
/// `paths` left out each file that names the symbol in a comment first.
#[test]
fn paths_and_counts_are_those_of_the_rows() {
    let tmp = tempfile::TempDir::new().unwrap();
    let root = tmp.path();
    index(root);
    for extra in [
        json!({}),
        json!({"contains": true}),
        json!({"ignore_case": true}),
        json!({"regex": true}),
        json!({"file": "src"}),
        json!({"symbols": true}),
        json!({"symbols": true, "contains": true}),
        json!({"symbols": true, "ignore_case": true}),
        json!({"symbols": true, "regex": true}),
        json!({"symbols": true, "regex": true, "exact": true}),
        json!({"kind": "function"}),
        json!({"kind": "struct"}),
        json!({"lang": "rust"}),
        json!({"include_generated": true, "include_locks": true}),
    ] {
        let search = |key: &str, v: Value| {
            let mut args = extra.clone();
            args["pattern"] = json!("alpha");
            args[key] = v;
            reflex::mcp::call_tool_data("search_code", args, root, None).unwrap()
        };
        let list = search("limit", json!(500));
        let rows = rows(&list);
        let files: BTreeSet<&str> = rows.iter().map(|r| r.rsplit_once(':').unwrap().0).collect();
        assert!(!rows.is_empty(), "{extra}");
        assert_eq!(
            search("paths", json!(true))["paths"],
            json!(files),
            "{extra}"
        );
        let count = search("mode", json!("count"));
        assert_eq!(
            (&count["count"], &count["files"]),
            (&json!(rows.len()), &json!(files.len())),
            "{extra}"
        );
    }
}

/// `--timeout` did nothing in an AST search until 2026-12-25. Each pattern runs for
/// minutes over this small file: the first gives a match at each step, the second none
/// at all (the cursor itself must stop).
#[test]
fn an_ast_search_stops_at_its_time_limit() {
    let tmp = tempfile::TempDir::new().unwrap();
    let root = tmp.path();
    let text: String = (0..1500).map(|i| format!("fn f{i}() {{}}\n")).collect();
    std::fs::write(root.join("a.rs"), text).unwrap();
    Indexer::new(CacheManager::new(root), IndexConfig::default())
        .index(root, false)
        .unwrap();
    for end in ["", " (struct_item) @c"] {
        let pattern = format!("(source_file (function_item) @a (function_item) @b{end})");
        let mut child = Command::new(env!("CARGO_BIN_EXE_rfx"))
            .current_dir(root)
            .args(["--no-update", "query", &pattern, "--ast", "--lang", "rust"])
            .args(["--timeout", "1", "--json"])
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(20);
        while child.try_wait().unwrap().is_none() {
            if Instant::now() > deadline {
                child.kill().unwrap();
                child.wait().unwrap();
                panic!("still running after 20 s: {pattern}");
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        let out = child.wait_with_output().unwrap();
        let text = String::from_utf8_lossy(&out.stdout);
        assert!(!out.status.success(), "{text}");
        assert!(text.contains("timeout exceeded (1 seconds)"), "{text}");
    }
}

/// Words of a shell command; `None` when a quote is left open.
fn words(command: &str) -> Option<Vec<String>> {
    let (mut words, mut word, mut quote) = (Vec::new(), None::<String>, None);
    for c in command.chars() {
        match (c, quote) {
            (c, Some(q)) if c == q => quote = None,
            ('"' | '\'', None) => {
                quote = Some(c);
                word.get_or_insert_default();
            }
            (' ', None) => words.extend(word.take()),
            // A comment, a pipe, the next command, a redirect
            ('#' | '|' | '&' | ';' | '>', None) if word.is_none() => break,
            _ => word.get_or_insert_default().push(c),
        }
    }
    words.extend(word);
    quote.is_none().then_some(words)
}

/// Commands that a page names because they are gone.
const REMOVED: &[&str] = &["rfx pulse wiki", "rfx pulse onboard", "rfx pulse timeline"];

/// Every `rfx …` line and `` `rfx …` `` of the docs is a command that `rfx` accepts.
/// `rfx deps X --reverse --limit 5` stood in `docs/DEPENDENCIES.md`; `rfx deps` has no
/// `--limit`.
#[test]
fn every_documented_command_parses() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let out = Command::new("git")
        .current_dir(root)
        .args([
            "ls-files",
            "*.md",
            ":!CHANGELOG.md",
            ":!.context",
            ":!benches",
            ":!tests",
        ])
        .output()
        .unwrap();
    let (mut seen, mut wrong) = (0, Vec::new());
    for file in String::from_utf8(out.stdout).unwrap().lines() {
        let text = std::fs::read_to_string(root.join(file)).unwrap();
        for (i, line) in text.lines().enumerate() {
            let line = line.trim();
            let whole = line.strip_prefix("$ ").unwrap_or(line);
            let mut commands: Vec<&str> = line.split('`').skip(1).step_by(2).collect();
            let inline = !commands.is_empty();
            commands.push(whole);
            for command in commands.into_iter().filter(|c| c.starts_with("rfx ")) {
                let Some(argv) = words(command) else { continue };
                // A form, not a command: `rfx deps <file>`, `rfx query …`
                let form = |w: &String| w.starts_with(['<', '[', '…']) || w.ends_with("...");
                if argv.iter().any(form) || REMOVED.contains(&command) {
                    continue;
                }
                seen += 1;
                if let Err(e) = <reflex::cli::Cli as clap::Parser>::try_parse_from(&argv) {
                    use clap::error::ErrorKind::*;
                    let e_text = e.to_string();
                    // `rfx refs --at` or `rfx pulse` in a sentence names the flag, the group.
                    let named = inline
                        && (matches!(
                            e.kind(),
                            MissingRequiredArgument | DisplayHelpOnMissingArgumentOrSubcommand
                        ) || e_text.contains("a value is required"));
                    if !named && !matches!(e.kind(), DisplayHelp | DisplayVersion) {
                        let why = e_text.lines().next().unwrap_or_default().to_string();
                        wrong.push(format!("{file}:{}: {command}: {why}", i + 1));
                    }
                }
            }
        }
    }
    assert!(seen > 100, "{seen} commands found: the reader is broken");
    assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));
}
