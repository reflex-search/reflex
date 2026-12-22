//! The front-end table (`src/front_ends.rs`) held to the answers: each row's requests
//! go to the CLI (the `rfx` binary, `--json`), the MCP server (in-process `tools/call`)
//! and `rfx serve` (a real server on a free port), over one fixture. Each held cell
//! must meet its rule against the row's primary answer:
//!
//! - `Identical`: the same JSON value.
//! - `Core`: the same [`core`].
//! - `ShapeGap`: the same core, a different value. A fix fails here, so the cell
//!   becomes `Identical` and `GAPS` in `src/front_ends.rs` goes down.
//! - `CoreGap`: a different core.

use reflex::front_ends::{Cli, Mcp, Op, Reach, Row, Same, Serve, rows};
use reflex::mcp::run_mcp_server_io_in;
use serde_json::{Value, json};
use std::io::{Cursor, Read, Write};
use std::net::TcpStream;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};
use tempfile::TempDir;

/// `alpha`: a function, two calls, a comment, a string and the README. `many`: 250
/// lines of text (past the default page, `DEFAULT_PAGE`). TypeScript pairs `a1 → a2`, `b1 → b2`,
/// `c1 ⇄ c2` (a cycle) and `src/lib.rs → src/util.rs`: four islands.
fn fixture() -> TempDir {
    let temp = TempDir::new().unwrap();
    let root = temp.path();
    std::fs::create_dir_all(root.join("src")).unwrap();
    let files = [
        (
            "src/lib.rs",
            "pub mod util;\nuse crate::util::name;\n\npub fn alpha() -> u32 {\n    1\n}\n\n\
             pub fn beta() -> u32 {\n    // alpha is the base case\n    alpha() + alpha()\n}\n",
        ),
        (
            "src/util.rs",
            "pub fn name() -> &'static str {\n    \"alpha\"\n}\n\npub fn gamma() -> u32 {\n    \
             crate::alpha()\n}\n",
        ),
        ("README.md", "Call alpha first.\n"),
        (
            "a1.ts",
            "import { two } from './a2';\nexport const one = two;\n",
        ),
        ("a2.ts", "export const two = 2;\n"),
        ("b1.ts", "import { b } from './b2';\nexport const a = b;\n"),
        ("b2.ts", "export const b = 1;\n"),
        ("c1.ts", "import { d } from './c2';\nexport const c = 1;\n"),
        ("c2.ts", "import { c } from './c1';\nexport const d = 1;\n"),
    ];
    for (path, text) in files {
        std::fs::write(root.join(path), text).unwrap();
    }
    std::fs::write(root.join("many.txt"), "many\n".repeat(250)).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_rfx"))
        .current_dir(root)
        .args(["index", "--quiet"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "rfx index failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    temp
}

fn run_cli(root: &Path, Cli(args): Cli) -> Value {
    let out = Command::new(env!("CARGO_BIN_EXE_rfx"))
        .current_dir(root)
        .args(args)
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "rfx {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_str(text.trim())
        .unwrap_or_else(|e| panic!("rfx {args:?} must print one JSON value: {e}\n{text}"))
}

/// The parsed `content[0].text` of a `tools/call`; a text answer as a JSON string.
fn run_mcp(root: &Path, m: Mcp) -> Value {
    let args: Value = serde_json::from_str(m.args).unwrap();
    let req = json!({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": { "name": m.tool, "arguments": args }
    });
    let mut out: Vec<u8> = Vec::new();
    run_mcp_server_io_in(
        root,
        Cursor::new(format!("{req}\n").into_bytes()),
        &mut out,
        false,
    )
    .expect("the server should not error");
    let line = String::from_utf8(out).unwrap();
    let v: Value = serde_json::from_str(line.lines().find(|l| !l.is_empty()).unwrap()).unwrap();
    assert!(
        v.get("error").is_none(),
        "{} errored: {}",
        m.tool,
        v["error"]
    );
    let text = v["result"]["content"][0]["text"].as_str().unwrap();
    serde_json::from_str(text).unwrap_or_else(|_| Value::String(text.to_string()))
}

/// `rfx serve` on a free port, stopped on drop.
struct Server {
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
    fn start(root: &Path) -> Server {
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let child = Command::new(env!("CARGO_BIN_EXE_rfx"))
            .current_dir(root)
            .args(["serve", "--port", &port.to_string()])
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
    fn try_send(&self, method: &str, path: &str, body: &str) -> Option<(u16, String)> {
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

    fn run(&self, s: Serve) -> Value {
        let (status, body) = self
            .try_send(s.method, s.path, s.body)
            .unwrap_or_else(|| panic!("no answer to {} {}", s.method, s.path));
        assert_eq!(status, 200, "{} {}: {body}", s.method, s.path);
        serde_json::from_str(&body).unwrap_or_else(|e| panic!("{}: not JSON ({e}): {body}", s.path))
    }
}

/// `(path, start line)` of each match: grouped results (`results[].matches[]`), flat
/// results (`results[]` with `span`) or MCP columns.
fn hits(v: &Value) -> Vec<(String, u64)> {
    if let Some(columns) = v["columns"].as_array() {
        let at = |name: &str| columns.iter().position(|c| c == name).unwrap();
        let (path, line) = (at("path"), at("start_line"));
        return v["rows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| {
                (
                    r[path].as_str().unwrap().to_string(),
                    r[line].as_u64().unwrap(),
                )
            })
            .collect();
    }
    let mut out = Vec::new();
    for item in v["results"].as_array().unwrap() {
        let path = item["path"].as_str().unwrap().to_string();
        match item["matches"].as_array() {
            Some(matches) => {
                for m in matches {
                    out.push((path.clone(), m["span"]["start_line"].as_u64().unwrap()));
                }
            }
            None => out.push((path, item["span"]["start_line"].as_u64().unwrap())),
        }
    }
    out
}

/// What "the same answer" keeps of `v` for `op`: the matches, the totals, the trust
/// verdict. A new operation does not compile until it has an arm.
fn core(op: Op, v: &Value) -> Value {
    let trust = &v["can_trust_results"];
    match op {
        Op::Search | Op::SearchDefaultPage | Op::Symbols => {
            json!({"hits": hits(v), "total": v["pagination"]["total"], "trust": trust})
        }
        Op::Ast => json!({"hits": hits(v), "trust": trust}),
        Op::Hotspots | Op::Circular | Op::Unused | Op::Islands => {
            json!({"results": v["results"], "total": v["pagination"]["total"], "trust": trust})
        }
        Op::Stats | Op::Index => json!({
            "total_files": v["total_files"],
            "files": v["files_by_language"],
            "lines": v["lines_by_language"],
        }),
        Op::Count
        | Op::Paths
        | Op::FindReferences
        | Op::ListLocations
        | Op::Dependencies
        | Op::Dependents
        | Op::TransitiveDependencies
        | Op::Freshness
        | Op::Health
        | Op::AnalyzeSummary
        | Op::Context
        | Op::ListFiles
        | Op::IndexCompact
        | Op::Ask
        | Op::SnapshotDiff
        | Op::SnapshotList
        | Op::SnapshotGc
        | Op::PulseChangelog
        | Op::PulseModel
        | Op::PulseGlossary => v.clone(),
    }
}

fn answer(root: &Path, server: &Server, row: &Row, front_end: &str) -> Value {
    match front_end {
        "cli" => run_cli(root, row.cli.request().unwrap()),
        "mcp" => run_mcp(root, row.mcp.request().unwrap()),
        "serve" => server.run(row.serve.request().unwrap()),
        _ => unreachable!(),
    }
}

fn primary(row: &Row) -> &'static str {
    match (row.cli, row.mcp, row.serve) {
        (Reach::Primary(_), _, _) => "cli",
        (_, Reach::Primary(_), _) => "mcp",
        _ => "serve",
    }
}

/// Every held cell meets its rule. All failures are reported at once.
#[test]
fn each_front_end_gives_the_primary_answer() {
    let temp = fixture();
    let root = temp.path();
    let server = Server::start(root);
    let mut failures = Vec::new();
    let mut checked = 0;
    for row in rows() {
        let held = row.held();
        if held.is_empty() {
            continue;
        }
        let base = primary(&row);
        let want = answer(root, &server, &row, base);
        for (front_end, same) in held {
            checked += 1;
            let got = answer(root, &server, &row, front_end);
            let (want_core, got_core) = (core(row.op, &want), core(row.op, &got));
            let why = match same {
                Same::Identical if got != want => Some("is not Identical"),
                Same::Core(_) | Same::ShapeGap(_) if got_core != want_core => {
                    Some("has a different core")
                }
                Same::ShapeGap(_) if got == want => {
                    Some("is Identical now: the gap is closed (say Identical, lower GAPS)")
                }
                Same::CoreGap(_) if got_core == want_core => {
                    Some("has the same core now: the gap is closed (lower GAPS)")
                }
                _ => None,
            };
            if let Some(why) = why {
                failures.push(format!(
                    "{:?} {front_end} vs {base} {why} ({same:?})\n  {base}: {want}\n  \
                     {front_end}: {got}",
                    row.op
                ));
            }
        }
    }
    assert!(checked >= 20, "only {checked} held cells were checked");
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}

/// With no section named, MCP gives the CLI's answer for 2 sections and a `hint` that
/// names the others.
#[test]
fn the_default_context_is_two_sections_and_a_hint() {
    let temp = fixture();
    let mut got = run_mcp(
        temp.path(),
        Mcp {
            tool: "gather_context",
            args: "{}",
        },
    );
    let hint = got.as_object_mut().unwrap().remove("hint").unwrap();
    assert!(hint.as_str().unwrap().contains("test_layout"), "{hint}");
    let want = run_cli(
        temp.path(),
        Cli(&["context", "--project-type", "--entry-points", "--json"]),
    );
    assert_eq!(got, want);
}

/// The table's analyze rows ask for a full page; an empty page takes other branches
/// (no result at all, an offset past the end, `limit` 0). The CLI answers each as MCP.
#[test]
fn an_empty_analyze_page_is_identical() {
    const PAGES: [(&[&str], &str); 8] = [
        (
            &["analyze", "--hotspots", "--offset", "9", "--json"],
            r#"{"kind":"hotspots","offset":9}"#,
        ),
        (
            &["analyze", "--circular", "--offset", "9", "--json"],
            r#"{"kind":"circular","offset":9}"#,
        ),
        (
            &["analyze", "--unused", "--offset", "9", "--json"],
            r#"{"kind":"unused","offset":9}"#,
        ),
        (
            &["analyze", "--islands", "--offset", "9", "--json"],
            r#"{"kind":"islands","offset":9}"#,
        ),
        (
            &["analyze", "--hotspots", "--limit", "0", "--json"],
            r#"{"kind":"hotspots","limit":0}"#,
        ),
        (
            &["analyze", "--circular", "--limit", "0", "--json"],
            r#"{"kind":"circular","limit":0}"#,
        ),
        (
            &["analyze", "--unused", "--limit", "0", "--json"],
            r#"{"kind":"unused","limit":0}"#,
        ),
        (
            &["analyze", "--islands", "--limit", "0", "--json"],
            r#"{"kind":"islands","limit":0}"#,
        ),
    ];
    let temp = fixture();
    let root = temp.path();
    let mut failures = Vec::new();
    for (args, mcp_args) in PAGES {
        let cli = run_cli(root, Cli(args));
        let mcp = run_mcp(
            root,
            Mcp {
                tool: "analyze",
                args: mcp_args,
            },
        );
        assert_eq!(
            cli["results"],
            json!([]),
            "rfx {args:?} must be an empty page: {cli}"
        );
        if cli != mcp {
            failures.push(format!("rfx {args:?}\n  cli: {cli}\n  mcp: {mcp}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}

/// The table's count and paths rows ask a fresh index for text that matches. A symbol
/// search, a zero with a known cause and a stale index take other branches: MCP left out
/// `files` for the first, the CLI `excluded_by_default` and `warning` for the others. A
/// count has no page, so `--offset` changes nothing.
#[test]
fn counts_and_paths_of_symbols_a_zero_and_a_stale_index_are_identical() {
    type Case = (&'static [&'static str], &'static str, &'static str);
    const SYMBOLS: Case = (
        &[
            "query",
            "alpha",
            "--symbols",
            "--count",
            "--offset",
            "1",
            "--json",
        ],
        r#"{"pattern":"alpha","symbols":true,"mode":"count"}"#,
        "files",
    );
    const ZERO: Case = (
        &["query", "pinned_word", "--count", "--json"],
        r#"{"pattern":"pinned_word","mode":"count"}"#,
        "excluded_by_default",
    );
    const STALE: Case = (
        &["query", "alpha", "--count", "--json", "--no-update"],
        r#"{"pattern":"alpha","mode":"count"}"#,
        "warning",
    );
    const PATHS_ZERO: Case = (
        &["query", "pinned_word", "--paths", "--json"],
        r#"{"pattern":"pinned_word","paths":true}"#,
        "excluded_by_default",
    );
    const PATHS_STALE: Case = (
        &["query", "alpha", "--paths", "--json", "--no-update"],
        r#"{"pattern":"alpha","paths":true}"#,
        "warning",
    );
    let check = |root: &Path, (args, mcp_args, field): Case| {
        let cli = run_cli(root, Cli(args));
        let mcp = run_mcp(
            root,
            Mcp {
                tool: "search_code",
                args: mcp_args,
            },
        );
        assert!(!cli[field].is_null(), "rfx {args:?}: no {field}: {cli}");
        assert_eq!(cli, mcp, "rfx {args:?} (left) vs MCP (right)");
    };
    let temp = fixture();
    let root = temp.path();
    std::fs::write(root.join("Cargo.lock"), "name = \"pinned_word\"\n").unwrap();
    // This command updates the index first; the in-process MCP server does not.
    let ast = run_cli(
        root,
        Cli(&[
            "query",
            "(function_item) @f",
            "--ast",
            "--lang",
            "rust",
            "--glob",
            "src/**/*.rs",
            "--count",
            "--json",
        ]),
    );
    assert_eq!(
        (&ast["count"], &ast["files"], &ast["pattern"]),
        (&json!(4), &json!(2), &json!("(function_item) @f")),
        "{ast}"
    );
    check(root, SYMBOLS);
    check(root, ZERO);
    check(root, PATHS_ZERO);

    // Its own workspace: this process remembers the first one's verdict for 1 s.
    let temp = fixture();
    std::fs::write(temp.path().join("new.md"), "new\n").unwrap();
    check(temp.path(), STALE);
    check(temp.path(), PATHS_STALE);
}
