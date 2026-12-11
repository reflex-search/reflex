//! Every matching mode against ripgrep, line by line.
//!
//! The docs promise each mode behaves like a ripgrep flag set:
//!
//! | mode                         | ripgrep        |
//! | ---                          | ---            |
//! | whole identifier (default)   | `rg -w -F`     |
//! | whole identifier, brackets   | `rg -F` (the pattern runs as an escaped substring) |
//! | `contains`                   | `rg -F`        |
//! | `regex`                      | `rg`           |
//! | any of these + `ignore_case` | the same + `-i` |
//!
//! A count can agree while the lines differ, so the test compares the set of
//! (path, line) pairs and prints both sides of a difference. The fixture holds the
//! cases that broke before: identifiers that extend a pattern (`realm_id_x`),
//! several matches on one line, the text tier (Markdown, an extensionless
//! `Makefile`), the Unicode folds of `k` (KELVIN SIGN) and `s` (LONG S), non-ASCII
//! identifiers, and files both tools skip (binary, hidden, `.ignore`d).
//!
//! One known difference is left out by design: a whole-identifier pattern whose
//! edge is not a word character (`blank?`). Reflex puts no boundary at that edge,
//! so Ruby's `blank? ` matches; `rg -w` asks for one on both sides.
//!
//! ripgrep must be on `PATH`. Without it the test is skipped, unless
//! `REFLEX_REQUIRE_RG=1` (CI sets it on Linux), which makes a missing `rg` a failure.

use reflex::mcp::run_mcp_server_io_in;
use reflex::models::IndexConfig;
use reflex::{CacheManager, Indexer};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::fs;
use std::io::Cursor;
use std::path::Path;
use std::process::Command;
use tempfile::TempDir;

type Lines = BTreeSet<(String, u64)>;

fn ripgrep_available() -> bool {
    let found = Command::new("rg")
        .arg("--version")
        .output()
        .is_ok_and(|out| out.status.success());
    if !found {
        #[expect(clippy::disallowed_methods, reason = "CI requires ripgrep")]
        let required = std::env::var("REFLEX_REQUIRE_RG").as_deref() == Ok("1");
        assert!(
            !required,
            "REFLEX_REQUIRE_RG=1 but ripgrep (rg) is not on PATH"
        );
        eprintln!("ripgrep not installed; skipping the parity test");
    }
    found
}

fn fixture() -> TempDir {
    let temp = TempDir::new().unwrap();
    let root = temp.path();
    let w = |rel: &str, body: &[u8]| {
        let p = root.join(rel);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(p, body).unwrap();
    };
    w(
        "src/lib.rs",
        b"use std::fmt;\n\
          pub fn realm_id() -> u32 { 0 }\n\
          pub fn realm_id_x() {}\n\
          fn xrealm_id() {}\n\
          struct RealmId; const REALM_ID: u32 = 1; let realmId = 2;\n\
          let a = realm_id(); let b = realm_id();\n\
          // realm_id in a comment\n\
          let s = \"realm_id in a string\";\n\
          fn foo() { bar(); } fn foobar() {}\n\
          runs-on: x; runs-onward; reruns-on\n\
          let n = 42; let x = id\n",
    );
    w(
        "src/unicode.rs",
        "let \u{17f}tate = 1; // LONG S\n\
         let \u{212a}elvin = 2; // KELVIN SIGN\n\
         let na\u{ef}ve = realm_id;\n\
         let \u{e9}foo = 3; foo\u{e9}\n\
         KELVIN: Kelvin kelvin\n\
         state STATE State\n"
            .as_bytes(),
    );
    w(
        "app/models.py",
        b"def realm_id():\n    return realm_id_cache[realm_id]\nclass RealmId:\n    pass\n",
    );
    w(
        "docs/notes.md",
        b"# Notes\n\nThe realm_id field. RealmID. runs-on: ubuntu\nCall foo() first.\n",
    );
    w("Makefile", b"realm_id:\n\techo foo()\n");
    // Both tools skip these.
    w("bin.dat", b"realm_id\0binary\n");
    w(".hidden/x.rs", b"fn realm_id() {}\n");
    w(".ignore", b"ignored/\n");
    w("ignored/x.rs", b"fn realm_id() {}\n");
    temp
}

fn index(root: &Path) {
    Indexer::new(CacheManager::new(root), IndexConfig::default())
        .index(root, false)
        .unwrap();
}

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
    let v: Value = serde_json::from_slice(&out).unwrap();
    assert!(v.get("error").is_none(), "{tool} {args}: {}", v["error"]);
    serde_json::from_str(v["result"]["content"][0]["text"].as_str().unwrap()).unwrap()
}

/// `search_code`'s matching lines.
fn search_code(root: &Path, pattern: &str, flags: &Value) -> Lines {
    // `force`: a pattern under 3 characters is refused as too broad otherwise.
    let mut args = json!({ "pattern": pattern, "limit": 100_000, "force": true });
    args.as_object_mut()
        .unwrap()
        .extend(flags.as_object().unwrap().clone());
    let v = call_tool(root, "search_code", args);
    assert_eq!(v["has_more"], false, "{v}");
    v["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            (
                row[0].as_str().unwrap().to_string(),
                row[2].as_u64().unwrap(),
            )
        })
        .collect()
}

/// `list_locations`' matching lines (no `regex` key on this tool).
fn list_locations(root: &Path, pattern: &str, flags: &Value) -> Lines {
    let mut args = json!({ "pattern": pattern, "force": true });
    args.as_object_mut()
        .unwrap()
        .extend(flags.as_object().unwrap().clone());
    let v = call_tool(root, "list_locations", args);
    v["locations"]
        .as_object()
        .unwrap()
        .iter()
        .flat_map(|(path, lines)| {
            lines
                .as_array()
                .unwrap()
                .iter()
                .map(move |n| (path.clone(), n.as_u64().unwrap()))
        })
        .collect()
}

fn ripgrep(root: &Path, pattern: &str, flags: &[&str]) -> Lines {
    let out = Command::new("rg")
        .current_dir(root)
        .env_remove("RIPGREP_CONFIG_PATH")
        .args([
            "-n",
            "--no-heading",
            "--with-filename",
            "--no-messages",
            "--color",
            "never",
            "--path-separator",
            "/",
        ])
        .args(flags)
        .args(["-e", pattern, "."])
        .output()
        .unwrap();
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(|l| {
            let mut parts = l.splitn(3, ':');
            let path = parts.next().unwrap();
            let line = parts.next().unwrap().parse().unwrap();
            (path.trim_start_matches("./").to_string(), line)
        })
        .collect()
}

fn same(what: &str, rg: &Lines, reflex: &Lines) -> Option<String> {
    (rg != reflex).then(|| {
        format!(
            "{what}\n  only rg:     {:?}\n  only Reflex: {:?}",
            rg.difference(reflex).collect::<Vec<_>>(),
            reflex.difference(rg).collect::<Vec<_>>()
        )
    })
}

#[test]
fn every_mode_matches_ripgrep_line_for_line() {
    if !ripgrep_available() {
        return;
    }
    let temp = fixture();
    let root = temp.path();
    index(root);

    let whole = [
        "realm_id",
        "RealmId",
        "runs-on",
        "foo",
        "fn",
        "id",
        "na\u{ef}ve",
    ];
    let brackets = ["foo()", "realm_id()", "realm_id_cache[realm_id]"];
    let substrings = ["realm_id", "runs-on", "oo", "foo(", "\u{17f}tate", "id\n"];
    let whole_i = ["realmid", "REALM_ID", "kelvin", "state"];
    let substrings_i = ["realm", "KELVIN", "\u{17f}", "State"];
    let regexes = [
        r"realm_?id",
        r"\bfn\s+\w+",
        r"^use ",
        r"(foo|bar)\(",
        r"[A-Z]{2,}_ID",
        r"\d+",
        r"\w+\x{e9}",
        r"id$",
        r"runs-\w+",
    ];
    let regexes_i = [r"realm_?id", r"kelvin", r"^STATE"];

    let mut cases: Vec<(&str, Value, Vec<&str>)> = Vec::new();
    for p in whole {
        cases.push((p, json!({}), vec!["-w", "-F"]));
    }
    for p in brackets {
        cases.push((p, json!({}), vec!["-F"]));
    }
    for p in substrings.iter().map(|p| p.trim_end()) {
        cases.push((p, json!({ "contains": true }), vec!["-F"]));
    }
    for p in whole_i {
        cases.push((p, json!({ "ignore_case": true }), vec!["-i", "-w", "-F"]));
    }
    for p in substrings_i {
        cases.push((
            p,
            json!({ "contains": true, "ignore_case": true }),
            vec!["-i", "-F"],
        ));
    }
    for p in regexes {
        cases.push((p, json!({ "regex": true }), vec![]));
    }
    for p in regexes_i {
        cases.push((p, json!({ "regex": true, "ignore_case": true }), vec!["-i"]));
    }

    let mut failures = Vec::new();
    for (pattern, flags, rg_flags) in &cases {
        let rg = ripgrep(root, pattern, rg_flags);
        assert!(
            !rg.is_empty(),
            "the fixture must hold matches for {pattern:?} {rg_flags:?}"
        );
        let what = format!("{pattern:?} {flags} vs rg {}", rg_flags.join(" "));
        failures.extend(same(
            &format!("search_code {what}"),
            &rg,
            &search_code(root, pattern, flags),
        ));
        if flags.get("regex").is_none() {
            failures.extend(same(
                &format!("list_locations {what}"),
                &rg,
                &list_locations(root, pattern, flags),
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
