//! An index run asked for with languages saves them, on every front end: `rfx index
//! --languages`, MCP `index_project` and `POST /index`. Later runs (the automatic
//! update, `rfx watch`) index the saved languages. Without languages, `index_project`
//! and `POST /index` keep them (an agent refreshes with `index_project {}`, which must
//! not widen the user's index); `rfx index` without `--languages` clears them.
//!
//! Through 2.8.3, `index_project` and `POST /index` used their languages for one run,
//! so the next automatic update indexed the saved set (or every language) again.

use reflex::mcp::run_mcp_server_io_in;
use reflex::{CacheManager, Language};
use serde_json::{Value, json};
use std::io::{Cursor, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};
use tempfile::TempDir;

const RFX: &str = env!("CARGO_BIN_EXE_rfx");

/// `alpha` in Rust, `beta` in Python. No `.git`: the freshness check walks the tree.
fn workspace() -> TempDir {
    let temp = TempDir::new().unwrap();
    std::fs::write(temp.path().join("a.rs"), "fn alpha() {}\n").unwrap();
    std::fs::write(temp.path().join("b.py"), "def beta():\n    pass\n").unwrap();
    temp
}

#[derive(Debug, Clone, Copy)]
enum FrontEnd {
    Cli,
    Mcp,
    Serve,
}

const FRONT_ENDS: [FrontEnd; 3] = [FrontEnd::Cli, FrontEnd::Mcp, FrontEnd::Serve];

/// One index run through `front_end`, with `languages` (`None`: no `languages` key,
/// and no `--languages`).
fn index(front_end: FrontEnd, root: &Path, languages: Option<&[&str]>) {
    let arguments = match languages {
        Some(list) => json!({ "languages": list }),
        None => json!({}),
    };
    match front_end {
        FrontEnd::Cli => {
            let mut args = vec!["index", "--quiet"];
            let list = languages.unwrap_or_default().join(",");
            if !list.is_empty() {
                args.extend(["--languages", list.as_str()]);
            }
            let out = Command::new(RFX)
                .current_dir(root)
                .args(&args)
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "rfx index: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
        FrontEnd::Mcp => {
            let req = json!({
                "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": { "name": "index_project", "arguments": arguments }
            });
            let mut out: Vec<u8> = Vec::new();
            run_mcp_server_io_in(
                root,
                Cursor::new(format!("{req}\n").into_bytes()),
                &mut out,
                false,
            )
            .unwrap();
            let reply: Value =
                serde_json::from_str(String::from_utf8(out).unwrap().lines().next().unwrap())
                    .unwrap();
            assert!(reply.get("error").is_none(), "index_project: {reply}");
            assert_ne!(reply["result"]["isError"], true, "index_project: {reply}");
        }
        FrontEnd::Serve => {
            let response = post_index(root, &arguments.to_string());
            assert!(
                response.starts_with("HTTP/1.1 200"),
                "POST /index: {response}"
            );
        }
    }
}

/// `POST /index` with `body` to an `rfx serve --no-update` on a free port.
fn post_index(root: &Path, body: &str) -> String {
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut server = Command::new(RFX)
        .current_dir(root)
        .args(["serve", "--no-update", "--port", &port.to_string()])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    let mut stream = loop {
        match TcpStream::connect(("127.0.0.1", port)) {
            Ok(stream) => break stream,
            Err(e) if Instant::now() >= deadline => {
                let _ = server.kill();
                panic!("rfx serve did not listen on {port}: {e}");
            }
            Err(_) => std::thread::sleep(Duration::from_millis(50)),
        }
    };
    let request = format!(
        "POST /index HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(request.as_bytes()).unwrap();
    let mut response = String::new();
    stream.read_to_string(&mut response).unwrap();
    let _ = server.kill();
    let _ = server.wait();
    response
}

/// The languages later runs index (`.reflex/config.toml` has none).
fn saved(root: &Path) -> Vec<Language> {
    CacheManager::new(root)
        .effective_index_config(&[])
        .unwrap()
        .languages
}

/// The answer of the next search for `pattern`, after its automatic update.
fn search(root: &Path, pattern: &str) -> Value {
    let out = Command::new(RFX)
        .current_dir(root)
        .args(["query", pattern, "--json"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "rfx query: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap()
}

fn matches(root: &Path, pattern: &str) -> u64 {
    search(root, pattern)["pagination"]["total"]
        .as_u64()
        .unwrap()
}

#[test]
fn each_front_end_saves_the_languages_it_was_given() {
    for front_end in FRONT_ENDS {
        let temp = workspace();
        let root = temp.path();
        index(front_end, root, Some(&["rust"]));
        assert_eq!(saved(root), vec![Language::Rust], "{front_end:?}");
        // The automatic update before this search indexes Rust only.
        assert_eq!(matches(root, "beta"), 0, "{front_end:?}");
        assert_eq!(matches(root, "alpha"), 1, "{front_end:?}");
    }
}

/// `index_project {}` and `POST /index` with no `languages` (or `[]`) index the saved
/// languages and keep them.
#[test]
fn a_server_run_without_languages_keeps_them() {
    for front_end in [FrontEnd::Mcp, FrontEnd::Serve] {
        for languages in [None, Some(&[][..])] {
            let temp = workspace();
            let root = temp.path();
            index(FrontEnd::Cli, root, Some(&["rust"]));
            index(front_end, root, languages);
            assert_eq!(
                saved(root),
                vec![Language::Rust],
                "{front_end:?} {languages:?}"
            );
            assert_eq!(matches(root, "beta"), 0, "{front_end:?} {languages:?}");
        }
    }
}

/// `rfx index` without `--languages` indexes every language and clears the saved ones.
#[test]
fn rfx_index_without_languages_clears_them() {
    let temp = workspace();
    let root = temp.path();
    index(FrontEnd::Cli, root, Some(&["rust"]));
    index(FrontEnd::Cli, root, None);
    assert_eq!(saved(root), Vec::<Language>::new());
    assert_eq!(matches(root, "beta"), 1);
}

/// The freshness check expects the saved languages. It read `.reflex/config.toml`
/// alone (through 2.8.3), so after a run with languages each file of another
/// language was added for good (no update indexes it): every answer was stale.
#[test]
fn an_index_of_the_saved_languages_is_fresh() {
    for front_end in FRONT_ENDS {
        let temp = workspace();
        let root = temp.path();
        index(front_end, root, Some(&["rust"]));
        let answer = search(root, "alpha");
        assert_eq!(answer["status"], "fresh", "{front_end:?}: {answer}");
        std::fs::write(root.join("c.py"), "def gamma():\n    pass\n").unwrap();
        let answer = search(root, "alpha");
        assert_eq!(answer["status"], "fresh", "{front_end:?}: {answer}");
        assert_eq!(matches(root, "gamma"), 0, "{front_end:?}");
    }
}
