//! An index run a server is asked for starts the symbol pass, as `rfx index` does.
//!
//! Through 2.6.0, MCP `index_project` and `rfx serve`'s `POST /index` indexed and
//! stopped: no `rfx index-symbols-internal` ran, so every symbol query parsed its
//! candidates on demand until the next `rfx index` or automatic update.

use reflex::background_indexer::{BackgroundIndexer, IndexerState};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};
use tempfile::TempDir;

const RFX: &str = env!("CARGO_BIN_EXE_rfx");

fn workspace() -> TempDir {
    let temp = TempDir::new().unwrap();
    std::fs::create_dir_all(temp.path().join(".git")).unwrap();
    std::fs::write(temp.path().join("a.rs"), "fn alpha() {}\n").unwrap();
    std::fs::write(temp.path().join("b.py"), "def beta():\n    pass\n").unwrap();
    temp
}

/// Wait (up to a minute) for a symbol pass to finish in `root`, and say how it
/// ended. A pass that never started leaves no `indexing.status`: `None`. Waiting
/// also keeps the pass from outliving the temp dir.
fn symbol_pass_outcome(root: &Path) -> Option<(IndexerState, usize)> {
    let cache = root.join(".reflex");
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        let status = BackgroundIndexer::get_status(&cache).ok().flatten();
        let done = status
            .as_ref()
            .is_some_and(|s| s.state != IndexerState::Running);
        if done && !BackgroundIndexer::is_running(&cache) {
            return status.map(|s| (s.state, s.parsed_files + s.cached_files));
        }
        if Instant::now() >= deadline {
            return status.map(|s| (s.state, s.parsed_files + s.cached_files));
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

#[test]
fn mcp_index_project_starts_the_symbol_pass() {
    let temp = workspace();
    let root = temp.path();
    // `--no-update`: `index_project` is listed and is the only run.
    let mut child = Command::new(RFX)
        .current_dir(root)
        .args(["mcp", "--no-update"])
        .env("REFLEX_SYMBOL_THREADS", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    writeln!(
        child.stdin.take().unwrap(),
        r#"{{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{{"name":"index_project","arguments":{{}}}}}}"#
    )
    .unwrap();
    let out = child.wait_with_output().unwrap();
    let reply: serde_json::Value =
        serde_json::from_str(String::from_utf8_lossy(&out.stdout).lines().next().unwrap()).unwrap();
    let text = reply["result"]["content"][0]["text"].as_str().unwrap_or("");
    let stats: serde_json::Value =
        serde_json::from_str(text).unwrap_or_else(|e| panic!("{e}: {reply}"));
    assert_eq!(stats["total_files"], 2, "{stats}");

    assert_eq!(
        symbol_pass_outcome(root),
        Some((IndexerState::Completed, 2)),
        "index_project did not start the symbol pass"
    );
}

#[test]
fn serve_post_index_starts_the_symbol_pass() {
    let temp = workspace();
    let root = temp.path();
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut server = Command::new(RFX)
        .current_dir(root)
        .args(["serve", "--no-update", "--port", &port.to_string()])
        .env("REFLEX_SYMBOL_THREADS", "1")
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
    stream
        .write_all(
            b"POST /index HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
        )
        .unwrap();
    let mut response = String::new();
    stream.read_to_string(&mut response).unwrap();
    let _ = server.kill();
    let _ = server.wait();
    assert!(response.starts_with("HTTP/1.1 200"), "{response}");

    assert_eq!(
        symbol_pass_outcome(root),
        Some((IndexerState::Completed, 2)),
        "POST /index did not start the symbol pass"
    );
}
