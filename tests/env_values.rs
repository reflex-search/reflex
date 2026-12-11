//! A variable with a value its row in `src/env_vars.rs` does not accept stops every
//! `rfx` command before it runs, and the error names the valid values ("No silent
//! widening"). An empty value counts as unset.

use std::path::Path;
use std::process::{Command, Output, Stdio};
use tempfile::TempDir;

/// The variables these tests set, removed first so the caller's shell cannot change
/// the answer.
const SET_HERE: &[&str] = &[
    "REFLEX_INDEX_BATCH_FILES",
    "REFLEX_MCP_GROUPED",
    "REFLEX_SQLITE_JOURNAL",
    "REFLEX_SYMBOL_THREADS",
];

fn project() -> TempDir {
    let temp = TempDir::new().unwrap();
    std::fs::write(temp.path().join("a.rs"), "fn alpha() {}\n").unwrap();
    temp
}

fn rfx(dir: &Path, args: &[&str], env: &[(&str, &str)]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_rfx"));
    cmd.current_dir(dir).args(args).stdin(Stdio::null());
    for name in SET_HERE {
        cmd.env_remove(name);
    }
    for (name, value) in env {
        cmd.env(name, value);
    }
    cmd.output().expect("spawn rfx")
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

#[test]
fn a_bad_number_stops_the_command_before_it_runs() {
    let p = project();
    let out = rfx(p.path(), &["index"], &[("REFLEX_INDEX_BATCH_FILES", "abc")]);
    let err = stderr(&out);
    assert_eq!(out.status.code(), Some(1), "{err}");
    assert!(
        err.contains(r#"REFLEX_INDEX_BATCH_FILES="abc" is not a whole number above 0"#),
        "{err}"
    );
    assert!(
        !p.path().join(".reflex").exists(),
        "the index run started before the check"
    );
}

#[test]
fn every_bad_value_is_named_once_with_the_nearest_word() {
    let p = project();
    let out = rfx(
        p.path(),
        &["index"],
        &[
            ("REFLEX_MCP_GROUPED", "flase"),
            ("REFLEX_SQLITE_JOURNAL", "wall"),
        ],
    );
    let err = stderr(&out);
    assert_eq!(out.status.code(), Some(1), "{err}");
    assert!(err.contains(r#"did you mean "false""#), "{err}");
    assert!(err.contains(r#"did you mean "WAL""#), "{err}");
    assert_eq!(err.matches(" is not ").count(), 2, "{err}");
}

/// `rfx mcp` does not start: stdout carries the protocol, and nothing is written there.
#[test]
fn the_mcp_server_does_not_start_on_a_bad_value() {
    let p = project();
    let out = rfx(p.path(), &["mcp"], &[("REFLEX_MCP_GROUPED", "maybe")]);
    let err = stderr(&out);
    assert_eq!(out.status.code(), Some(1), "{err}");
    assert!(
        out.stdout.is_empty(),
        "{}",
        String::from_utf8_lossy(&out.stdout)
    );
    assert!(err.contains("REFLEX_MCP_GROUPED"), "{err}");
}

#[test]
fn good_and_empty_values_run() {
    let p = project();
    let out = rfx(
        p.path(),
        &["index"],
        &[
            ("REFLEX_INDEX_BATCH_FILES", "40"),
            ("REFLEX_SQLITE_JOURNAL", "delete"),
            ("REFLEX_MCP_GROUPED", "OFF"),
            ("REFLEX_SYMBOL_THREADS", " "),
        ],
    );
    assert!(out.status.success(), "{}", stderr(&out));
}
