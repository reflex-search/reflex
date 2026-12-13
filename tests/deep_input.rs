//! A use nested deep in a file is named by its caller in time linear in the depth, on a
//! small stack.
//!
//! `find_references` names each use's caller by climbing from the use to its function.
//! tree-sitter's `Node::parent` walks down from the root on every call, so a climb of
//! `d` levels with it cost `d²`: a call nested 20,000 deep took `rfx refs` over 5
//! minutes (2.6.0, 2026-12-12), and `rfx mcp` answers one call at a time. The climbs
//! now walk a path found in one walk down (`bind::up::up`). `--at` and its tests walk
//! climb and step between siblings everywhere in the binders: those steps read an index
//! of the tree (`bind::up::Climb`).
//!
//! The same input also holds the stack: the caller lookup runs on a test thread
//! (2 MiB), far below the 16 MiB command thread of `main.rs`. Code that recursed once
//! per level would abort the test binary here.

use std::path::Path;
use std::sync::mpsc;
use std::time::Duration;

/// Deep enough that the old climb took over a minute per file in a debug build.
const DEPTH: usize = 20_000;

/// Each file: `target` defined, then called from `f` (a test in Rust) inside `DEPTH`
/// nested parentheses or blocks. Every language with a caller lookup.
fn files() -> Vec<(&'static str, String, usize, &'static str)> {
    let (o, c) = ("(".repeat(DEPTH), ")".repeat(DEPTH));
    let (bo, bc) = ("{".repeat(DEPTH), "}".repeat(DEPTH));
    vec![
        (
            "a.rs",
            format!(
                "fn target() -> i32 {{ 1 }}\n#[test]\nfn f() {{ {bo} {o}target(){c}; {bc} }}\n"
            ),
            3,
            "f",
        ),
        (
            "a.go",
            format!(
                "package a\n\nfunc target() int {{ return 1 }}\nfunc f() int {{ return {o}target(){c} }}\n"
            ),
            4,
            "f",
        ),
        (
            "a.ts",
            format!(
                "function target(): number {{ return 1 }}\nfunction f() {{ return {o}target(){c} }}\n"
            ),
            2,
            "f",
        ),
        (
            "a.js",
            format!(
                "function target() {{ return 1 }}\nconst f = {}target();\n",
                "() => ".repeat(DEPTH)
            ),
            2,
            "f",
        ),
        (
            "a.py",
            format!("def target():\n    return 1\n\ndef f():\n    return {o}target(){c}\n"),
            5,
            "f",
        ),
        (
            "A.java",
            format!(
                "class A {{\n  static int target() {{ return 1; }}\n  int f() {{ return {o}target(){c}; }}\n}}\n"
            ),
            3,
            "f",
        ),
        (
            "a.kt",
            format!("fun target(): Int = 1\nfun f(): Int = {o}target(){c}\n"),
            2,
            "f",
        ),
        (
            "A.cs",
            format!(
                "class A {{\n  static int target() {{ return 1; }}\n  int f() {{ return {o}target(){c}; }}\n}}\n"
            ),
            3,
            "f",
        ),
        (
            "a.php",
            format!(
                "<?php\nfunction target() {{ return 1; }}\nfunction f() {{ return {o}target(){c}; }}\n"
            ),
            3,
            "f",
        ),
        (
            "a.rb",
            format!("def target\n  1\nend\n\ndef f\n  {o}target{c}\nend\n"),
            6,
            "f",
        ),
        (
            "a.c",
            format!("int target(void) {{ return 1; }}\nint f(void) {{ return {o}target(){c}; }}\n"),
            2,
            "f",
        ),
        (
            "a.cpp",
            format!("int target() {{ return 1; }}\nint f() {{ {bo} {o}target(){c}; {bc} }}\n"),
            2,
            "f",
        ),
        (
            "a.zig",
            format!("fn target() i32 {{ return 1; }}\nfn f() i32 {{ return {o}target(){c}; }}\n"),
            2,
            "f",
        ),
    ]
}

/// The caller lookup for each file's deep line, on its own thread. Fails after
/// `limit` instead of hanging (the old climb took minutes).
fn callers(root: &Path, limit: Duration) -> Vec<Option<String>> {
    let lines: Vec<(String, usize)> = files()
        .iter()
        .map(|(p, _, l, _)| (p.to_string(), *l))
        .collect();
    let root = root.to_path_buf();
    let (tx, rx) = mpsc::channel();
    std::thread::Builder::new()
        .stack_size(2 * 1024 * 1024)
        .spawn(move || {
            let found = reflex::bind::enclosing_fns(&root, "target", &lines);
            let _ = tx.send(found.into_iter().map(|lf| lf.caller).collect());
        })
        .unwrap();
    rx.recv_timeout(limit).unwrap_or_else(|_| {
        panic!("the callers of {DEPTH}-deep uses took over {limit:?}: a climb costs depth²")
    })
}

/// Run `rfx args` in `dir`: (success, stdout, stderr). Kill it and fail past `limit`.
/// The pipes are read on their own threads: a full pipe would stop the child.
fn rfx(dir: &Path, args: &[&str], limit: Duration) -> (bool, Vec<u8>, String) {
    use std::io::Read;
    let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_rfx"))
        .current_dir(dir)
        .args(args)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn rfx");
    let drain = |mut r: Box<dyn Read + Send>| {
        std::thread::spawn(move || {
            let mut b = Vec::new();
            let _ = r.read_to_end(&mut b);
            b
        })
    };
    let out = drain(Box::new(child.stdout.take().unwrap()));
    let err = drain(Box::new(child.stderr.take().unwrap()));
    let start = std::time::Instant::now();
    let status = loop {
        if let Some(s) = child.try_wait().unwrap() {
            break s;
        }
        if start.elapsed() > limit {
            let _ = child.kill();
            panic!("rfx {args:?} took over {limit:?} on deep input");
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    let err = String::from_utf8_lossy(&err.join().unwrap()).into_owned();
    (status.success(), out.join().unwrap(), err)
}

/// The real binary, with its threads: the index, the symbol pass it starts and
/// `rfx refs` (which names callers on rayon's pool) finish on the deep files and
/// answer with each caller.
#[test]
fn the_binary_indexes_and_answers_on_deep_input() {
    let dir = tempfile::tempdir().unwrap();
    for (p, text, ..) in files() {
        std::fs::write(dir.path().join(p), text).unwrap();
    }
    let limit = Duration::from_secs(60);
    let (ok, _, err) = rfx(dir.path(), &["index", "--quiet"], limit);
    assert!(ok, "{err}");
    let (ok, out, err) = rfx(
        dir.path(),
        &["refs", "target", "--json", "--no-update"],
        limit,
    );
    assert!(ok, "{err}");
    let answer: serde_json::Value = serde_json::from_slice(&out).unwrap();
    let rows = answer["references"].as_array().unwrap();
    for (p, _, line, want) in files() {
        let row = rows
            .iter()
            .find(|r| r["path"] == p && r["line"] == line)
            .unwrap_or_else(|| panic!("no reference at {p}:{line}"));
        assert_eq!(row["in"], want, "{p}:{line}");
    }
}

#[test]
fn a_deep_use_is_named_by_its_caller_in_linear_time() {
    let dir = tempfile::tempdir().unwrap();
    for (p, text, ..) in files() {
        std::fs::write(dir.path().join(p), text).unwrap();
    }
    // 13 files at the old rate: over 10 minutes. Linear: well under a second.
    let found = callers(dir.path(), Duration::from_secs(30));
    for ((p, _, line, want), got) in files().iter().zip(found) {
        assert_eq!(got.as_deref(), Some(*want), "{p}:{line}");
    }
}

/// `rfx refs target --at` its definition, and the tests walk from it, on each deep
/// file. Both climbed with tree-sitter's `Node::parent` and sibling calls: depth 4,000
/// took up to 66 s per file in a release build (Rust; C++ 12 s; 2.7.0, 2026-12-13), so
/// 20,000 deep took hours. Each step now reads the tree's index (`bind::up::Climb`).
///
/// Every file in one directory: the search names `target` in each, and a binder that
/// parsed another language's file with its own grammar met tree-sitter's error
/// recovery, quadratic on some text: the C++ binder took over 150 s on the JavaScript
/// file of nested `() =>` (release, 2.8.0). Each binder now reads only its own
/// language's files.
#[test]
fn at_and_its_tests_walk_answer_on_deep_input_in_linear_time() {
    // Linear: well under a second per call in a debug build. Quadratic: hours.
    let limit = Duration::from_secs(90);
    let dir = tempfile::tempdir().unwrap();
    for (p, text, ..) in files() {
        std::fs::write(dir.path().join(p), text).unwrap();
    }
    let (ok, _, err) = rfx(dir.path(), &["index", "--quiet"], limit);
    assert!(ok, "{err}");
    for (p, text, line, want) in files() {
        // `target` is defined on the first line that names it.
        let def = 1 + text.lines().position(|l| l.contains("target")).unwrap();
        let at = format!("{p}:{def}");
        let args = ["refs", "target", "--at", &at, "--json", "--no-update"];
        let (ok, out, err) = rfx(dir.path(), &args, limit);
        assert!(ok, "{at}: {err}");
        let answer: serde_json::Value = serde_json::from_slice(&out).unwrap();
        let rows = answer["references"].as_array().unwrap();
        let row = rows
            .iter()
            .find(|r| r["path"] == p && r["line"] == line)
            .unwrap_or_else(|| panic!("--at {at}: no reference at {p}:{line}: {answer}"));
        assert_eq!(row["in"], want, "{p}:{line}");
        // A use is in a file of the definition's language (C++ also reads C, TypeScript
        // JavaScript): the C++ binder took the `target()` of the Go, Rust, Python, …
        // files for uses of its own.
        let ext = |f: &str| f.rsplit('.').next().unwrap_or("").to_string();
        for r in rows {
            let (a, b) = (ext(p), ext(r["path"].as_str().unwrap()));
            let reads = a == b || matches!((&*a, &*b), ("ts", "js") | ("js", "ts") | ("cpp", "c"));
            assert!(reads, "--at {at}: a use in {}: {answer}", r["path"]);
        }

        let (ok, out, err) = rfx(dir.path(), &[&args[..], &["--tests"]].concat(), limit);
        assert!(ok, "{at} --tests: {err}");
        let walk: serde_json::Value = serde_json::from_slice(&out).unwrap();
        if p.ends_with(".rs") {
            assert_eq!(walk["tests"][p][0][1], "f", "{at} --tests: {walk}");
        }
    }
}

/// A Python call indented to column 256 or more had no caller, and its function no
/// symbol: tree-sitter-python's scanner saves each indentation width in one byte, so
/// the file parsed as one ERROR node (2.8.0; `parsers::python::grammar_text`). 4-space
/// code gets there 64 blocks deep, tabs 32; 98 nested `if`s is the deepest CPython
/// accepts ("too many levels of indentation" at 100 levels): column 396, or 792.
#[test]
fn a_python_call_indented_past_column_255_is_named_by_its_caller() {
    let dir = tempfile::tempdir().unwrap();
    let mut lines = Vec::new();
    for (p, unit) in [("spaces.py", "    "), ("tabs.py", "\t")] {
        let mut text = String::from("def target():\n    return 1\n\ndef f():\n");
        for k in 1..=98 {
            text += &format!("{}if x:\n", unit.repeat(k));
        }
        text += &format!("{}target()\n", unit.repeat(99));
        std::fs::write(dir.path().join(p), text).unwrap();
        lines.push((p.to_string(), 103));
    }
    let found = reflex::bind::enclosing_fns(dir.path(), "target", &lines);
    for ((p, line), lf) in lines.iter().zip(found) {
        assert_eq!(lf.caller.as_deref(), Some("f"), "{p}:{line}");
        assert_eq!(lf.caller_line, Some(4), "{p}:{line}");
    }
    // The binary: `f` is a symbol, and `--at` (its own parse, `bind::py`) names it too.
    let limit = Duration::from_secs(60);
    let (ok, _, err) = rfx(dir.path(), &["index", "--quiet"], limit);
    assert!(ok, "{err}");
    let args = [
        "query",
        "f",
        "--symbols",
        "--force",
        "--json",
        "--no-update",
    ];
    let (ok, out, err) = rfx(dir.path(), &args, limit);
    assert!(ok, "{err}");
    let answer: serde_json::Value = serde_json::from_slice(&out).unwrap();
    let mut paths: Vec<&str> = answer["results"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["path"].as_str().unwrap())
        .collect();
    paths.sort();
    assert_eq!(paths, ["spaces.py", "tabs.py"], "{answer}");
    for (p, line) in &lines {
        let at = format!("{p}:1");
        let args = ["refs", "target", "--at", &at, "--json", "--no-update"];
        let (ok, out, err) = rfx(dir.path(), &args, limit);
        assert!(ok, "{at}: {err}");
        let answer: serde_json::Value = serde_json::from_slice(&out).unwrap();
        let row = answer["references"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["path"] == p.as_str() && r["line"] == *line)
            .unwrap_or_else(|| panic!("--at {at}: no reference at {p}:{line}: {answer}"));
        assert_eq!(row["in"], "f", "--at {at}");
    }
}
