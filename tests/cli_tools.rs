//! CLI parity with the MCP tools (task 1.4 of `.context/AGENT_EDGE_PLAN.md`): an agent
//! that runs `rfx` through Bash gets the MCP answers.
//!
//! - `rfx refs` = `find_references`, `rfx locations` = `list_locations`: `--json` is
//!   the MCP answer, value for value; the text form is grep-like.
//! - Every JSON-object answer carries `status` and `can_trust_results`
//!   (`rfx query --count --json`, `rfx analyze --json`).
//! - `rfx` run in a subdirectory answers from the enclosing index; it does not build
//!   a second one there.

use reflex::mcp::run_mcp_server_io_in;
use serde_json::{Value, json};
use std::io::Cursor;
use std::path::Path;
use std::process::{Command, Output};
use tempfile::TempDir;

/// `alpha` is defined once, called twice in code, and named in a comment, a string
/// and the README (text tier).
fn indexed_fixture() -> TempDir {
    let temp = TempDir::new().unwrap();
    let root = temp.path();
    std::fs::create_dir_all(root.join(".git")).unwrap();
    std::fs::create_dir_all(root.join("src")).unwrap();
    std::fs::write(
        root.join("src/lib.rs"),
        "pub mod util;\n\
         \n\
         pub fn alpha() -> u32 {\n\
         \x20   1\n\
         }\n\
         \n\
         pub fn beta() -> u32 {\n\
         \x20   // alpha is the base case\n\
         \x20   alpha() + alpha()\n\
         }\n",
    )
    .unwrap();
    std::fs::write(
        root.join("src/util.rs"),
        "pub fn name() -> &'static str {\n\
         \x20   \"alpha\"\n\
         }\n\
         \n\
         pub fn gamma() -> u32 {\n\
         \x20   crate::alpha()\n\
         }\n",
    )
    .unwrap();
    std::fs::write(root.join("README.md"), "Call alpha first.\n").unwrap();
    let out = rfx(root, &["index", "--quiet"]);
    assert!(out.status.success(), "rfx index failed: {}", stderr(&out));
    temp
}

fn rfx(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_rfx"))
        .current_dir(dir)
        .args(args)
        .output()
        .expect("spawn rfx")
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

fn json_out(dir: &Path, args: &[&str]) -> Value {
    let out = rfx(dir, args);
    assert!(
        out.status.success(),
        "rfx {args:?} failed: {}",
        stderr(&out)
    );
    serde_json::from_str(stdout(&out).trim()).unwrap_or_else(|e| {
        panic!(
            "rfx {args:?} must print one JSON value: {e}\n{}",
            stdout(&out)
        )
    })
}

/// One MCP tool call, in-process; the parsed `content[0].text`.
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
    .expect("server should not error");
    let line = String::from_utf8(out).unwrap();
    let v: Value = serde_json::from_str(line.lines().find(|l| !l.is_empty()).unwrap()).unwrap();
    assert!(v.get("error").is_none(), "{tool} errored: {}", v["error"]);
    serde_json::from_str(v["result"]["content"][0]["text"].as_str().unwrap()).unwrap()
}

#[test]
fn refs_json_is_the_find_references_answer() {
    let temp = indexed_fixture();
    let root = temp.path();
    for (cli, mcp) in [
        (vec!["refs", "alpha", "--json"], json!({"pattern": "alpha"})),
        (
            vec!["refs", "alpha", "--json", "--include-strings"],
            json!({"pattern": "alpha", "include_strings": true}),
        ),
        (
            vec!["refs", "alpha", "--json", "--count"],
            json!({"pattern": "alpha", "mode": "count"}),
        ),
        (
            vec!["refs", "alpha", "--json", "-n", "1", "-o", "1"],
            json!({"pattern": "alpha", "limit": 1, "offset": 1}),
        ),
    ] {
        assert_eq!(
            json_out(root, &cli),
            call_tool(root, "find_references", mcp),
            "{cli:?}"
        );
    }
}

#[test]
fn locations_json_is_the_list_locations_answer() {
    let temp = indexed_fixture();
    let root = temp.path();
    for (cli, mcp) in [
        (
            vec!["locations", "alpha", "--json"],
            json!({"pattern": "alpha"}),
        ),
        (
            vec!["loc", "alpha", "--json", "--preview", "--glob", "src/**"],
            json!({"pattern": "alpha", "preview": true, "glob": ["src/**"]}),
        ),
        (
            vec!["locations", "alph", "--json", "--contains", "-l", "rust"],
            json!({"pattern": "alph", "contains": true, "lang": "rust"}),
        ),
    ] {
        assert_eq!(
            json_out(root, &cli),
            call_tool(root, "list_locations", mcp),
            "{cli:?}"
        );
    }
}

/// The code-only answer: the comment line (8) and the string line (util.rs 2) are
/// left out, the README is not a code file.
#[test]
fn refs_text_lists_uses_in_code_only() {
    let temp = indexed_fixture();
    let out = rfx(temp.path(), &["refs", "alpha"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert_eq!(
        stdout(&out),
        "definition src/lib.rs:3 Function alpha\n\
         src/lib.rs:3:pub fn alpha() -> u32 {\n\
         src/lib.rs:9:    alpha() + alpha()  [in beta:7]\n\
         src/util.rs:6:    crate::alpha()  [in gamma:5]\n"
    );
    assert!(
        stderr(&out).contains("3 references in code; 2 lines only in comments or strings left out"),
        "{}",
        stderr(&out)
    );
    let count = rfx(temp.path(), &["refs", "alpha", "--count"]);
    assert_eq!(stdout(&count).trim(), "3");
}

#[test]
fn locations_text_is_one_line_per_file() {
    let temp = indexed_fixture();
    let out = rfx(temp.path(), &["locations", "alpha"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert_eq!(
        stdout(&out),
        "README.md:1\nsrc/lib.rs:3,8,9\nsrc/util.rs:2,6\n"
    );
    let preview = rfx(
        temp.path(),
        &["locations", "alpha", "--preview", "--file", "util"],
    );
    assert_eq!(
        stdout(&preview),
        "src/util.rs:2:\"alpha\"\nsrc/util.rs:6:crate::alpha()\n"
    );
}

/// `rfx refs` took `--file`, `--include-generated` and `--include-locks` and searched as
/// if they were not there (until 2026-12-22).
#[test]
fn refs_follows_the_path_and_tier_filters() {
    let temp = indexed_fixture();
    let root = temp.path();
    std::fs::write(
        root.join("src/a_generated.rs"),
        "pub fn made() -> u32 {\n    crate::alpha()\n}\n",
    )
    .unwrap();
    let lines = |args: &[&str]| -> Vec<String> {
        let v = json_out(root, &[&["refs", "alpha", "--json"], args].concat());
        let refs = v["references"].as_array().unwrap();
        refs.iter()
            .map(|r| format!("{}:{}", r["path"].as_str().unwrap(), r["line"]))
            .collect()
    };
    assert_eq!(lines(&["--file", "util"]), ["src/util.rs:6"]);
    assert_eq!(
        lines(&["--include-generated"]),
        [
            "src/a_generated.rs:2",
            "src/lib.rs:3",
            "src/lib.rs:9",
            "src/util.rs:6"
        ]
    );
    let count = rfx(root, &["refs", "alpha", "--file", "util", "--count"]);
    assert_eq!(stdout(&count), "1\n");
}

#[test]
fn json_objects_carry_the_freshness_fields() {
    let temp = indexed_fixture();
    let root = temp.path();
    for args in [
        vec!["query", "alpha", "--count", "--json"],
        vec!["analyze", "--json"],
        vec!["analyze", "--hotspots", "--json"],
        vec!["analyze", "--unused", "--json"],
    ] {
        let v = json_out(root, &args);
        assert_eq!(v["status"], "fresh", "{args:?}: {v}");
        assert_eq!(v["can_trust_results"], true, "{args:?}: {v}");
    }
}

/// An agent `cd`s into `src/`: the answers come from the root index, paths stay
/// relative to it, a relative `deps` path is rebased, and no `src/.reflex/` appears.
#[test]
fn a_subdirectory_uses_the_enclosing_index() {
    let temp = indexed_fixture();
    let src = temp.path().join("src");
    let out = rfx(&src, &["locations", "alpha"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(
        stdout(&out).contains("src/lib.rs:3,8,9"),
        "{}",
        stdout(&out)
    );
    assert!(
        stderr(&out).contains("using the index at"),
        "{}",
        stderr(&out)
    );
    let deps = json_out(&src, &["deps", "util.rs", "--reverse", "--json"]);
    assert_eq!(deps["dependents"], json!(["src/lib.rs"]), "{deps}");
    assert!(
        !src.join(".reflex").exists(),
        "a second index was built in src/"
    );
}

/// Every `Here` row of `cli::PATH_ARGS`: the command run in `src/` with a path from
/// there answers as it does at the root with the path from the root. `--at` (9239357)
/// and `context --path` were read from the root instead.
#[test]
fn every_path_argument_is_read_from_where_rfx_ran() {
    use reflex::cli::{PATH_ARGS, PathArg};
    let temp = indexed_fixture();
    let root = temp.path();
    std::fs::create_dir_all(root.join("src/inner")).unwrap();
    std::fs::write(
        root.join("src/inner/deep.rs"),
        "pub fn delta() -> u32 {\n    crate::alpha()\n}\n",
    )
    .unwrap();
    let src = root.join("src");
    // (subcommand, argument, args run in src/, the same args run at the root)
    type Case<'a> = (&'a str, &'a str, &'a [&'a str], &'a [&'a str]);
    let cases: &[Case] = &[
        (
            "query",
            "scope",
            &["query", "alpha", "inner", "--paths"],
            &["query", "alpha", "src/inner", "--paths"],
        ),
        (
            "locations",
            "scope",
            &["locations", "alpha", "util.rs"],
            &["locations", "alpha", "src/util.rs"],
        ),
        (
            "refs",
            "scope",
            &["refs", "alpha", "inner"],
            &["refs", "alpha", "src/inner"],
        ),
        (
            "refs",
            "at",
            &["refs", "alpha", "--at", "lib.rs:3"],
            &["refs", "alpha", "--at", "src/lib.rs:3"],
        ),
        (
            "impact",
            "at",
            &["impact", "lib.rs:3"],
            &["impact", "src/lib.rs:3"],
        ),
        (
            "deps",
            "file",
            &["deps", "util.rs", "--reverse", "--json"],
            &["deps", "src/util.rs", "--reverse", "--json"],
        ),
        (
            "context",
            "path",
            &["context", "--path", "inner", "--structure"],
            &["context", "--path", "src/inner", "--structure"],
        ),
    ];
    let same = |here: &[&str], at_root: &[&str]| {
        let (a, b) = (rfx(&src, here), rfx(root, at_root));
        assert!(a.status.success(), "rfx {here:?} in src/: {}", stderr(&a));
        assert!(b.status.success(), "rfx {at_root:?}: {}", stderr(&b));
        assert!(!stdout(&a).trim().is_empty(), "rfx {here:?}: no output");
        assert_eq!(
            stdout(&a),
            stdout(&b),
            "rfx {here:?} in src/, {at_root:?} at the root"
        );
    };
    for (sub, arg, kind) in PATH_ARGS {
        if *kind != PathArg::Here {
            continue;
        }
        let Some((_, _, here, at_root)) = cases.iter().find(|c| (c.0, c.1) == (*sub, *arg)) else {
            panic!("no case for `rfx {sub} --{arg}` (a Here row of cli::PATH_ARGS): add one");
        };
        same(here, at_root);
    }
    // A path from the root still works there when it names nothing from src/.
    same(
        &["context", "--path", "src/inner", "--structure"],
        &["context", "--path", "src/inner", "--structure"],
    );
    same(
        &["refs", "alpha", "--at", "src/lib.rs:3"],
        &["refs", "alpha", "--at", "src/lib.rs:3"],
    );
}

/// Every `Here` row of `cli::PATH_ARGS` refuses a path outside the index, from the root
/// and from a subdirectory. `context --path /etc` listed `/etc`, and `refs --at` took
/// its definition from a file outside, both with `can_trust_results: true`.
#[test]
fn every_path_argument_refuses_a_path_outside_the_index() {
    use reflex::cli::{PATH_ARGS, PathArg};
    let temp = indexed_fixture();
    let root = temp.path();
    let other = TempDir::new().unwrap();
    std::fs::write(other.path().join("x.rs"), "pub fn alpha() {}\n").unwrap();
    let up = "../".repeat(root.canonicalize().unwrap().components().count() + 2);
    let absolute = other.path().join("x.rs").display().to_string();
    for (sub, arg, kind) in PATH_ARGS {
        if *kind != PathArg::Here {
            continue;
        }
        for outside in [absolute.as_str(), "../x.rs", up.as_str()] {
            let at = format!("{outside}:1");
            let args: Vec<&str> = match (*sub, *arg) {
                ("query" | "refs" | "locations", "scope") => vec![sub, "alpha", outside],
                ("refs", "at") => vec!["refs", "alpha", "--at", &at],
                ("impact", "at") => vec!["impact", &at],
                ("deps", "file") => vec!["deps", outside],
                ("context", "path") => vec!["context", "--structure", "--path", outside],
                _ => panic!("no case for `rfx {sub} --{arg}`: add one"),
            };
            let mut dirs = vec![root.to_path_buf()];
            if outside != "../x.rs" {
                dirs.push(root.join("src")); // `../x.rs` is inside from there
            }
            for dir in dirs {
                let out = rfx(&dir, &args);
                assert!(!out.status.success(), "rfx {args:?}: {}", stdout(&out));
                assert!(
                    stderr(&out).contains("is outside the indexed root"),
                    "rfx {args:?}: {}",
                    stderr(&out)
                );
            }
        }
    }
    // Inside, however it is spelled.
    let name = root.file_name().unwrap().to_str().unwrap();
    let lib = root.join("src/lib.rs").display().to_string();
    let plain = stdout(&rfx(root, &["refs", "alpha", "--at", "src/lib.rs:3"]));
    assert!(plain.contains("definition src/lib.rs:3"), "{plain}");
    for spelled in [
        lib,
        format!("../{name}/src/lib.rs"),
        "src/../src/lib.rs".into(),
    ] {
        let out = rfx(root, &["refs", "alpha", "--at", &format!("{spelled}:3")]);
        assert_eq!(stdout(&out), plain, "{spelled}: {}", stderr(&out));
    }
}

/// `--reverse` lists direct importers only; a depth was ignored without a word.
#[test]
fn deps_refuses_reverse_with_depth() {
    let temp = indexed_fixture();
    let out = rfx(
        temp.path(),
        &["deps", "src/util.rs", "--reverse", "--depth", "2"],
    );
    assert!(!out.status.success());
    assert!(
        stderr(&out).contains("cannot be combined"),
        "{}",
        stderr(&out)
    );
}

/// Internal, external and stdlib imports in Rust and Python, and a Go package import
/// that reaches two files.
fn imports_fixture() -> TempDir {
    let temp = TempDir::new().unwrap();
    let root = temp.path();
    let files = [
        (
            "Cargo.toml",
            "[package]\nname = \"m\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\nserde = \"1\"\n",
        ),
        (
            "src/main.rs",
            "mod util;\n\
             use std::collections::HashMap;\n\
             use serde::Serialize;\n\
             use crate::util::helper;\n\
             fn main() { let _m: HashMap<u8, u8> = HashMap::new(); helper(); }\n",
        ),
        ("src/util.rs", "pub fn helper() {}\n"),
        (
            "app.py",
            "import os\nimport requests\nfrom pkg import tools\n",
        ),
        ("pyproject.toml", "[project]\nname = \"pkg\"\n"),
        ("pkg/__init__.py", ""),
        ("pkg/tools.py", "def run():\n    pass\n"),
        ("go.mod", "module example.com/m\n\ngo 1.21\n"),
        ("util/a.go", "package util\n\nfunc A() {}\n"),
        ("util/b.go", "package util\n\nfunc B() {}\n"),
        (
            "cmd/main.go",
            "package main\n\nimport \"fmt\"\nimport \"github.com/pkg/errors\"\nimport \"example.com/m/util\"\n\n\
             func main() { fmt.Println(errors.New(\"x\")); util.A() }\n",
        ),
        (
            "cmd/grouped/main.go",
            "package main\n\
             \n\
             import (\n\
             \t\"fmt\"\n\
             \t// the project's own package\n\
             \tu \"example.com/m/util\"\n\
             \n\
             \t_ \"github.com/pkg/errors\"\n\
             )\n\
             \n\
             func main() { fmt.Println(u.A) }\n",
        ),
    ];
    std::fs::create_dir_all(root.join(".git")).unwrap();
    for (path, text) in files {
        let path = root.join(path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }
    let out = rfx(root, &["index", "--quiet"]);
    assert!(out.status.success(), "rfx index failed: {}", stderr(&out));
    temp
}

/// `rfx deps --json` runs the MCP tool: the same entries in every form (they differed
/// until 2026-12-13: the CLI had `import_type` and the import as written, MCP the
/// resolved path and `resolved_paths`), and the same warnings for a suffix path.
#[test]
fn deps_json_is_the_get_dependencies_answer() {
    let temp = imports_fixture();
    let root = temp.path();
    for (cli, mcp) in [
        (
            vec!["deps", "src/main.rs", "--json"],
            json!({"path": "src/main.rs"}),
        ),
        (vec!["deps", "app.py", "--json"], json!({"path": "app.py"})),
        (
            vec!["deps", "cmd/main.go", "--json"],
            json!({"path": "cmd/main.go"}),
        ),
        (
            vec!["deps", "util.rs", "--json"],
            json!({"path": "util.rs"}),
        ),
        (
            vec!["deps", "src/util.rs", "--reverse", "--json"],
            json!({"path": "src/util.rs", "reverse": true}),
        ),
        (
            vec!["deps", "src/main.rs", "--depth", "2", "--json"],
            json!({"path": "src/main.rs", "depth": 2}),
        ),
    ] {
        assert_eq!(
            json_out(root, &cli),
            call_tool(root, "get_dependencies", mcp),
            "{cli:?}"
        );
    }
}

/// Each direct import says what it is (the MCP description promises
/// internal/external/stdlib), where it goes when it is the project's, and leaves out
/// what it does not have.
#[test]
fn deps_entries_carry_import_type_and_resolved_paths() {
    let temp = imports_fixture();
    let root = temp.path();
    let deps = |path: &str| json_out(root, &["deps", path, "--json"])["dependencies"].clone();
    assert_eq!(
        deps("src/main.rs"),
        json!([
            {"path": "util", "line": 1, "import_type": "mod_decl", "resolved_paths": ["src/util.rs"]},
            {"path": "std::collections::HashMap", "line": 2, "import_type": "stdlib"},
            {"path": "serde::Serialize", "line": 3, "import_type": "external"},
            {"path": "crate::util::helper", "line": 4, "import_type": "internal", "resolved_paths": ["src/util.rs"]},
        ])
    );
    assert_eq!(
        deps("app.py"),
        json!([
            {"path": "os", "line": 1, "import_type": "stdlib"},
            {"path": "requests", "line": 2, "import_type": "external"},
            {"path": "pkg", "line": 3, "import_type": "internal", "symbols": ["tools"],
             "resolved_paths": ["pkg/__init__.py", "pkg/tools.py"]},
        ])
    );
    assert_eq!(
        deps("cmd/main.go"),
        json!([
            {"path": "fmt", "line": 3, "import_type": "stdlib"},
            {"path": "github.com/pkg/errors", "line": 4, "import_type": "external"},
            {"path": "example.com/m/util", "line": 5, "import_type": "internal",
             "resolved_paths": ["util/a.go", "util/b.go"]},
        ])
    );
}

/// Each import of a grouped Go `import ( ... )` has its own line. Every one had the
/// line of `import (` until 2026-12-13.
#[test]
fn grouped_go_imports_have_their_own_lines() {
    let temp = imports_fixture();
    let root = temp.path();
    assert_eq!(
        json_out(root, &["deps", "cmd/grouped/main.go", "--json"])["dependencies"],
        json!([
            {"path": "fmt", "line": 4, "import_type": "stdlib"},
            {"path": "example.com/m/util", "line": 6, "import_type": "internal",
             "resolved_paths": ["util/a.go", "util/b.go"]},
            {"path": "github.com/pkg/errors", "line": 8, "import_type": "external"},
        ])
    );
}

/// The import forms the extractors missed or misread until 2026-12-14: a Rust group
/// of paths, Python aliased modules, Go raw-string paths and a Zig `@import(` whose
/// path is on the next line.
fn import_forms_fixture() -> TempDir {
    let temp = TempDir::new().unwrap();
    let root = temp.path();
    let files = [
        (
            "Cargo.toml",
            "[package]\nname = \"m\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        ),
        ("src/main.rs", "mod a;\nmod c;\nmod user;\nfn main() {}\n"),
        ("src/a.rs", "pub fn b() {}\npub struct B;\n"),
        ("src/c.rs", "pub fn d() {}\npub struct D;\n"),
        (
            "src/user.rs",
            "use crate::{a::b, c::d};\n\
             use crate::{\n    \
                 a::B,\n    \
                 c::{self as cc, D},\n\
             };\n",
        ),
        (
            "app.py",
            "import numpy as np\nimport pkg.tools as t, json\n",
        ),
        ("pyproject.toml", "[project]\nname = \"pkg\"\n"),
        ("pkg/__init__.py", ""),
        ("pkg/tools.py", "def run():\n    pass\n"),
        ("go.mod", "module example.com/m\n\ngo 1.21\n"),
        ("util/a.go", "package util\n\nfunc A() {}\n"),
        (
            "cmd/main.go",
            "package main\n\nimport `fmt`\nimport (\n\tu `example.com/m/util`\n)\n\n\
             func main() { fmt.Println(u.A) }\n",
        ),
        (
            "zig/main.zig",
            "const util = @import(\n    \"util.zig\",\n);\n\npub fn main() void {\n    util.run();\n}\n",
        ),
        ("zig/util.zig", "pub fn run() void {}\n"),
    ];
    std::fs::create_dir_all(root.join(".git")).unwrap();
    for (path, text) in files {
        let path = root.join(path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }
    let out = rfx(root, &["index", "--quiet"]);
    assert!(out.status.success(), "rfx index failed: {}", stderr(&out));
    temp
}

/// `use crate::{a::b, c::d};` reaches `a.rs` and `c.rs`, as `use crate::a::b;` does:
/// it was one external row `crate` that reached no file.
#[test]
fn grouped_rust_paths_reach_their_files() {
    let temp = import_forms_fixture();
    let root = temp.path();
    assert_eq!(
        json_out(root, &["deps", "src/user.rs", "--json"])["dependencies"],
        json!([
            {"path": "crate::a::b", "line": 1, "import_type": "internal",
             "resolved_paths": ["src/a.rs"]},
            {"path": "crate::c::d", "line": 1, "import_type": "internal",
             "resolved_paths": ["src/c.rs"]},
            {"path": "crate::a::B", "line": 3, "import_type": "internal",
             "resolved_paths": ["src/a.rs"]},
            {"path": "crate::c", "line": 4, "import_type": "internal",
             "symbols": ["self", "D"], "resolved_paths": ["src/c.rs"]},
        ])
    );
    let importers = json_out(root, &["deps", "src/c.rs", "--reverse", "--json"]);
    assert!(importers.to_string().contains("src/user.rs"), "{importers}");
}

/// `import numpy as np` is an import of `numpy`: aliased modules had no row.
#[test]
fn aliased_python_modules_have_their_rows() {
    let temp = import_forms_fixture();
    let root = temp.path();
    assert_eq!(
        json_out(root, &["deps", "app.py", "--json"])["dependencies"],
        json!([
            {"path": "numpy", "line": 1, "import_type": "external"},
            {"path": "pkg.tools", "line": 2, "import_type": "internal",
             "resolved_paths": ["pkg/tools.py"]},
            {"path": "json", "line": 2, "import_type": "stdlib"},
        ])
    );
}

/// The resolution gaps fixed on 2026-12-14: items of a Rust crate root, the
/// submodules a Rust group names, and the whole Python standard library.
fn resolution_fixture() -> TempDir {
    let temp = TempDir::new().unwrap();
    let root = temp.path();
    let files = [
        (
            "Cargo.toml",
            "[package]\nname = \"m\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        ),
        (
            "src/lib.rs",
            "pub mod a;\npub mod parsers;\npub mod user;\npub struct Stream;\n",
        ),
        ("src/a.rs", "pub mod b;\npub struct Item;\n"),
        ("src/a/b.rs", "pub struct B;\n"),
        (
            "src/parsers/mod.rs",
            "pub mod python;\npub mod rust;\npub struct Language;\n",
        ),
        ("src/parsers/python.rs", "pub fn parse() {}\n"),
        (
            "src/parsers/rust.rs",
            "use super::Language;\n\
             pub fn parse() {}\n\
             #[cfg(test)]\n\
             mod tests {\n    \
                 use super::*;\n\
             }\n",
        ),
        (
            "src/user.rs",
            "use crate::Stream;\n\
             use crate::{a::Item, Stream as S};\n\
             use crate::parsers::{rust, python, Language};\n\
             use crate::parsers::{self, rust as r};\n\
             use crate::a::{b, Item as I};\n\
             use std::io::{self, Read};\n",
        ),
        (
            "tool/Cargo.toml",
            "[package]\nname = \"tool\"\nversion = \"0.1.0\"\n\n\
             [[bin]]\nname = \"tool\"\npath = \"core/main.rs\"\n",
        ),
        (
            "tool/core/main.rs",
            "mod flags;\nuse crate::flags::Args;\nuse m::{a, Stream};\nstruct Config;\nfn main() {}\n",
        ),
        (
            "tool/core/flags.rs",
            "use crate::Config;\npub struct Args;\n",
        ),
        (
            "src/bin/run.rs",
            "mod helper;\nuse crate::helper::go;\nuse crate::Stream;\nuse m::Stream as S;\nfn main() {}\n",
        ),
        ("src/bin/helper.rs", "pub fn go() {}\n"),
        (
            "app.py",
            "import inspect\n\
             import getpass\n\
             import importlib.metadata\n\
             import tomllib, rich\n\
             import types.a\n\
             from types import a\n",
        ),
        ("pyproject.toml", "[project]\nname = \"types\"\n"),
        ("types/__init__.py", ""),
        ("types/a.py", "X = 1\n"),
        ("scripts/run.py", "import getpass\n"),
        ("scripts/getpass.py", "def getpass():\n    pass\n"),
    ];
    std::fs::create_dir_all(root.join(".git")).unwrap();
    for (path, text) in files {
        let path = root.join(path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }
    let out = rfx(root, &["index", "--quiet"]);
    assert!(out.status.success(), "rfx index failed: {}", stderr(&out));
    temp
}

/// `use crate::Stream;` (an item of the crate root, grouped or not) reaches `lib.rs`,
/// and `crate::` in a binary whose root is `tool/core/main.rs` reaches that root's
/// tree. Both reached no file until 2026-12-14. A path into the importing file and
/// `super::Item` reach no file.
#[test]
fn rust_paths_to_crate_root_items_reach_the_root() {
    let temp = resolution_fixture();
    let root = temp.path();
    let deps = |path: &str| json_out(root, &["deps", path, "--json"])["dependencies"].clone();
    let user = deps("src/user.rs");
    assert_eq!(
        user[0],
        json!({"path": "crate::Stream", "line": 1, "import_type": "internal",
               "resolved_paths": ["src/lib.rs"]})
    );
    assert_eq!(
        user[1],
        json!({"path": "crate::a::Item", "line": 2, "import_type": "internal",
               "resolved_paths": ["src/a.rs"]})
    );
    assert_eq!(
        user[2],
        json!({"path": "crate::Stream", "line": 2, "import_type": "internal",
               "resolved_paths": ["src/lib.rs"]})
    );
    assert_eq!(
        deps("tool/core/flags.rs"),
        json!([{"path": "crate::Config", "line": 1, "import_type": "internal",
                "resolved_paths": ["tool/core/main.rs"]}])
    );
    assert_eq!(
        deps("tool/core/main.rs")[1],
        json!({"path": "crate::flags::Args", "line": 2, "import_type": "internal",
               "resolved_paths": ["tool/core/flags.rs"]})
    );
    // `src/bin/run.rs` is a crate root of its own: `crate::` is its tree (beside it),
    // never `src/lib.rs`; the library is `m::`
    assert_eq!(
        deps("src/bin/run.rs"),
        json!([
            {"path": "helper", "line": 1, "import_type": "mod_decl",
             "resolved_paths": ["src/bin/helper.rs"]},
            {"path": "crate::helper::go", "line": 2, "import_type": "internal",
             "resolved_paths": ["src/bin/helper.rs"]},
            {"path": "crate::Stream", "line": 3, "import_type": "internal"},
            {"path": "m::Stream", "line": 4, "import_type": "internal",
             "resolved_paths": ["src/lib.rs"]},
        ])
    );
    assert_eq!(
        deps("src/parsers/rust.rs"),
        json!([
            {"path": "super::Language", "line": 1, "import_type": "internal"},
            {"path": "super::*", "line": 5, "import_type": "internal"},
        ])
    );
    let importers = json_out(root, &["deps", "src/lib.rs", "--reverse", "--json"]);
    for importer in ["src/user.rs", "tool/core/main.rs"] {
        assert!(importers.to_string().contains(importer), "{importers}");
    }
}

/// `use crate::parsers::{rust, python, Language};` reaches the submodules it names
/// beside `parsers/mod.rs`, as Python's `from pkg import tools` reaches
/// `pkg/tools.py`; `self` and items add nothing. It reached `parsers/mod.rs` only
/// until 2026-12-14.
#[test]
fn rust_group_names_that_are_submodules_reach_their_files() {
    let temp = resolution_fixture();
    let root = temp.path();
    let user = json_out(root, &["deps", "src/user.rs", "--json"])["dependencies"].clone();
    assert_eq!(
        user.as_array().unwrap()[3..],
        [
            json!({"path": "crate::parsers", "line": 3, "import_type": "internal",
                   "symbols": ["rust", "python", "Language"],
                   "resolved_paths": ["src/parsers/mod.rs", "src/parsers/python.rs",
                                      "src/parsers/rust.rs"]}),
            json!({"path": "crate::parsers", "line": 4, "import_type": "internal",
                   "symbols": ["self", "rust"],
                   "resolved_paths": ["src/parsers/mod.rs", "src/parsers/rust.rs"]}),
            json!({"path": "crate::a", "line": 5, "import_type": "internal",
                   "symbols": ["b", "Item"],
                   "resolved_paths": ["src/a.rs", "src/a/b.rs"]}),
            json!({"path": "std::io", "line": 6, "import_type": "stdlib",
                   "symbols": ["self", "Read"]}),
        ]
    );
    // A workspace crate's root names its submodules too
    assert_eq!(
        json_out(root, &["deps", "tool/core/main.rs", "--json"])["dependencies"][2],
        json!({"path": "m", "line": 3, "import_type": "internal",
               "symbols": ["a", "Stream"], "resolved_paths": ["src/lib.rs", "src/a.rs"]})
    );
    let importers = json_out(
        root,
        &["deps", "src/parsers/rust.rs", "--reverse", "--json"],
    );
    assert!(importers.to_string().contains("src/user.rs"), "{importers}");
    // `analyze` reads the same edges: `src/user.rs` is the second importer (after
    // `parsers/mod.rs`), so `python.rs` is a hotspot; it was not one
    let hotspots = json_out(root, &["analyze", "--hotspots", "--json", "--all"]);
    assert!(
        hotspots["results"]
            .as_array()
            .unwrap()
            .contains(&json!({"import_count": 2, "path": "src/parsers/python.rs"})),
        "{hotspots}"
    );
}

/// `files` written under a new git root, indexed.
fn fixture_of(files: &[(&str, &str)]) -> TempDir {
    let temp = TempDir::new().unwrap();
    let root = temp.path();
    std::fs::create_dir_all(root.join(".git")).unwrap();
    for (path, text) in files {
        let path = root.join(path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }
    let out = rfx(root, &["index", "--quiet"]);
    assert!(out.status.success(), "rfx index failed: {}", stderr(&out));
    temp
}

/// `mod tests;` in `src/fs/file.rs` is `src/fs/file/tests.rs`, a `mod` in an inline
/// module is in that module's directory, and `#[path]` names its file: the row
/// says which (`inline::deep`, `file/sys.rs`). Each looked beside the declaring
/// file and reached a sibling or no file until 2026-12-16 (tokio: 74 unresolved
/// `mod` rows, 0 now).
#[test]
fn rust_mod_declarations_reach_the_file_rustc_reads() {
    let temp = fixture_of(&[
        (
            "Cargo.toml",
            "[package]\nname = \"k\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        ),
        ("src/lib.rs", "mod fs;\nmod tests;\n"),
        ("src/tests.rs", ""),
        ("src/fs/mod.rs", "mod file;\n"),
        (
            "src/fs/file.rs",
            "#[cfg(test)]\n\
             mod tests;\n\
             #[path = \"file/sys.rs\"]\n\
             mod imp;\n\
             mod inline {\n    \
                 mod deep;\n\
             }\n\
             use self::imp::Handle;\n",
        ),
        ("src/fs/tests.rs", ""),
        ("src/fs/file/tests.rs", ""),
        ("src/fs/file/sys.rs", "pub struct Handle;\n"),
        ("src/fs/file/imp.rs", ""),
        ("src/fs/file/inline/deep.rs", ""),
        ("tests/it.rs", "mod support {\n    pub mod io;\n}\n"),
        ("tests/support/io.rs", ""),
    ]);
    let root = temp.path();
    let deps = |path: &str| json_out(root, &["deps", path, "--json"])["dependencies"].clone();
    assert_eq!(
        deps("src/fs/file.rs"),
        json!([
            {"path": "tests", "line": 2, "import_type": "mod_decl",
             "resolved_paths": ["src/fs/file/tests.rs"]},
            {"path": "file/sys.rs", "line": 4, "import_type": "mod_decl",
             "resolved_paths": ["src/fs/file/sys.rs"]},
            {"path": "inline::deep", "line": 6, "import_type": "mod_decl",
             "resolved_paths": ["src/fs/file/inline/deep.rs"]},
            {"path": "self::imp::Handle", "line": 8, "import_type": "internal",
             "resolved_paths": ["src/fs/file/imp.rs"]},
        ])
    );
    assert_eq!(
        deps("tests/it.rs"),
        json!([{"path": "support::io", "line": 2, "import_type": "mod_decl",
                "resolved_paths": ["tests/support/io.rs"]}])
    );
    assert_eq!(
        deps("src/lib.rs")[1],
        json!({"path": "tests", "line": 2, "import_type": "mod_decl",
               "resolved_paths": ["src/tests.rs"]})
    );
    let importers = json_out(root, &["deps", "src/fs/tests.rs", "--reverse", "--json"]);
    assert_eq!(importers["dependents"], json!([]), "{importers}");
}

/// rich's `setup.py` is a shim whose only `name` is inside
/// `if __name__ == "__main__":`, and its `pyproject.toml` names it under
/// `[tool.poetry]`: the package was read as `__main__`, so 427 `rich.*` imports
/// were external (until 2026-12-16). A package directory with an `__init__.py`
/// beside a config, or in its `src/`, is the project's whatever the distribution
/// is called (`python-thing` provides `thing`; click's `src/click`).
#[test]
fn python_packages_are_read_from_poetry_setup_py_and_their_directories() {
    let temp = fixture_of(&[
        (
            "pyproject.toml",
            "[tool.poetry]\nname = \"rich\"\nversion = \"1.0\"\n\n\
             [tool.poetry.dependencies]\npython = \">=3.9\"\n",
        ),
        (
            "setup.py",
            "import setuptools\n\nif __name__ == \"__main__\":\n    setuptools.setup(name=\"rich\")\n",
        ),
        ("rich/__init__.py", ""),
        ("rich/text.py", "class Text: pass\n"),
        (
            "rich/console.py",
            "from rich.text import Text\nimport rich.text\nimport __main__\n",
        ),
        ("tests/__init__.py", ""),
        ("tests/render.py", ""),
        ("tests/test_text.py", "from tests.render import render\n"),
        (
            "thing/pyproject.toml",
            "[project]\nname = \"python-thing\"\n",
        ),
        ("thing/src/thing/__init__.py", ""),
        ("thing/src/thing/core.py", "from thing.util import x\n"),
        ("thing/src/thing/util.py", "x = 1\n"),
    ]);
    let root = temp.path();
    let deps = |path: &str| json_out(root, &["deps", path, "--json"])["dependencies"].clone();
    assert_eq!(
        deps("rich/console.py"),
        json!([
            {"path": "rich.text", "line": 1, "import_type": "internal", "symbols": ["Text"],
             "resolved_paths": ["rich/text.py"]},
            {"path": "rich.text", "line": 2, "import_type": "internal",
             "resolved_paths": ["rich/text.py"]},
            {"path": "__main__", "line": 3, "import_type": "external"},
        ])
    );
    assert_eq!(
        deps("tests/test_text.py"),
        json!([{"path": "tests.render", "line": 1, "import_type": "internal",
                "symbols": ["render"], "resolved_paths": ["tests/render.py"]}])
    );
    assert_eq!(
        deps("thing/src/thing/core.py"),
        json!([{"path": "thing.util", "line": 1, "import_type": "internal",
                "symbols": ["x"], "resolved_paths": ["thing/src/thing/util.py"]}])
    );
}

/// `inspect`, `getpass` and the rest of `sys.stdlib_module_names` are stdlib: the
/// list had 57 modules until 2026-12-14. A workspace package named like one
/// (`types`) is still the workspace's, and a script's `getpass.py` beside it is
/// still not resolved.
#[test]
fn the_whole_python_standard_library_is_stdlib() {
    let temp = resolution_fixture();
    let root = temp.path();
    assert_eq!(
        json_out(root, &["deps", "app.py", "--json"])["dependencies"],
        json!([
            {"path": "inspect", "line": 1, "import_type": "stdlib"},
            {"path": "getpass", "line": 2, "import_type": "stdlib"},
            {"path": "importlib.metadata", "line": 3, "import_type": "stdlib"},
            {"path": "tomllib", "line": 4, "import_type": "stdlib"},
            {"path": "rich", "line": 4, "import_type": "external"},
            {"path": "types.a", "line": 5, "import_type": "internal",
             "resolved_paths": ["types/a.py"]},
            {"path": "types", "line": 6, "import_type": "internal", "symbols": ["a"],
             "resolved_paths": ["types/__init__.py", "types/a.py"]},
        ])
    );
    assert_eq!(
        json_out(root, &["deps", "scripts/run.py", "--json"])["dependencies"],
        json!([{"path": "getpass", "line": 1, "import_type": "stdlib"}])
    );
}

/// A Go path in backquotes and a Zig `@import(` with its path on the next line are
/// imports: neither had a row.
#[test]
fn raw_go_paths_and_split_zig_imports_have_their_rows() {
    let temp = import_forms_fixture();
    let root = temp.path();
    assert_eq!(
        json_out(root, &["deps", "cmd/main.go", "--json"])["dependencies"],
        json!([
            {"path": "fmt", "line": 3, "import_type": "stdlib"},
            {"path": "example.com/m/util", "line": 5, "import_type": "internal",
             "resolved_paths": ["util/a.go"]},
        ])
    );
    assert_eq!(
        json_out(root, &["deps", "zig/main.zig", "--json"])["dependencies"],
        json!([
            {"path": "util.zig", "line": 2, "import_type": "internal",
             "resolved_paths": ["zig/util.zig"]},
        ])
    );
}

/// An index whose import rows other parser code wrote is stale, though no file
/// changed, and the next command extracts them again. A parser fix (the line of a
/// grouped Go import) reached an existing index only once a file changed.
#[test]
fn rows_from_other_parser_code_are_extracted_again() {
    let temp = imports_fixture();
    let root = temp.path();
    let conn = reflex::cache::open_meta_db(root.join(".reflex/meta.db")).unwrap();
    conn.execute_batch(
        "UPDATE statistics SET value = '0000000000000000' WHERE key = 'extraction_hash';
         UPDATE file_dependencies SET line_number = 3;",
    )
    .unwrap();
    drop(conn);

    let args = ["deps", "cmd/grouped/main.go", "--json"];
    let stale = json_out(root, &[&["--no-update"], &args[..]].concat());
    assert_eq!(stale["status"], "stale", "{stale}");
    assert_eq!(stale["can_trust_results"], false, "{stale}");
    assert!(
        stale["warning"]["reason"]
            .as_str()
            .is_some_and(|r| r.contains("other parser code")),
        "{stale}"
    );

    let updated = json_out(root, &args);
    assert_eq!(updated["status"], "fresh", "{updated}");
    let lines: Vec<u64> = updated["dependencies"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| d["line"].as_u64().unwrap())
        .collect();
    assert_eq!(lines, [4, 6, 8], "{updated}");
}

/// Agents pass paths the way grep takes them (`rfx locations X src/`): seen twice in
/// the first arm-S sessions (2026-11-10), where the error sent the agent back to Grep.
#[test]
fn path_arguments_scope_the_search_like_grep() {
    let temp = indexed_fixture();
    let root = temp.path();
    let run = |dir: &Path, args: &[&str]| {
        let out = rfx(dir, args);
        assert!(out.status.success(), "rfx {args:?}: {}", stderr(&out));
        stdout(&out)
    };
    // A directory, a file, `.` (the whole index), and --pattern with a path.
    assert_eq!(
        run(root, &["locations", "alpha", "src/"]),
        "src/lib.rs:3,8,9\nsrc/util.rs:2,6\n"
    );
    assert_eq!(
        run(root, &["locations", "alpha", "./src/util.rs"]),
        "src/util.rs:2,6\n"
    );
    assert_eq!(run(root, &["locations", "alpha", "."]).lines().count(), 3);
    assert_eq!(
        run(root, &["locations", "--pattern", "alpha", "src"])
            .lines()
            .count(),
        2
    );
    // A directory narrows a --glob that has no '/'.
    assert_eq!(
        run(root, &["locations", "alpha", "src", "--glob", "util.*"]),
        "src/util.rs:2,6\n"
    );
    // rfx refs and rfx query take them too.
    assert_eq!(
        run(root, &["refs", "alpha", "src/util.rs", "--count"]).trim(),
        "1"
    );
    assert_eq!(
        json_out(root, &["query", "alpha", "src/lib.rs", "--count", "--json"])["count"],
        3
    );
    // From a subdirectory, a path is relative to it.
    let src = root.join("src");
    assert_eq!(
        run(&src, &["locations", "alpha", "util.rs"]),
        "src/util.rs:2,6\n"
    );
    assert_eq!(run(&src, &["locations", "alpha", "."]).lines().count(), 2);
    // A path that does not exist is an error, as in grep.
    let out = rfx(root, &["locations", "alpha", "nope/"]);
    assert!(!out.status.success());
    assert!(
        stderr(&out).contains("nope/: no such file or directory"),
        "{}",
        stderr(&out)
    );
}

/// Two methods named `run`: `--at` keeps the uses of the one at that line.
#[test]
fn refs_at_binds_uses_to_one_definition() {
    let temp = TempDir::new().unwrap();
    let root = temp.path();
    std::fs::create_dir_all(root.join(".git")).unwrap();
    std::fs::create_dir_all(root.join("src")).unwrap();
    std::fs::write(root.join("src/lib.rs"), "pub mod a;\npub mod b;\n").unwrap();
    std::fs::write(
        root.join("src/a.rs"),
        "pub struct A;\n\
         impl A {\n\
         \x20   pub fn run(&self) -> u32 { 1 }\n\
         }\n\
         pub fn use_a(x: &A) -> u32 {\n\
         \x20   x.run()\n\
         }\n",
    )
    .unwrap();
    std::fs::write(
        root.join("src/b.rs"),
        "pub struct B;\n\
         impl B {\n\
         \x20   pub fn run(&self) -> u32 { 2 }\n\
         }\n\
         pub fn use_b(y: B) -> u32 {\n\
         \x20   y.run() + B::run(&y)\n\
         }\n",
    )
    .unwrap();
    let out = rfx(root, &["index", "--quiet"]);
    assert!(out.status.success(), "rfx index failed: {}", stderr(&out));

    let cli = json_out(root, &["refs", "run", "--json", "--at", "src/a.rs:3"]);
    assert_eq!(
        cli,
        call_tool(
            root,
            "find_references",
            json!({"pattern": "run", "at": "src/a.rs:3"})
        )
    );
    assert_eq!(cli["definition"]["path"], "src/a.rs");
    assert_eq!(cli["definition"]["line"], 3);
    let refs: Vec<(String, u64, String)> = cli["references"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            (
                r["path"].as_str().unwrap().to_string(),
                r["line"].as_u64().unwrap(),
                r["in"].as_str().unwrap_or("").to_string(),
            )
        })
        .collect();
    assert_eq!(refs, vec![("src/a.rs".to_string(), 6, "use_a".to_string())]);
    // The caller's own line: the next `--at` when walking callers up.
    assert_eq!(cli["references"][0]["in_line"], 5);
    assert_eq!(cli["possible"].as_array().map_or(0, |p| p.len()), 0);
    // The lines left out, with their text: b.rs's definition and its use.
    let left: Vec<(String, u64)> = cli["left_out"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            (
                r["path"].as_str().unwrap().to_string(),
                r["line"].as_u64().unwrap(),
            )
        })
        .collect();
    assert_eq!(
        left,
        vec![("src/b.rs".to_string(), 3), ("src/b.rs".to_string(), 6)]
    );
    assert_eq!(cli["elsewhere"], 2);

    // The other definition binds the line in b.rs (two uses on one line).
    let b = json_out(root, &["refs", "run", "--json", "--at", "src/b.rs:3"]);
    assert_eq!(b["references"][0]["path"], "src/b.rs", "{b}");
    assert_eq!(b["references"][0]["line"], 6, "{b}");
    assert_eq!(b["returned_count"], 1, "{b}");

    // Without --at: both definitions, and how to keep the uses of one.
    let plain = json_out(root, &["refs", "run", "--json"]);
    assert_eq!(
        plain["definitions"].as_array().map(|d| d.len()),
        Some(2),
        "{plain}"
    );
    assert!(
        plain["hint"]
            .as_str()
            .is_some_and(|h| h.contains("at: \"path:line\"")),
        "{plain}"
    );
    let out = rfx(root, &["refs", "run"]);
    let text = stdout(&out);
    assert!(text.starts_with("2 definitions of run;"), "{text}");
    assert!(text.contains("definition src/a.rs:3 "), "{text}");
    assert!(text.contains("definition src/b.rs:3 "), "{text}");
    assert!(
        text.contains("For the uses of one: rfx refs run --at PATH:LINE"),
        "{text}"
    );
    assert!(
        text.contains("src/a.rs:6:    x.run()  [in use_a:5]"),
        "{text}"
    );
    assert!(
        !stderr(&out).contains("Hint:"),
        "said once: {}",
        stderr(&out)
    );

    // Text form: the caller in brackets, with the line of its name (the next --at).
    let out = rfx(root, &["refs", "run", "--at", "src/a.rs:3"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(stdout(&out).contains("src/a.rs:6:"), "{}", stdout(&out));
    assert!(stdout(&out).contains("[in use_a:5]"), "{}", stdout(&out));
    assert!(
        stdout(&out).contains("left out (these name another item called run):\nsrc/b.rs:3:"),
        "{}",
        stdout(&out)
    );
}

/// Past 40 left-out lines, `--at` groups them by file with no text: a common name
/// (`spawn`) left out 1,028 rows (84 KB), which the agent saw only as a preview.
#[test]
fn refs_at_groups_a_long_left_out_list_by_file() {
    let temp = TempDir::new().unwrap();
    let root = temp.path();
    std::fs::create_dir_all(root.join(".git")).unwrap();
    std::fs::create_dir_all(root.join("src")).unwrap();
    std::fs::write(root.join("src/lib.rs"), "pub mod a;\npub mod b;\n").unwrap();
    std::fs::write(
        root.join("src/a.rs"),
        "pub struct A;\n\
         impl A {\n\
         \x20   pub fn run(&self) -> u32 { 1 }\n\
         }\n\
         pub fn use_a(x: &A) -> u32 {\n\
         \x20   x.run()\n\
         }\n",
    )
    .unwrap();
    let mut b = String::from("pub struct B;\nimpl B {\n    pub fn run(&self) -> u32 { 2 }\n}\n");
    for i in 0..45 {
        b.push_str(&format!(
            "pub fn use_b{i}(y: B) -> u32 {{\n    y.run()\n}}\n"
        ));
    }
    std::fs::write(root.join("src/b.rs"), b).unwrap();
    let out = rfx(root, &["index", "--quiet"]);
    assert!(out.status.success(), "rfx index failed: {}", stderr(&out));

    let cli = json_out(root, &["refs", "run", "--json", "--at", "src/a.rs:3"]);
    assert_eq!(cli["elsewhere"], 46, "{cli}");
    assert!(cli.get("left_out").is_none(), "{cli}");
    let lines = cli["left_out_by_file"]["src/b.rs"].as_array().unwrap();
    assert_eq!(lines.len(), 46, "{cli}");
    assert_eq!(lines[0], 3);
    assert_eq!(lines[1], 6);

    let out = rfx(root, &["refs", "run", "--at", "src/a.rs:3"]);
    let text = stdout(&out);
    assert!(
        text.contains(
            "left out (these name another item called run; lines by file):\nsrc/b.rs:3,6,9,"
        ),
        "{text}"
    );
    assert!(!text.contains("y.run()"), "no text past the cap: {text}");
}

/// `rfx refs X --at P:L --tests`: the walk from one function up to the tests, with
/// the guard of each call, the trait hop (a method called only through its trait goes
/// on from the functions that name the type) and helpers in test modules followed.
/// `rfx refs X --tests`: only the uses inside test functions, marked `[in test f:L]`.
#[test]
fn refs_tests_walks_to_the_tests_and_marks_test_callers() {
    let temp = TempDir::new().unwrap();
    let root = temp.path();
    std::fs::create_dir_all(root.join(".git")).unwrap();
    std::fs::create_dir_all(root.join("src")).unwrap();
    std::fs::write(root.join("src/lib.rs"), "pub mod a;\n").unwrap();
    std::fs::write(
        root.join("src/a.rs"),
        "pub struct Cfg { pub quit: bool }\n\
         pub fn leaf() -> u32 { 1 }\n\
         pub fn mid(c: &Cfg) -> u32 {\n\
         \x20   if c.quit {\n\
         \x20       leaf()\n\
         \x20   } else {\n\
         \x20       0\n\
         \x20   }\n\
         }\n\
         pub trait Sink { fn sink(&self) -> u32; }\n\
         pub struct S;\n\
         impl Sink for S {\n\
         \x20   fn sink(&self) -> u32 { leaf() }\n\
         }\n\
         pub fn make() -> S { S }\n\
         #[cfg(test)]\n\
         mod tests {\n\
         \x20   use super::*;\n\
         \x20   #[test]\n\
         \x20   fn quits() { mid(&Cfg { quit: true }); }\n\
         \x20   #[tokio::test]\n\
         \x20   async fn makes() { make(); }\n\
         \x20   fn helper() -> u32 { leaf() }\n\
         \x20   #[test]\n\
         \x20   fn plain() { assert_eq!(helper(), 1); }\n\
         }\n",
    )
    .unwrap();
    let out = rfx(root, &["index", "--quiet"]);
    assert!(out.status.success(), "rfx index failed: {}", stderr(&out));

    let walk = json_out(
        root,
        &["refs", "leaf", "--json", "--at", "src/a.rs:2", "--tests"],
    );
    assert_eq!(walk["test_count"], 3, "{walk}");
    assert_eq!(
        walk["tests"]["src/a.rs"],
        json!([
            [20, "quits", "mid", "src/a.rs:3"],
            [22, "makes", "make", "src/a.rs:15"],
            [25, "plain", "helper", "src/a.rs:23"]
        ]),
        "{walk}"
    );
    // How each function the tests call reaches `leaf`.
    assert_eq!(
        walk["chains"]["src/a.rs:3"],
        json!(["mid", "leaf"]),
        "{walk}"
    );
    assert_eq!(
        walk["chains"]["src/a.rs:15"],
        json!(["make", "S", "sink", "leaf"]),
        "{walk}"
    );
    let functions = walk["functions"].as_array().unwrap();
    let mid = functions.iter().find(|f| f["fn"] == "mid").unwrap();
    assert_eq!(mid["guard"], "4: if c.quit", "{walk}");
    let make = functions.iter().find(|f| f["fn"] == "make").unwrap();
    assert_eq!(make["calls"], "S", "{walk}");
    assert_eq!(make["via"], "sink is in impl Sink for S", "{walk}");

    let out = rfx(root, &["refs", "leaf", "--at", "src/a.rs:2", "--tests"]);
    let text = stdout(&out);
    assert!(
        text.contains("mid src/a.rs:3 calls leaf at 5; guard 4: if c.quit"),
        "{text}"
    );
    assert!(
        text.contains("make src/a.rs:15 names S at 15 (trait hop: sink is in impl Sink for S)"),
        "{text}"
    );
    // Tests come first, grouped under the chain they reach `leaf` through.
    let tests_at = text.find("via mid src/a.rs:3 -> leaf\n  src/a.rs: 20 quits\n");
    assert!(tests_at.is_some(), "{text}");
    assert!(
        text.contains("via make src/a.rs:15 -> S -> sink -> leaf\n  src/a.rs: 22 makes\n"),
        "{text}"
    );
    assert!(tests_at < text.find("calls near it"), "{text}");

    // MCP sends the walk as this text, not the walk's JSON (that overflowed Claude
    // Code's tool-result limit), and names the MCP call in its note.
    let mcp = call_tool(
        root,
        "find_references",
        json!({"pattern": "leaf", "at": "src/a.rs:2", "tests": true}),
    );
    assert_eq!(
        mcp["walk"].as_str().unwrap(),
        text.replace(" (--json lists them)", ""),
        "{mcp}"
    );
    for key in ["functions", "tests", "chains", "definition"] {
        assert!(mcp.get(key).is_none(), "{key} in {mcp}");
    }
    assert_eq!(mcp["test_count"], 3, "{mcp}");
    assert_eq!(mcp["status"], "fresh", "{mcp}");
    assert_eq!(mcp["can_trust_results"], true, "{mcp}");
    let note = mcp["note"].as_str().unwrap();
    assert!(
        note.contains("find_references NAME with tests:true"),
        "{note}"
    );
    assert!(!note.contains("rfx "), "{note}");

    let plain = json_out(root, &["refs", "mid", "--json", "--tests"]);
    let refs = plain["references"].as_array().unwrap();
    assert_eq!(refs.len(), 1, "{plain}");
    assert_eq!(refs[0]["line"], 20);
    assert_eq!(refs[0]["in_test"], true);
    let none = json_out(root, &["refs", "leaf", "--json", "--tests"]);
    assert_eq!(none["returned_count"], 0, "{none}");
    assert_eq!(none["not_in_tests"], 4, "{none}");
    let out = rfx(root, &["refs", "mid", "--tests"]);
    assert!(
        stdout(&out).contains("[in test quits:20]"),
        "{}",
        stdout(&out)
    );
    // `--at` rows carry the mark too.
    let at = json_out(root, &["refs", "mid", "--at", "src/a.rs:3", "--json"]);
    let rows = at["references"].as_array().unwrap();
    assert!(
        rows.iter().any(|r| r["line"] == 20 && r["in_test"] == true),
        "{at}"
    );
}

/// More guard kinds (tokio's `IoStack`, 2026-11-20): a match arm on a variant needs what
/// the condition its construction runs under needs; that condition is a parameter, so
/// it needs what the callers pass (`self.enable_io`); a method that sets the word on
/// its own object (`enable_io`), or calls one on it (`enable_all`), is a setter.
#[test]
fn refs_tests_judges_variant_and_parameter_guards() {
    let temp = TempDir::new().unwrap();
    let root = temp.path();
    std::fs::create_dir_all(root.join(".git")).unwrap();
    std::fs::create_dir_all(root.join("src")).unwrap();
    std::fs::write(root.join("src/lib.rs"), "pub mod a;\n").unwrap();
    std::fs::write(
        root.join("src/a.rs"),
        "pub struct Builder { enable_io: bool }\n\
         impl Builder {\n\
         \x20   pub fn new() -> Self { Builder { enable_io: false } }\n\
         \x20   pub fn enable_io(&mut self) -> &mut Self { self.enable_io = true; self }\n\
         \x20   pub fn enable_all(&mut self) -> &mut Self { self.enable_io(); self }\n\
         \x20   pub fn build(&self) -> Stack { create_stack(self.enable_io) }\n\
         }\n\
         pub enum Stack { Enabled(u8), Disabled(u8) }\n\
         fn create_stack(enabled: bool) -> Stack {\n\
         \x20   if enabled {\n\
         \x20       Stack::Enabled(1)\n\
         \x20   } else {\n\
         \x20       Stack::Disabled(0)\n\
         \x20   }\n\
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
    )
    .unwrap();
    let out = rfx(root, &["index", "--quiet"]);
    assert!(out.status.success(), "rfx index failed: {}", stderr(&out));

    let walk = json_out(
        root,
        &["refs", "leaf", "--json", "--at", "src/a.rs:16", "--tests"],
    );
    let kept: Vec<&str> = walk["tests"]["src/a.rs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r[1].as_str().unwrap())
        .collect();
    assert_eq!(kept, ["io", "all"], "{walk}");
    assert_eq!(walk["unset_count"], 1, "{walk}");
    assert_eq!(walk["unset"][0]["needs"], "enable_io", "{walk}");
    assert_eq!(
        walk["unset"][0]["guard"], "park 20: match self => Stack::Enabled(_)",
        "{walk}"
    );
}

/// Two more guard kinds (ripgrep's printer): a local read from the settings (`let spec =
/// self.config.colors; if spec.is_none() { return }`) needs that field; a collection
/// that must not be empty (`if !self.matches.is_empty()`) needs what its filler runs
/// under (`if !self.needs { return }`), and a field named like a method (`needs`) needs
/// what the method's `||` needs. A condition around the nearest one counts too.
#[test]
fn refs_tests_judges_locals_and_filled_collections() {
    let temp = TempDir::new().unwrap();
    let root = temp.path();
    std::fs::create_dir_all(root.join(".git")).unwrap();
    std::fs::create_dir_all(root.join("src")).unwrap();
    std::fs::write(root.join("src/lib.rs"), "pub mod a;\n").unwrap();
    std::fs::write(
        root.join("src/a.rs"),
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
    )
    .unwrap();
    let out = rfx(root, &["index", "--quiet"]);
    assert!(out.status.success(), "rfx index failed: {}", stderr(&out));

    let walk = json_out(
        root,
        &["refs", "leaf", "--json", "--at", "src/a.rs:3", "--tests"],
    );
    let kept: Vec<&str> = walk["tests"]["src/a.rs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r[1].as_str().unwrap())
        .collect();
    assert_eq!(kept, ["column_stats", "paint_color"], "{walk}");
    assert_eq!(walk["unset_count"], 3, "{walk}");
    let needs: Vec<&str> = walk["unset"]
        .as_array()
        .unwrap()
        .iter()
        .map(|u| u["needs"].as_str().unwrap())
        .collect();
    assert!(needs.contains(&"colors or column"), "{walk}");
    assert!(needs.contains(&"colors"), "{walk}");
}

/// Two methods of one trait impl that call the same function: each is a path. ripgrep's
/// `StandardSink::replace` is called by `matched` (no guard) and by `context` (`if
/// searcher.invert_match()`); the walk hopped the type once, gave `matched` no callers,
/// and left out every test that never sets `invert_match` (held-out check, 2026-11-22).
#[test]
fn refs_tests_counts_every_trait_method_of_a_hopped_type() {
    let temp = TempDir::new().unwrap();
    let root = temp.path();
    std::fs::create_dir_all(root.join(".git")).unwrap();
    std::fs::create_dir_all(root.join("src")).unwrap();
    std::fs::write(root.join("src/lib.rs"), "pub mod a;\n").unwrap();
    std::fs::write(
        root.join("src/a.rs"),
        "pub trait Sink { fn matched(&mut self) -> u32; fn context(&mut self) -> u32; }\n\
         pub struct Config { invert: bool }\n\
         pub struct Std { config: Config }\n\
         pub fn leaf() -> u32 { 1 }\n\
         impl Std {\n\
         \x20   pub fn new() -> Std { Std { config: Config { invert: false } } }\n\
         \x20   pub fn invert(&mut self, yes: bool) -> &mut Std { self.config.invert = yes; self }\n\
         \x20   fn replace(&mut self) -> u32 { leaf() }\n\
         }\n\
         impl Sink for Std {\n\
         \x20   fn matched(&mut self) -> u32 {\n\
         \x20       let n = self.replace();\n\
         \x20       n + 1\n\
         \x20   }\n\
         \x20   fn context(&mut self) -> u32 {\n\
         \x20       if self.config.invert {\n\
         \x20           return self.replace();\n\
         \x20       }\n\
         \x20       0\n\
         \x20   }\n\
         }\n\
         pub fn search<S: Sink>(s: &mut S) -> u32 { s.matched() + s.context() }\n\
         #[cfg(test)]\n\
         mod tests {\n\
         \x20   use super::*;\n\
         \x20   #[test]\n\
         \x20   fn plain() { search(&mut Std::new()); }\n\
         \x20   #[test]\n\
         \x20   fn inverted() { search(Std::new().invert(true)); }\n\
         }\n",
    )
    .unwrap();
    let out = rfx(root, &["index", "--quiet"]);
    assert!(out.status.success(), "rfx index failed: {}", stderr(&out));

    let walk = json_out(
        root,
        &["refs", "leaf", "--json", "--at", "src/a.rs:4", "--tests"],
    );
    let kept: Vec<&str> = walk["tests"]["src/a.rs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r[1].as_str().unwrap())
        .collect();
    assert_eq!(kept, ["plain", "inverted"], "{walk}");
    assert!(walk.get("unset").is_none(), "{walk}");
    // The target, not a forwarder taken at its level (`replace`).
    assert_eq!(walk["definition"]["line"], 4, "{walk}");
}

/// A field built from a conditional local needs what the condition needs: ripgrep's
/// `let stats = if self.config.stats || self.config.kind.requires_stats() { … }` is on
/// for `stats(true)` or for `SummaryKind::CountMatches` (`requires_stats` is true for
/// it alone). Held-out check, 2026-11-22: `count_matches` was left out as "needs stats".
#[test]
fn refs_tests_judges_a_field_built_from_a_conditional_local() {
    let temp = TempDir::new().unwrap();
    let root = temp.path();
    std::fs::create_dir_all(root.join(".git")).unwrap();
    std::fs::create_dir_all(root.join("src")).unwrap();
    std::fs::write(root.join("src/lib.rs"), "pub mod a;\n").unwrap();
    std::fs::write(
        root.join("src/a.rs"),
        "pub struct Stats { n: u32 }\n\
         pub fn leaf() -> u32 { 1 }\n\
         pub enum Kind { Count, CountMatches }\n\
         impl Kind {\n\
         \x20   fn requires_stats(&self) -> bool {\n\
         \x20       match *self {\n\
         \x20           Kind::CountMatches => true,\n\
         \x20           Kind::Count => false,\n\
         \x20       }\n\
         \x20   }\n\
         }\n\
         pub struct Config { kind: Kind, stats: bool }\n\
         pub struct Builder { config: Config }\n\
         pub struct Sink { stats: Option<Stats> }\n\
         impl Builder {\n\
         \x20   pub fn new() -> Builder { Builder { config: Config { kind: Kind::Count, stats: false } } }\n\
         \x20   pub fn kind(&mut self, k: Kind) -> &mut Builder { self.config.kind = k; self }\n\
         \x20   pub fn stats(&mut self, yes: bool) -> &mut Builder { self.config.stats = yes; self }\n\
         \x20   pub fn sink(&self) -> Sink {\n\
         \x20       let stats = if self.config.stats || self.config.kind.requires_stats() {\n\
         \x20           Some(Stats { n: 0 })\n\
         \x20       } else {\n\
         \x20           None\n\
         \x20       };\n\
         \x20       Sink { stats }\n\
         \x20   }\n\
         }\n\
         impl Sink {\n\
         \x20   pub fn finish(&mut self) -> u32 {\n\
         \x20       if let Some(ref mut stats) = self.stats {\n\
         \x20           stats.n += 1;\n\
         \x20           return leaf();\n\
         \x20       }\n\
         \x20       0\n\
         \x20   }\n\
         }\n\
         #[cfg(test)]\n\
         mod tests {\n\
         \x20   use super::*;\n\
         \x20   #[test]\n\
         \x20   fn plain() { Builder::new().sink().finish(); }\n\
         \x20   #[test]\n\
         \x20   fn with_stats() { Builder::new().stats(true).sink().finish(); }\n\
         \x20   #[test]\n\
         \x20   fn count_matches() { Builder::new().kind(Kind::CountMatches).sink().finish(); }\n\
         }\n",
    )
    .unwrap();
    let out = rfx(root, &["index", "--quiet"]);
    assert!(out.status.success(), "rfx index failed: {}", stderr(&out));

    let walk = json_out(
        root,
        &["refs", "leaf", "--json", "--at", "src/a.rs:2", "--tests"],
    );
    let kept: Vec<&str> = walk["tests"]["src/a.rs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r[1].as_str().unwrap())
        .collect();
    assert_eq!(kept, ["with_stats", "count_matches"], "{walk}");
    assert_eq!(walk["unset_count"], 1, "{walk}");
    assert_eq!(walk["unset"][0]["needs"], "stats or CountMatches", "{walk}");
}

/// The setter check: a guard that needs a setting on (`unless c.term.is_none()`) leaves
/// out the tests that never set it, or set it to `None`; a function above the guard
/// that sets it before its call keeps its tests.
#[test]
fn refs_tests_leaves_out_tests_that_never_set_what_a_guard_needs() {
    let temp = TempDir::new().unwrap();
    let root = temp.path();
    std::fs::create_dir_all(root.join(".git")).unwrap();
    std::fs::create_dir_all(root.join("src")).unwrap();
    std::fs::write(root.join("src/lib.rs"), "pub mod a;\n").unwrap();
    std::fs::write(
        root.join("src/a.rs"),
        "#[derive(Default)]\n\
         pub struct Cfg { pub term: Option<u8> }\n\
         impl Cfg {\n\
         \x20   pub fn term(mut self, t: Option<u8>) -> Self { self.term = t; self }\n\
         }\n\
         pub fn leaf() -> u32 { 1 }\n\
         pub fn inner(c: &Cfg) -> u32 {\n\
         \x20   if c.term.is_none() {\n\
         \x20       return 0;\n\
         \x20   }\n\
         \x20   leaf()\n\
         }\n\
         pub fn run(c: Cfg) -> u32 { inner(&c) }\n\
         pub fn run_lines() -> u32 { inner(&Cfg { term: Some(b'\\n') }) }\n\
         #[cfg(test)]\n\
         mod tests {\n\
         \x20   use super::*;\n\
         \x20   #[test]\n\
         \x20   fn sets() { run(Cfg::default().term(Some(1))); }\n\
         \x20   #[test]\n\
         \x20   fn sets_none() { run(Cfg::default().term(None)); }\n\
         \x20   #[test]\n\
         \x20   fn never() { run(Cfg::default()); }\n\
         \x20   #[test]\n\
         \x20   fn lines() { run_lines(); }\n\
         }\n",
    )
    .unwrap();
    let out = rfx(root, &["index", "--quiet"]);
    assert!(out.status.success(), "rfx index failed: {}", stderr(&out));

    let walk = json_out(
        root,
        &["refs", "leaf", "--json", "--at", "src/a.rs:6", "--tests"],
    );
    let kept: Vec<&str> = walk["tests"]["src/a.rs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r[1].as_str().unwrap())
        .collect();
    assert_eq!(kept, ["sets", "lines"], "{walk}");
    assert_eq!(walk["unset_count"], 2, "{walk}");
    assert_eq!(walk["unset"][0]["needs"], "term", "{walk}");
    assert_eq!(
        walk["unset"][0]["guard"], "inner 8: unless c.term.is_none()",
        "{walk}"
    );
    assert_eq!(
        walk["unset"][0]["tests"]["src/a.rs"],
        json!([21, 23]),
        "{walk}"
    );

    let out = rfx(root, &["refs", "leaf", "--at", "src/a.rs:6", "--tests"]);
    let text = stdout(&out);
    assert!(text.contains("left out: 2 more tests"), "{text}");
    assert!(
        text.contains("needs term (inner 8: unless c.term.is_none()): 2 tests: src/a.rs 2"),
        "{text}"
    );
}

#[test]
fn refs_tests_keeps_a_test_that_can_reach_the_target_past_the_depth() {
    // `never` and `left` set no `term`, so the short path through `inner` stops them.
    // `never` also calls `p{n}`, and `p{n}` … `p1` reach `leaf` with no guard: the walk
    // lists nothing past `WALK_DEPTH`, but must keep `never`. At 10 calls the levels
    // past the depth find `never`; at 14 they are cut too, and any test may reach the
    // cut function. `q10` … `q1` also reach `leaf`, but nothing calls `q10`: `left`
    // stays out at 10.
    for (n, left_kept) in [(10, false), (14, true)] {
        let temp = TempDir::new().unwrap();
        let root = temp.path();
        std::fs::create_dir_all(root.join(".git")).unwrap();
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(root.join("src/lib.rs"), "pub mod a;\n").unwrap();
        let mut chain = String::new();
        for f in ["p", "q"] {
            let m = if f == "p" { n } else { 10 };
            for i in 1..=m {
                let callee = if i == 1 {
                    "leaf".to_string()
                } else {
                    format!("{f}{}", i - 1)
                };
                chain.push_str(&format!(
                    "pub fn {f}{i}() -> u32 {{\n    println!(\"{i}\");\n    {callee}()\n}}\n"
                ));
            }
        }
        std::fs::write(
            root.join("src/a.rs"),
            format!(
                "#[derive(Default)]\n\
                 pub struct Cfg {{ pub term: Option<u8> }}\n\
                 pub fn leaf() -> u32 {{ 1 }}\n\
                 pub fn inner(c: &Cfg) -> u32 {{\n\
                 \x20   if c.term.is_none() {{\n\
                 \x20       return 0;\n\
                 \x20   }}\n\
                 \x20   leaf()\n\
                 }}\n\
                 pub fn run(c: Cfg) -> u32 {{ inner(&c) }}\n\
                 {chain}\
                 #[cfg(test)]\n\
                 mod tests {{\n\
                 \x20   use super::*;\n\
                 \x20   #[test]\n\
                 \x20   fn sets() {{ run(Cfg {{ term: Some(1) }}); }}\n\
                 \x20   #[test]\n\
                 \x20   fn never() {{ run(Cfg::default()); p{n}(); }}\n\
                 \x20   #[test]\n\
                 \x20   fn left() {{ run(Cfg::default()); }}\n\
                 }}\n"
            ),
        )
        .unwrap();
        let out = rfx(root, &["index", "--quiet"]);
        assert!(out.status.success(), "rfx index failed: {}", stderr(&out));

        let walk = json_out(
            root,
            &["refs", "leaf", "--json", "--at", "src/a.rs:3", "--tests"],
        );
        assert_eq!(walk["stopped"], "depth", "{n}: {walk}");
        let kept: Vec<&str> = walk["tests"]["src/a.rs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r[1].as_str().unwrap())
            .collect();
        let want: &[&str] = if left_kept {
            &["sets", "never", "left"]
        } else {
            &["sets", "never"]
        };
        assert_eq!(kept, want, "{n}: {walk}");
    }
}

/// `rfx analyze` prints its text from the JSON answer MCP gives too
/// (`mcp::analyze_list_result`): each list as a tree and a table, the count on stderr.
#[test]
fn analyze_lists_as_text() {
    let temp = TempDir::new().unwrap();
    let root = temp.path();
    for (path, text) in [
        ("a1.ts", "import { two } from './a2';\n"),
        ("a2.ts", "export const two = 2;\n"),
        ("a3.ts", "import { two } from './a2';\n"),
        ("c1.ts", "import { d } from './c2';\nexport const c = 1;\n"),
        ("c2.ts", "import { c } from './c1';\nexport const d = 1;\n"),
        ("alone.ts", "export const e = 1;\n"),
    ] {
        std::fs::write(root.join(path), text).unwrap();
    }
    const LEFT_OUT: &str = " (1 component(s) excluded by size filter 2-3; use \
                            --min-island-size/--max-island-size to adjust)";
    let islands_end = format!("\nFound 2 island(s){LEFT_OUT}\n");
    let islands_page_2 = format!("\nShowing 1/2 islands{LEFT_OUT}\n");
    let islands_none = format!("No islands at offset 9{LEFT_OUT}\n");
    let islands_count = format!("Found 2 islands{LEFT_OUT}\n");
    let page_end = "\nFound 1 unused files (3 total)\nUse --limit and --offset to paginate\n";
    // The arguments after `analyze`, stdout, stderr.
    #[rustfmt::skip]
    let cases: &[(&str, &str, &str)] = &[
        ("--circular", "Circular Dependencies Found:\n\nCycle 1:\n  → c1.ts\n  → c2.ts\n  → c1.ts (cycle completes)\n", "\nFound 1 cycles\n"),
        ("--circular --format table", "Cycle  Files in Cycle\n-----  --------------\n1      c1.ts → c2.ts\n", "\nFound 1 cycles\n"),
        ("--hotspots", "Hotspots (Most-Imported Files):\n  1. a2.ts (2 imports)\n", "\nFound 1 hotspots\n"),
        ("--hotspots --format table", "Rank  Imports  File\n----  -------  ----\n1     2        a2.ts\n", "\nFound 1 hotspots\n"),
        ("--unused --limit 1 --offset 1", "Unused Files (No Incoming Dependencies):\n  1. a3.ts\n", page_end),
        ("--unused --format table --limit 1", "Path\n----\na1.ts\n", page_end),
        ("--islands", "Islands (Disconnected Components):\n\nIsland 1 (3 files):\n  ├─ a1.ts\n  ├─ a2.ts\n  ├─ a3.ts\n\nIsland 2 (2 files):\n  ├─ c1.ts\n  ├─ c2.ts\n", &islands_end),
        ("--islands --format table --sort asc", "Island  Size  Files\n------  ----  -----\n1       2     c1.ts, c2.ts\n2       3     a1.ts, a2.ts, a3.ts\n", &islands_end),
        ("--islands --offset 1", "Islands (Disconnected Components):\n\nIsland 2 (2 files):\n  ├─ c1.ts\n  ├─ c2.ts\n", &islands_page_2),
        ("--islands --offset 9", &islands_none, ""),
        ("--islands --count", &islands_count, ""),
        ("--hotspots --min-dependents 9", "No hotspots found.\n", ""),
        ("--circular --offset 9", "No circular dependencies found at offset 9.\n", ""),
    ];
    let out = rfx(root, &["index", "--quiet"]);
    assert!(out.status.success(), "{}", stderr(&out));
    for (args, want_out, want_err) in cases {
        let args: Vec<&str> = std::iter::once("analyze").chain(args.split(' ')).collect();
        let out = rfx(root, &args);
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert_eq!(
            (stdout.as_ref(), stderr(&out).as_str()),
            (*want_out, *want_err),
            "rfx {args:?}"
        );
    }
    let out = rfx(root, &["analyze", "--unused", "--sort", "size"]);
    assert!(
        !out.status.success() && stderr(&out).contains("Invalid sort order 'size'"),
        "{}",
        stderr(&out)
    );
}

/// `rfx analyze --glob` / `--exclude` were accepted and ignored: the answer was the
/// whole graph's.
#[test]
fn analyze_reads_its_path_filters() {
    let temp = TempDir::new().unwrap();
    let root = temp.path();
    for (path, text) in [
        ("src/a.ts", "import { b } from '../lib/b';\n"),
        (
            "src/c.ts",
            "import { b } from '../lib/b';\nimport { d } from '../lib/d';\nexport const c = 1;\n",
        ),
        ("lib/b.ts", "export const b = 1;\n"),
        (
            "lib/d.ts",
            "import { c } from '../src/c';\nexport const d = 1;\n",
        ),
        (
            "tools/x.ts",
            "import { y } from './y';\nimport { g } from '../gen/g_generated';\n",
        ),
        ("tools/w.ts", "import { g } from '../gen/g_generated';\n"),
        // A generated file is no node of the graph, but imports reach it
        ("gen/g_generated.ts", "export const g = 1;\n"),
        ("tools/y.ts", "export const y = 1;\n"),
        ("notes/n.md", "text\n"),
    ] {
        let path = root.join(path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }
    let out = rfx(root, &["index", "--quiet"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let run = |args: &str| {
        let args: Vec<&str> = ["analyze", "--json"]
            .into_iter()
            .chain(args.split(' '))
            .collect();
        let out = rfx(root, &args);
        assert!(out.status.success(), "{args:?}: {}", stderr(&out));
        serde_json::from_slice::<Value>(&out.stdout).unwrap()
    };

    let cycle = json!([{"paths": ["lib/d.ts", "src/c.ts"]}]);
    let sorted = |mut v: Value| {
        for row in v.as_array_mut().unwrap() {
            row["paths"]
                .as_array_mut()
                .unwrap()
                .sort_by_key(|p| p.to_string());
        }
        v
    };
    for (args, want) in [
        ("--unused", json!(["src/a.ts", "tools/w.ts", "tools/x.ts"])),
        ("--unused --glob src/**", json!(["src/a.ts"])),
        (
            "--unused --exclude src/**",
            json!(["tools/w.ts", "tools/x.ts"]),
        ),
        ("--unused --glob *.ts --exclude tools/", json!(["src/a.ts"])),
        // The count of the whole graph: both importers are outside lib/
        (
            "--hotspots --glob lib/**",
            json!([{"path": "lib/b.ts", "import_count": 2}]),
        ),
        (
            "--hotspots --exclude lib/**",
            json!([{"path": "gen/g_generated.ts", "import_count": 2}]),
        ),
        ("--hotspots --glob tools/**", json!([])),
    ] {
        assert_eq!(run(args)["results"], want, "{args}");
    }
    // One file is enough, and the cycle is whole
    for args in ["--circular --glob src/**", "--circular --exclude src/**"] {
        assert_eq!(sorted(run(args)["results"].clone()), cycle, "{args}");
    }
    assert_eq!(run("--circular --glob tools/**")["results"], json!([]));
    let mut islands = run("--islands --glob tools/**");
    islands["results"] = sorted(islands["results"].clone());
    assert_eq!(
        islands["results"][0]["paths"],
        json!([
            "gen/g_generated.ts",
            "tools/w.ts",
            "tools/x.ts",
            "tools/y.ts"
        ])
    );
    assert_eq!(islands["pagination"]["total"], 1);
    // The size filter counts only the islands the patterns ask for
    assert!(islands.get("filter").is_none(), "{islands}");

    // A zero the patterns caused says so, in every form
    for args in [
        "--unused --glob crates/**",
        "--unused --glob notes/**",
        "--unused --count --glob crates/**",
        "--islands --exclude *.ts",
    ] {
        assert!(
            run(args)["hint"]
                .as_str()
                .is_some_and(|h| h.contains("import graph")),
            "{args}"
        );
    }
    assert!(run("--hotspots --glob tools/**").get("hint").is_none());
    let text = rfx(root, &["analyze", "--unused", "--glob", "crates/**"]);
    assert!(
        stderr(&text).contains("Hint: No file of the import graph"),
        "{}",
        stderr(&text)
    );

    for refused in [
        &["analyze", "--glob", "src/**"][..],
        &["analyze", "--exclude", "src/**"],
        &["analyze", "--unused", "--glob", "a{b"],
        &["analyze", "--format", "xml"],
        &["analyze", "--unused", "--limit", "0", "--format", "xml"],
        &["deps", "src/a.ts", "--format", "xml"],
        &["analyze", "--unused", "--force"],
    ] {
        assert!(!rfx(root, refused).status.success(), "{refused:?}");
    }
    let summary = rfx(root, &["analyze", "--format", "json"]);
    assert!(serde_json::from_slice::<Value>(&summary.stdout).is_ok());
}

/// `rfx impact` takes a line inside the function, and gives the uses outside tests with
/// their callers, then the tests and the chain from each.
#[test]
fn impact_lists_uses_and_tests() {
    let temp = indexed_fixture();
    let root = temp.path();
    std::fs::write(
        root.join("src/check.rs"),
        "#[test]\nfn gamma_runs() {\n    crate::util::gamma();\n}\n",
    )
    .unwrap();
    // `alpha` is on line 3; line 4 is its body.
    let out = rfx(root, &["impact", "src/lib.rs:4"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let text = stdout(&out);
    assert!(text.starts_with("alpha  src/lib.rs:3\n"), "{text}");
    assert!(text.contains("src/util.rs:6  [in gamma]"), "{text}");
    assert!(
        text.contains("via gamma src/util.rs:5 -> alpha\n  src/check.rs: 2 gamma_runs\n"),
        "{text}"
    );
    let out = rfx(root, &["impact", "src/lib.rs:3", "--json"]);
    let json: Value = serde_json::from_str(&stdout(&out)).unwrap();
    assert_eq!(json["status"], "fresh", "{json}");
    assert_eq!(json["tests"]["test_count"], 1, "{json}");
    assert_eq!(json["uses"]["definition"]["symbol"], "alpha", "{json}");
    let out = rfx(root, &["impact", "src/lib.rs:1"]);
    assert!(!out.status.success());
    assert!(
        stderr(&out).contains("no function at src/lib.rs:1"),
        "{}",
        stderr(&out)
    );
}
