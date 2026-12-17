//! `stats()` counts the files the index holds, whatever branch git is on now.
//!
//! Through 2.8.3 it counted the rows of the branch git named. A repository with no
//! commit has none: the index files its rows under `_default`, since git names no
//! commit. Nor has a branch no run wrote rows for while the index is fresh: after the
//! first commit, or after `git checkout -b` (same tree, nothing to update). So
//! `rfx stats` said 0 files, and `analyze` (islands of at most half the file count)
//! listed no island.

use serde_json::Value;
use std::path::Path;
use std::process::Command;
use tempfile::TempDir;

const RFX: &str = env!("CARGO_BIN_EXE_rfx");

fn git(root: &Path, args: &[&str]) {
    let out = Command::new("git")
        .arg("-C")
        .arg(root)
        .args(["-c", "user.email=t@example.com", "-c", "user.name=T"])
        .args(args)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "git {args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn rfx_json(root: &Path, args: &[&str]) -> Value {
    let out = Command::new(RFX)
        .current_dir(root)
        .args(args)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "rfx {args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap_or_else(|e| {
        panic!(
            "rfx {args:?}: {e}: {}",
            String::from_utf8_lossy(&out.stdout)
        )
    })
}

/// Two TypeScript islands (`a1 → a2`, `b1 → b2`) and a README: 5 files. A git
/// repository with no commit, indexed.
fn no_commit_repo() -> TempDir {
    let temp = TempDir::new().unwrap();
    let root = temp.path();
    git(root, &["init", "-q"]);
    let files = [
        (
            "a1.ts",
            "import { two } from './a2';\nexport const one = two;\n",
        ),
        ("a2.ts", "export const two = 2;\n"),
        ("b1.ts", "import { b } from './b2';\nexport const a = b;\n"),
        ("b2.ts", "export const b = 1;\n"),
        ("README.md", "Two islands.\n"),
    ];
    for (path, text) in files {
        std::fs::write(root.join(path), text).unwrap();
    }
    let out = Command::new(RFX)
        .current_dir(root)
        .args(["index", "--quiet"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "rfx index: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    temp
}

/// `rfx stats --json`: the total and the sum of the per-language counts.
fn counts(root: &Path) -> (u64, u64) {
    let stats = rfx_json(root, &["stats", "--json"]);
    assert_eq!(stats["status"], "fresh", "{stats}");
    let by_language: u64 = stats["files_by_language"]
        .as_object()
        .unwrap()
        .values()
        .map(|n| n.as_u64().unwrap())
        .sum();
    (stats["total_files"].as_u64().unwrap(), by_language)
}

fn islands(root: &Path) -> u64 {
    rfx_json(root, &["analyze", "--islands", "--json"])["pagination"]["total"]
        .as_u64()
        .unwrap()
}

#[test]
fn a_repository_with_no_commit_counts_its_files() {
    let temp = no_commit_repo();
    assert_eq!(counts(temp.path()), (5, 5));
    assert_eq!(islands(temp.path()), 2);
}

#[test]
fn the_first_commit_keeps_the_count() {
    let temp = no_commit_repo();
    let root = temp.path();
    git(root, &["add", "-A"]);
    git(root, &["commit", "-qm", "first"]);
    assert_eq!(counts(root), (5, 5));
    assert_eq!(islands(root), 2);
}

#[test]
fn a_new_branch_on_the_same_tree_keeps_the_count() {
    let temp = no_commit_repo();
    let root = temp.path();
    git(root, &["add", "-A"]);
    git(root, &["commit", "-qm", "first"]);
    let out = Command::new(RFX)
        .current_dir(root)
        .args(["index", "--quiet"])
        .output()
        .unwrap();
    assert!(out.status.success());
    assert_eq!(counts(root), (5, 5));
    git(root, &["checkout", "-q", "-b", "feature"]);
    assert_eq!(counts(root), (5, 5));
    assert_eq!(islands(root), 2);
}

/// `rfx stats` names the branch of a repository with no commit, and warns only
/// when the index is stale (it said "Branch not indexed" on a fresh index).
#[test]
fn the_text_names_the_branch_and_the_count() {
    let temp = no_commit_repo();
    let root = temp.path();
    let text = |root: &Path| {
        let out = Command::new(RFX)
            .current_dir(root)
            .arg("stats")
            .output()
            .unwrap();
        assert!(out.status.success());
        String::from_utf8(out.stdout).unwrap()
    };
    let before = text(root);
    assert!(before.contains(" (no commit yet)\n"), "{before}");
    assert!(before.contains("Files indexed:  5\n"), "{before}");
    assert!(!before.contains("⚠️"), "{before}");

    git(root, &["add", "-A"]);
    git(root, &["commit", "-qm", "first"]);
    git(root, &["checkout", "-q", "-b", "feature"]);
    let after = text(root);
    assert!(after.contains("Branch:         feature@"), "{after}");
    assert!(after.contains("Files indexed:  5\n"), "{after}");
    assert!(!after.contains("⚠️"), "{after}");

    std::fs::write(root.join("c.ts"), "export const c = 3;\n").unwrap();
    let stale = Command::new(RFX)
        .current_dir(root)
        .args(["--no-update", "stats"])
        .output()
        .unwrap();
    let stale = String::from_utf8(stale.stdout).unwrap();
    assert!(
        stale.contains("⚠️  Files changed since the index was built"),
        "{stale}"
    );
}
