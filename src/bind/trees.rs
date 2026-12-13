//! Parsed files kept across calls by `rfx mcp`.
//!
//! `find_references` names the caller of every use ([`super::enclosing_fns`]): one
//! tree-sitter parse per file that holds a use, 1.2 ms for a 16 KB Rust file
//! (2026-12-12). An agent asks about the same files again and again, so the server
//! keeps the trees it parsed, keyed by the file's bytes (blake3): an edited file has
//! other bytes and is parsed again, so the answer is the one a fresh parse gives.
//!
//! Off unless [`keep_parsed_files`] turns it on: the one-shot CLI would hold trees
//! it never reads again. Bounded by the source text it holds ([`CAP_BYTES`]), least
//! recently used out first. Shared by every thread (rayon parses files in parallel).

use super::up::Indexed;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};

/// A parsed file: the text the tree was parsed from (Rust's parse rewrites item macros
/// to spaces first) and its tree.
pub(crate) type Parsed = Arc<(String, Indexed)>;

/// Which parse made a tree: the same bytes give another tree under another parse.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Kind {
    /// `rust::parse_items`: item-level brace macros opened.
    RustItems,
    /// `Table::parse` by the table of a language (`Language as u8`): the grammar
    /// follows the language and the path.
    Table(u8),
}

/// The most source text kept. A tree takes about 34× its text in memory (300 Rust
/// files of 16 KB: +157 MiB RSS, 2026-12-12), so about 70 MiB in all: 128 such files.
const CAP_BYTES: usize = 2 << 20;

static ON: AtomicBool = AtomicBool::new(false);
static CACHE: LazyLock<Mutex<Cache>> = LazyLock::new(Mutex::default);

/// Keep parsed files across calls (`rfx mcp`), or stop and drop the ones kept.
pub fn keep_parsed_files(on: bool) {
    ON.store(on, Ordering::Relaxed);
    if !on {
        *lock() = Cache::default();
    }
}

/// `src` (the text of `path`) parsed by `parse`, from the kept trees when the same
/// bytes were parsed the same way before. None: `parse` gave none (not kept).
pub(crate) fn parsed(
    kind: Kind,
    path: &str,
    src: String,
    parse: impl FnOnce(String) -> Option<(String, Indexed)>,
) -> Option<Parsed> {
    if !ON.load(Ordering::Relaxed) {
        return parse(src).map(Arc::new);
    }
    let key = Key {
        kind,
        path: path.to_string(),
        hash: *blake3::hash(src.as_bytes()).as_bytes(),
    };
    if let Some(p) = lock().get(&key) {
        return Some(p);
    }
    let p = Arc::new(parse(src)?);
    lock().put(key, p.clone());
    Some(p)
}

fn lock() -> MutexGuard<'static, Cache> {
    CACHE.lock().unwrap_or_else(|e| e.into_inner())
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct Key {
    kind: Kind,
    /// The grammar of a [`Kind::Table`] parse follows the path (`.tsx`).
    path: String,
    hash: [u8; 32],
}

/// Trees by key, with the tick of their last use; `order` is the same entries by tick.
#[derive(Default)]
struct Cache {
    files: HashMap<Key, (u64, Parsed)>,
    order: BTreeMap<u64, Key>,
    tick: u64,
    bytes: usize,
}

impl Cache {
    fn get(&mut self, key: &Key) -> Option<Parsed> {
        self.tick += 1;
        let (t, p) = self.files.get_mut(key)?;
        let old = std::mem::replace(t, self.tick);
        let p = p.clone();
        if let Some(k) = self.order.remove(&old) {
            self.order.insert(self.tick, k);
        }
        Some(p)
    }

    fn put(&mut self, key: Key, p: Parsed) {
        let size = p.0.len();
        if size > CAP_BYTES {
            return;
        }
        self.tick += 1;
        if let Some((old, prev)) = self.files.insert(key.clone(), (self.tick, p)) {
            self.order.remove(&old);
            self.bytes -= prev.0.len();
        }
        self.order.insert(self.tick, key);
        self.bytes += size;
        while self.bytes > CAP_BYTES
            && let Some((_, k)) = self.order.pop_first()
        {
            if let Some((_, p)) = self.files.remove(&k) {
                self.bytes -= p.0.len();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bind::up::ParseIndexed;

    fn tree(src: &str) -> (String, Indexed) {
        let mut p = tree_sitter::Parser::new();
        p.set_language(&tree_sitter_rust::LANGUAGE.into()).unwrap();
        (src.to_string(), p.parse_indexed(src).unwrap())
    }

    fn key(path: &str, n: u8) -> Key {
        Key {
            kind: Kind::Table(0),
            path: path.into(),
            hash: [n; 32],
        }
    }

    /// The cache on: a file edited between two calls (same size, so the same length
    /// and, within the file system's clock, maybe the same mtime) gives the new answer,
    /// and the old bytes again give the old one.
    #[test]
    fn an_edited_file_gives_the_answer_of_a_fresh_parse() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let callers = |path: &str, line: usize| {
            super::super::enclosing_fns(root, "target", &[(path.to_string(), line)])[0]
                .caller
                .clone()
        };
        let rust = |f: &str| format!("fn {f}() {{\n    target();\n}}\n");
        let go = |f: &str| format!("package a\n\nfunc {f}() {{\n\ttarget()\n}}\n");
        keep_parsed_files(true);
        for (path, line, text) in [
            ("a.rs", 2, &rust as &dyn Fn(&str) -> String),
            ("a.go", 4, &go),
        ] {
            for f in ["alpha", "gamma", "alpha"] {
                std::fs::write(root.join(path), text(f)).unwrap();
                assert_eq!(callers(path, line).as_deref(), Some(f), "{path}");
                assert_eq!(callers(path, line).as_deref(), Some(f), "{path}, kept");
            }
        }
        // The second call with the same bytes does not parse.
        let src = rust("alpha");
        let a = parsed(Kind::RustItems, "b.rs", src.clone(), |s| Some(tree(&s))).unwrap();
        let b = parsed(Kind::RustItems, "b.rs", src, |_| unreachable!()).unwrap();
        assert!(Arc::ptr_eq(&a, &b));
        keep_parsed_files(false);
    }

    #[test]
    fn the_least_recently_used_tree_goes_first_past_the_cap() {
        let mut c = Cache::default();
        let big = "x".repeat(CAP_BYTES / 2 - 1);
        c.put(key("a", 1), Arc::new(tree(&big)));
        c.put(key("b", 2), Arc::new(tree(&big)));
        assert!(c.get(&key("a", 1)).is_some());
        c.put(key("c", 3), Arc::new(tree(&big)));
        assert!(c.get(&key("b", 2)).is_none(), "b was used least recently");
        assert!(c.get(&key("a", 1)).is_some());
        assert!(c.get(&key("c", 3)).is_some());
        assert_eq!(c.bytes, 2 * big.len());
        assert_eq!(c.files.len(), c.order.len());
    }
}
