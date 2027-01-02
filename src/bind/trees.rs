//! Parsed files kept across calls by `rfx mcp`.
//!
//! `find_references` names the caller of every use ([`super::enclosing_fns`]): one
//! tree-sitter parse per file that holds a use, 1.2 ms for a 16 KB Rust file
//! (2026-12-12). An agent asks about the same files again and again, so the server
//! keeps the trees it parsed, keyed by the file's bytes (blake3): an edited file has
//! other bytes and is parsed again, so the answer is the one a fresh parse gives.
//!
//! Off unless [`keep_parsed_files`] turns it on: the one-shot CLI would hold trees
//! it never reads again. Bounded by the memory its trees and their indexes can take,
//! estimated ([`CAP_BYTES`]), least recently used out first. Shared by every thread
//! (rayon parses files in parallel).

use super::up::Indexed;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, OnceLock};

/// A parsed file: the text the tree was parsed from (Rust's parse rewrites item macros
/// to spaces first) and its tree.
pub(crate) type Parsed = Arc<Code>;

pub(crate) struct Code {
    pub src: String,
    pub tree: Indexed,
    /// `rust::imported_root`: each name a `use` line imports → its path's first segment.
    pub imports: OnceLock<HashMap<String, String>>,
}

/// Which parse made a tree: the same bytes give another tree under another parse.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Kind {
    /// `rust::parse_items`: item-level brace macros opened.
    RustItems,
    /// `rust::parse_flat`: expression macros opened too.
    RustFlat,
    /// `Table::parse` by the table of a language (`Language as u8`): the grammar
    /// follows the language and the path.
    Table(u8),
}

/// The bytes a tree takes per byte of its text, near the most measured: 22–35 on the
/// files of 7 efficacy corpora (RSS, 2026-12-13).
const TREE_PER_BYTE: usize = 34;

/// The most memory kept, estimated: 92 MiB, the trees of 2 MiB of text (what the cap
/// on the text alone kept, 128 Rust files of 16 KB) and their indexes at 12 B a byte,
/// the median measured (8–16).
const CAP_BYTES: usize = (TREE_PER_BYTE + 12) * (2 << 20);

/// The cap while a tests walk runs: the trees of about 12 MiB of text. A walk binds
/// the same files at every function it visits, and an LRU smaller than the files it
/// goes round is no cache: without it, one walk on Reflex's own code parsed for 45 of
/// its 56 s (2.8.4, 2027-01-02).
const WALK_CAP_BYTES: usize = (TREE_PER_BYTE + 12) * (12 << 20);

/// What a kept file can take: its tree, and the index of the tree that climbs build
/// once they add up (`up::Indexed::index_bytes`, 48 B a node), counted before it is
/// built. Counting the text alone held up to ~30 MiB of indexes beyond the cap.
/// Counting an index once built (tried 2026-12-13) let trees go to make room for it,
/// and a session that asked about the same files again parsed them again: RSS
/// 113 → 137 MiB over 800 `find_references` calls on tokio, each round 15 % slower.
fn cost(p: &Parsed) -> usize {
    p.src.len() * TREE_PER_BYTE + p.tree.index_bytes()
}

static ON: AtomicBool = AtomicBool::new(false);
static WALKS: AtomicUsize = AtomicUsize::new(0);
static CACHE: LazyLock<Mutex<Cache>> = LazyLock::new(Mutex::default);

/// Keeps parsed files, under the larger cap, until it drops.
pub(crate) struct Walk;

pub(crate) fn keep_for_walk() -> Walk {
    WALKS.fetch_add(1, Ordering::SeqCst);
    lock().cap = WALK_CAP_BYTES;
    Walk
}

impl Drop for Walk {
    fn drop(&mut self) {
        let mut c = lock();
        if WALKS.fetch_sub(1, Ordering::SeqCst) > 1 {
            return;
        }
        if ON.load(Ordering::Relaxed) {
            c.cap = CAP_BYTES;
            c.trim();
        } else {
            *c = Cache::default();
        }
    }
}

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
    let code = |(src, tree)| {
        Arc::new(Code {
            src,
            tree,
            imports: OnceLock::new(),
        })
    };
    if !ON.load(Ordering::Relaxed) && WALKS.load(Ordering::SeqCst) == 0 {
        return parse(src).map(code);
    }
    let key = Key {
        kind,
        path: path.to_string(),
        hash: *blake3::hash(src.as_bytes()).as_bytes(),
    };
    if let Some(p) = lock().get(&key) {
        return Some(p);
    }
    let p = code(parse(src)?);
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
struct Cache {
    files: HashMap<Key, (u64, Parsed)>,
    order: BTreeMap<u64, Key>,
    tick: u64,
    /// The [`cost`] of the files kept.
    bytes: usize,
    cap: usize,
}

impl Default for Cache {
    fn default() -> Self {
        Cache {
            files: HashMap::new(),
            order: BTreeMap::new(),
            tick: 0,
            bytes: 0,
            cap: CAP_BYTES,
        }
    }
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
        let size = cost(&p);
        if size > self.cap {
            return;
        }
        self.tick += 1;
        if let Some((old, prev)) = self.files.insert(key.clone(), (self.tick, p)) {
            self.order.remove(&old);
            self.bytes -= cost(&prev);
        }
        self.order.insert(self.tick, key);
        self.bytes += size;
        self.trim();
    }

    fn trim(&mut self) {
        while self.bytes > self.cap
            && let Some((_, k)) = self.order.pop_first()
        {
            if let Some((_, p)) = self.files.remove(&k) {
                self.bytes -= cost(&p);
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

    fn code(src: &str) -> Parsed {
        let (src, tree) = tree(src);
        Arc::new(Code {
            src,
            tree,
            imports: OnceLock::new(),
        })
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
        let src = "fn f() { g(1) }\n".repeat(20);
        let one = cost(&code(&src));
        let mut c = Cache {
            cap: 2 * one + one / 2,
            ..Cache::default()
        };
        c.put(key("a", 1), code(&src));
        c.put(key("b", 2), code(&src));
        assert!(c.get(&key("a", 1)).is_some());
        c.put(key("c", 3), code(&src));
        assert!(c.get(&key("b", 2)).is_none(), "b was used least recently");
        assert!(c.get(&key("a", 1)).is_some());
        assert!(c.get(&key("c", 3)).is_some());
        assert_eq!(c.bytes, 2 * one);
        assert_eq!(c.files.len(), c.order.len());
    }

    /// A tree is counted with the index its climbs may build, before it has one, so
    /// the cap still holds once they build it.
    #[test]
    fn a_tree_counts_its_index_before_it_is_built() {
        let src = "fn f() { g(1) }\n".repeat(20);
        let p = code(&src);
        let mut c = Cache::default();
        c.put(key("a", 1), p.clone());
        let index = crate::bind::up::build_index(&p.tree);
        assert!(index > 0);
        assert_eq!(c.bytes, src.len() * TREE_PER_BYTE + index);
    }
}
