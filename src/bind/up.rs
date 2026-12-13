//! Climbing a tree in time linear in its depth.
//!
//! `Node::parent` walks down from the root on every call (tree-sitter 0.26,
//! `ts_node_parent`), so a loop that climbs `d` levels with it costs `d²` steps. A
//! call nested 20,000 deep took `find_references` over 5 minutes (2.6.0, 2026-12-12).
//! The sibling steps cost the same: `ts_node__prev_sibling` and `ts_node__next_sibling`
//! start with `ts_node_parent`. `rfx refs target --at F:L` on a file 4,000 deep took
//! up to 66 s (release, Rust; C++ 12 s; 2.7.0, 2026-12-13).
//!
//! Two ways out, both here:
//! - [`up`] walks down once and returns the whole path; a climb iterates it.
//! - [`Climb`] (`n.up()`, `n.prev_sib()`, `n.next_sib()`, `n.prev_named_sib()`): the
//!   parent and siblings of a node of a tree made by [`ParseIndexed`]. The first steps
//!   walk down from the root as tree-sitter does, and count what the walks cost; once
//!   that reaches four times the tree's node count, an index of the tree is built (one
//!   cursor walk, 48 bytes a node) and every later step reads it. A tree that is climbed a little (a symbol
//!   extraction, a parse the Rust binder throws away) never pays for an index; one
//!   that is climbed a lot pays once. Each answer is tree-sitter's (checked node by
//!   node on 13 grammars, `tests::steps_match`).
//!
//! `clippy.toml` refuses `Node::parent`, the four sibling calls and `Parser::parse`
//! (use [`ParseIndexed`]) everywhere else: the slow climb cannot come back by a new
//! call.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ops::Deref;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, OnceLock, RwLock};
use tree_sitter::ffi::TSNode;
use tree_sitter::{Node, Parser, Tree};

/// `n` and each node above it: `n` first, the root last. One walk down from `root`.
pub(crate) fn up<'t>(root: Node<'t>, n: Node<'t>) -> Vec<Node<'t>> {
    let mut path = vec![root];
    let mut cur = root;
    while cur != n {
        // The child that holds `n`, or `n` itself.
        let Some(next) = cur.child_with_descendant(n) else {
            break;
        };
        path.push(next);
        cur = next;
    }
    path.reverse();
    path
}

/// [`up`] from the smallest node at byte `a` (`descendant_for_byte_range(a, a)`).
pub(crate) fn up_from_byte(tree: &Tree, a: usize) -> Vec<Node<'_>> {
    let root = tree.root_node();
    root.descendant_for_byte_range(a, a)
        .map_or_else(Vec::new, |n| up(root, n))
}

/// `Parser::parse` as a tree whose climbs and sibling steps ([`Climb`]) do not walk
/// down from the root.
pub(crate) trait ParseIndexed {
    /// `text` parsed (no old tree), registered for [`Climb`].
    fn parse_indexed(&mut self, text: impl AsRef<[u8]>) -> Option<Indexed>;
}

impl ParseIndexed for Parser {
    #[expect(
        clippy::disallowed_methods,
        reason = "the one place a tree is parsed: it is registered for Climb here"
    )]
    fn parse_indexed(&mut self, text: impl AsRef<[u8]>) -> Option<Indexed> {
        self.parse(text, None).map(Indexed::new)
    }
}

/// A parsed tree, registered so that [`Climb`] finds its index from any of its nodes.
/// Derefs to the [`Tree`].
pub(crate) struct Indexed {
    tree: Tree,
    entry: Arc<Entry>,
}

impl Indexed {
    fn new(tree: Tree) -> Self {
        let root = tree.root_node().into_raw();
        let entry = Arc::new(Entry {
            root: Raw(root),
            alive: AtomicBool::new(true),
            work: AtomicU64::new(0),
            budget: tree.root_node().descendant_count() as u64 * BUDGET_PER_NODE,
            index: OnceLock::new(),
        });
        write_trees().insert(root.tree as usize, entry.clone());
        Indexed { tree, entry }
    }

    /// The bytes the tree's index takes once its climbs build one: 48 a node. A holder
    /// of trees counts it from the start (`super::trees`).
    pub(crate) fn index_bytes(&self) -> usize {
        self.tree.root_node().descendant_count() * INDEX_BYTES_PER_NODE
    }
}

/// What [`Index`] stores per node: the node, its start, its three links.
const INDEX_BYTES_PER_NODE: usize =
    std::mem::size_of::<Raw>() + std::mem::size_of::<u32>() + std::mem::size_of::<[u32; 3]>();

impl Deref for Indexed {
    type Target = Tree;
    fn deref(&self) -> &Tree {
        &self.tree
    }
}

impl std::fmt::Debug for Indexed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.tree.fmt(f)
    }
}

impl Drop for Indexed {
    /// Unregister before the tree is freed: a later tree at the same address must not
    /// find this index.
    fn drop(&mut self) {
        self.entry.alive.store(false, Ordering::Release);
        let key = self.entry.root.0.tree as usize;
        {
            let mut trees = write_trees();
            if trees.get(&key).is_some_and(|e| Arc::ptr_eq(e, &self.entry)) {
                trees.remove(&key);
            }
        }
        // This thread's last tree is most often this one: let its index go now.
        let _ = LAST.try_with(|l| {
            if let Ok(mut l) = l.try_borrow_mut()
                && l.as_ref().is_some_and(|(k, _)| *k == key)
            {
                *l = None;
            }
        });
    }
}

/// The parent and siblings of a node, without tree-sitter's walk down from the root
/// (see the module doc). Each answer is the tree-sitter call's.
pub(crate) trait Climb<'t> {
    /// `Node::parent`.
    fn up(&self) -> Option<Node<'t>>;
    /// `Node::prev_sibling`.
    fn prev_sib(&self) -> Option<Node<'t>>;
    /// `Node::next_sibling`.
    fn next_sib(&self) -> Option<Node<'t>>;
    /// `Node::prev_named_sibling`.
    fn prev_named_sib(&self) -> Option<Node<'t>>;
}

impl<'t> Climb<'t> for Node<'t> {
    fn up(&self) -> Option<Node<'t>> {
        step(*self, Step::Parent)
    }
    fn prev_sib(&self) -> Option<Node<'t>> {
        step(*self, Step::Prev)
    }
    fn next_sib(&self) -> Option<Node<'t>> {
        step(*self, Step::Next)
    }
    fn prev_named_sib(&self) -> Option<Node<'t>> {
        step(*self, Step::PrevNamed)
    }
}

/// tree-sitter's call for `s`: for a tree [`ParseIndexed`] did not make, and the cases
/// the index leaves to it.
#[expect(
    clippy::disallowed_methods,
    reason = "the calls Climb stands for, where it has no faster answer"
)]
fn tree_sitter_step<'t>(n: Node<'t>, s: Step) -> Option<Node<'t>> {
    match s {
        Step::Parent => n.parent(),
        Step::Prev => n.prev_sibling(),
        Step::Next => n.next_sibling(),
        Step::PrevNamed => n.prev_named_sibling(),
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Step {
    Parent,
    Prev,
    Next,
    PrevNamed,
}

/// A node as tree-sitter's C library holds it: plain data, pointers into a tree that
/// is never written after the parse (tree-sitter's `Tree` is `Send + Sync`).
#[derive(Clone, Copy)]
struct Raw(TSNode);
// SAFETY: a `TSNode` is read-only data about an immutable tree; it is only turned
// back into a `Node` while that tree is alive (see `step`).
unsafe impl Send for Raw {}
// SAFETY: as above.
unsafe impl Sync for Raw {}

/// One registered tree.
struct Entry {
    /// Its root; `root.0.tree` is the tree's address, the registry's key.
    root: Raw,
    /// False from the moment its [`Indexed`] starts to drop.
    alive: AtomicBool,
    /// What the steps before the index cost: the levels walked down from the root,
    /// and half the children at each (a level's walk stops at the child that holds
    /// the node).
    work: AtomicU64,
    /// The work past which the index is built ([`BUDGET_PER_NODE`] per node).
    budget: u64,
    index: OnceLock<Index>,
}

/// The work ([`Entry::work`]) a tree's walks may cost, per node of the tree, before
/// its index is built. Measured on the tests walk (2026-12-13, release): ¼ per node
/// built indexes for trees the Rust binder parses and drops (tokio, ripgrep: +1–7 %
/// against no index), 1 per node +0–4 %; 4 is level with no index there and keeps
/// the Java walk's gain (jsoup `Token.name`: 12.4 → 8.8 s). A fixed 64 steps per
/// tree cost the Rust walks +2–10 %.
const BUDGET_PER_NODE: u64 = 4;

/// `u32::MAX`: no such node.
const NONE: u32 = u32::MAX;

/// Every node of a tree, in a cursor's preorder, with its parent and siblings.
struct Index {
    nodes: Vec<Raw>,
    /// The start byte of `nodes[i]`. Preorder is document order, so it never goes
    /// down: a node is found by a binary search on its start, then its subtree.
    starts: Vec<u32>,
    /// `[parent, prev, next]` of `nodes[i]` (positions in `nodes`).
    links: Vec<[u32; 3]>,
    /// The tree has an error node. tree-sitter's `next_sibling` then misses some
    /// tokens right after a node (`ident` `;`: None), so `next_sib` takes its call.
    has_error: bool,
}

impl Index {
    /// One cursor walk of the tree under `root`. The cursor goes through the same
    /// nodes as tree-sitter's children: hidden nodes are skipped, their children
    /// taken in their place.
    fn build(root: Node<'_>) -> Index {
        let n = root.descendant_count();
        let mut nodes = Vec::with_capacity(n);
        let mut starts = Vec::with_capacity(n);
        let mut links = Vec::with_capacity(n);
        let r = root.into_raw();
        nodes.push(Raw(r));
        starts.push(r.context[0]);
        links.push([NONE; 3]);
        // For each open node: its position and the position of its last child so far.
        let mut open: Vec<(u32, u32)> = Vec::new();
        let mut c = root.walk();
        let mut cur = 0u32;
        'walk: loop {
            if c.goto_first_child() {
                open.push((cur, NONE));
            } else {
                loop {
                    if c.goto_next_sibling() {
                        break;
                    }
                    if !c.goto_parent() {
                        break 'walk;
                    }
                    open.pop();
                }
            }
            let i = u32::try_from(nodes.len()).expect("under 4G nodes");
            let top = open.last_mut().expect("a child has a parent");
            links.push([top.0, top.1, NONE]);
            if top.1 != NONE {
                links[top.1 as usize][2] = i;
            }
            top.1 = i;
            let raw = c.node().into_raw();
            nodes.push(Raw(raw));
            starts.push(raw.context[0]);
            cur = i;
        }
        debug_assert!(starts.is_sorted(), "preorder is document order");
        Index {
            nodes,
            starts,
            links,
            has_error: root.has_error(),
        }
    }

    /// The position of `n` in `nodes`: the first node with its start and its subtree
    /// (a small leaf is stored inline, so its "pointer" is its data: two equal tokens
    /// share it, and are told apart by their start).
    fn find(&self, n: &TSNode) -> Option<u32> {
        let start = n.context[0];
        let mut i = self.starts.partition_point(|&s| s < start);
        while self.starts.get(i) == Some(&start) {
            if self.nodes[i].0.id == n.id {
                return Some(i as u32);
            }
            i += 1;
        }
        None
    }

    fn node(&self, i: u32) -> Node<'_> {
        // SAFETY: as in `step`: the tree is alive while its index is read.
        unsafe { Node::from_raw(self.nodes[i as usize].0) }
    }

    /// The position of `n`'s answer to `s`, NONE when it has none; None when the
    /// index does not answer it (see `has_error`).
    fn step(&self, i: u32, s: Step) -> Option<u32> {
        let l = self.links[i as usize];
        Some(match s {
            Step::Parent => l[0],
            Step::Prev => l[1],
            Step::Next if self.has_error => return None,
            Step::Next => {
                // tree-sitter's skips a zero-width node right after `n` (the empty
                // content of ``` `` ```).
                let end = self.node(i).end_byte();
                let mut j = l[2];
                while j != NONE && self.node(j).end_byte() <= end {
                    j = self.links[j as usize][2];
                }
                j
            }
            Step::PrevNamed => {
                let mut j = l[1];
                while j != NONE && !self.node(j).is_named() {
                    j = self.links[j as usize][1];
                }
                j
            }
        })
    }
}

/// Every live [`Indexed`] tree, by its address.
static TREES: LazyLock<RwLock<HashMap<usize, Arc<Entry>>>> = LazyLock::new(Default::default);

fn write_trees() -> std::sync::RwLockWriteGuard<'static, HashMap<usize, Arc<Entry>>> {
    TREES.write().unwrap_or_else(|e| e.into_inner())
}

thread_local! {
    /// The tree this thread stepped in last: a climb stays in one tree, so most steps
    /// skip the registry's lock.
    static LAST: RefCell<Option<(usize, Arc<Entry>)>> = const { RefCell::new(None) };
}

/// `n`'s answer to `s`: from its tree's index, or by a walk down from the root that
/// counts what it costs, until that cost has paid for the index.
fn step<'t>(n: Node<'t>, s: Step) -> Option<Node<'t>> {
    let raw = n.into_raw();
    let tree = raw.tree as usize;
    LAST.with(|l| {
        let mut l = l.borrow_mut();
        let fresh = l
            .as_ref()
            .is_some_and(|(k, e)| *k == tree && e.alive.load(Ordering::Acquire));
        if !fresh {
            let trees = TREES.read().unwrap_or_else(|e| e.into_inner());
            *l = trees.get(&tree).map(|e| (tree, e.clone()));
        }
        let Some((_, e)) = l.as_ref() else {
            return tree_sitter_step(n, s);
        };
        // `e` is the entry of the tree `n` is in: `n` borrows that tree, so it is alive,
        // and no two live trees share an address. So is every node of its index.
        if let Some(index) = e.index.get() {
            return match index.find(&raw).and_then(|i| index.step(i, s)) {
                // SAFETY: `nodes[j]` is a node of `n`'s tree, alive for `'t` (above).
                Some(j) => {
                    (j != NONE).then(|| unsafe { Node::from_raw(index.nodes[j as usize].0) })
                }
                None => tree_sitter_step(n, s),
            };
        }
        // SAFETY: `e.root` is the root of `n`'s tree, which is alive (above).
        let root: Node<'t> = unsafe { Node::from_raw(e.root.0) };
        let (parent, mut work) = parent_walk(root, n);
        let answer = match s {
            Step::Parent => parent,
            _ => match parent.map(|p| sibling(p, n, s)) {
                Some((Some(answer), w)) if !(s == Step::Next && root.has_error()) => {
                    work += w;
                    answer
                }
                _ => tree_sitter_step(n, s),
            },
        };
        if e.work.fetch_add(work, Ordering::Relaxed) + work >= e.budget {
            e.index.get_or_init(|| Index::build(root));
        }
        answer
    })
}

/// `ts_node_parent` (tree-sitter 0.26), with what it cost ([`Entry::work`]): from the
/// root, the child that holds `n` until the next one is `n`.
fn parent_walk<'t>(root: Node<'t>, n: Node<'t>) -> (Option<Node<'t>>, u64) {
    if root == n {
        return (None, 1);
    }
    let mut node = root;
    let mut work = 1 + node.child_count() as u64 / 2;
    while let Some(next) = node.child_with_descendant(n)
        && next != n
    {
        node = next;
        work += 1 + node.child_count() as u64 / 2;
    }
    (Some(node), work)
}

/// `n`'s sibling `s` among the children of its parent `p` (the index's answer, built
/// the same way), with the children read. None: `n` is not among them.
fn sibling<'t>(p: Node<'t>, n: Node<'t>, s: Step) -> (Option<Option<Node<'t>>>, u64) {
    let mut c = p.walk();
    let mut read = 0;
    let (mut prev, mut prev_named, mut found) = (None, None, false);
    let mut more = c.goto_first_child();
    while more {
        let x = c.node();
        read += 1;
        if found {
            // tree-sitter's next skips a zero-width node right after `n`.
            if x.end_byte() > n.end_byte() {
                return (Some(Some(x)), read);
            }
        } else if x == n && x.start_byte() == n.start_byte() {
            match s {
                Step::Prev => return (Some(prev), read),
                Step::PrevNamed => return (Some(prev_named), read),
                _ => found = true,
            }
        } else {
            prev = Some(x);
            if x.is_named() {
                prev_named = Some(x);
            }
        }
        more = c.goto_next_sibling();
    }
    (found.then_some(None), read)
}

/// Build the index of `tree` now; the bytes it takes.
#[cfg(test)]
pub(crate) fn build_index(tree: &Indexed) -> usize {
    let index = tree
        .entry
        .index
        .get_or_init(|| Index::build(tree.root_node()));
    index.nodes.capacity() * std::mem::size_of::<Raw>()
        + index.starts.capacity() * std::mem::size_of::<u32>()
        + index.links.capacity() * std::mem::size_of::<[u32; 3]>()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each node's next is its parent, from the node at the byte to the root.
    #[test]
    #[expect(
        clippy::disallowed_methods,
        reason = "checks against tree-sitter's call"
    )]
    fn the_path_is_the_chain_of_parents() {
        let mut parser = tree_sitter::Parser::new();
        parser
            .set_language(&tree_sitter_rust::LANGUAGE.into())
            .unwrap();
        let src = "fn f() { if a { g((1, h(2))); } }";
        let tree = parser.parse_indexed(src).unwrap();
        for a in 0..src.len() {
            let path = up_from_byte(&tree, a);
            let n = tree.root_node().descendant_for_byte_range(a, a).unwrap();
            assert_eq!(path.first(), Some(&n));
            assert_eq!(path.last(), Some(&tree.root_node()));
            for w in path.windows(2) {
                assert_eq!(w[0].parent(), Some(w[1]), "byte {a}");
            }
        }
    }

    /// Every node's four steps through the index against tree-sitter's calls, in
    /// `src` parsed by `lang`. Returns the number of nodes checked.
    #[expect(
        clippy::disallowed_methods,
        reason = "checks against tree-sitter's calls"
    )]
    pub(crate) fn steps_match(lang: &tree_sitter::Language, src: &str) -> Result<usize, String> {
        let mut parser = tree_sitter::Parser::new();
        parser.set_language(lang).unwrap();
        let tree = parser.parse_indexed(src).unwrap();
        let root = tree.root_node();
        // Build the index now: it takes the bytes `index_bytes` counts for it.
        let built = build_index(&tree);
        if built != tree.index_bytes() {
            return Err(format!(
                "the index took {built} bytes, index_bytes counts {}",
                tree.index_bytes()
            ));
        }
        let mut c = root.walk();
        let mut count = 0;
        loop {
            let n = c.node();
            count += 1;
            // The walk before the index: where it answers, it answers the same.
            let walked = parent_walk(root, n).0;
            let walk = |s: Step| match walked.map(|p| sibling(p, n, s).0) {
                Some(Some(a)) if !(s == Step::Next && root.has_error()) => a,
                _ => tree_sitter_step(n, s),
            };
            let pairs = [
                ("parent", n.up(), n.parent()),
                ("prev", n.prev_sib(), n.prev_sibling()),
                ("next", n.next_sib(), n.next_sibling()),
                ("prev_named", n.prev_named_sib(), n.prev_named_sibling()),
                ("walked parent", walked, n.parent()),
                ("walked prev", walk(Step::Prev), n.prev_sibling()),
                ("walked next", walk(Step::Next), n.next_sibling()),
                (
                    "walked prev_named",
                    walk(Step::PrevNamed),
                    n.prev_named_sibling(),
                ),
            ];
            for (what, got, want) in pairs {
                if got != want {
                    return Err(format!(
                        "{what} of {} at {:?}: index {:?}, tree-sitter {:?}",
                        n.kind(),
                        n.start_position(),
                        got.map(|g| (g.kind(), g.start_position())),
                        want.map(|w| (w.kind(), w.start_position())),
                    ));
                }
            }
            if c.goto_first_child() {
                continue;
            }
            loop {
                if c.goto_next_sibling() {
                    break;
                }
                if !c.goto_parent() {
                    return Ok(count);
                }
            }
        }
    }

    #[test]
    fn the_index_answers_what_tree_sitter_answers() {
        let src = "fn f() { if a { g((1, h(2))); } /* c */ let x = [1, 2, 3]; }\n\
                   struct S { a: u8, b: Vec<u8> }\nimpl S { fn g(&self) -> u8 { self.a } }\n";
        let n = steps_match(&tree_sitter_rust::LANGUAGE.into(), src).unwrap();
        assert!(n > 50, "{n} nodes");
    }

    /// Every file of `tests/corpus` that has a grammar.
    #[test]
    fn the_index_answers_what_tree_sitter_answers_on_the_test_corpus() {
        let mut files = Vec::new();
        let mut dirs = vec![std::path::PathBuf::from("tests/corpus")];
        while let Some(d) = dirs.pop() {
            for e in crate::walk_order::read_dir(&d).unwrap().flatten() {
                let p = e.path();
                if p.is_dir() {
                    dirs.push(p);
                } else {
                    files.push(p);
                }
            }
        }
        let mut checked = 0;
        for p in files {
            let lang = crate::models::Language::from_path(&p);
            let Ok(grammar) = crate::parsers::ParserFactory::get_language_grammar(lang) else {
                continue;
            };
            let src = std::fs::read_to_string(&p).unwrap();
            steps_match(&grammar, &src).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
            checked += 1;
        }
        assert!(checked > 40, "{checked} files");
    }

    /// A tree climbed a little has no index; once its walks cost its node count, it
    /// has one.
    #[test]
    fn the_index_is_built_once_the_walks_have_paid_for_it() {
        let mut parser = tree_sitter::Parser::new();
        parser
            .set_language(&tree_sitter_rust::LANGUAGE.into())
            .unwrap();
        let tree = parser.parse_indexed("fn f() { g(1) }").unwrap();
        let leaf = tree.root_node().descendant_for_byte_range(11, 11).unwrap();
        leaf.up();
        assert!(tree.entry.index.get().is_none());
        for _ in 0..tree.root_node().descendant_count() * BUDGET_PER_NODE as usize {
            leaf.up();
        }
        assert!(tree.entry.index.get().is_some());
    }

    /// A dropped tree leaves the registry, and a node of the next tree is not
    /// answered from the old one's index.
    #[test]
    #[expect(
        clippy::disallowed_methods,
        reason = "checks against tree-sitter's call"
    )]
    fn a_dropped_tree_is_forgotten() {
        let mut parser = tree_sitter::Parser::new();
        parser
            .set_language(&tree_sitter_rust::LANGUAGE.into())
            .unwrap();
        // Each tree is parsed where the last one was freed, most often at its address.
        for src in [
            "fn f() { g(1) }",
            "fn f() { g(1, 2) }",
            "struct S;",
            "fn f() {}",
        ] {
            let tree = parser.parse_indexed(src).unwrap();
            let key = tree.root_node().into_raw().tree as usize;
            let entry = tree.entry.clone();
            let _ = build_index(&tree);
            {
                let mut c = tree.root_node().walk();
                loop {
                    let n = c.node();
                    assert_eq!(n.up(), n.parent(), "{src}");
                    assert_eq!(n.next_sib(), n.next_sibling(), "{src}");
                    if !c.goto_first_child() && !c.goto_next_sibling() {
                        break;
                    }
                }
            }
            drop(tree);
            assert!(!entry.alive.load(Ordering::Acquire));
            let trees = TREES.read().unwrap();
            assert!(trees.get(&key).is_none_or(|e| !Arc::ptr_eq(e, &entry)));
        }
    }
}
