//! Climbing a tree in time linear in its depth.
//!
//! `Node::parent` walks down from the root on every call (tree-sitter 0.26,
//! `ts_node_parent`), so a loop that climbs `d` levels with it costs `d²` steps. A
//! call nested 20,000 deep took `find_references` over 5 minutes (2.6.0, 2026-12-12).
//! [`up`] walks down once and returns the whole path; a climb iterates it.

use tree_sitter::{Node, Tree};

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

#[cfg(test)]
mod tests {
    use super::*;

    /// Each node's next is its parent, from the node at the byte to the root.
    #[test]
    fn the_path_is_the_chain_of_parents() {
        let mut parser = tree_sitter::Parser::new();
        parser
            .set_language(&tree_sitter_rust::LANGUAGE.into())
            .unwrap();
        let src = "fn f() { if a { g((1, h(2))); } }";
        let tree = parser.parse(src, None).unwrap();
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
}
