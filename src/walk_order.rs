//! The order of every directory walk: by name.
//!
//! `std::fs::read_dir` returns a directory's entries in the file system's order:
//! creation order on one, hash order on another (ext4), sorted on a third (NTFS).
//! File ids, `walk_seq` and every output in walk order followed it, so the same tree
//! printed `deps --reverse`, `analyze --unused` and `list-files` in another order on
//! another machine (7a5dbf5 was this on CI). Every directory read goes through this
//! module (`clippy.toml` refuses `ignore::WalkBuilder::new` and `std::fs::read_dir`
//! elsewhere) and returns entries sorted by name.
//!
//! A walk visits files in pre-order, each directory's entries by name, so two paths
//! compare by their parts, first differing part first ([`cmp`]). The library update
//! path places a new or rewritten file among the indexed ones with it, without
//! listing a directory.

use std::cmp::Ordering;
use std::io;
use std::path::Path;

/// A directory walk from `root` that visits each directory's entries by name. The
/// order holds for `build()`; `build_parallel()` visits in any order.
#[expect(
    clippy::disallowed_methods,
    reason = "the one place a walk is made: it sorts"
)]
pub fn walk_builder(root: impl AsRef<Path>) -> ignore::WalkBuilder {
    let mut builder = ignore::WalkBuilder::new(root);
    builder.sort_by_file_name(|a, b| a.cmp(b));
    builder
}

/// `std::fs::read_dir`, sorted by name (an entry that could not be read comes last).
/// The items are those of `read_dir`, so a call site changes only the name it calls.
#[expect(
    clippy::disallowed_methods,
    reason = "the one place a directory is listed: it sorts"
)]
pub fn read_dir(
    path: impl AsRef<Path>,
) -> io::Result<std::vec::IntoIter<io::Result<std::fs::DirEntry>>> {
    let mut entries: Vec<io::Result<std::fs::DirEntry>> = std::fs::read_dir(path)?.collect();
    entries.sort_by(|a, b| match (a, b) {
        (Ok(a), Ok(b)) => a.file_name().cmp(&b.file_name()),
        (Ok(_), Err(_)) => Ordering::Less,
        (Err(_), Ok(_)) => Ordering::Greater,
        (Err(_), Err(_)) => Ordering::Equal,
    });
    Ok(entries.into_iter())
}

/// The walk order of two `/`-separated paths relative to the root: by their parts,
/// first differing part first, each part by name; a directory comes before
/// everything under it.
pub fn cmp(a: &str, b: &str) -> Ordering {
    a.split('/').cmp(b.split('/'))
}

/// Where `path` goes in `ordered` (in walk order): the index of the first entry
/// after it, or of `path` itself when it is there.
pub fn insert_position<S: AsRef<str>>(ordered: &[S], path: &str) -> usize {
    ordered.partition_point(|p| cmp(p.as_ref(), path) == Ordering::Less)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    /// Files under `root` in the order the walk visits them.
    fn walked(root: &Path) -> Vec<String> {
        walk_builder(root)
            .hidden(false)
            .build()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_type().is_some_and(|t| t.is_file()))
            .map(|e| crate::index_path::rel_slash(root, e.path()))
            .collect()
    }

    /// 300 files written in a scrambled order, so the file system's own order is
    /// not the names'. Names that sort differently as paths and as parts:
    /// `a.rs` < `a/x` as text, but the directory `a` comes first in the walk.
    fn tree() -> tempfile::TempDir {
        let temp = tempfile::TempDir::new().unwrap();
        let mut state = 7u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as usize
        };
        let dirs = ["", "a", "a/b", "a/b/c", "d", "d/e", "zz", "m/n/o/p", "a-b"];
        for i in 0..300 {
            let dir = dirs[next() % dirs.len()];
            let name = format!("f{}_{}.rs", next() % 1000, i);
            let path = temp.path().join(dir).join(name);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, "x").unwrap();
        }
        for name in ["a.rs", "a0.rs", "d.txt"] {
            fs::write(temp.path().join(name), "x").unwrap();
        }
        temp
    }

    #[test]
    fn the_walk_is_in_name_order() {
        let temp = tree();
        let walked = walked(temp.path());
        let mut by_parts = walked.clone();
        by_parts.sort_by(|a, b| cmp(a, b));
        assert_eq!(walked, by_parts);
        // A directory's files come before a sibling whose name sorts after the
        // directory's as text: `a/…` before `a-b/…`, `a.rs` and `a0.rs`.
        let pos = |p: &str| walked.iter().position(|w| w == p).unwrap();
        let last_in_a = walked.iter().rposition(|w| w.starts_with("a/")).unwrap();
        assert!(last_in_a < pos("a.rs") && pos("a.rs") < pos("a0.rs"));
        assert!(walked.iter().position(|w| w.starts_with("a-b/")).unwrap() > last_in_a);
    }

    #[test]
    fn inserting_each_file_finds_its_walk_position() {
        let temp = tree();
        let expected = walked(temp.path());
        for (k, path) in expected.iter().enumerate().step_by(7) {
            let mut rest = expected.clone();
            rest.remove(k);
            assert_eq!(insert_position(&rest, path), k, "{path}");
        }
        assert_eq!(insert_position(&expected, &expected[5]), 5);
    }

    #[test]
    fn read_dir_lists_by_name() {
        let temp = tempfile::TempDir::new().unwrap();
        for name in ["b", "a.rs", "c", "a"] {
            fs::write(temp.path().join(name), "x").unwrap();
        }
        let names: Vec<String> = read_dir(temp.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, ["a", "a.rs", "b", "c"]);
    }
}
