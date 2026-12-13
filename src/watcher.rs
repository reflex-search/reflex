//! File system watcher for automatic reindexing
//!
//! The watcher monitors the workspace for file changes and, after a debounce,
//! hands the changed paths to [`Indexer::update_paths`]. A change reaches the
//! indexer only when an index run would see it: [`Judge`] asks the index walk
//! (ignore files, dot-directories, `[index] include/exclude`) for a path that
//! exists, and the index itself for a path that is gone.

use anyhow::{Context, Result};
use notify::event::ModifyKind;
use notify::{Config, Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher};
use std::collections::{BTreeSet, HashSet};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::time::{Duration, Instant};

use crate::index_path::IndexPath;
use crate::indexer::{Indexer, PathPolicy};
use crate::output;

/// Configuration for file watching
#[derive(Debug, Clone)]
pub struct WatchConfig {
    /// Debounce duration in milliseconds
    /// Waits this long after the last change before triggering reindex
    pub debounce_ms: u64,
    /// Suppress output (only log errors)
    pub quiet: bool,
}

impl Default for WatchConfig {
    fn default() -> Self {
        Self {
            debounce_ms: 15000, // 15 seconds
            quiet: false,
        }
    }
}

/// Events taken off the channel at once, so a burst is judged with one walk.
const MAX_EVENTS_PER_BATCH: usize = 4096;

/// Watch a directory for file changes and auto-reindex
///
/// This function blocks until interrupted (Ctrl+C).
///
/// # Algorithm
///
/// 1. Set up file system watcher using notify crate
/// 2. Keep the changed paths an index run would see ([`Judge`]), deduplicated
/// 3. Wait for debounce period after last change
/// 4. Update the index with those paths ([`Indexer::update_paths`])
/// 5. Repeat
///
/// # Debouncing
///
/// The debounce timer resets on every change that is kept. This batches
/// rapid changes (e.g., multi-file refactors, format-on-save) into a
/// single reindex operation. A change the index would not see (a build writing
/// under a gitignored `target/`) neither resets the timer nor delays it.
///
/// Example timeline:
/// ```text
/// t=0s:  File A changed  [timer starts]
/// t=2s:  File B changed  [timer resets]
/// t=5s:  File C changed  [timer resets]
/// t=20s: Timer expires    [reindex A, B, C]
/// ```
pub fn watch(path: &Path, indexer: Indexer, config: WatchConfig) -> Result<()> {
    log::info!(
        "Starting file watcher for {:?} with {}ms debounce",
        path,
        config.debounce_ms
    );

    // Setup channel for receiving file system events
    let (tx, rx) = channel();

    // Create watcher with default config
    let mut watcher =
        RecommendedWatcher::new(tx, Config::default()).context("Failed to create file watcher")?;

    // Start watching the directory recursively
    watcher
        .watch(path, RecursiveMode::Recursive)
        .context("Failed to start watching directory")?;

    if !config.quiet {
        println!(
            "Watching for changes (debounce: {}s)...",
            config.debounce_ms / 1000
        );
    }

    let mut judge = Judge::new(path, &indexer);
    // Changed paths that exist, and paths that are gone (the index must drop them).
    let mut pending_files: BTreeSet<PathBuf> = BTreeSet::new();
    let mut pending_deletions: BTreeSet<PathBuf> = BTreeSet::new();
    let mut last_event_time: Option<Instant> = None;
    let debounce_duration = Duration::from_millis(config.debounce_ms);

    // Event loop
    loop {
        // Try to receive events with 100ms timeout (allows checking debounce timer)
        match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(first) => {
                let mut changes = Vec::new();
                for received in
                    std::iter::once(first).chain(rx.try_iter().take(MAX_EVENTS_PER_BATCH))
                {
                    match received {
                        Ok(event) => changes.extend(event_changes(&event)),
                        Err(e) => log::warn!("Watch error: {}", e),
                    }
                }
                for kept in judge.keep(changes) {
                    if kept.gone {
                        log::debug!("Detected removal: {:?}", kept.path);
                        pending_files.remove(&kept.path);
                        pending_deletions.insert(kept.path);
                    } else {
                        log::debug!("Detected change: {:?}", kept.path);
                        pending_deletions.remove(&kept.path);
                        pending_files.insert(kept.path);
                    }
                    last_event_time = Some(Instant::now());
                }
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => {
                log::info!("Watcher channel disconnected, stopping...");
                break;
            }
        }

        // Checked after every receive, not only on a quiet 100 ms: a steady stream of
        // events the judge drops must not hold the update back.
        let has_pending = !pending_files.is_empty() || !pending_deletions.is_empty();
        if let Some(last_time) = last_event_time
            && has_pending
            && last_time.elapsed() >= debounce_duration
        {
            // Trigger reindex
            let total_changes = pending_files.len() + pending_deletions.len();
            if !config.quiet {
                if pending_deletions.is_empty() {
                    println!(
                        "\nDetected {} changed file(s), reindexing...",
                        pending_files.len()
                    );
                } else {
                    println!(
                        "\nDetected {} change(s) ({} deleted), reindexing...",
                        total_changes,
                        pending_deletions.len()
                    );
                }
            }

            // Only the collected paths are read; `update_paths` runs a full
            // index itself when one of them needs it (an ignore file, the
            // config, a resolver config, a branch change).
            let changed: Vec<PathBuf> = pending_files
                .iter()
                .chain(&pending_deletions)
                .cloned()
                .collect();
            let start = Instant::now();
            match indexer.update_paths(path, &changed) {
                Ok(stats) => {
                    let elapsed = start.elapsed();
                    if !config.quiet {
                        println!(
                            "✓ Reindexed {} files in {:.1}ms\n",
                            stats.total_files,
                            elapsed.as_secs_f64() * 1000.0
                        );
                    }
                    log::info!("Reindexed {} files in {:?}", stats.total_files, elapsed);
                }
                Err(e) => {
                    output::error(&format!("✗ Reindex failed: {}", e));
                    log::error!("Reindex failed: {}", e);
                }
            }

            // Clear pending changes
            pending_files.clear();
            pending_deletions.clear();
            last_event_time = None;
        }
    }

    if !config.quiet {
        println!("Watcher stopped.");
    }

    Ok(())
}

/// One path a file system event names.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Change {
    path: PathBuf,
    /// Whether the path counts when it is a directory: it was created, renamed or
    /// removed (an update then walks it). A directory's metadata change does not.
    dirs: bool,
}

/// Every path a file system event names: a rename names the old path and the new
/// one (`RenameMode::Both`), and each must reach the indexer (the old one is gone,
/// the new one added). Access events and `Other` (a backend's rescan notice) name
/// no change.
fn event_changes(event: &Event) -> Vec<Change> {
    let dirs = match event.kind {
        EventKind::Create(_)
        | EventKind::Remove(_)
        | EventKind::Modify(ModifyKind::Name(_))
        | EventKind::Any => true,
        EventKind::Modify(_) => false,
        EventKind::Access(_) | EventKind::Other => return Vec::new(),
    };
    event
        .paths
        .iter()
        .map(|path| Change {
            path: path.clone(),
            dirs,
        })
        .collect()
}

/// A change the indexer must see.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Kept {
    path: PathBuf,
    /// Nothing is at the path any more (deleted, or the old name of a rename).
    gone: bool,
}

/// What decides whether one change is kept.
enum Ask {
    /// `.reflex/config.toml`, or an ignore file at the root.
    Always,
    /// An ignore file: kept when the walk reaches its directory (it reads it there).
    WalkParent(String),
    /// A path that exists: kept when the walk reaches it.
    Walk(String),
    /// A path that is gone: kept when the index holds a file at or under it.
    Index(String),
}

/// Decides which changed paths reach the indexer, by the rules an index run
/// applies: [`Indexer::reached_among`] (the index walk itself: `.gitignore`,
/// `.ignore`, dot-directories unless `[index] hidden`, `[index] include/exclude`;
/// never `.git/` or `.reflex/`) and [`PathPolicy::classify`] for a path that
/// exists, [`Indexer::indexed_among`] for one that is gone. An ignore file and
/// `.reflex/config.toml` are kept so that the update plans its full run.
struct Judge<'a> {
    root: PathBuf,
    abs_root: PathBuf,
    indexer: &'a Indexer,
    policy: PathPolicy,
    /// Directories the walk does not enter (ignored, hidden, excluded), relative:
    /// a change under one is dropped without a walk. Cleared when a rule file
    /// change is kept.
    unreached_dirs: HashSet<String>,
}

impl<'a> Judge<'a> {
    fn new(root: &Path, indexer: &'a Indexer) -> Self {
        Self {
            root: root.to_path_buf(),
            abs_root: root.canonicalize().unwrap_or_else(|_| root.to_path_buf()),
            indexer,
            policy: indexer.path_policy(root),
            unreached_dirs: HashSet::new(),
        }
    }

    fn rel_of(&self, path: &Path) -> Option<String> {
        IndexPath::under(&self.root, path)
            .or_else(|| IndexPath::under(&self.abs_root, path))
            .map(String::from)
    }

    /// Whether `rel` is, or is under, a directory the walk does not enter.
    fn under_unreached(&self, rel: &str) -> bool {
        if self.unreached_dirs.is_empty() {
            return false;
        }
        let mut end = rel.len();
        loop {
            if self.unreached_dirs.contains(&rel[..end]) {
                return true;
            }
            match rel[..end].rfind('/') {
                Some(slash) => end = slash,
                None => return false,
            }
        }
    }

    /// Remember the outermost directory on the way to `rel` that the walk did not
    /// reach (its parent was reached), if it is still a directory.
    fn note_unreached(&mut self, rel: &str, reached: &HashSet<String>) {
        let mut end = 0;
        loop {
            let next = rel[end..].find('/').map(|i| end + i);
            let prefix = &rel[..next.unwrap_or(rel.len())];
            if !reached.contains(prefix) {
                if self.root.join(prefix).is_dir() {
                    self.unreached_dirs.insert(prefix.to_string());
                }
                return;
            }
            match next {
                Some(slash) => end = slash + 1,
                None => return,
            }
        }
    }

    /// The changes among `changes` the indexer must see, in order.
    fn keep(&mut self, changes: Vec<Change>) -> Vec<Kept> {
        let mut asks: Vec<(PathBuf, bool, bool, Ask)> = Vec::new();
        for change in changes {
            let Some(rel) = self.rel_of(&change.path) else {
                continue;
            };
            let first = rel.split('/').next().unwrap_or("");
            if rel.is_empty() || first == ".git" {
                continue;
            }
            let meta = std::fs::symlink_metadata(&change.path).ok();
            let gone = meta.is_none();
            let is_dir = meta.as_ref().is_some_and(|m| m.is_dir());
            let name = rel.rsplit('/').next().unwrap_or(&rel);
            let ask = if first == crate::cache::CACHE_DIR {
                if rel != crate::indexer::FIXED_RULE_FILES[0] {
                    continue;
                }
                Ask::Always
            } else if crate::indexer::is_ignore_file_name(name) {
                match rel.rsplit_once('/') {
                    None => Ask::Always,
                    Some((dir, _)) if self.under_unreached(dir) => continue,
                    Some((dir, _)) => Ask::WalkParent(dir.to_string()),
                }
            } else if self.under_unreached(&rel) {
                continue;
            } else if gone {
                Ask::Index(rel)
            } else if is_dir && !change.dirs {
                continue;
            } else {
                Ask::Walk(rel)
            };
            asks.push((change.path, gone, is_dir, ask));
        }

        let mut walk: Vec<String> = Vec::new();
        let mut index: Vec<String> = Vec::new();
        for (_, _, _, ask) in &asks {
            match ask {
                Ask::Walk(rel) | Ask::WalkParent(rel) => walk.push(rel.clone()),
                Ask::Index(rel) => index.push(rel.clone()),
                Ask::Always => {}
            }
        }
        walk.sort();
        walk.dedup();
        index.sort();
        index.dedup();
        let reached = if walk.is_empty() {
            HashSet::new()
        } else {
            self.indexer.reached_among(&self.root, &walk)
        };
        let indexed = if index.is_empty() {
            HashSet::new()
        } else {
            self.indexer.indexed_among(&index).unwrap_or_else(|e| {
                log::warn!("Could not read the index to judge deleted paths: {}", e);
                index.iter().cloned().collect()
            })
        };

        let mut out = Vec::new();
        let mut rules_changed = false;
        for (path, gone, is_dir, ask) in asks {
            let keep = match &ask {
                Ask::Always => true,
                Ask::WalkParent(dir) => {
                    let reached_dir = reached.contains(dir);
                    if !reached_dir {
                        self.note_unreached(dir, &reached);
                    }
                    reached_dir
                }
                Ask::Walk(rel) => {
                    if reached.contains(rel) {
                        // The walker's classifier: the text tier is watched too, and a
                        // lock file exactly when the mode indexes it.
                        is_dir || self.policy.classify(&path).is_some()
                    } else {
                        self.note_unreached(rel, &reached);
                        false
                    }
                }
                Ask::Index(rel) => indexed.contains(rel),
            };
            if keep {
                rules_changed |= matches!(ask, Ask::Always | Ask::WalkParent(_));
                out.push(Kept { path, gone });
            }
        }
        if rules_changed {
            self.unreached_dirs.clear();
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::CacheManager;
    use crate::models::{IndexConfig, IndexMode};
    use notify::event::{AccessKind, CreateKind, DataChange, MetadataKind, RemoveKind, RenameMode};
    use std::fs;
    use tempfile::TempDir;

    fn write(root: &Path, rel: &str, text: &str) {
        let path = root.join(rel);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, text).unwrap();
    }

    fn git_init(root: &Path) {
        let status = std::process::Command::new("git")
            .args(["init", "-q"])
            .current_dir(root)
            .status()
            .expect("git");
        assert!(status.success());
    }

    fn event(kind: EventKind, root: &Path, rels: &[&str]) -> Event {
        Event {
            kind,
            paths: rels.iter().map(|r| root.join(r)).collect(),
            attrs: Default::default(),
        }
    }

    fn modify() -> EventKind {
        EventKind::Modify(ModifyKind::Data(DataChange::Any))
    }

    /// The relative paths the judge keeps for one event, with `-` before a gone one.
    fn kept(judge: &mut Judge, root: &Path, kind: EventKind, rels: &[&str]) -> Vec<String> {
        judge
            .keep(event_changes(&event(kind, root, rels)))
            .into_iter()
            .map(|k| {
                let rel = judge.rel_of(&k.path).unwrap();
                if k.gone { format!("-{rel}") } else { rel }
            })
            .collect()
    }

    #[test]
    fn test_watch_config_default() {
        let config = WatchConfig::default();
        assert_eq!(config.debounce_ms, 15000);
        assert!(!config.quiet);
    }

    #[test]
    fn test_event_changes_kinds() {
        let root = Path::new("/w");
        let paths = |kind| -> Vec<(PathBuf, bool)> {
            event_changes(&event(kind, root, &["a.rs"]))
                .into_iter()
                .map(|c| (c.path, c.dirs))
                .collect()
        };
        let a = PathBuf::from("/w/a.rs");
        assert_eq!(
            paths(EventKind::Create(CreateKind::File)),
            vec![(a.clone(), true)]
        );
        assert_eq!(paths(modify()), vec![(a.clone(), false)]);
        assert_eq!(
            paths(EventKind::Modify(ModifyKind::Metadata(MetadataKind::Any))),
            vec![(a.clone(), false)]
        );
        assert_eq!(
            paths(EventKind::Remove(RemoveKind::File)),
            vec![(a.clone(), true)]
        );
        assert!(paths(EventKind::Access(AccessKind::Read)).is_empty());
        assert!(paths(EventKind::Other).is_empty());
    }

    /// `RenameMode::Both` names the old path and the new one; both must reach the
    /// indexer (only the first did).
    #[test]
    fn test_event_changes_rename_names_both_paths() {
        let root = Path::new("/w");
        let both = event(
            EventKind::Modify(ModifyKind::Name(RenameMode::Both)),
            root,
            &["old.rs", "new.rs"],
        );
        let got: Vec<PathBuf> = event_changes(&both).into_iter().map(|c| c.path).collect();
        assert_eq!(got, vec![root.join("old.rs"), root.join("new.rs")]);
        assert!(event_changes(&both).iter().all(|c| c.dirs));
    }

    /// The walk's own rules: an edit under a gitignored directory, a file an ignore
    /// pattern names, a dot-directory, `.git/` or `.reflex/` never reaches the
    /// indexer; an edit to a tracked file and to an ignore file does.
    #[test]
    fn test_judge_drops_what_the_walk_ignores() {
        let temp = TempDir::new().unwrap();
        let root = temp.path();
        git_init(root);
        write(root, ".gitignore", "target/\nnode_modules/\n*.log\n");
        write(root, "src/a.rs", "fn a() {}");
        write(root, "src/.gitignore", "gen/\n");
        write(root, "target/debug/build.rs", "fn b() {}");
        write(root, "target/.gitignore", "*\n");
        write(root, "node_modules/x/index.js", "x");
        write(root, "notes.log", "log");
        write(root, ".github/workflows/ci.yml", "on: push");
        write(root, ".reflex/meta.db", "");
        write(root, ".reflex/config.toml", "");
        write(root, ".git/index", "");
        let indexer = Indexer::new(CacheManager::new(root), IndexConfig::default());
        let mut judge = Judge::new(root, &indexer);

        for rel in [
            "target/debug/build.rs",
            "node_modules/x/index.js",
            "notes.log",
            ".github/workflows/ci.yml",
            ".reflex/meta.db",
            ".git/index",
            "target/.gitignore",
        ] {
            assert!(
                kept(&mut judge, root, modify(), &[rel]).is_empty(),
                "{rel} must not trigger an update"
            );
        }
        assert!(judge.unreached_dirs.contains("target"));
        // A burst under `target/` is dropped by the cache, a new file too.
        write(root, "target/debug/new.rs", "fn c() {}");
        assert!(
            kept(
                &mut judge,
                root,
                EventKind::Create(CreateKind::File),
                &["target/debug/new.rs", "target/debug"]
            )
            .is_empty()
        );

        assert_eq!(
            kept(&mut judge, root, modify(), &["src/a.rs"]),
            ["src/a.rs"]
        );
        // Rule files: the update plans a full run for them.
        assert_eq!(
            kept(&mut judge, root, modify(), &[".reflex/config.toml"]),
            [".reflex/config.toml"]
        );
        assert_eq!(
            kept(&mut judge, root, modify(), &["src/.gitignore"]),
            ["src/.gitignore"]
        );
        assert_eq!(
            kept(&mut judge, root, modify(), &[".gitignore"]),
            [".gitignore"]
        );
        assert!(
            judge.unreached_dirs.is_empty(),
            "a rule change clears the cache"
        );
    }

    /// A path that is gone is kept when the index holds it: `rm -rf target/` and a
    /// deleted `*.log` cost nothing, a deleted source file reaches the indexer.
    #[test]
    fn test_judge_keeps_deletions_the_index_holds() {
        let temp = TempDir::new().unwrap();
        let root = temp.path();
        git_init(root);
        write(root, ".gitignore", "target/\n*.log\n");
        write(root, "src/a.rs", "fn a() {}");
        write(root, "src/b.rs", "fn b() {}");
        write(root, "target/out.rs", "fn c() {}");
        write(root, "notes.log", "log");
        let indexer = Indexer::new(CacheManager::new(root), IndexConfig::default());
        indexer.index(root, false).unwrap();
        fs::remove_dir_all(root.join("target")).unwrap();
        fs::remove_file(root.join("notes.log")).unwrap();
        fs::remove_dir_all(root.join("src")).unwrap();
        let mut judge = Judge::new(root, &indexer);
        let remove = EventKind::Remove(RemoveKind::Any);
        assert!(
            kept(
                &mut judge,
                root,
                remove,
                &["target/out.rs", "target", "notes.log"]
            )
            .is_empty()
        );
        assert_eq!(
            kept(&mut judge, root, remove, &["src/a.rs", "src"]),
            ["-src/a.rs", "-src"]
        );
    }

    /// The classifier the walker uses: the text tier and lock files are watched in
    /// tracked mode, not in allowlist mode; a dot-file and a directory's metadata
    /// change are not watched; a created directory is.
    #[test]
    fn test_judge_uses_the_walkers_classifier() {
        let temp = TempDir::new().unwrap();
        let root = temp.path();
        for rel in [
            "src/main.rs",
            "README.md",
            "config.yaml",
            "test.xyz",
            "package-lock.json",
            ".hidden.rs",
        ] {
            write(root, rel, "content");
        }
        fs::create_dir_all(root.join("newdir")).unwrap();
        let tracked = Indexer::new(CacheManager::new(root), IndexConfig::default());
        let mut judge = Judge::new(root, &tracked);
        for rel in [
            "src/main.rs",
            "README.md",
            "config.yaml",
            "test.xyz",
            "package-lock.json",
        ] {
            assert_eq!(kept(&mut judge, root, modify(), &[rel]), [rel], "{rel}");
        }
        assert!(kept(&mut judge, root, modify(), &[".hidden.rs"]).is_empty());
        let chmod = EventKind::Modify(ModifyKind::Metadata(MetadataKind::Permissions));
        assert!(kept(&mut judge, root, chmod, &["newdir"]).is_empty());
        assert_eq!(
            kept(
                &mut judge,
                root,
                EventKind::Create(CreateKind::Folder),
                &["newdir"]
            ),
            ["newdir"]
        );

        let allowlist = Indexer::new(
            CacheManager::new(root),
            IndexConfig {
                mode: IndexMode::Allowlist,
                ..Default::default()
            },
        );
        let mut judge = Judge::new(root, &allowlist);
        assert_eq!(
            kept(&mut judge, root, modify(), &["README.md"]),
            ["README.md"]
        );
        assert!(
            kept(
                &mut judge,
                root,
                modify(),
                &["test.xyz", "package-lock.json"]
            )
            .is_empty()
        );
    }

    /// A rename, file and directory alike, as notify reports it (`Both`): after the
    /// update the old paths are gone from the index and the new ones are in it.
    #[test]
    fn test_rename_updates_the_index() {
        let temp = TempDir::new().unwrap();
        let root = temp.path();
        write(root, "src/a.rs", "fn alpha() {}");
        write(root, "src/sub/c.rs", "fn gamma() {}");
        let indexer = Indexer::new(CacheManager::new(root), IndexConfig::default());
        indexer.index(root, false).unwrap();
        fs::rename(root.join("src/a.rs"), root.join("src/b.rs")).unwrap();
        fs::rename(root.join("src/sub"), root.join("src/moved")).unwrap();

        let rename = EventKind::Modify(ModifyKind::Name(RenameMode::Both));
        let mut judge = Judge::new(root, &indexer);
        let mut changes = event_changes(&event(rename, root, &["src/a.rs", "src/b.rs"]));
        changes.extend(event_changes(&event(
            rename,
            root,
            &["src/sub", "src/moved"],
        )));
        let kept = judge.keep(changes);
        let gone: Vec<bool> = kept.iter().map(|k| k.gone).collect();
        assert_eq!(gone, [true, false, true, false]);
        let paths: Vec<PathBuf> = kept.into_iter().map(|k| k.path).collect();
        indexer.update_paths(root, &paths).unwrap();

        let rels = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let held = indexer
            .indexed_among(&rels(&[
                "src/a.rs",
                "src/b.rs",
                "src/sub/c.rs",
                "src/moved/c.rs",
            ]))
            .unwrap();
        let mut held: Vec<String> = held.into_iter().collect();
        held.sort();
        assert_eq!(held, ["src/b.rs", "src/moved/c.rs"]);
    }
}
