//! File system watcher for automatic reindexing
//!
//! The watcher monitors the workspace for file changes and automatically
//! reindexes with configurable debouncing. A reindex rebuilds the whole index
//! (there is no per-file update path yet; see `.context/TODO.md`).

use anyhow::{Context, Result};
use notify::{Config, Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::time::{Duration, Instant};

use crate::indexer::Indexer;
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

/// Watch a directory for file changes and auto-reindex
///
/// This function blocks until interrupted (Ctrl+C).
///
/// # Algorithm
///
/// 1. Set up file system watcher using notify crate
/// 2. Collect file change events into a HashSet (deduplicate)
/// 3. Wait for debounce period after last change
/// 4. Trigger a reindex (rebuilds the whole index and, today, the whole symbol cache)
/// 5. Repeat
///
/// # Debouncing
///
/// The debounce timer resets on every file change event. This batches
/// rapid changes (e.g., multi-file refactors, format-on-save) into a
/// single reindex operation.
///
/// Example timeline:
/// ```text
/// t=0s:  File A changed  [timer starts]
/// t=2s:  File B changed  [timer resets]
/// t=5s:  File C changed  [timer resets]
/// t=20s: Timer expires    [reindex A, B, C]
/// ```
pub fn watch(path: &Path, indexer: Indexer, config: WatchConfig) -> Result<()> {
    let policy = indexer.path_policy(path);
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

    // Track pending file changes
    let mut pending_files: HashSet<PathBuf> = HashSet::new();
    // Deleted file paths that need to be removed from the index.
    // Tracked separately because the file no longer exists on disk and
    // should_watch_file() cannot reliably inspect it.
    let mut pending_deletions: HashSet<PathBuf> = HashSet::new();
    let mut last_event_time: Option<Instant> = None;
    let debounce_duration = Duration::from_millis(config.debounce_ms);

    // Event loop
    loop {
        // Try to receive events with 100ms timeout (allows checking debounce timer)
        match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(Ok(event)) => {
                // Process the file system event
                if let Some((changed_path, is_removal)) = process_event_typed(&event) {
                    if is_removal {
                        // File is gone — we can no longer call should_watch_file() on it,
                        // but we must still reindex so the deleted entry is removed.
                        // Accept any path whose extension suggests a code file OR has no
                        // extension at all (e.g. a deleted directory triggers a broad Remove).
                        let is_indexed = changed_path.extension().is_none()
                            || crate::models::Language::from_path(&changed_path).is_indexable();
                        if is_indexed {
                            log::debug!("Detected removal: {:?}", changed_path);
                            pending_deletions.insert(changed_path);
                            last_event_time = Some(Instant::now());
                        }
                    } else if should_watch_file_with(&changed_path, Some(&policy))
                        || is_rule_file_path(path, &changed_path)
                    {
                        log::debug!("Detected change: {:?}", changed_path);
                        pending_files.insert(changed_path);
                        last_event_time = Some(Instant::now());
                    }
                }
            }
            Ok(Err(e)) => {
                log::warn!("Watch error: {}", e);
            }
            Err(RecvTimeoutError::Timeout) => {
                // Check if debounce period has elapsed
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
            Err(RecvTimeoutError::Disconnected) => {
                log::info!("Watcher channel disconnected, stopping...");
                break;
            }
        }
    }

    if !config.quiet {
        println!("Watcher stopped.");
    }

    Ok(())
}

/// Process a file system event and extract the changed path together with a
/// flag indicating whether this is a deletion (Remove) event.
///
/// Returns `Some((path, is_removal))`, or `None` for events that should be
/// ignored (metadata-only changes, etc.).
fn process_event_typed(event: &Event) -> Option<(PathBuf, bool)> {
    match event.kind {
        EventKind::Remove(_) => event.paths.first().cloned().map(|p| (p, true)),
        EventKind::Create(_) | EventKind::Modify(_) => {
            event.paths.first().cloned().map(|p| (p, false))
        }
        _ => None,
    }
}

/// Process a file system event and extract the changed path
///
/// Returns None if the event should be ignored (e.g., metadata changes, directory events)
#[allow(dead_code)]
fn process_event(event: &Event) -> Option<PathBuf> {
    process_event_typed(event).map(|(p, _)| p)
}

/// Check if a file should trigger a reindex
///
/// Returns true if the file has a supported language extension
#[cfg(test)]
fn should_watch_file(path: &Path) -> bool {
    should_watch_file_with(path, None)
}

/// [`should_watch_file`] under the workspace's `[index] include/exclude` policy.
/// Whether `changed` (absolute, under `root`) is a file that decides WHICH files
/// are indexed: an ignore file or `.reflex/config.toml`.
fn is_rule_file_path(root: &Path, changed: &Path) -> bool {
    let rel = crate::index_path::IndexPath::under(root, changed)
        .or_else(|| crate::index_path::IndexPath::relative(changed))
        .map_or_else(|| crate::index_path::slash(changed), String::from);
    crate::indexer::is_rule_file(&rel)
}

fn should_watch_file_with(path: &Path, policy: Option<&crate::indexer::PathPolicy>) -> bool {
    let default_policy;
    let policy = match policy {
        Some(p) => p,
        None => {
            default_policy = crate::indexer::PathPolicy::default();
            &default_policy
        }
    };
    // Skip hidden files and directories, unless `[index] hidden` walks them.
    if !policy.hidden()
        && let Some(file_name) = path.file_name()
        && file_name.to_string_lossy().starts_with('.')
    {
        return false;
    }

    // Skip directories
    if path.is_dir() {
        return false;
    }

    // The same classifier as the walker: the text tier is watched too, so editing
    // a README, a config file or a Makefile triggers a reindex like any other
    // indexed file, and a lock file is watched exactly when the mode indexes it.
    policy.classify(path).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    #[test]
    fn test_should_watch_rust_file() {
        let temp = TempDir::new().unwrap();
        let rust_file = temp.path().join("test.rs");
        fs::write(&rust_file, "fn main() {}").unwrap();

        assert!(should_watch_file(&rust_file));
    }

    #[test]
    fn test_should_not_watch_unsupported_file() {
        let temp = TempDir::new().unwrap();
        // Since 2.0.0 (tracked mode) every non-binary file is indexed, so every
        // file is watched; only allowlist mode leaves an unclaimed extension out.
        let unknown = temp.path().join("test.xyz");
        fs::write(&unknown, "mystery format").unwrap();
        assert!(should_watch_file(&unknown));
        let allowlist_policy = crate::indexer::PathPolicy::from_config(
            temp.path(),
            &crate::models::IndexConfig {
                mode: crate::models::IndexMode::Allowlist,
                ..Default::default()
            },
        );
        assert!(!should_watch_file_with(&unknown, Some(&allowlist_policy)));

        // A lock file matches a text extension but must not trigger a reindex.
        // Tracked mode (the default) indexes lock files, so it watches them too;
        // allowlist mode does neither.
        let lock = temp.path().join("package-lock.json");
        fs::write(&lock, "{}").unwrap();
        assert!(should_watch_file(&lock));
        let allowlist = crate::indexer::PathPolicy::from_config(
            temp.path(),
            &crate::models::IndexConfig {
                mode: crate::models::IndexMode::Allowlist,
                ..Default::default()
            },
        );
        assert!(!should_watch_file_with(&lock, Some(&allowlist)));
    }

    #[test]
    fn test_should_watch_text_tier_file() {
        let temp = TempDir::new().unwrap();
        // Editing a README must trigger a reindex like any other indexed file.
        for name in ["README.md", "config.yaml", "notes.txt"] {
            let path = temp.path().join(name);
            fs::write(&path, "content").unwrap();
            assert!(should_watch_file(&path), "{name} should be watched");
        }
    }

    #[test]
    fn test_should_not_watch_hidden_file() {
        let temp = TempDir::new().unwrap();
        let hidden_file = temp.path().join(".hidden.rs");
        fs::write(&hidden_file, "fn main() {}").unwrap();

        assert!(!should_watch_file(&hidden_file));
    }

    #[test]
    fn test_should_not_watch_directory() {
        let temp = TempDir::new().unwrap();
        let dir = temp.path().join("src");
        fs::create_dir(&dir).unwrap();

        assert!(!should_watch_file(&dir));
    }

    #[test]
    fn test_watch_config_default() {
        let config = WatchConfig::default();
        assert_eq!(config.debounce_ms, 15000);
        assert!(!config.quiet);
    }

    #[test]
    fn test_process_event_create() {
        let event = Event {
            kind: EventKind::Create(notify::event::CreateKind::File),
            paths: vec![PathBuf::from("/test/file.rs")],
            attrs: Default::default(),
        };

        let path = process_event(&event);
        assert!(path.is_some());
        assert_eq!(path.unwrap(), PathBuf::from("/test/file.rs"));
    }

    #[test]
    fn test_process_event_modify() {
        let event = Event {
            kind: EventKind::Modify(notify::event::ModifyKind::Data(
                notify::event::DataChange::Any,
            )),
            paths: vec![PathBuf::from("/test/file.rs")],
            attrs: Default::default(),
        };

        let path = process_event(&event);
        assert!(path.is_some());
        assert_eq!(path.unwrap(), PathBuf::from("/test/file.rs"));
    }

    #[test]
    fn test_process_event_access_ignored() {
        let event = Event {
            kind: EventKind::Access(notify::event::AccessKind::Read),
            paths: vec![PathBuf::from("/test/file.rs")],
            attrs: Default::default(),
        };

        let path = process_event(&event);
        assert!(path.is_none());
    }
}
