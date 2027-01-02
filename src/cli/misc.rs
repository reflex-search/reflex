use crate::cache::CacheManager;
use anyhow::{Context, Result};

/// Handle the `stats` subcommand
pub(super) fn handle_stats(as_json: bool, pretty_json: bool) -> Result<()> {
    log::info!("Showing index statistics");

    let cache = CacheManager::new(".");

    if !cache.exists() {
        anyhow::bail!(
            "No index found in current directory.\n\
             \n\
             Run 'rfx index' to build the code search index first.\n\
             This will scan all files in the current directory and create a .reflex/ cache.\n\
             \n\
             Example:\n\
             $ rfx index          # Index current directory\n\
             $ rfx stats          # Show index statistics"
        );
    }

    let stats = cache.stats().with_context(|| {
        "Failed to read index statistics.\n\
         The cache may be corrupted. To recover:\n\
         $ rfx index              # Rebuild the index\n\
         $ rfx clear && rfx index # Clear and rebuild from scratch"
    })?;

    // Trigram count: the manifest's count of the live files' trigrams, or (a cache
    // without a manifest) the trigrams.bin header (magic + version + num_trigrams +
    // num_files = 24 bytes)
    let summary = crate::snapshot::store_summary(cache.path());
    let trigram_count = if let Some(live) = summary.live_trigrams {
        live
    } else {
        let trigrams_path = summary.trigram_files[0].clone();
        if trigrams_path.exists() {
            use std::io::Read;
            std::fs::File::open(&trigrams_path)
                .ok()
                .and_then(|mut f| {
                    let mut header = [0u8; 24];
                    f.read_exact(&mut header).ok()?;
                    if &header[..4] == b"RFTG" {
                        Some(u64::from_le_bytes([
                            header[8], header[9], header[10], header[11], header[12], header[13],
                            header[14], header[15],
                        ]))
                    } else {
                        None
                    }
                })
                .unwrap_or(0)
        } else {
            0
        }
    };

    if as_json {
        super::print_json_with_status(serde_json::to_value(&stats)?, pretty_json)?;
    } else {
        println!("Reflex Index Statistics");
        println!("=======================");

        // The branch git is on. The counts below are the index's, whatever branch
        // its last run indexed; whether they match the files on disk is the
        // freshness verdict, by content (a commit or a branch switch that changes
        // no file leaves the index fresh).
        let root = super::command_root()?;
        if crate::git::is_git_repo(&root) {
            match crate::git::get_git_state(&root) {
                Ok(git_state) => {
                    let dirty_indicator = if git_state.dirty {
                        " (uncommitted changes)"
                    } else {
                        " (clean)"
                    };
                    println!(
                        "Branch:         {}@{}{}",
                        git_state.branch,
                        &git_state.commit[..7],
                        dirty_indicator
                    );
                }
                // `git init` and no commit yet: HEAD names a branch, git no commit.
                Err(e) => {
                    log::debug!("No git state: {e}");
                    let branch = crate::git::read_head_branch(&root)
                        .unwrap_or_else(|| "(unknown)".to_string());
                    let no_commit = crate::git::is_git_available()
                        && crate::git::get_current_commit(&root).is_err();
                    let note = if no_commit { " (no commit yet)" } else { "" };
                    println!("Branch:         {branch}{note}");
                }
            }
        } else {
            // Not a git repository - show (None)
            println!("Branch:         (None)");
        }
        if let Ok((status, _, warning)) =
            super::engine(CacheManager::new("."), true).get_index_status()
            && status != crate::models::IndexStatus::Fresh
        {
            let reason = warning.map_or_else(
                || "The index may not match the files on disk".to_string(),
                |w| w.reason,
            );
            println!("                ⚠️  {reason}");
        }

        println!("Files indexed:  {}", stats.total_files);
        println!(
            "Index size:     {}",
            super::format_bytes(stats.index_size_bytes)
        );
        if trigram_count > 0 {
            println!("Trigrams:       {}", trigram_count);
        }
        println!("Last updated:   {}", stats.last_updated);

        // Display language breakdown if we have indexed files
        if !stats.files_by_language.is_empty() {
            println!("\nFiles by language:");

            // Sort languages by count (descending) for consistent output
            let mut lang_vec: Vec<_> = stats.files_by_language.iter().collect();
            lang_vec.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));

            // Calculate column widths
            let max_lang_len = lang_vec
                .iter()
                .map(|(lang, _)| lang.len())
                .max()
                .unwrap_or(8);
            let lang_width = max_lang_len.max(8); // At least "Language" header width

            // Print table header
            println!("  {:<width$}  Files  Lines", "Language", width = lang_width);
            println!("  {}  -----  -------", "-".repeat(lang_width));

            // Print rows
            for (language, file_count) in lang_vec {
                let line_count = stats.lines_by_language.get(language).copied().unwrap_or(0);
                println!(
                    "  {:<width$}  {:5}  {:7}",
                    language,
                    file_count,
                    line_count,
                    width = lang_width
                );
            }
        }
    }

    Ok(())
}

/// Handle the `clear` subcommand
pub(super) fn handle_clear(skip_confirm: bool) -> Result<()> {
    let cache = CacheManager::new(".");

    if !cache.exists() {
        println!("No cache to clear.");
        return Ok(());
    }

    if !skip_confirm {
        println!(
            "This will delete the local Reflex cache at: {:?}",
            cache.path()
        );
        print!("Are you sure? [y/N] ");
        use std::io::{self, Write};
        #[expect(clippy::disallowed_methods, reason = "the CLI's prompt")]
        io::stdout().flush()?;

        let mut input = String::new();
        io::stdin().read_line(&mut input)?;

        if !input.trim().eq_ignore_ascii_case("y") {
            println!("Cancelled.");
            return Ok(());
        }
    }

    cache.clear()?;
    println!("Cache cleared successfully.");

    Ok(())
}

/// Handle the `list-files` subcommand
pub(super) fn handle_list_files(
    as_json: bool,
    pretty_json: bool,
    lang_filter: Option<String>,
    glob_patterns: Vec<String>,
) -> Result<()> {
    use crate::models::Language;

    let cache = CacheManager::new(".");

    if !cache.exists() {
        anyhow::bail!(
            "No index found in current directory.\n\
             \n\
             Run 'rfx index' to build the code search index first.\n\
             This will scan all files in the current directory and create a .reflex/ cache.\n\
             \n\
             Example:\n\
             $ rfx index            # Index current directory\n\
             $ rfx list-files       # List indexed files"
        );
    }

    // Validate --lang if provided (REF-94)
    let lang_name_filter: Option<String> = if let Some(ref lang_str) = lang_filter {
        if Language::from_name(lang_str).is_none() {
            anyhow::bail!(
                "Unknown language: '{}'\n\nSupported languages:\n  {}\n\nExample: rfx list-files --lang rust",
                lang_str,
                Language::supported_names_help()
            );
        }
        // Normalise to the canonical lowercase name stored in the DB
        Some(lang_str.to_lowercase())
    } else {
        None
    };

    // Build globset for --glob filtering
    // Same gitignore rules as `rfx query --glob`.
    let glob_set = crate::query::result::build_glob_set(&glob_patterns, "glob");

    let all_files = cache.list_files()?;

    let files: Vec<_> = all_files
        .into_iter()
        .filter(|f| {
            // Language filter: compare lowercase language name
            if let Some(ref wanted_lang) = lang_name_filter
                && !f.language.to_lowercase().starts_with(wanted_lang.as_str())
                && f.language.to_lowercase() != *wanted_lang
            {
                return false;
            }
            // Glob filter
            if let Some(ref gs) = glob_set
                && !gs.is_match(&f.path)
            {
                return false;
            }
            true
        })
        .collect();

    if as_json {
        let total = files.len();
        let envelope = serde_json::json!({ "files": files, "total": total });
        super::print_json_with_status(envelope, pretty_json)?;
    } else if files.is_empty() {
        println!("No files indexed yet.");
    } else {
        println!("Indexed Files ({} total):", files.len());
        println!();
        for file in &files {
            println!("  {} ({})", file.path, file.language);
        }
    }

    Ok(())
}

/// Handle the `mcp` subcommand
pub(super) fn handle_mcp(no_update: bool, editor_workspace: bool) -> Result<()> {
    log::info!("Starting MCP server");
    let root = if editor_workspace {
        editor_root(
            crate::env_vars::WORKSPACE_FOLDER_PATHS.get_os(),
            super::command_root()?,
            crate::semantic::config::user_home_dir(),
        )?
    } else {
        std::path::PathBuf::from(".")
    };
    crate::mcp::run_mcp_server(&root, no_update)
}

/// The folder an editor has open: `named` (its first directory, comma-separated when
/// there are several), else `cwd`. The home directory or `/` is refused: the first
/// tool call would index all of it.
fn editor_root(
    named: Option<std::ffi::OsString>,
    cwd: std::path::PathBuf,
    home: Option<std::path::PathBuf>,
) -> Result<std::path::PathBuf> {
    use std::path::PathBuf;
    if let Some(named) = named {
        let whole = PathBuf::from(&named);
        if whole.is_dir() {
            return Ok(whole);
        }
        if let Some(first) = named
            .into_string()
            .ok()
            .and_then(|list| list.split(',').map(PathBuf::from).find(|p| p.is_dir()))
        {
            return Ok(first);
        }
    }
    if cwd.parent().is_none() || home.is_some_and(|home| home == cwd) {
        anyhow::bail!(
            "the editor named no workspace (WORKSPACE_FOLDER_PATHS) and started the server in {}; not indexing it. Open a folder, or set up this server in the project's own MCP config",
            cwd.display()
        );
    }
    Ok(cwd)
}

/// Handle the `context` command
#[allow(clippy::too_many_arguments)]
pub(super) fn handle_context(
    structure: bool,
    path: Option<String>,
    file_types: bool,
    project_type: bool,
    framework: bool,
    entry_points: bool,
    test_layout: bool,
    config_files: bool,
    depth: usize,
    json: bool,
) -> Result<()> {
    let cache = CacheManager::new(".");

    if !cache.exists() {
        anyhow::bail!(
            "No index found in current directory.\n\
             \n\
             Run 'rfx index' to build the code search index first.\n\
             \n\
             Example:\n\
             $ rfx index                  # Index current directory\n\
             $ rfx context                # Generate context"
        );
    }

    // Build context options
    let opts = crate::context::ContextOptions {
        structure,
        path,
        file_types,
        project_type,
        framework,
        entry_points,
        test_layout,
        config_files,
        depth,
        json,
    };

    // Generate context
    let context_output = crate::context::generate_context(&cache, &opts)
        .context("Failed to generate codebase context")?;

    // Print output. The JSON answer says whether to trust it, like every other one.
    if json {
        let value: serde_json::Value = serde_json::from_str(&context_output)
            .context("Failed to read the generated context JSON")?;
        super::print_json_with_status(value, true)?;
    } else {
        println!("{}", context_output);
    }

    Ok(())
}

#[cfg(test)]
mod editor_root_tests {
    use super::editor_root;

    #[test]
    fn named_folder_wins_and_home_is_refused() {
        let a = tempfile::tempdir().unwrap();
        let home = tempfile::tempdir().unwrap();
        let (a, home) = (a.path().to_path_buf(), home.path().to_path_buf());
        let list = format!("{},{}", a.display(), home.display());
        for named in [a.display().to_string(), list] {
            let root = editor_root(Some(named.into()), home.clone(), Some(home.clone()));
            assert_eq!(root.unwrap(), a);
        }
        assert_eq!(editor_root(None, a.clone(), Some(home.clone())).unwrap(), a);
        assert!(editor_root(None, home.clone(), Some(home.clone())).is_err());
        assert!(editor_root(Some("".into()), "/".into(), None).is_err());
    }
}
