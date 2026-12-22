use crate::cache::CacheManager;
use anyhow::Result;
use std::path::PathBuf;

/// Handle the `analyze` subcommand
#[allow(clippy::too_many_arguments)]
pub(super) fn handle_analyze(
    circular: bool,
    hotspots: bool,
    min_dependents: usize,
    unused: bool,
    islands: bool,
    min_island_size: usize,
    max_island_size: Option<usize>,
    format: String,
    as_json: bool,
    pretty_json: bool,
    count_only: bool,
    all: bool,
    _plain: bool,
    _glob_patterns: Vec<String>,
    _exclude_patterns: Vec<String>,
    _force: bool,
    limit: Option<usize>,
    offset: Option<usize>,
    sort: Option<String>,
) -> Result<()> {
    use crate::dependency::DependencyIndex;
    use crate::mcp::{GraphList, analyze_list_result, merge_warnings};

    log::info!("Starting analyze command");

    let cache = CacheManager::new(".");

    if !cache.exists() {
        anyhow::bail!(
            "No index found in current directory.\n\
             \n\
             Run 'rfx index' to build the code search index first.\n\
             \n\
             Example:\n\
             $ rfx index             # Index current directory\n\
             $ rfx analyze           # Run dependency analysis"
        );
    }

    let deps_index = DependencyIndex::new(cache);

    // On stderr, so stdout stays parseable in every format
    let warnings = deps_index.low_resolution_warnings().unwrap_or_default();
    for warning in &warnings {
        eprintln!("Warning: {warning}");
    }

    // JSON mode overrides format
    let format = if as_json { "json" } else { &format };

    // Smart limit handling for analyze commands (default: 200 per page)
    let final_limit = if all {
        None // --all means no limit
    } else if let Some(user_limit) = limit {
        Some(user_limit) // Use user-specified limit
    } else {
        Some(200) // Default: limit to 200 results per page for token efficiency
    };

    // If no specific flags, show summary
    if !circular && !hotspots && !unused && !islands {
        return handle_analyze_summary(
            &deps_index,
            min_dependents,
            count_only,
            as_json,
            pretty_json,
        );
    }

    let lists = [
        (circular, GraphList::Circular),
        (hotspots, GraphList::Hotspots { min_dependents }),
        (unused, GraphList::Unused),
        (
            islands,
            GraphList::Islands {
                min_size: min_island_size,
                max_size: max_island_size,
            },
        ),
    ];
    for (asked, list) in lists {
        if !asked {
            continue;
        }
        let offset = offset.unwrap_or(0);
        let page = analyze_list_result(&deps_index, list, final_limit, offset, sort.as_deref())?;
        if format == "json" {
            let mut answer = if count_only {
                serde_json::json!({"count": page["pagination"]["total"]})
            } else {
                page
            };
            merge_warnings(&mut answer, warnings.clone());
            super::print_json_with_status(answer, pretty_json)?;
        } else {
            print_graph_list(list, &page, format, count_only)?;
        }
    }

    Ok(())
}

/// Handle analyze summary (default --analyze behavior)
fn handle_analyze_summary(
    deps_index: &crate::dependency::DependencyIndex,
    min_dependents: usize,
    count_only: bool,
    as_json: bool,
    pretty_json: bool,
) -> Result<()> {
    if as_json {
        let mut summary = crate::mcp::analyze_summary_result(deps_index, min_dependents)?;
        crate::mcp::merge_warnings(
            &mut summary,
            deps_index.low_resolution_warnings().unwrap_or_default(),
        );
        return super::print_json_with_status(summary, pretty_json);
    }

    // Gather counts, from one read of the import graph
    let graph = deps_index.import_graph()?;
    let cycles = graph.cycles();
    let hotspots = graph.hotspots(None, min_dependents);
    let unused = graph.unused();
    let all_islands = graph.islands();

    // Split islands into meaningful clusters (2+ files) vs isolated singletons.
    // This matches what `--islands` shows by default (min_island_size=1 but with a
    // max_island_size cap that trims the dominant cluster).
    let vendored = deps_index.vendored_file_count()?;
    let multi_file_islands = all_islands.iter().filter(|i| i.len() >= 2).count();
    let singleton_islands = all_islands.len() - multi_file_islands;

    if count_only {
        // Just show counts without any extra formatting
        println!("{} circular dependencies", cycles.len());
        println!(
            "{} hotspots ({}+ dependents)",
            hotspots.len(),
            min_dependents
        );
        println!("{} unused files", unused.len());
        println!(
            "{} islands ({} multi-file, {} isolated)",
            all_islands.len(),
            multi_file_islands,
            singleton_islands
        );
        if vendored > 0 {
            println!("{} vendored files (not in the graph)", vendored);
        }
    } else {
        // Full summary with headers and suggestions
        println!("Dependency Analysis Summary\n");

        // Circular dependencies
        println!("Circular Dependencies: {} cycle(s)", cycles.len());

        // Hotspots
        println!(
            "Hotspots: {} file(s) with {}+ dependents",
            hotspots.len(),
            min_dependents
        );

        // Unused
        println!("Unused Files: {} file(s)", unused.len());

        // Islands — show both total and the multi-file breakdown so the count matches --islands
        if singleton_islands > 0 {
            println!(
                "Islands: {} disconnected component(s) ({} clusters of 2+ files, {} isolated files)",
                all_islands.len(),
                multi_file_islands,
                singleton_islands
            );
        } else {
            println!("Islands: {} disconnected component(s)", all_islands.len());
        }
        if vendored > 0 {
            println!(
                "Vendored: {} file(s), searchable but not in the import graph",
                vendored
            );
        }

        println!("\nUse specific flags for detailed results:");
        println!("  rfx analyze --circular");
        println!("  rfx analyze --hotspots");
        println!("  rfx analyze --unused");
        println!("  rfx analyze --islands");
    }

    Ok(())
}

/// Handle the `deps` subcommand
pub(super) fn handle_deps(
    file: PathBuf,
    reverse: bool,
    depth: usize,
    format: String,
    as_json: bool,
    pretty_json: bool,
) -> Result<()> {
    use crate::dependency::DependencyIndex;

    log::info!("Starting deps command");
    // Reverse lists direct importers only; the depth used to be ignored without a word
    // (the MCP `get_dependencies` refuses the pair too).
    if reverse && depth != 1 {
        anyhow::bail!(
            "--reverse and --depth cannot be combined: --reverse lists the files that import this one directly"
        );
    }

    let cache = CacheManager::new(".");

    if !cache.exists() {
        anyhow::bail!(
            "No index found in current directory.\n\
             \n\
             Run 'rfx index' to build the code search index first.\n\
             \n\
             Example:\n\
             $ rfx index          # Index current directory\n\
             $ rfx deps <file>    # Analyze dependencies"
        );
    }

    let deps_index = DependencyIndex::new(cache);

    // JSON mode overrides format
    let format = if as_json { "json" } else { &format };

    // A path outside the root (absolute, or climbing above it with `..`) is refused;
    // a suffix match (`mcp.rs` → `src/mcp.rs`) is named. Output uses the indexed path.
    let given = crate::index_path::slash(&file);
    let root = super::command_root()?;
    let named = deps_index
        .find_named_file(&root, &given)?
        .ok_or_else(|| anyhow::anyhow!("File '{}' not found in index", given))?;
    if let Some(note) = named.note(&given) {
        eprintln!("Note: {note}");
    }
    let file_id = named.id;
    let file_str = named.path;
    for warning in deps_index.graph_warnings_for(&file_str).unwrap_or_default() {
        eprintln!("Warning: {warning}");
    }

    // `--json` is the MCP `get_dependencies` answer for the same path, from the same
    // handler, so the two cannot drift apart. `update_before` already ran.
    if format == "json" {
        let mut args = serde_json::json!({ "path": given });
        if reverse {
            args["reverse"] = serde_json::json!(true);
        } else if depth != 1 {
            args["depth"] = serde_json::json!(depth);
        }
        let data = crate::mcp::call_tool_data("get_dependencies", args, &root, None)?;
        let text = if pretty_json {
            serde_json::to_string_pretty(&data)?
        } else {
            serde_json::to_string(&data)?
        };
        println!("{text}");
        return Ok(());
    }

    if reverse {
        // Show dependents (who imports this file)
        let dependents = deps_index.get_dependents(file_id)?;
        let paths = deps_index.get_file_paths(&dependents)?;

        match format {
            "tree" => {
                println!("Files that import {}:", file_str);
                // `dependents` is in walk order; `paths` is a HashMap.
                for path in dependents.iter().filter_map(|id| paths.get(id)) {
                    println!("  └─ {}", path);
                }
                eprintln!("\nFound {} dependents", dependents.len());
            }
            "table" => {
                println!("ID     Path");
                println!("-----  ----");
                for id in &dependents {
                    if let Some(path) = paths.get(id) {
                        println!("{:<5}  {}", id, path);
                    }
                }
                eprintln!("\nFound {} dependents", dependents.len());
            }
            _ => {
                anyhow::bail!("Unknown format '{}'. Supported: json, tree, table", format);
            }
        }
    } else {
        // Show dependencies (what this file imports)
        if depth == 1 {
            // Direct dependencies only
            let deps = deps_index.get_dependencies(file_id)?;

            match format {
                "tree" => {
                    println!("Dependencies of {}:", file_str);
                    for dep in &deps {
                        let type_label = match dep.import_type {
                            crate::models::ImportType::Internal => "[internal]",
                            crate::models::ImportType::External => "[external]",
                            crate::models::ImportType::Stdlib => "[stdlib]",
                            crate::models::ImportType::ModDecl => "[mod_decl]",
                        };
                        println!(
                            "  └─ {} {} (line {})",
                            dep.imported_path, type_label, dep.line_number
                        );
                    }
                    eprintln!("\nFound {} dependencies", deps.len());
                }
                "table" => {
                    println!("Path                          Type       Line");
                    println!("----------------------------  ---------  ----");
                    for dep in &deps {
                        let type_str = match dep.import_type {
                            crate::models::ImportType::Internal => "internal",
                            crate::models::ImportType::External => "external",
                            crate::models::ImportType::Stdlib => "stdlib",
                            crate::models::ImportType::ModDecl => "mod_decl",
                        };
                        println!(
                            "{:<28}  {:<9}  {}",
                            dep.imported_path, type_str, dep.line_number
                        );
                    }
                    eprintln!("\nFound {} dependencies", deps.len());
                }
                _ => {
                    anyhow::bail!("Unknown format '{}'. Supported: json, tree, table", format);
                }
            }
        } else {
            // Transitive dependencies (depth > 1)
            // By depth, then walk order: the id order of a full build.
            let transitive = deps_index.get_transitive_deps_ordered(file_id, depth)?;
            let file_ids: Vec<_> = transitive.iter().map(|&(id, _)| id).collect();
            let paths = deps_index.get_file_paths(&file_ids)?;

            match format {
                "tree" => {
                    println!("Dependencies of {} (depth {}):", file_str, depth);
                    // Skip depth 0 (the file itself)
                    for (id, d) in transitive.iter().filter(|(_, d)| *d > 0) {
                        if let Some(path) = paths.get(id) {
                            println!("{}└─ {}", "  ".repeat(*d - 1), path);
                        }
                    }
                    eprintln!("\nFound {} transitive dependencies", transitive.len());
                }
                "table" => {
                    println!("Depth  File ID  Path");
                    println!("-----  -------  ----");
                    // "File ID" is the id a full build gives the file (its 1-based
                    // walk position), not the stable internal id.
                    let ranks = deps_index.walk_ranks(&file_ids)?;
                    for (id, d) in &transitive {
                        if let Some(path) = paths.get(id) {
                            let shown = ranks.get(id).copied().unwrap_or(*id);
                            println!("{:<5}  {:<7}  {}", d, shown, path);
                        }
                    }
                    eprintln!("\nFound {} transitive dependencies", transitive.len());
                }
                _ => {
                    anyhow::bail!("Unknown format '{}'. Supported: json, tree, table", format);
                }
            }
        }
    }

    Ok(())
}

/// One `analyze` list as text, from its JSON answer. The results go to stdout, the
/// count under them to stderr.
fn print_graph_list(
    list: crate::mcp::GraphList,
    page: &serde_json::Value,
    format: &str,
    count_only: bool,
) -> Result<()> {
    use crate::mcp::GraphList::{Circular, Hotspots, Islands, Unused};

    let number = |v: &serde_json::Value| v.as_u64().unwrap_or(0);
    let total = number(&page["pagination"]["total"]);
    let offset = number(&page["pagination"]["offset"]);
    let results = page["results"].as_array().map_or(&[][..], Vec::as_slice);
    let count = results.len() as u64;
    let filter = &page["filter"];
    let filter_note = if filter.is_null() {
        String::new()
    } else {
        format!(
            " ({} component(s) excluded by size filter {}-{}; use --min-island-size/--max-island-size to adjust)",
            filter["excluded_count"], filter["min_size"], filter["max_size"]
        )
    };

    if count_only {
        match list {
            Circular => println!("Found {total} circular dependencies"),
            Hotspots { min_dependents } => {
                println!("Found {total} hotspots with {min_dependents}+ dependents")
            }
            Unused => println!("Found {total} unused files"),
            Islands { .. } => println!("Found {total} islands{filter_note}"),
        }
        return Ok(());
    }
    if results.is_empty() {
        match list {
            Circular if total == 0 => println!("No circular dependencies found."),
            Circular => println!("No circular dependencies found at offset {offset}."),
            Hotspots { .. } if total == 0 => println!("No hotspots found."),
            Hotspots { .. } => println!("No hotspots found at offset {offset}."),
            Unused if total == 0 => {
                println!("No unused files found (all files have incoming dependencies).")
            }
            Unused => println!("No unused files found at offset {offset}."),
            Islands { .. } if offset < total && filter.is_null() => println!("No islands found."),
            Islands { .. } if offset < total => println!("No islands found{filter_note}"),
            Islands { .. } if !filter.is_null() => {
                println!("No islands at offset {offset}{filter_note}")
            }
            Islands { .. } => println!("No islands found at offset {offset}."),
        }
        return Ok(());
    }

    let table = match format {
        "tree" => false,
        "table" => true,
        _ => anyhow::bail!("Unknown format '{}'. Supported: json, tree, table", format),
    };
    match (list, table) {
        (Circular, false) => println!("Circular Dependencies Found:"),
        (Circular, true) => println!("Cycle  Files in Cycle\n-----  --------------"),
        (Hotspots { .. }, false) => println!("Hotspots (Most-Imported Files):"),
        (Hotspots { .. }, true) => println!("Rank  Imports  File\n----  -------  ----"),
        (Unused, false) => println!("Unused Files (No Incoming Dependencies):"),
        (Unused, true) => println!("Path\n----"),
        (Islands { .. }, false) => println!("Islands (Disconnected Components):"),
        (Islands { .. }, true) => println!("Island  Size  Files\n------  ----  -----"),
    }
    for (n, result) in (1..).zip(results) {
        let path = result["path"].as_str().or(result.as_str()).unwrap_or("");
        let paths: Vec<&str> = result["paths"]
            .as_array()
            .map(|p| p.iter().filter_map(|p| p.as_str()).collect())
            .unwrap_or_default();
        let (imports, id, size) = (
            number(&result["import_count"]),
            number(&result["island_id"]),
            number(&result["size"]),
        );
        match (list, table) {
            (Circular, false) => {
                println!("\nCycle {n}:");
                for path in &paths {
                    println!("  → {path}");
                }
                if let Some(first) = paths.first() {
                    println!("  → {first} (cycle completes)");
                }
            }
            (Circular, true) => println!("{n:<5}  {}", paths.join(" → ")),
            (Hotspots { .. }, false) => println!("  {n}. {path} ({imports} imports)"),
            (Hotspots { .. }, true) => println!("{n:<4}  {imports:<7}  {path}"),
            (Unused, false) => println!("  {n}. {path}"),
            (Unused, true) => println!("{path}"),
            (Islands { .. }, false) => {
                println!("\nIsland {id} ({size} files):");
                for path in &paths {
                    println!("  ├─ {path}");
                }
            }
            (Islands { .. }, true) => println!("{id:<6}  {size:<4}  {}", paths.join(", ")),
        }
    }

    let what = match list {
        Circular => "cycles",
        Hotspots { .. } => "hotspots",
        Unused => "unused files",
        Islands { .. } => "island(s)",
    };
    match list {
        Islands { .. } if total > count => {
            eprintln!("\nShowing {count}/{total} islands{filter_note}")
        }
        _ if total > count => eprintln!("\nFound {count} {what} ({total} total)"),
        _ => eprintln!("\nFound {count} {what}{filter_note}"),
    }
    if page["pagination"]["has_more"] == true {
        eprintln!("Use --limit and --offset to paginate");
    }
    Ok(())
}
