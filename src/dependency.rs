//! Dependency tracking and graph analysis
//!
//! This module provides functionality for tracking file dependencies (imports/includes)
//! and analyzing the dependency graph of a codebase.
//!
//! # Architecture
//!
//! The system uses a "depth-1 storage" approach:
//! - Only direct dependencies are stored in the database
//! - Deeper relationships are computed on-demand via graph traversal
//! - This provides O(n) storage while enabling any-depth queries
//!
//! # Example
//!
//! ```no_run
//! use reflex::dependency::DependencyIndex;
//! use reflex::cache::CacheManager;
//!
//! let cache = CacheManager::new(".");
//! let deps = DependencyIndex::new(cache);
//!
//! // Get direct dependencies of a file
//! let file_deps = deps.get_dependencies(42)?;
//!
//! // Get files that import this file (reverse lookup)
//! let dependents = deps.get_dependents(42)?;
//!
//! // Traverse dependency graph to depth 3
//! let transitive = deps.get_transitive_deps(42, 3)?;
//! # Ok::<(), anyhow::Error>(())
//! ```

use anyhow::{Context, Result};
use rusqlite::Connection;
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;

use crate::cache::CacheManager;
use crate::models::{Dependency, DependencyInfo, ImportType};

/// In-memory `path → file_id` lookup for the indexer's dependency phase.
///
/// Built once from the `files` table after the files transaction commits, then
/// answers the same question as [`DependencyIndex::get_file_id_by_path`] without
/// a SQLite connection per call: exact match first, then a unique suffix match.
/// Before 2.0.0 every miss ran `SELECT … WHERE path LIKE '%' || ?`, a full scan
/// of the `files` table, and a Kubernetes-sized tree spent ~500 s of a ~530 s
/// index in that loop.
///
/// The suffix match is ASCII-case-insensitive, like SQLite `LIKE`, but `_` and
/// `%` in the probe are literal. `LIKE` treated them as wildcards, so a probe of
/// `foo_bar.h` also matched `fooXbar.h` and reported a false ambiguity; a
/// filename's underscore is a character, not a pattern.
pub struct PathResolver {
    /// `path → id`, case-sensitive, the `path = ?` fast path.
    exact: HashMap<String, i64>,
    /// `(ASCII-lowercased, byte-reversed path, id)`, sorted by key, so every path
    /// ending in a probe is a contiguous run found by binary search.
    suffix: Vec<(Vec<u8>, i64)>,
}

impl PathResolver {
    /// Load every `(id, path)` row from `files`.
    pub fn from_conn(conn: &Connection) -> Result<Self> {
        let mut stmt = conn
            .prepare("SELECT id, path FROM files")
            .context("Failed to prepare files query")?;
        let rows = stmt
            .query_map([], |row| {
                Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?))
            })
            .context("Failed to read files table")?
            .collect::<std::result::Result<Vec<_>, _>>()
            .context("Failed to read files rows")?;
        Ok(Self::from_rows(rows))
    }

    /// Build from `(id, path)` pairs.
    pub fn from_rows(rows: impl IntoIterator<Item = (i64, String)>) -> Self {
        let rows = rows.into_iter();
        let (lower, _) = rows.size_hint();
        let mut exact = HashMap::with_capacity(lower);
        let mut suffix = Vec::with_capacity(lower);
        for (id, path) in rows {
            suffix.push((Self::suffix_key(&path), id));
            exact.insert(path, id);
        }
        suffix.sort_unstable();
        Self { exact, suffix }
    }

    /// Number of paths known to the resolver.
    pub fn len(&self) -> usize {
        self.exact.len()
    }

    /// Whether the resolver knows no paths.
    pub fn is_empty(&self) -> bool {
        self.exact.is_empty()
    }

    fn suffix_key(path: &str) -> Vec<u8> {
        path.bytes().rev().map(|b| b.to_ascii_lowercase()).collect()
    }

    /// Add `path` with `id` (replacing the id a known path had).
    pub fn insert(&mut self, id: i64, path: &str) {
        if let Some(old) = self.exact.insert(path.to_string(), id) {
            self.remove_suffix(path, old);
        }
        let entry = (Self::suffix_key(path), id);
        let at = self.suffix.partition_point(|e| *e < entry);
        self.suffix.insert(at, entry);
    }

    /// Forget `path`.
    pub fn remove(&mut self, path: &str) {
        if let Some(id) = self.exact.remove(path) {
            self.remove_suffix(path, id);
        }
    }

    fn remove_suffix(&mut self, path: &str, id: i64) {
        let entry = (Self::suffix_key(path), id);
        if let Ok(at) = self.suffix.binary_search(&entry) {
            self.suffix.remove(at);
        }
    }

    /// The id of exactly `path` (an index path), no suffix match.
    pub fn get_exact(&self, path: &str) -> Option<i64> {
        self.exact.get(path).copied()
    }

    /// Same contract as [`DependencyIndex::get_file_id_by_path`] for an index path
    /// (the resolver's `IndexPath::named` answer): `Ok(Some)` on an exact or
    /// unique-suffix match, `Ok(None)` on no match, `Err` when the suffix is
    /// ambiguous.
    pub fn get_file_id_by_path(&self, path: &str) -> Result<Option<i64>> {
        if let Some(&id) = self.exact.get(path) {
            return Ok(Some(id));
        }

        // The whole path or a suffix of whole segments, ASCII case-insensitive:
        // `a.h` matches `include/a.h`, not `lib/xa.h`
        let probe = Self::suffix_key(path);
        let start = self
            .suffix
            .partition_point(|(key, _)| key.as_slice() < probe.as_slice());
        let mut matches = self.suffix[start..]
            .iter()
            .take_while(|(key, _)| key.starts_with(&probe))
            .filter(|(key, _)| key.len() == probe.len() || key[probe.len()] == b'/');
        match (matches.next(), matches.next()) {
            (None, _) => Ok(None),
            (Some((_, id)), None) => Ok(Some(*id)),
            (Some(_), Some(_)) => anyhow::bail!(
                "Ambiguous path '{}' matches multiple files\n\nPlease be more specific.",
                path
            ),
        }
    }
}

/// Writes dependency and export rows on a connection inside a transaction the
/// caller holds (the index run commits `files`, dependency and export rows once).
///
/// Statements are prepared once and reused. Until 2.0.0 the indexer opened a
/// fresh connection for each lookup, each per-file `DELETE` and each per-file
/// insert batch, committing (and fsyncing) twice per file and once per export row.
pub struct DependencyWriter<'c> {
    tx: &'c Connection,
    deps: usize,
    exports: usize,
}

impl<'c> DependencyWriter<'c> {
    const INSERT_DEPENDENCY: &'static str = "INSERT INTO file_dependencies \
         (file_id, imported_path, resolved_file_id, import_type, line_number, imported_symbols, \
          resolved_package, resolved_member) \
         VALUES (?, ?, ?, ?, ?, ?, ?, ?)";
    const INSERT_EXPORT: &'static str = "INSERT INTO file_exports \
         (file_id, exported_symbol, source_path, resolved_source_id, line_number) \
         VALUES (?, ?, ?, ?, ?)";

    /// Write on `conn`, inside a transaction the caller holds.
    pub fn new(conn: &'c Connection) -> Self {
        Self {
            tx: conn,
            deps: 0,
            exports: 0,
        }
    }

    /// Drop every dependency row of `file_id`, then insert `deps`.
    ///
    /// Equivalent to `clear_dependencies` followed by `batch_insert_dependencies`.
    pub fn replace_dependencies(&mut self, file_id: i64, deps: &[Dependency]) -> Result<()> {
        self.tx
            .prepare_cached("DELETE FROM file_dependencies WHERE file_id = ?")?
            .execute([file_id])?;
        if deps.is_empty() {
            return Ok(());
        }
        let mut stmt = self.tx.prepare_cached(Self::INSERT_DEPENDENCY)?;
        for dep in deps {
            let symbols_json = dep
                .imported_symbols
                .as_ref()
                .map(|syms| serde_json::to_string(syms).unwrap_or_else(|_| "[]".to_string()));
            stmt.execute(rusqlite::params![
                dep.file_id,
                dep.imported_path,
                dep.resolved_file_id,
                import_type_str(&dep.import_type),
                dep.line_number as i64,
                symbols_json,
                dep.resolved_package,
                dep.resolved_member,
            ])?;
        }
        self.deps += deps.len();
        Ok(())
    }

    /// Drop every package membership of `file_id`, then record `members`
    /// (`(package key, member)`; member `""` for a whole-directory package).
    pub fn replace_members(&mut self, file_id: i64, members: &[(String, String)]) -> Result<()> {
        self.tx
            .prepare_cached("DELETE FROM package_members WHERE file_id = ?")?
            .execute([file_id])?;
        let mut stmt = self.tx.prepare_cached(
            "INSERT OR IGNORE INTO package_members (package, member, file_id) VALUES (?, ?, ?)",
        )?;
        for (package, member) in members {
            stmt.execute(rusqlite::params![package, member, file_id])?;
        }
        Ok(())
    }

    /// Drop every dependency, export and package-membership row (a full build
    /// writes them all again).
    pub fn clear_all(&mut self) -> Result<()> {
        self.tx.execute_batch(
            "DELETE FROM file_dependencies;
             DELETE FROM file_exports;
             DELETE FROM package_members;",
        )?;
        Ok(())
    }

    /// Drop every export row of `file_id` (exports have no key to replace them by).
    pub fn clear_exports(&mut self, file_id: i64) -> Result<()> {
        self.tx
            .prepare_cached("DELETE FROM file_exports WHERE file_id = ?")?
            .execute([file_id])?;
        Ok(())
    }

    /// Insert one export row (same columns as [`DependencyIndex::insert_export`]).
    pub fn insert_export(
        &mut self,
        file_id: i64,
        exported_symbol: Option<&str>,
        source_path: &str,
        resolved_source_id: Option<i64>,
        line_number: usize,
    ) -> Result<()> {
        self.tx
            .prepare_cached(Self::INSERT_EXPORT)?
            .execute(rusqlite::params![
                file_id,
                exported_symbol,
                source_path,
                resolved_source_id,
                line_number as i64,
            ])?;
        self.exports += 1;
        Ok(())
    }

    /// `(dependencies, exports)` written so far.
    pub fn counts(&self) -> (usize, usize) {
        (self.deps, self.exports)
    }
}

fn import_type_str(import_type: &ImportType) -> &'static str {
    match import_type {
        ImportType::Internal => "internal",
        ImportType::External => "external",
        ImportType::Stdlib => "stdlib",
        ImportType::ModDecl => "mod_decl",
    }
}

/// Below this many internal imports a language's resolution rate is not reported.
pub const LOW_RESOLUTION_MIN_IMPORTS: usize = 100;

/// A language whose resolved share of internal imports is below this gets a warning.
pub const LOW_RESOLUTION_RATE: f64 = 0.5;

/// Internal imports of one language and how many resolve to an indexed file.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct LanguageResolution {
    /// The `files.language` name (`Go`, `CSharp`, …).
    pub language: String,
    pub internal: usize,
    pub resolved: usize,
}

impl LanguageResolution {
    pub fn rate(&self) -> f64 {
        if self.internal == 0 {
            1.0
        } else {
            self.resolved as f64 / self.internal as f64
        }
    }

    pub fn is_low(&self) -> bool {
        self.internal >= LOW_RESOLUTION_MIN_IMPORTS && self.rate() < LOW_RESOLUTION_RATE
    }

    pub fn warning(&self) -> String {
        let name = match self.language.as_str() {
            "CSharp" => "C#",
            "Cpp" => "C++",
            other => other,
        };
        format!(
            "{name}: {} of {} internal imports ({:.1}%) resolve to indexed files; \
             islands, unused files, hotspots, cycles and dependents for {name} files are incomplete",
            self.resolved,
            self.internal,
            self.rate() * 100.0
        )
    }
}

/// Manages dependency storage and graph operations
pub struct DependencyIndex {
    cache: Option<CacheManager>,
    db_path: PathBuf,
}

impl DependencyIndex {
    /// Create a new dependency index for the given cache
    pub fn new(cache: CacheManager) -> Self {
        let db_path = cache.path().join("meta.db");
        Self {
            cache: Some(cache),
            db_path,
        }
    }

    /// Create a dependency index pointing directly at a database file.
    ///
    /// Used by Pulse to run analysis against snapshot databases.
    pub fn from_db_path(db_path: impl Into<PathBuf>) -> Self {
        Self {
            cache: None,
            db_path: db_path.into(),
        }
    }

    /// Get a reference to the cache manager.
    ///
    /// Panics if this index was created via `from_db_path()`.
    pub fn get_cache(&self) -> &CacheManager {
        self.cache
            .as_ref()
            .expect("DependencyIndex created with from_db_path has no CacheManager")
    }

    /// Open a database connection to the backing store.
    fn open_conn(&self) -> Result<Connection> {
        crate::cache::open_meta_db(&self.db_path).context("Failed to open database")
    }

    /// Insert a dependency into the database
    ///
    /// # Arguments
    ///
    /// * `file_id` - Source file ID
    /// * `imported_path` - Import path as written in source
    /// * `resolved_file_id` - Resolved target file ID (None if external/stdlib)
    /// * `import_type` - Type of import (internal/external/stdlib)
    /// * `line_number` - Line where import appears
    /// * `imported_symbols` - Optional list of imported symbols
    pub fn insert_dependency(
        &self,
        file_id: i64,
        imported_path: String,
        resolved_file_id: Option<i64>,
        import_type: ImportType,
        line_number: usize,
        imported_symbols: Option<Vec<String>>,
    ) -> Result<()> {
        let conn = self.open_conn()?;

        let import_type_str = match import_type {
            ImportType::Internal => "internal",
            ImportType::External => "external",
            ImportType::Stdlib => "stdlib",
            ImportType::ModDecl => "mod_decl",
        };

        let symbols_json = imported_symbols
            .as_ref()
            .map(|syms| serde_json::to_string(syms).unwrap_or_else(|_| "[]".to_string()));

        conn.execute(
            "INSERT INTO file_dependencies (file_id, imported_path, resolved_file_id, import_type, line_number, imported_symbols)
             VALUES (?, ?, ?, ?, ?, ?)",
            rusqlite::params![
                file_id,
                imported_path,
                resolved_file_id,
                import_type_str,
                line_number as i64,
                symbols_json,
            ],
        )?;

        Ok(())
    }

    /// Insert an export into the database
    ///
    /// # Arguments
    ///
    /// * `file_id` - Source file ID containing the export statement
    /// * `exported_symbol` - Symbol name being exported (None for wildcard exports)
    /// * `source_path` - Path where the symbol is re-exported from
    /// * `resolved_source_id` - Resolved target file ID (None if unresolved)
    /// * `line_number` - Line where export appears
    pub fn insert_export(
        &self,
        file_id: i64,
        exported_symbol: Option<String>,
        source_path: String,
        resolved_source_id: Option<i64>,
        line_number: usize,
    ) -> Result<()> {
        let conn = self.open_conn()?;

        conn.execute(
            "INSERT INTO file_exports (file_id, exported_symbol, source_path, resolved_source_id, line_number)
             VALUES (?, ?, ?, ?, ?)",
            rusqlite::params![
                file_id,
                exported_symbol,
                source_path,
                resolved_source_id,
                line_number as i64,
            ],
        )?;

        Ok(())
    }

    /// Batch insert multiple dependencies in a single transaction
    ///
    /// More efficient than individual inserts for bulk operations.
    pub fn batch_insert_dependencies(&self, dependencies: &[Dependency]) -> Result<()> {
        if dependencies.is_empty() {
            return Ok(());
        }

        let mut conn = self.open_conn()?;

        let tx = conn.transaction()?;

        for dep in dependencies {
            let import_type_str = match dep.import_type {
                ImportType::Internal => "internal",
                ImportType::External => "external",
                ImportType::Stdlib => "stdlib",
                ImportType::ModDecl => "mod_decl",
            };

            let symbols_json = dep
                .imported_symbols
                .as_ref()
                .map(|syms| serde_json::to_string(syms).unwrap_or_else(|_| "[]".to_string()));

            tx.execute(
                DependencyWriter::INSERT_DEPENDENCY,
                rusqlite::params![
                    dep.file_id,
                    dep.imported_path,
                    dep.resolved_file_id,
                    import_type_str,
                    dep.line_number as i64,
                    symbols_json,
                    dep.resolved_package,
                    dep.resolved_member,
                ],
            )?;
        }

        tx.commit()?;
        log::debug!("Batch inserted {} dependencies", dependencies.len());
        Ok(())
    }

    /// Get all direct dependencies for a file
    ///
    /// Returns a list of files/modules that this file imports.
    pub fn get_dependencies(&self, file_id: i64) -> Result<Vec<Dependency>> {
        let conn = self.open_conn()?;

        let mut stmt = conn.prepare(
            "SELECT file_id, imported_path, resolved_file_id, import_type, line_number, imported_symbols,
                    resolved_package, resolved_member
             FROM file_dependencies
             WHERE file_id = ?
             ORDER BY line_number",
        )?;

        let deps = stmt
            .query_map([file_id], |row| {
                let import_type_str: String = row.get(3)?;
                let import_type = match import_type_str.as_str() {
                    "internal" => ImportType::Internal,
                    "external" => ImportType::External,
                    "stdlib" => ImportType::Stdlib,
                    "mod_decl" => ImportType::ModDecl,
                    _ => ImportType::External,
                };

                let symbols_json: Option<String> = row.get(5)?;
                let imported_symbols =
                    symbols_json.and_then(|json| serde_json::from_str(&json).ok());

                Ok(Dependency {
                    file_id: row.get(0)?,
                    imported_path: row.get(1)?,
                    resolved_file_id: row.get(2)?,
                    resolved_package: row.get(6)?,
                    resolved_member: row.get(7)?,
                    import_type,
                    line_number: row.get::<_, i64>(4)? as usize,
                    imported_symbols,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;

        Ok(deps)
    }

    /// Get all files that depend on this file (reverse lookup)
    ///
    /// Returns a list of file IDs that import this file.
    /// Uses `resolved_file_id` column for instant SQL lookup (sub-10ms).
    pub fn get_dependents(&self, file_id: i64) -> Result<Vec<i64>> {
        let conn = self.open_conn()?;

        // Pure SQL query on resolved_file_id (instant). Walk order: a full build
        // numbers files in walk order, and ids are stable across updates.
        let mut stmt = conn.prepare(
            "SELECT f.id
             FROM files f
             WHERE f.id IN (SELECT src FROM import_edges WHERE dst = ?)
             ORDER BY f.walk_seq",
        )?;

        let dependents: Vec<i64> = stmt
            .query_map([file_id], |row| row.get(0))?
            .collect::<Result<Vec<_>, _>>()?;

        Ok(dependents)
    }

    /// The files `file_id` imports, each once, in (import row, target walk) order.
    fn direct_targets(&self, file_id: i64) -> Result<Vec<i64>> {
        let conn = self.open_conn()?;
        let mut stmt = conn.prepare_cached(
            "SELECT e.dst FROM import_edges e JOIN files t ON t.id = e.dst
             WHERE e.src = ? ORDER BY e.dep_id, t.walk_seq",
        )?;
        let mut seen = HashSet::new();
        let targets = stmt
            .query_map([file_id], |row| row.get::<_, i64>(0))?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(targets.into_iter().filter(|id| seen.insert(*id)).collect())
    }

    /// For each import of `file_id`, keyed by `(line, imported path)`, the paths of
    /// the files it reaches: the import's own target first, then in walk order.
    fn package_targets(&self, file_id: i64) -> Result<HashMap<(usize, String), Vec<String>>> {
        let conn = self.open_conn()?;
        let mut stmt = conn.prepare(
            "SELECT d.line_number, d.imported_path, t.path
             FROM import_edges e
             JOIN file_dependencies d ON d.id = e.dep_id
             JOIN files t ON t.id = e.dst
             WHERE e.src = ?
             ORDER BY d.id, t.id != COALESCE(d.resolved_file_id, -1), t.path",
        )?;
        let mut out: HashMap<(usize, String), Vec<String>> = HashMap::new();
        let rows = stmt.query_map([file_id], |row| {
            Ok((
                row.get::<_, i64>(0)? as usize,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
            ))
        })?;
        for row in rows {
            let (line, imported, path) = row?;
            out.entry((line, imported)).or_default().push(path);
        }
        Ok(out)
    }

    /// Get dependencies as DependencyInfo (for API output)
    ///
    /// Converts internal Dependency records to simplified DependencyInfo
    /// suitable for JSON output.
    pub fn get_dependencies_info(&self, file_id: i64) -> Result<Vec<DependencyInfo>> {
        let deps = self.get_dependencies(file_id)?;

        let mut packages = self.package_targets(file_id)?;
        let dep_infos = deps
            .into_iter()
            .map(|dep| {
                // A package import, or one that reaches several files (a Python
                // package and its submodules), lists the files it reaches
                let reached = packages.remove(&(dep.line_number, dep.imported_path.clone()));
                let resolved_paths = if dep.resolved_package.is_some() {
                    Some(reached.unwrap_or_default())
                } else {
                    reached.filter(|paths| paths.len() > 1)
                };
                // Try to get the resolved path (all deps are internal now)
                let path = if let Some(resolved_id) = dep.resolved_file_id {
                    // Try to get the actual file path
                    self.get_file_path(resolved_id).unwrap_or(dep.imported_path)
                } else {
                    dep.imported_path
                };

                DependencyInfo {
                    path,
                    line: Some(dep.line_number),
                    symbols: dep.imported_symbols,
                    resolved_paths,
                }
            })
            .collect();

        Ok(dep_infos)
    }

    /// Get transitive dependencies up to a given depth
    ///
    /// Traverses the dependency graph using BFS to find all dependencies
    /// reachable within the specified depth.
    /// Uses `resolved_file_id` column for instant SQL lookup (sub-100ms).
    ///
    /// # Arguments
    ///
    /// * `file_id` - Starting file ID
    /// * `max_depth` - Maximum traversal depth (0 = only direct deps)
    ///
    /// # Returns
    ///
    /// HashMap mapping file_id to depth (distance from start file)
    pub fn get_transitive_deps(
        &self,
        file_id: i64,
        max_depth: usize,
    ) -> Result<HashMap<i64, usize>> {
        let mut visited = HashMap::new();
        let mut queue = VecDeque::new();

        // Start with the initial file at depth 0
        queue.push_back((file_id, 0));
        visited.insert(file_id, 0);

        while let Some((current_id, depth)) = queue.pop_front() {
            if depth >= max_depth {
                continue;
            }

            for resolved_id in self.direct_targets(current_id)? {
                // Only visit if we haven't seen it or found a shorter path
                if let std::collections::hash_map::Entry::Vacant(e) = visited.entry(resolved_id) {
                    e.insert(depth + 1);
                    queue.push_back((resolved_id, depth + 1));
                }
            }
        }

        Ok(visited)
    }

    /// [`get_transitive_deps`](Self::get_transitive_deps) as a list ordered by depth,
    /// then walk order (the id order of a full build), so the same index always
    /// prints the same list. The start file is the first entry, at depth 0.
    pub fn get_transitive_deps_ordered(
        &self,
        file_id: i64,
        max_depth: usize,
    ) -> Result<Vec<(i64, usize)>> {
        let transitive = self.get_transitive_deps(file_id, max_depth)?;
        let ids: Vec<i64> = transitive.keys().copied().collect();
        let ranks = self.walk_ranks(&ids)?;
        let mut ordered: Vec<(i64, usize)> = transitive.into_iter().collect();
        ordered.sort_unstable_by_key(|&(id, depth)| {
            (depth, ranks.get(&id).copied().unwrap_or(i64::MAX), id)
        });
        Ok(ordered)
    }

    /// Detect circular dependencies in the entire codebase
    ///
    /// Uses depth-first search to find cycles in the dependency graph.
    /// Uses `resolved_file_id` column for instant SQL lookup (sub-100ms).
    ///
    /// Returns a list of cycle paths, where each cycle is represented as
    /// a vector of file IDs forming the cycle.
    pub fn detect_circular_dependencies(&self) -> Result<Vec<Vec<i64>>> {
        Ok(self.import_graph()?.cycles())
    }

    /// The whole import graph, read once. `rfx analyze` (summary) and the other
    /// callers that run several of cycles, hotspots, unused and islands load it
    /// once and ask it each; the single-analysis methods load it for one answer.
    pub fn import_graph(&self) -> Result<ImportGraph> {
        ImportGraph::load(&self.open_conn()?)
    }

    /// Get file paths for a list of file IDs
    ///
    /// Useful for converting file ID results to human-readable paths.
    pub fn get_file_paths(&self, file_ids: &[i64]) -> Result<HashMap<i64, String>> {
        let conn = self.open_conn()?;

        let mut paths = HashMap::new();

        for &file_id in file_ids {
            if let Ok(path) =
                conn.query_row("SELECT path FROM files WHERE id = ?", [file_id], |row| {
                    row.get::<_, String>(0)
                })
            {
                paths.insert(file_id, path);
            }
        }

        Ok(paths)
    }

    /// `id → 1-based position in walk order` for the given ids: the id a full
    /// build gives each file (it numbers files 1..N in walk order). Outputs that
    /// sort or print ids use this, so they do not depend on update history.
    pub fn walk_ranks(&self, file_ids: &[i64]) -> Result<HashMap<i64, i64>> {
        let conn = self.open_conn()?;
        let wanted: HashSet<i64> = file_ids.iter().copied().collect();
        let mut stmt = conn.prepare("SELECT id FROM files ORDER BY walk_seq")?;
        let mut ranks = HashMap::with_capacity(wanted.len());
        let ids = stmt.query_map([], |row| row.get::<_, i64>(0))?;
        for (i, id) in ids.enumerate() {
            let id = id?;
            if wanted.contains(&id) {
                ranks.insert(id, i as i64 + 1);
            }
        }
        Ok(ranks)
    }

    /// Get file path for a single file ID
    fn get_file_path(&self, file_id: i64) -> Result<String> {
        let conn = self.open_conn()?;

        let path = conn.query_row("SELECT path FROM files WHERE id = ?", [file_id], |row| {
            row.get::<_, String>(0)
        })?;

        Ok(path)
    }

    /// Find hotspots (most imported files)
    ///
    /// Returns a list of (file_id, count) tuples sorted by import count descending.
    ///
    /// # Arguments
    ///
    /// * `limit` - Maximum number of hotspots to return (None = all)
    /// * `min_dependents` - Minimum number of imports required to be a hotspot (default: 2)
    pub fn find_hotspots(
        &self,
        limit: Option<usize>,
        min_dependents: usize,
    ) -> Result<Vec<(i64, usize)>> {
        Ok(self.import_graph()?.hotspots(limit, min_dependents))
    }

    /// Find unused files (files with no incoming dependencies)
    ///
    /// Files that are never imported are potential candidates for deletion.
    ///
    /// **Barrel Export Resolution**: This function now follows barrel export chains
    /// to detect files that are indirectly imported via re-exports. For example:
    /// - `WithLabel.vue` exported by `packages/ui/components/index.ts`
    /// - App imports `@packages/ui/components` (resolves to index.ts)
    /// - This function follows the export chain and marks `WithLabel.vue` as used
    pub fn find_unused_files(&self) -> Result<Vec<i64>> {
        Ok(self.import_graph()?.unused())
    }

    /// Resolve barrel export chains to find all files transitively exported from a given file
    ///
    /// Given a barrel file (e.g., `index.ts` that re-exports from other files), this function
    /// follows the export chain to find all source files that are transitively exported.
    ///
    /// # Example
    ///
    /// If `packages/ui/components/index.ts` contains:
    /// ```typescript
    /// export { default as WithLabel } from './WithLabel.vue';
    /// export { default as Button } from './Button.vue';
    /// ```
    ///
    /// Then calling this with the file_id of `index.ts` will return the file IDs of
    /// `WithLabel.vue` and `Button.vue`.
    ///
    /// # Arguments
    ///
    /// * `barrel_file_id` - File ID of the barrel file to start from
    ///
    /// # Returns
    ///
    /// Vec of file IDs that are transitively exported (includes the barrel file itself)
    pub fn resolve_through_barrel_exports(&self, barrel_file_id: i64) -> Result<Vec<i64>> {
        let conn = self.open_conn()?;

        let mut resolved_files = Vec::new();
        let mut visited = HashSet::new();
        let mut queue = VecDeque::new();

        // Start with the barrel file itself
        queue.push_back(barrel_file_id);
        visited.insert(barrel_file_id);

        while let Some(current_id) = queue.pop_front() {
            resolved_files.push(current_id);

            // Get all exports from this file
            let mut stmt = conn.prepare(
                "SELECT resolved_source_id
                 FROM file_exports
                 WHERE file_id = ? AND resolved_source_id IS NOT NULL",
            )?;

            let exported_files: Vec<i64> = stmt
                .query_map([current_id], |row| row.get(0))?
                .collect::<Result<Vec<_>, _>>()?;

            // Follow each exported file
            for exported_id in exported_files {
                if !visited.contains(&exported_id) {
                    visited.insert(exported_id);
                    queue.push_back(exported_id);
                }
            }
        }

        Ok(resolved_files)
    }

    /// Find disconnected components (islands) in the dependency graph
    ///
    /// An "island" is a connected component - a group of files that depend on each
    /// other (directly or transitively) but have no dependencies to files outside
    /// the group.
    ///
    /// This is useful for identifying:
    /// - Independent subsystems that could be extracted as separate modules
    /// - Unreachable code clusters that might be dead code
    /// - Microservice boundaries in a monolith
    ///
    /// Returns a list of islands, where each island is a vector of file IDs.
    /// Islands are sorted by size (largest first).
    pub fn find_islands(&self) -> Result<Vec<Vec<i64>>> {
        Ok(self.import_graph()?.islands())
    }

    /// Build a cache of imported_path → file_id mappings for efficient lookup
    ///
    /// This method queries all unique imported_path values from the database
    /// and resolves each one to a file_id using fuzzy matching. The resulting
    /// cache enables O(1) lookups instead of repeated database queries.
    ///
    /// This is used internally by graph analysis operations (hotspots, circular
    /// dependencies, reverse lookups, etc.) to avoid O(N*M*K) query complexity.
    ///
    /// # Performance
    ///
    /// Building the cache requires O(N*M) queries where:
    /// - N = number of unique imported_path values (~1,000-5,000)
    /// - M = average number of path variants tried per path (~10)
    ///
    /// However, this is done ONCE upfront, enabling O(1) lookups for all
    /// subsequent operations. Without caching, each operation would make
    /// 10,000-100,000+ queries.
    ///
    /// # Returns
    ///
    /// HashMap mapping imported_path to resolved file_id (only includes
    /// successfully resolved paths; external/unresolved paths are omitted)
    #[allow(dead_code)]
    fn build_resolution_cache(&self) -> Result<HashMap<String, i64>> {
        let conn = self.open_conn()?;

        // Get all unique imported_path values (single query)
        let mut stmt = conn.prepare("SELECT DISTINCT imported_path FROM file_dependencies")?;

        let imported_paths: Vec<String> = stmt
            .query_map([], |row| row.get(0))?
            .collect::<Result<Vec<_>, _>>()?;

        let total_paths = imported_paths.len();
        log::info!(
            "Building resolution cache for {} unique imported paths",
            total_paths
        );

        // Resolve each imported_path once
        let mut cache = HashMap::new();

        for imported_path in imported_paths {
            if let Ok(Some(file_id)) = self.resolve_imported_path_to_file_id(&imported_path) {
                cache.insert(imported_path, file_id);
            }
        }

        log::info!(
            "Resolution cache built: {} resolved, {} unresolved",
            cache.len(),
            total_paths - cache.len()
        );

        Ok(cache)
    }

    /// Clear all dependencies for a file (used during incremental reindexing)
    pub fn clear_dependencies(&self, file_id: i64) -> Result<()> {
        let conn = self.open_conn()?;

        conn.execute("DELETE FROM file_dependencies WHERE file_id = ?", [file_id])?;

        Ok(())
    }

    /// Resolve an imported path to a file ID using fuzzy matching
    ///
    /// This method converts an import path (e.g., namespace, module path) to various
    /// file path variants and tries to find a matching file using fuzzy path matching.
    ///
    /// # Arguments
    ///
    /// * `imported_path` - The import path as stored in the database
    ///   (e.g., "Rcm\\Http\\Controllers\\Controller", "crate::models", etc.)
    ///
    /// # Returns
    ///
    /// `Some(file_id)` if exactly one matching file is found, `None` otherwise
    ///
    /// # Examples
    ///
    /// - `Rcm\\Http\\Controllers\\Controller` → finds `services/php/rcm-backend/app/Http/Controllers/Controller.php`
    /// - `crate::models` → finds `src/models.rs`
    pub fn resolve_imported_path_to_file_id(&self, imported_path: &str) -> Result<Option<i64>> {
        let path_variants = generate_path_variants(imported_path);

        for variant in &path_variants {
            if let Ok(Some(file_id)) = self.get_file_id_by_path(variant) {
                log::trace!(
                    "Resolved '{}' → '{}' (file_id: {})",
                    imported_path,
                    variant,
                    file_id
                );
                return Ok(Some(file_id));
            }
        }

        Ok(None)
    }

    /// The id of the file at `path`, a path relative to the root (`./a/../b.rs` and
    /// `src\util.rs` on Windows fold): the exact path, else the one indexed path that
    /// ends with its whole segments (`Controllers/Foo.php`), ASCII case-insensitive.
    ///
    /// `Ok(None)` when nothing matches or the path is not relative to the root;
    /// an error when several paths end with it. For a path a user or an agent
    /// typed, use [`Self::find_named_file`]: it refuses a path outside the root and
    /// says which file a suffix match took.
    pub fn get_file_id_by_path(&self, path: &str) -> Result<Option<i64>> {
        let Some(rel) = crate::index_path::IndexPath::parse(path) else {
            return Ok(None);
        };
        Ok(self.lookup(rel.as_str(), path)?.map(|file| file.id))
    }

    /// The file a user or an agent names (`rfx deps`, `get_dependencies`, `rfx ask`).
    ///
    /// The old lookup guessed: `../other/src/x.rs` lost its `../`, and an absolute
    /// path was cut at its first `src`, `app` or `lib`, so a path outside the root
    /// answered for a file inside it. Now an absolute path must be under `root`, a
    /// relative one must not climb above it, and a suffix match is named
    /// ([`NamedFile::note`]).
    pub fn find_named_file(
        &self,
        root: &std::path::Path,
        given: &str,
    ) -> Result<Option<NamedFile>> {
        let Some(rel) = named_index_path(root, given) else {
            return Err(crate::errors::ReflexError::InvalidParams(format!(
                "'{given}' is outside the indexed root ({}); the index covers only files under it",
                crate::index_path::slash(
                    &root.canonicalize().unwrap_or_else(|_| root.to_path_buf())
                )
            ))
            .into());
        };
        self.lookup(rel.as_str(), given)
    }

    /// The exact path, else the one path that ends with its whole segments.
    fn lookup(&self, rel: &str, given: &str) -> Result<Option<NamedFile>> {
        let conn = self.open_conn()?;
        match conn.query_row("SELECT id FROM files WHERE path = ?", [rel], |row| {
            row.get::<_, i64>(0)
        }) {
            Ok(id) => {
                return Ok(Some(NamedFile {
                    id,
                    path: rel.to_string(),
                    by_suffix: false,
                }));
            }
            Err(rusqlite::Error::QueryReturnedNoRows) => {}
            Err(e) => return Err(e.into()),
        }
        if rel.is_empty() {
            return Ok(None);
        }

        // Files whose path ends with `/` + the path (whole segments; ASCII
        // case-insensitive, as `PathResolver` matches)
        let mut stmt = conn.prepare(
            "SELECT id, path FROM files
             WHERE lower(path) = lower(?1)
                OR lower(substr(path, -(length(?1) + 1))) = lower('/' || ?1)",
        )?;
        let matches: Vec<(i64, String)> = stmt
            .query_map([rel], |row| Ok((row.get(0)?, row.get(1)?)))?
            .collect::<Result<Vec<_>, _>>()?;

        match matches.as_slice() {
            [] => Ok(None),
            [(id, path)] => Ok(Some(NamedFile {
                id: *id,
                path: path.clone(),
                by_suffix: true,
            })),
            _ => {
                let paths: Vec<&str> = matches.iter().map(|(_, p)| p.as_str()).collect();
                anyhow::bail!(
                    "Ambiguous path '{}' matches multiple files:\n  {}\n\nPlease be more specific.",
                    given,
                    paths.join("\n  ")
                );
            }
        }
    }

    /// Internal imports per language (the `files.language` name) and how many of them
    /// resolve to an indexed file, in language order.
    ///
    /// The graph `analyze` and `get_dependencies` answer from holds only resolved
    /// imports, so a low rate means those answers are incomplete for that language.
    pub fn internal_resolution_by_language(&self) -> Result<Vec<LanguageResolution>> {
        let conn = self.open_conn()?;
        let mut stmt = conn.prepare(
            "SELECT f.language, COUNT(*),
                    SUM(d.resolved_file_id IS NOT NULL
                        OR EXISTS (SELECT 1 FROM package_members m
                                    WHERE m.package = d.resolved_package
                                      AND m.member = COALESCE(d.resolved_member, '')
                                      AND m.file_id != d.file_id))
             FROM file_dependencies d
             JOIN files f ON d.file_id = f.id
             WHERE d.import_type = 'internal'
               -- vendored code's own imports are not the project's graph
               AND f.vendored = 0
               -- C# calls every non-System using internal: leave out the NuGet ones,
               -- whose root namespace (`Newtonsoft` of `Newtonsoft.Json`) no file declares
               AND NOT (COALESCE(d.resolved_package, '') LIKE 'cs:%' AND NOT EXISTS (
                   SELECT 1 FROM package_members m,
                       (SELECT 'cs:' || CASE WHEN instr(substr(d.resolved_package, 4), '.') > 0
                            THEN substr(d.resolved_package, 4, instr(substr(d.resolved_package, 4), '.') - 1)
                            ELSE substr(d.resolved_package, 4) END AS root)
                   WHERE m.package = root
                      OR (m.package > root || '.' AND m.package < root || '/')))
             GROUP BY f.language
             ORDER BY f.language",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok(LanguageResolution {
                language: row.get(0)?,
                internal: row.get::<_, i64>(1)? as usize,
                resolved: row.get::<_, i64>(2)? as usize,
            })
        })?;
        Ok(rows.collect::<Result<Vec<_>, _>>()?)
    }

    /// The low-resolution warning for the language of the file at `path`, if any.
    /// Vendored code files (`files.vendored`, text tiers left out): searchable, but
    /// not in the import graph (see [`crate::vendor`]).
    pub fn vendored_file_count(&self) -> Result<usize> {
        let conn = self.open_conn()?;
        let n: i64 = conn.query_row(
            "SELECT COUNT(*) FROM files
             WHERE vendored = 1 AND language NOT IN ('Text', 'Lock', 'Generated', 'Unknown')",
            [],
            |r| r.get(0),
        )?;
        Ok(n as usize)
    }

    /// The warnings a `get_dependencies` answer about `path` carries: the file is
    /// vendored (so it has no edges), or its language's graph is mostly missing.
    pub fn graph_warnings_for(&self, path: &str) -> Result<Vec<String>> {
        let Some(id) = self.get_file_id_by_path(path).ok().flatten() else {
            return Ok(Vec::new());
        };
        let conn = self.open_conn()?;
        let vendored: bool =
            conn.query_row("SELECT vendored FROM files WHERE id = ?", [id], |r| {
                r.get(0)
            })?;
        if vendored {
            return Ok(vec![format!(
                "{path} is vendored; vendored files are not in the import graph"
            )]);
        }
        Ok(self.low_resolution_warning_for(path)?.into_iter().collect())
    }

    pub fn low_resolution_warning_for(&self, path: &str) -> Result<Option<String>> {
        let Some(id) = self.get_file_id_by_path(path).ok().flatten() else {
            return Ok(None);
        };
        let conn = self.open_conn()?;
        let language: Option<String> = conn
            .query_row("SELECT language FROM files WHERE id = ?", [id], |row| {
                row.get(0)
            })
            .ok();
        Ok(language.and_then(|language| {
            self.internal_resolution_by_language()
                .ok()?
                .into_iter()
                .find(|l| l.language == language && l.is_low())
                .map(|l| l.warning())
        }))
    }

    /// One warning per language whose graph is mostly missing: at least
    /// [`LOW_RESOLUTION_MIN_IMPORTS`] internal imports, under [`LOW_RESOLUTION_RATE`]
    /// of them resolved. Front ends attach these to `analyze` and `get_dependencies`
    /// answers so a graph built from 0.3 % of the edges is never presented as fact.
    pub fn low_resolution_warnings(&self) -> Result<Vec<String>> {
        Ok(self
            .internal_resolution_by_language()?
            .iter()
            .filter(|l| l.is_low())
            .map(LanguageResolution::warning)
            .collect())
    }

    /// Get all internal dependencies with their resolution status
    ///
    /// Returns detailed information about each internal dependency including source file,
    /// imported path, and whether it was successfully resolved.
    ///
    /// # Returns
    ///
    /// A vector of tuples: (source_file, imported_path, resolved_file_path)
    /// where resolved_file_path is None if the dependency couldn't be resolved.
    pub fn get_all_internal_dependencies(&self) -> Result<Vec<(String, String, Option<String>)>> {
        let conn = self.open_conn()?;

        let mut stmt = conn.prepare(
            "SELECT
                f.path,
                d.imported_path,
                f2.path as resolved_path
            FROM file_dependencies d
            JOIN files f ON d.file_id = f.id
            LEFT JOIN files f2 ON d.resolved_file_id = f2.id
            WHERE d.import_type = 'internal'
            ORDER BY f.path",
        )?;

        let mut deps = Vec::new();

        let rows = stmt.query_map([], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, Option<String>>(2)?,
            ))
        })?;

        for row in rows {
            deps.push(row?);
        }

        Ok(deps)
    }

    /// Get total count of dependencies by type (for debugging)
    pub fn get_dependency_count_by_type(&self) -> Result<Vec<(String, usize)>> {
        let conn = self.open_conn()?;

        let mut stmt = conn.prepare(
            "SELECT import_type, COUNT(*) as count
             FROM file_dependencies
             GROUP BY import_type
             ORDER BY import_type",
        )?;

        let mut counts = Vec::new();

        let rows = stmt.query_map([], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)? as usize))
        })?;

        for row in rows {
            counts.push(row?);
        }

        Ok(counts)
    }
}

/// One row of `import_edges`, with what the analyses order and filter by.
#[derive(Clone, Copy)]
struct GraphEdge {
    src: i64,
    dst: i64,
    /// The import row (`file_dependencies.id`): extraction order within a file.
    dep_id: i64,
    src_walk: i64,
    dst_walk: i64,
    /// Not a Rust `mod foo;` (ownership rather than use) and not a C#
    /// whole-namespace edge: the edges cycle detection follows.
    in_cycles: bool,
}

/// The import graph read once (`import_edges`, ~420k package-expanded edges on
/// Kubernetes), with the nodes and groups the whole-graph analyses share.
/// Each analysis used to load the edges on its own connection: `rfx analyze`
/// read them four times.
pub struct ImportGraph {
    edges: Vec<GraphEdge>,
    /// `CODE_FILES` `(id, path)` in walk order.
    code_files: Vec<(i64, String)>,
    /// `CODE_FILES` ids in path order: graph traversals start from them in this
    /// order.
    code_ids_by_path: Vec<i64>,
    /// [`sibling_groups`]
    siblings: Vec<Vec<i64>>,
    /// SwiftPM entry targets' member files (`@main` can be in any file).
    swift_entries: Vec<i64>,
    /// `file_exports`: barrel file → files it re-exports.
    exports: HashMap<i64, Vec<i64>>,
}

impl ImportGraph {
    fn load(conn: &Connection) -> Result<Self> {
        // Every file's walk position (an edge can end at any non-vendored file)
        let mut stmt = conn.prepare("SELECT id, walk_seq FROM files")?;
        let walk: HashMap<i64, i64> = stmt
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))?
            .collect::<Result<_, _>>()?;
        let walk_of = |id: i64| walk.get(&id).copied().unwrap_or_default();

        // Cycles leave out a C# `using` too: it reaches every file of a namespace,
        // which is no evidence that this file uses that one, and namespaces
        // commonly use each other; as file edges they made 11,130 "cycles" of
        // dotnet/runtime.
        let mut stmt = conn.prepare(
            "SELECT src, dst, dep_id,
                    import_type != 'mod_decl' AND (package IS NULL OR package NOT LIKE 'cs:%')
               FROM import_edges",
        )?;
        let edges = stmt
            .query_map([], |row| {
                let (src, dst) = (row.get::<_, i64>(0)?, row.get::<_, i64>(1)?);
                Ok(GraphEdge {
                    src,
                    dst,
                    dep_id: row.get(2)?,
                    src_walk: walk_of(src),
                    dst_walk: walk_of(dst),
                    in_cycles: row.get::<_, Option<bool>>(3)?.unwrap_or(false),
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;

        let mut stmt = conn.prepare(&format!(
            "SELECT id, path FROM files WHERE {CODE_FILES} ORDER BY walk_seq"
        ))?;
        let code_files: Vec<(i64, String)> = stmt
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))?
            .collect::<Result<_, _>>()?;
        let mut stmt = conn.prepare(&format!(
            "SELECT id FROM files WHERE {CODE_FILES} ORDER BY path"
        ))?;
        let code_ids_by_path: Vec<i64> = stmt
            .query_map([], |row| row.get(0))?
            .collect::<Result<_, _>>()?;

        let mut stmt = conn.prepare("SELECT file_id FROM package_members WHERE member = ?1")?;
        let swift_entries: Vec<i64> = stmt
            .query_map([crate::parsers::swift_imports::ENTRY_MEMBER], |row| {
                row.get(0)
            })?
            .collect::<Result<_, _>>()?;

        // Only the set the chains reach is used, so no order is needed (a
        // snapshot's `file_exports` is a view, with no rowid)
        let mut stmt = conn.prepare(
            "SELECT file_id, resolved_source_id FROM file_exports
              WHERE resolved_source_id IS NOT NULL",
        )?;
        let mut exports: HashMap<i64, Vec<i64>> = HashMap::new();
        for row in stmt.query_map([], |row| Ok((row.get::<_, i64>(0)?, row.get::<_, i64>(1)?)))? {
            let (barrel, source) = row?;
            exports.entry(barrel).or_default().push(source);
        }

        Ok(Self {
            edges,
            code_files,
            code_ids_by_path,
            siblings: sibling_groups(conn)?,
            swift_entries,
            exports,
        })
    }

    /// Every `(importer, imported file)` pair once, the first time it occurs in
    /// `key` order: the row order each reader read `file_dependencies` in before
    /// package edges existed, so outputs are unchanged.
    fn edge_pairs<K: Ord>(
        &self,
        keep: impl Fn(&GraphEdge) -> bool,
        key: impl Fn(&GraphEdge) -> K,
    ) -> Vec<(i64, i64)> {
        let mut edges: Vec<&GraphEdge> = self.edges.iter().filter(|e| keep(e)).collect();
        edges.sort_by_key(|e| key(e));
        let mut seen = HashSet::with_capacity(edges.len());
        edges
            .into_iter()
            .map(|e| (e.src, e.dst))
            .filter(|pair| seen.insert(*pair))
            .collect()
    }

    /// Circular dependencies: a list of cycle paths, each a vector of file ids.
    pub fn cycles(&self) -> Vec<Vec<i64>> {
        // Each file's edges by importer id, then import row (= extraction order)
        let mut graph: HashMap<i64, Vec<i64>> = HashMap::new();
        for (file_id, target_id) in
            self.edge_pairs(|e| e.in_cycles, |e| (e.src, e.dep_id, e.dst_walk))
        {
            graph.entry(file_id).or_default().push(target_id);
        }

        let mut visited = HashSet::new();
        let mut rec_stack = HashSet::new();
        let mut path = Vec::new();
        let mut cycles = Vec::new();
        for &file_id in &self.code_ids_by_path {
            if !visited.contains(&file_id) {
                dfs_cycle_detect(
                    file_id,
                    &graph,
                    &mut visited,
                    &mut rec_stack,
                    &mut path,
                    &mut cycles,
                );
            }
        }
        cycles
    }

    /// Hotspots (most imported files): `(file_id, distinct importers)` by count
    /// descending, then walk order (the id order a full build produces).
    ///
    /// * `limit` - Maximum number of hotspots to return (None = all)
    /// * `min_dependents` - Minimum number of importers required to be a hotspot
    pub fn hotspots(&self, limit: Option<usize>, min_dependents: usize) -> Vec<(i64, usize)> {
        // Distinct importers per file (a file importing a target twice counts once)
        let mut pairs: Vec<(i64, i64, i64)> = self
            .edges
            .iter()
            .map(|e| (e.dst, e.dst_walk, e.src))
            .collect();
        pairs.sort_unstable();
        pairs.dedup();
        let mut counts: Vec<(i64, i64, usize)> = Vec::new();
        for (dst, walk, _) in pairs {
            match counts.last_mut() {
                Some((last, _, n)) if *last == dst => *n += 1,
                _ => counts.push((dst, walk, 1)),
            }
        }
        counts.sort_by_key(|&(dst, walk, n)| (std::cmp::Reverse(n), walk, dst));
        let mut hotspots: Vec<(i64, usize)> = counts
            .into_iter()
            .filter(|&(_, _, n)| n >= min_dependents)
            .map(|(dst, _, n)| (dst, n))
            .collect();
        if let Some(lim) = limit {
            hotspots.truncate(lim);
        }
        hotspots
    }

    /// Unused files: code files no import reaches, directly, through a barrel
    /// file's re-exports, or as a sibling of a used file or entry point in one
    /// Go package or SwiftPM target. Known entry points are never unused. Walk
    /// order.
    pub fn unused(&self) -> Vec<i64> {
        // Files imported directly, then everything their re-export chains reach
        let mut direct: Vec<i64> = self.edges.iter().map(|e| e.dst).collect();
        direct.sort_unstable();
        direct.dedup();
        let mut used_files: HashSet<i64> = direct.iter().copied().collect();
        let mut queue = VecDeque::from(direct);
        while let Some(id) = queue.pop_front() {
            for &source in self.exports.get(&id).map_or(&[][..], Vec::as_slice) {
                if used_files.insert(source) {
                    queue.push_back(source);
                }
            }
        }

        // A package whose member is used or an entry point is used as a whole
        // (`cmd/x/flags.go` beside `cmd/x/main.go`)
        let mut entry_points: HashSet<i64> = self
            .code_files
            .iter()
            .filter(|(_, path)| is_entry_point(path))
            .map(|(id, _)| *id)
            .collect();
        entry_points.extend(&self.swift_entries);
        for group in &self.siblings {
            if group
                .iter()
                .any(|id| used_files.contains(id) || entry_points.contains(id))
            {
                used_files.extend(group);
            }
        }

        self.code_files
            .iter()
            .filter(|(id, path)| !used_files.contains(id) && !is_entry_point(path))
            .map(|(id, _)| *id)
            .collect()
    }

    /// Disconnected components (islands): groups of files that import each
    /// other (directly or transitively) and nothing outside the group, largest
    /// first.
    pub fn islands(&self) -> Vec<Vec<i64>> {
        // Undirected (A imports B => edge A-B and B-A). Rows in (importer walk
        // order, row order): the order a full build inserts them in. Adjacency
        // order decides each island's member order.
        let mut graph: HashMap<i64, Vec<i64>> = HashMap::new();
        for (file_id, target_id) in
            self.edge_pairs(|_| true, |e| (e.src_walk, e.dep_id, e.dst_walk))
        {
            graph.entry(file_id).or_default().push(target_id);
            graph.entry(target_id).or_default().push(file_id);
        }

        // Files of one package belong together even when none imports another
        for group in &self.siblings {
            for pair in group.windows(2) {
                graph.entry(pair[0]).or_default().push(pair[1]);
                graph.entry(pair[1]).or_default().push(pair[0]);
            }
        }

        let mut visited = HashSet::new();
        let mut islands = Vec::new();
        for &file_id in &self.code_ids_by_path {
            if !visited.contains(&file_id) {
                let mut island = Vec::new();
                dfs_island(file_id, &graph, &mut visited, &mut island);
                islands.push(island);
            }
        }

        // Largest first (a stable sort: equal sizes keep their discovery order)
        islands.sort_by_key(|a: &Vec<_>| std::cmp::Reverse(a.len()));
        log::info!("Found {} islands (connected components)", islands.len());
        islands
    }
}

/// DFS for cycle detection over the pre-built graph. Iterative (a real Go or
/// Java graph is thousands of files deep), visiting in the order the recursive
/// version did, so the cycles come out the same.
fn dfs_cycle_detect(
    start: i64,
    graph: &HashMap<i64, Vec<i64>>,
    visited: &mut HashSet<i64>,
    rec_stack: &mut HashSet<i64>,
    path: &mut Vec<i64>,
    cycles: &mut Vec<Vec<i64>>,
) {
    const NONE: &[i64] = &[];
    // (node, index of its next neighbour)
    let mut stack: Vec<(i64, usize)> = vec![(start, 0)];
    visited.insert(start);
    rec_stack.insert(start);
    path.push(start);

    while let Some((node, next)) = stack.last_mut() {
        let neighbors = graph.get(node).map_or(NONE, Vec::as_slice);
        if let Some(&target_id) = neighbors.get(*next) {
            *next += 1;
            if !visited.contains(&target_id) {
                visited.insert(target_id);
                rec_stack.insert(target_id);
                path.push(target_id);
                stack.push((target_id, 0));
            } else if rec_stack.contains(&target_id) {
                // Found a cycle! Extract it from path
                if let Some(cycle_start) = path.iter().position(|&id| id == target_id) {
                    cycles.push(path[cycle_start..].to_vec());
                }
            }
        } else {
            let node = *node;
            stack.pop();
            path.pop();
            rec_stack.remove(&node);
        }
    }
}

/// DFS for finding connected components (islands). Iterative, in the
/// preorder the recursive version produced.
fn dfs_island(
    start: i64,
    graph: &HashMap<i64, Vec<i64>>,
    visited: &mut HashSet<i64>,
    island: &mut Vec<i64>,
) {
    const NONE: &[i64] = &[];
    visited.insert(start);
    island.push(start);
    let mut stack: Vec<(i64, usize)> = vec![(start, 0)];
    while let Some((node, next)) = stack.last_mut() {
        let neighbors = graph.get(node).map_or(NONE, Vec::as_slice);
        match neighbors.get(*next) {
            Some(&neighbor) => {
                *next += 1;
                if visited.insert(neighbor) {
                    island.push(neighbor);
                    stack.push((neighbor, 0));
                }
            }
            None => {
                stack.pop();
            }
        }
    }
}

/// The member files of each Go package and SwiftPM target, in walk order. They
/// compile as one unit and use each other with no import, so islands and unused
/// files treat each group as connected. (JVM and C# packages are not: a
/// namespace can span unrelated projects.)
fn sibling_groups(conn: &Connection) -> Result<Vec<Vec<i64>>> {
    let mut stmt = conn.prepare(
        "SELECT m.package, m.file_id FROM package_members m
         JOIN files f ON f.id = m.file_id
         WHERE (m.package LIKE 'go:%' OR m.package LIKE 'swift:%') AND m.member = ''
           AND f.vendored = 0
         ORDER BY m.package, f.walk_seq",
    )?;
    let mut groups: Vec<Vec<i64>> = Vec::new();
    let mut current: Option<String> = None;
    let rows = stmt.query_map([], |row| {
        Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?))
    })?;
    for row in rows {
        let (package, id) = row?;
        if current.as_deref() != Some(package.as_str()) {
            groups.push(Vec::new());
            current = Some(package);
        }
        groups.last_mut().expect("pushed above").push(id);
    }
    Ok(groups)
}

/// `files` rows that can take part in the import graph. Text, lock and generated
/// files have no import extraction, so as graph nodes they were only ever islands
/// and "unused" (every README and lock file on 2.1.0).
const CODE_FILES: &str =
    "language NOT IN ('Text', 'Lock', 'Generated', 'Unknown') AND vendored = 0";

/// Return true if the given file path is a well-known project entry point.
///
/// Entry points are always reachable by definition and should never appear in the
/// "unused files" list even when nothing else imports them (REF-89).
fn is_entry_point(p: &str) -> bool {
    // Exact well-known Rust/generic entry points
    if matches!(
        p,
        "src/lib.rs" | "src/main.rs" | "build.rs" | "lib.rs" | "main.rs"
    ) {
        return true;
    }

    // Test / bench / example / fixture directories, at any depth (`staging/x/test/`,
    // Maven's `src/test/`, a .NET `Foo.Tests/` project)
    let (dirs, filename) = match p.rsplit_once('/') {
        Some((dirs, name)) => (dirs, name),
        None => ("", p),
    };
    if dirs.split('/').any(|d| {
        matches!(
            d,
            "tests" | "Tests" | "test" | "benches" | "examples" | "testdata" | "__tests__"
        ) || d.ends_with(".Tests")
            || d.ends_with(".UnitTests")
    }) {
        return true;
    }

    // Program entry points by language convention
    if matches!(
        filename,
        "main.go"
            | "Program.cs"
            | "__main__.py"
            | "manage.py"
            | "conftest.py"
            | "setup.py"
            | "main.swift"
            | "Package.swift"
    ) || (filename.starts_with("Package@swift-") && filename.ends_with(".swift"))
    {
        return true;
    }

    // Files whose names follow common test/spec conventions
    let stem = filename.rsplit_once('.').map_or(filename, |(stem, _)| stem);
    filename.starts_with("test_")
        || filename.ends_with("_test.rs")
        || filename.ends_with("_spec.rs")
        || filename.ends_with("_test.go")
        || filename.ends_with("_test.py")
        || ((filename.ends_with(".java")
            || filename.ends_with(".kt")
            || filename.ends_with(".cs")
            || filename.ends_with(".swift"))
            && (stem.ends_with("Test")
                || stem.ends_with("Tests")
                // Maven Failsafe integration tests: `FooIT`, not `EXIT`
                || stem
                    .strip_suffix("IT")
                    .and_then(|s| s.chars().last())
                    .is_some_and(char::is_lowercase)))
}

/// Generate path variants for an import path
///
/// Converts a namespace/import path to multiple file path variants for fuzzy matching.
/// Tries progressively shorter paths to handle custom PSR-4 mappings.
///
/// Examples:
/// - `Rcm\\Http\\Controllers\\Controller` →
///   - `Rcm/Http/Controllers/Controller.php`
///   - `Http/Controllers/Controller.php`
///   - `Controllers/Controller.php`
///   - `Controller.php`
fn generate_path_variants(import_path: &str) -> Vec<String> {
    // Remove quotes if present (some languages quote import paths)
    let path = import_path.trim_matches('"').trim_matches('\'');

    // Each namespace part (`\` in PHP, `::` in Rust) or path part is a directory
    let components: Vec<&str> = path
        .split("::")
        .flat_map(|s| s.split(['\\', '/']))
        .filter(|s| !s.is_empty())
        .collect();

    if components.is_empty() {
        return vec![];
    }

    let mut variants = Vec::new();

    // Generate progressively shorter paths
    // E.g., for "Rcm/Http/Controllers/Controller":
    // 1. Rcm/Http/Controllers/Controller.php (full path)
    // 2. Http/Controllers/Controller.php (without first component)
    // 3. Controllers/Controller.php (without first two)
    // 4. Controller.php (just the class name)
    for start_idx in 0..components.len() {
        let suffix = components[start_idx..].join("/");

        // Try with .php extension (most common)
        if !suffix.ends_with(".php") {
            variants.push(format!("{}.php", suffix));
        } else {
            variants.push(suffix.clone());
        }

        // Also try without extension (for languages that don't use extensions in imports)
        if !suffix.contains('.') {
            // Try common extensions
            variants.push(format!("{}.rs", suffix));
            variants.push(format!("{}.ts", suffix));
            variants.push(format!("{}.js", suffix));
            variants.push(format!("{}.py", suffix));
        }
    }

    variants
}

/// A file a user or an agent names, found in the index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NamedFile {
    pub id: i64,
    /// Its path in the index.
    pub path: String,
    /// No indexed path was the text given; the one path that ends with it was
    /// taken (`mcp.rs` → `src/mcp.rs`), or one that differs only in case.
    pub by_suffix: bool,
}

impl NamedFile {
    /// The sentence that names the file a suffix match took, if one did.
    pub fn note(&self, given: &str) -> Option<String> {
        self.by_suffix.then(|| {
            format!(
                "'{given}' is {}: the only indexed path that ends with it",
                self.path
            )
        })
    }
}

/// `given` as a path relative to `root`: a relative path that does not climb above
/// it, or a path that resolves under it (absolute, or `../root/x.rs`; spelled as
/// given or with links resolved). `None` otherwise.
fn named_index_path(root: &std::path::Path, given: &str) -> Option<crate::index_path::IndexPath> {
    use crate::index_path::IndexPath;
    if let Some(rel) = IndexPath::parse(given) {
        return Some(rel);
    }
    let path = root.join(given);
    let real_root = root.canonicalize().ok();
    let real_path = path.canonicalize().ok();
    let roots = [Some(root.to_path_buf()), real_root];
    let paths = [Some(path.to_path_buf()), real_path];
    roots
        .iter()
        .flatten()
        .find_map(|r| paths.iter().flatten().find_map(|p| IndexPath::under(r, p)))
}

/// Resolve a Rust import path to an absolute file path
///
/// This function handles Rust-specific path resolution rules:
/// - `crate::` - Starts from crate root (src/lib.rs or src/main.rs)
/// - `super::` - Goes up one module level
/// - `self::` - Stays in current module
/// - `mod name` - Looks for name.rs or name/mod.rs
/// - External crates - Returns None
///
/// # Arguments
///
/// * `import_path` - The import path as written in source (e.g., "crate::models::Language")
/// * `current_file` - Path to the file containing the import (e.g., "src/query.rs")
/// * `project_root` - Root directory of the project
///
/// # Returns
///
/// `Some(path)` if the import resolves to a project file, `None` if it's external/stdlib
pub fn resolve_rust_import(
    import_path: &str,
    current_file: &str,
    project_root: &std::path::Path,
) -> Option<String> {
    use std::path::{Path, PathBuf};

    // External crates and stdlib - don't resolve
    if !import_path.starts_with("crate::")
        && !import_path.starts_with("super::")
        && !import_path.starts_with("self::")
    {
        return None;
    }

    let current_path = Path::new(current_file);
    let mut resolved_path: Option<PathBuf> = None;

    if import_path.starts_with("crate::") {
        // Start from crate root (src/lib.rs or src/main.rs)
        let crate_root = if project_root.join("src/lib.rs").exists()
            || project_root.join("src/main.rs").exists()
        {
            project_root.join("src")
        } else {
            // Fallback to src/ directory
            project_root.join("src")
        };

        let path_parts: Vec<&str> = import_path
            .strip_prefix("crate::")
            .unwrap()
            .split("::")
            .collect();

        resolved_path = resolve_module_path(&crate_root, &path_parts);
    } else if import_path.starts_with("super::") {
        // Go up one directory from current file's parent (the current module's parent)
        if let Some(current_dir) = current_path.parent()
            && let Some(parent_dir) = current_dir.parent()
        {
            let path_parts: Vec<&str> = import_path
                .strip_prefix("super::")
                .unwrap()
                .split("::")
                .collect();

            resolved_path = resolve_module_path(parent_dir, &path_parts);
        }
    } else if import_path.starts_with("self::") {
        // Stay in current directory
        if let Some(current_dir) = current_path.parent() {
            let path_parts: Vec<&str> = import_path
                .strip_prefix("self::")
                .unwrap()
                .split("::")
                .collect();

            resolved_path = resolve_module_path(current_dir, &path_parts);
        }
    }

    resolved_path
        .and_then(|p| crate::index_path::IndexPath::under(project_root, &p))
        .map(crate::index_path::IndexPath::into_string)
}

/// Resolve a module path given a starting directory and path components
///
/// Handles Rust's module system rules:
/// - `foo` → check foo.rs or foo/mod.rs
/// - `foo::bar` → check foo/bar.rs or foo/bar/mod.rs
fn resolve_module_path(
    start_dir: &std::path::Path,
    components: &[&str],
) -> Option<std::path::PathBuf> {
    if components.is_empty() {
        return None;
    }

    let mut current = start_dir.to_path_buf();

    // For all components except the last, they must be directories
    for &component in &components[..components.len() - 1] {
        // Try as a directory with mod.rs
        let dir_path = current.join(component);
        let mod_file = dir_path.join("mod.rs");

        if mod_file.exists() {
            current = dir_path;
        } else {
            // Component must be a directory for nested paths
            return None;
        }
    }

    // For the last component, try both file.rs and file/mod.rs
    let last_component = components.last().unwrap();

    // Try as a single file
    let file_path = current.join(format!("{}.rs", last_component));
    if file_path.exists() {
        return Some(file_path);
    }

    // Try as a directory with mod.rs
    let dir_path = current.join(last_component);
    let mod_file = dir_path.join("mod.rs");
    if mod_file.exists() {
        return Some(mod_file);
    }

    None
}

/// Resolve a `mod` declaration to a file path
///
/// For `mod parser;`, this checks for:
/// - `parser.rs` (sibling file)
/// - `parser/mod.rs` (directory module)
pub fn resolve_rust_mod_declaration(
    mod_name: &str,
    current_file: &str,
    _project_root: &std::path::Path,
) -> Option<String> {
    use std::path::Path;

    let current_path = Path::new(current_file);
    let current_dir = current_path.parent()?;

    // Try sibling file
    let sibling = current_dir.join(format!("{}.rs", mod_name));
    if sibling.exists() {
        return Some(crate::index_path::slash(&sibling));
    }

    // Try directory module
    let dir_mod = current_dir.join(mod_name).join("mod.rs");
    if dir_mod.exists() {
        return Some(crate::index_path::slash(&dir_mod));
    }

    None
}

/// Resolve a PHP import path to a file path
///
/// This function handles PHP-specific namespace-to-file mapping:
/// - Converts backslash-separated namespaces to forward-slash paths
/// - Handles PSR-4 autoloading conventions
/// - Filters out external vendor namespaces (returns None for non-project code)
///
/// # Arguments
///
/// * `import_path` - PHP namespace path (e.g., "App\\Http\\Controllers\\UserController")
/// * `current_file` - Not used for PHP (PHP uses absolute namespaces)
/// * `project_root` - Root directory of the project
///
/// # Returns
///
/// `Some(path)` if the import resolves to a project file, `None` if it's external/stdlib
///
/// # Examples
///
/// - `App\\Http\\Controllers\\FooController` → `app/Http/Controllers/FooController.php`
/// - `App\\Models\\User` → `app/Models/User.php`
/// - `Illuminate\\Database\\Migration` → `None` (external vendor namespace)
pub fn resolve_php_import(
    import_path: &str,
    _current_file: &str,
    project_root: &std::path::Path,
) -> Option<String> {
    // External vendor namespaces (Laravel, Symfony, etc.) - don't resolve
    const VENDOR_NAMESPACES: &[&str] = &[
        "Illuminate\\",
        "Symfony\\",
        "Laravel\\",
        "Psr\\",
        "Doctrine\\",
        "Monolog\\",
        "PHPUnit\\",
        "Carbon\\",
        "GuzzleHttp\\",
        "Composer\\",
        "Predis\\",
        "League\\",
    ];

    // Check if this is a vendor namespace
    for vendor_ns in VENDOR_NAMESPACES {
        if import_path.starts_with(vendor_ns) {
            return None;
        }
    }

    // Convert namespace to file path
    // PHP namespaces use backslashes: App\Http\Controllers\FooController
    // Files use forward slashes: app/Http/Controllers/FooController.php
    let file_path = import_path.split('\\').collect::<Vec<_>>().join("/");

    // Try common PSR-4 mappings (lowercase first component)
    // App\... → app/...
    // Database\... → database/...
    let path_candidates = vec![
        // Try with lowercase first component (PSR-4 standard)
        {
            let parts: Vec<&str> = file_path.split('/').collect();
            if let Some(first) = parts.first() {
                let mut result = vec![first.to_lowercase()];
                result.extend(parts[1..].iter().map(|s| s.to_string()));
                result.join("/") + ".php"
            } else {
                file_path.clone() + ".php"
            }
        },
        // Try exact path (some projects use exact case)
        file_path.clone() + ".php",
        // Try all lowercase (legacy projects)
        file_path.to_lowercase() + ".php",
    ];

    // Check each candidate path
    for candidate in &path_candidates {
        let full_path = project_root.join(candidate);
        if full_path.exists() {
            // Return relative path
            return Some(candidate.clone());
        }
    }

    // If no file found, return None (likely external or not yet created)
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn setup_test_cache() -> (TempDir, CacheManager) {
        let temp = TempDir::new().unwrap();
        let cache = CacheManager::new(temp.path());
        cache.init().unwrap();

        // Add some test files
        cache.update_file("src/main.rs", "rust", 100).unwrap();
        cache.update_file("src/lib.rs", "rust", 50).unwrap();
        cache.update_file("src/utils.rs", "rust", 30).unwrap();

        (temp, cache)
    }

    /// A Go-style package import: one row keyed by package, expanded to every
    /// member file when the graph is read.
    #[test]
    fn package_import_links_every_member() {
        let temp = TempDir::new().unwrap();
        let cache = CacheManager::new(temp.path());
        cache.init().unwrap();
        cache.update_file("cmd/a.go", "Go", 10).unwrap();
        cache.update_file("pkg/b/b1.go", "Go", 10).unwrap();
        cache.update_file("pkg/b/b2.go", "Go", 10).unwrap();
        let index = DependencyIndex::new(cache);
        let id = |p: &str| index.get_file_id_by_path(p).unwrap().unwrap();
        let (a, b1, b2) = (id("cmd/a.go"), id("pkg/b/b1.go"), id("pkg/b/b2.go"));
        {
            let conn = index.open_conn().unwrap();
            let mut writer = DependencyWriter::new(&conn);
            for b in [b1, b2] {
                writer
                    .replace_members(b, &[("go:pkg/b".to_string(), String::new())])
                    .unwrap();
            }
            writer
                .replace_dependencies(
                    a,
                    &[Dependency {
                        file_id: a,
                        imported_path: "example.com/m/pkg/b".to_string(),
                        resolved_file_id: None,
                        resolved_package: Some("go:pkg/b".to_string()),
                        resolved_member: None,
                        import_type: ImportType::Internal,
                        line_number: 3,
                        imported_symbols: None,
                    }],
                )
                .unwrap();
        }

        assert_eq!(index.get_dependents(b2).unwrap(), vec![a]);
        let mut reached: Vec<i64> = index
            .get_transitive_deps(a, 1)
            .unwrap()
            .into_keys()
            .collect();
        reached.sort();
        assert_eq!(reached, vec![a, b1, b2]);
        assert_eq!(index.find_islands().unwrap(), vec![vec![a, b1, b2]]);
        assert_eq!(
            index.find_hotspots(None, 1).unwrap(),
            vec![(b1, 1), (b2, 1)]
        );
        assert!(!index.find_unused_files().unwrap().contains(&b2));
        assert_eq!(
            index.internal_resolution_by_language().unwrap(),
            vec![LanguageResolution {
                language: "Go".to_string(),
                internal: 1,
                resolved: 1,
            }]
        );
        let info = index.get_dependencies_info(a).unwrap();
        assert_eq!(info.len(), 1, "one entry per import: {info:?}");
        assert_eq!(
            info[0].resolved_paths,
            Some(vec!["pkg/b/b1.go".to_string(), "pkg/b/b2.go".to_string()])
        );
    }

    #[test]
    fn entry_points_cover_each_language() {
        for p in [
            "src/main.rs",
            "tests/a.rs",
            "staging/src/k8s.io/api/test/x.go",
            "cmd/kubelet/main.go",
            "pkg/a/a_test.go",
            "pkg/a/testdata/x.go",
            "module/src/test/java/org/x/FooTest.java",
            "module/src/main/java/org/x/FooIT.java",
            "app/src/main/kotlin/FooTests.kt",
            "src/App/Program.cs",
            "src/Foo.Tests/Bar.cs",
            "django/__main__.py",
            "manage.py",
            "pkg/conftest.py",
            "pkg/test_views.py",
            "pkg/views_test.py",
        ] {
            assert!(is_entry_point(p), "{p}");
        }
        for p in [
            "src/util.rs",
            "pkg/a/a.go",
            "pkg/latest/x.go",
            "src/main/java/org/x/EXIT.java",
            "src/main/java/org/x/Audit.java",
            "src/App/Contest.cs",
            "django/db/models.py",
        ] {
            assert!(!is_entry_point(p), "{p}");
        }
    }

    #[test]
    fn test_insert_and_get_dependencies() {
        let (_temp, cache) = setup_test_cache();
        let deps_index = DependencyIndex::new(cache);

        // Get file IDs
        let main_id = 1i64;
        let lib_id = 2i64;

        // Insert a dependency: main.rs imports lib.rs
        deps_index
            .insert_dependency(
                main_id,
                "crate::lib".to_string(),
                Some(lib_id),
                ImportType::Internal,
                5,
                None,
            )
            .unwrap();

        // Retrieve dependencies
        let deps = deps_index.get_dependencies(main_id).unwrap();
        assert_eq!(deps.len(), 1);
        assert_eq!(deps[0].imported_path, "crate::lib");
        assert_eq!(deps[0].resolved_file_id, Some(lib_id));
        assert_eq!(deps[0].import_type, ImportType::Internal);
    }

    #[test]
    fn test_reverse_lookup() {
        let (_temp, cache) = setup_test_cache();
        let deps_index = DependencyIndex::new(cache);

        let main_id = 1i64;
        let lib_id = 2i64;
        let utils_id = 3i64;

        // main.rs imports lib.rs
        deps_index
            .insert_dependency(
                main_id,
                "crate::lib".to_string(),
                Some(lib_id),
                ImportType::Internal,
                5,
                None,
            )
            .unwrap();

        // utils.rs also imports lib.rs
        deps_index
            .insert_dependency(
                utils_id,
                "crate::lib".to_string(),
                Some(lib_id),
                ImportType::Internal,
                3,
                None,
            )
            .unwrap();

        // Get files that import lib.rs
        let dependents = deps_index.get_dependents(lib_id).unwrap();
        assert_eq!(dependents.len(), 2);
        assert!(dependents.contains(&main_id));
        assert!(dependents.contains(&utils_id));
    }

    #[test]
    fn test_transitive_dependencies() {
        let (_temp, cache) = setup_test_cache();
        let deps_index = DependencyIndex::new(cache);

        let file1 = 1i64;
        let file2 = 2i64;
        let file3 = 3i64;

        // file1 → file2 → file3
        deps_index
            .insert_dependency(
                file1,
                "file2".to_string(),
                Some(file2),
                ImportType::Internal,
                1,
                None,
            )
            .unwrap();

        deps_index
            .insert_dependency(
                file2,
                "file3".to_string(),
                Some(file3),
                ImportType::Internal,
                1,
                None,
            )
            .unwrap();

        // Get transitive deps at depth 2
        let transitive = deps_index.get_transitive_deps(file1, 2).unwrap();

        // Should include file1 (depth 0), file2 (depth 1), file3 (depth 2)
        assert_eq!(transitive.len(), 3);
        assert_eq!(transitive.get(&file1), Some(&0));
        assert_eq!(transitive.get(&file2), Some(&1));
        assert_eq!(transitive.get(&file3), Some(&2));
    }

    /// Every transitive-deps output (CLI json/tree/table, MCP) printed `HashMap`
    /// order through 2.2.0. Within a depth the order is walk order, not id order.
    #[test]
    fn transitive_deps_ordered_by_depth_then_walk_order() {
        let (_temp, cache) = setup_test_cache();
        let deps_index = DependencyIndex::new(cache);
        let id = |p: &str| deps_index.get_file_id_by_path(p).unwrap().unwrap();
        let (main, lib, utils) = (id("src/main.rs"), id("src/lib.rs"), id("src/utils.rs"));
        {
            let conn = deps_index.open_conn().unwrap();
            for (file, seq) in [(main, 1), (lib, 3), (utils, 2)] {
                conn.execute("UPDATE files SET walk_seq = ? WHERE id = ?", [seq, file])
                    .unwrap();
            }
        }
        for target in [lib, utils] {
            deps_index
                .insert_dependency(
                    main,
                    "x".to_string(),
                    Some(target),
                    ImportType::Internal,
                    1,
                    None,
                )
                .unwrap();
        }

        let ordered = deps_index.get_transitive_deps_ordered(main, 2).unwrap();
        assert_eq!(ordered, vec![(main, 0), (utils, 1), (lib, 1)]);
    }

    #[test]
    fn test_batch_insert() {
        let (_temp, cache) = setup_test_cache();
        let deps_index = DependencyIndex::new(cache);

        let deps = vec![
            Dependency {
                file_id: 1,
                imported_path: "std::collections".to_string(),
                resolved_file_id: None,
                resolved_package: None,
                resolved_member: None,
                import_type: ImportType::Stdlib,
                line_number: 1,
                imported_symbols: Some(vec!["HashMap".to_string()]),
            },
            Dependency {
                file_id: 1,
                imported_path: "crate::lib".to_string(),
                resolved_file_id: Some(2),
                resolved_package: None,
                resolved_member: None,
                import_type: ImportType::Internal,
                line_number: 2,
                imported_symbols: None,
            },
        ];

        deps_index.batch_insert_dependencies(&deps).unwrap();

        let retrieved = deps_index.get_dependencies(1).unwrap();
        assert_eq!(retrieved.len(), 2);
    }

    #[test]
    fn test_clear_dependencies() {
        let (_temp, cache) = setup_test_cache();
        let deps_index = DependencyIndex::new(cache);

        // Insert dependencies
        deps_index
            .insert_dependency(
                1,
                "crate::lib".to_string(),
                Some(2),
                ImportType::Internal,
                1,
                None,
            )
            .unwrap();

        // Verify they exist
        assert_eq!(deps_index.get_dependencies(1).unwrap().len(), 1);

        // Clear them
        deps_index.clear_dependencies(1).unwrap();

        // Verify they're gone
        assert_eq!(deps_index.get_dependencies(1).unwrap().len(), 0);
    }

    #[test]
    fn test_resolve_rust_import_crate() {
        use std::fs;
        use tempfile::TempDir;

        let temp = TempDir::new().unwrap();
        let project_root = temp.path();

        // Create directory structure
        fs::create_dir_all(project_root.join("src")).unwrap();
        fs::write(project_root.join("src/lib.rs"), "").unwrap();
        fs::write(project_root.join("src/models.rs"), "").unwrap();

        // Test crate:: resolution
        let resolved = resolve_rust_import("crate::models", "src/query.rs", project_root);

        assert_eq!(resolved, Some("src/models.rs".to_string()));
    }

    #[test]
    fn test_resolve_rust_import_super() {
        use std::fs;
        use tempfile::TempDir;

        let temp = TempDir::new().unwrap();
        let project_root = temp.path();

        // Create directory structure: src/parsers/rust.rs needs to import src/models.rs
        fs::create_dir_all(project_root.join("src/parsers")).unwrap();
        fs::write(project_root.join("src/models.rs"), "").unwrap();
        fs::write(project_root.join("src/parsers/rust.rs"), "").unwrap();

        // Test super:: resolution from parsers/rust.rs
        // Use absolute path for current_file
        let current_file = project_root.join("src/parsers/rust.rs");
        let resolved = resolve_rust_import(
            "super::models",
            &crate::index_path::slash(&current_file),
            project_root,
        );

        assert_eq!(resolved, Some("src/models.rs".to_string()));
    }

    #[test]
    fn test_resolve_rust_import_external() {
        use tempfile::TempDir;

        let temp = TempDir::new().unwrap();
        let project_root = temp.path();

        // External crates should return None
        let resolved = resolve_rust_import("serde::Serialize", "src/models.rs", project_root);

        assert_eq!(resolved, None);

        // Stdlib should return None
        let resolved =
            resolve_rust_import("std::collections::HashMap", "src/models.rs", project_root);

        assert_eq!(resolved, None);
    }

    #[test]
    fn test_resolve_rust_mod_declaration() {
        use std::fs;
        use tempfile::TempDir;

        let temp = TempDir::new().unwrap();
        let project_root = temp.path();

        // Create directory structure
        fs::create_dir_all(project_root.join("src")).unwrap();
        fs::write(project_root.join("src/lib.rs"), "").unwrap();
        fs::write(project_root.join("src/parser.rs"), "").unwrap();

        // Test mod declaration resolution
        let resolved = resolve_rust_mod_declaration(
            "parser",
            &crate::index_path::slash(&project_root.join("src/lib.rs")),
            project_root,
        );

        assert!(resolved.is_some());
        assert!(resolved.unwrap().ends_with("src/parser.rs"));
    }

    #[test]
    fn test_resolve_rust_import_nested() {
        use std::fs;
        use tempfile::TempDir;

        let temp = TempDir::new().unwrap();
        let project_root = temp.path();

        // Create directory structure: src/models/language.rs
        fs::create_dir_all(project_root.join("src/models")).unwrap();
        fs::write(project_root.join("src/models/mod.rs"), "").unwrap();
        fs::write(project_root.join("src/models/language.rs"), "").unwrap();

        // Test nested module resolution
        let resolved = resolve_rust_import("crate::models::language", "src/query.rs", project_root);

        assert_eq!(resolved, Some("src/models/language.rs".to_string()));
    }
}
