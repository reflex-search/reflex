//! Cache management and memory-mapped I/O
//!
//! The cache module handles the `.reflex/` directory structure:
//! - `meta.db`: Metadata, file fingerprints, dependencies and the symbol cache (SQLite)
//! - `content.bin`: Memory-mapped file contents (binary)
//! - `trigrams.bin`: Trigram inverted index (per-file varint blocks, V4 format)
//! - `config.toml`: Index settings (TOML text)

use anyhow::{Context, Result};
use rusqlite::{Connection, OptionalExtension};
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use crate::models::IndexedFile;

/// Default cache directory name
pub const CACHE_DIR: &str = ".reflex";

/// File names within the cache directory
pub const META_DB: &str = "meta.db";
#[deprecated(note = "tokens.bin is no longer written")]
pub const TOKENS_BIN: &str = "tokens.bin";
#[deprecated(note = "hashes.json is no longer written; hashes live in meta.db")]
pub const HASHES_JSON: &str = "hashes.json";
pub const CONFIG_TOML: &str = "config.toml";
/// `.reflex/.gitignore`: see [`CacheManager::init_gitignore`].
pub const GITIGNORE: &str = ".gitignore";
/// Its body. `*` also matches the file itself, so `git status` lists nothing in
/// `.reflex/`.
const GITIGNORE_BODY: &str = "# Written by Reflex: the index is local, built from the working tree.\n\
# To share the project settings: git add -f .reflex/config.toml\n\
*\n";
/// `statistics` key: the `--languages` of the last `rfx index` run that passed one
/// (JSON list). Older binaries ignore it.
pub const LANGUAGES_OVERRIDE_KEY: &str = "languages_override";

/// Open a SQLite database with Reflex's standard pragmas.
///
/// Every connection to `meta.db` (and to the symbol cache, which lives in the same
/// file) MUST go through this helper. Plain `Connection::open` leaves SQLite at its
/// defaults, which caused three separate production failures:
///
/// 1. **No `busy_timeout`** — the default is 0, so `BEGIN IMMEDIATE` returned
///    `database is locked` *instantly* whenever the background symbol indexer held a
///    write. Agents saw a raw SQLite error instead of a retry.
/// 2. **No `journal_mode=WAL`** — readers blocked writers and vice versa, and
///    [`CacheManager::checkpoint_wal`] was issuing `wal_checkpoint(TRUNCATE)` against a
///    rollback-journal database, where it does nothing.
/// 3. **No `foreign_keys=ON`** — SQLite disables foreign keys per connection by
///    default, so the `ON DELETE CASCADE` clauses in the schema never fired and
///    deleting a row from `files` orphaned its `file_branches` / `file_dependencies` /
///    `file_exports` rows.
///
/// Pragma order is load-bearing: `journal_mode=WAL` itself can return `SQLITE_BUSY`
/// when another connection is attached, so `busy_timeout` must be set first.
///
/// Set `REFLEX_SQLITE_JOURNAL=delete` to opt out of WAL on network filesystems, where
/// WAL requires shared-memory support that NFS/SMB do not reliably provide.
pub fn open_meta_db(db_path: impl AsRef<Path>) -> Result<Connection> {
    let db_path = db_path.as_ref();
    let conn = Connection::open(db_path)
        .with_context(|| format!("Failed to open {}", db_path.display()))?;

    // Must come first: the journal_mode change below can itself hit a busy database.
    conn.busy_timeout(std::time::Duration::from_millis(SQLITE_BUSY_TIMEOUT_MS))
        .context("Failed to set busy_timeout")?;

    let journal_mode = std::env::var("REFLEX_SQLITE_JOURNAL")
        .unwrap_or_else(|_| "WAL".to_string())
        .to_uppercase();

    // query_row, not execute: `PRAGMA journal_mode` returns the resulting mode as a row.
    if let Err(e) = conn.query_row(
        &format!("PRAGMA journal_mode={}", journal_mode),
        [],
        |row| row.get::<_, String>(0),
    ) {
        // A read-only or network filesystem can refuse WAL. Degrading to the default
        // journal is correct here — losing concurrency beats failing to open the cache.
        log::warn!(
            "Could not set journal_mode={} on {}: {} (continuing with the default journal)",
            journal_mode,
            db_path.display(),
            e
        );
    }

    conn.execute_batch("PRAGMA foreign_keys=ON;")
        .context("Failed to enable foreign keys")?;

    Ok(conn)
}

/// How long a SQLite connection waits for a competing writer before giving up.
///
/// The background symbol indexer writes in batches; 5s comfortably covers one batch.
/// A pass that holds the database for longer than this is caught earlier and more
/// clearly by the `BackgroundIndexer::is_running` gate in `Indexer::index`.
const SQLITE_BUSY_TIMEOUT_MS: u64 = 5_000;

/// Manages the Reflex cache directory
#[derive(Clone)]
pub struct CacheManager {
    cache_path: PathBuf,
}

impl CacheManager {
    /// Create a new cache manager for the given root directory
    pub fn new(root: impl AsRef<Path>) -> Self {
        let cache_path = root.as_ref().join(CACHE_DIR);
        Self { cache_path }
    }

    /// Initialize the cache directory structure if it doesn't exist
    pub fn init(&self) -> Result<()> {
        log::info!("Initializing cache at {:?}", self.cache_path);

        if !self.cache_path.exists() {
            std::fs::create_dir_all(&self.cache_path)?;
        }

        // Create meta.db with schema
        self.init_meta_db()?;

        // Create default config.toml
        self.init_config_toml()?;

        self.init_gitignore();

        log::info!("Cache initialized successfully");
        Ok(())
    }

    /// Create `config.toml` and `.gitignore` if they are missing: what `init` does
    /// besides the schema, for a cache whose schema this binary already completed a
    /// run on.
    pub(crate) fn ensure_config(&self) -> Result<()> {
        self.init_config_toml()?;
        self.init_gitignore();
        Ok(())
    }

    /// Write `.reflex/.gitignore` (`*`) if it is missing, like `.pytest_cache/` and
    /// `.venv/` do. A repository that does not ignore `.reflex/` itself then never
    /// shows the index in `git status`, and `git add -A` never commits it (an agent
    /// runs `rfx` in every repository it opens). An existing file is left as it is.
    /// Best-effort: a failed write never fails the index run.
    fn init_gitignore(&self) {
        use std::io::Write;
        let path = self.cache_path.join(GITIGNORE);
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
        {
            Ok(mut file) => {
                if let Err(e) = file.write_all(GITIGNORE_BODY.as_bytes()) {
                    log::debug!("Could not write {}: {}", path.display(), e);
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => log::debug!("Could not create {}: {}", path.display(), e),
        }
    }

    /// Initialize meta.db with SQLite schema
    fn init_meta_db(&self) -> Result<()> {
        let db_path = self.cache_path.join(META_DB);

        // Always run: every statement is `IF NOT EXISTS`, so this is a no-op on
        // a complete database and a repair on a half-built one. (An indexer
        // killed during schema creation used to leave meta.db with some tables
        // missing; the old "skip if the file exists" check then made every later
        // run fail with `no such table: file_branches`.) One transaction so a
        // kill mid-way leaves either the old state or the full schema.
        let conn = open_meta_db(&db_path).context("Failed to create meta.db")?;
        conn.execute_batch("BEGIN IMMEDIATE")
            .context("Failed to begin meta.db schema transaction")?;

        // Create files table.
        //
        // The last four columns are the working-tree fingerprint: what freshness
        // compares the tree against. Before 2.0.0 the baseline was the indexed
        // COMMIT, so a dirty tree could never be reported fresh, however many times
        // it was re-indexed. `hash` is the blake3 of the bytes that went into
        // content.bin; `size`/`mtime_ns` let a status check skip the hash for files
        // that have not been touched; `dirty_at_index` marks paths `git status`
        // listed at index time, which must be re-checked even once git reports them
        // clean again (an edit reverted after it was indexed).
        conn.execute(
            "CREATE TABLE IF NOT EXISTS files (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                path TEXT NOT NULL UNIQUE,
                last_indexed INTEGER NOT NULL,
                language TEXT NOT NULL,
                token_count INTEGER DEFAULT 0,
                line_count INTEGER DEFAULT 0,
                size INTEGER NOT NULL DEFAULT 0,
                mtime_ns INTEGER NOT NULL DEFAULT 0,
                hash TEXT NOT NULL DEFAULT '',
                dirty_at_index INTEGER NOT NULL DEFAULT 0,
                walk_seq INTEGER NOT NULL DEFAULT 0,
                vendored INTEGER NOT NULL DEFAULT 0
            )",
            [],
        )?;
        Self::migrate_files_columns(&conn)?;

        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_files_path ON files(path)",
            [],
        )?;
        // Walk-order probes of a library update (`Indexer::update_paths`).
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_files_walk_seq ON files(walk_seq)",
            [],
        )?;

        // Create statistics table
        conn.execute(
            "CREATE TABLE IF NOT EXISTS statistics (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at INTEGER NOT NULL
            )",
            [],
        )?;

        // Initialize default statistics. `OR IGNORE`: an existing cache keeps its
        // `total_files` (its `updated_at` is the "Last updated" time) and its
        // `last_compaction`. Resetting them on every run made the unlocked
        // background compaction start on every `rfx` command.
        let now = chrono::Utc::now().timestamp();
        conn.execute(
            "INSERT OR IGNORE INTO statistics (key, value, updated_at) VALUES (?, ?, ?)",
            ["total_files", "0", &now.to_string()],
        )?;
        // Who wrote this cache. The old `cache_version = "1"` row was never read by
        // anything; this replaces it with something actionable, so a refusal can name
        // the version that owns the cache instead of just a hash.
        conn.execute(
            "INSERT OR REPLACE INTO statistics (key, value, updated_at) VALUES (?, ?, ?)",
            [
                "writer_version",
                env!("CARGO_PKG_VERSION"),
                &now.to_string(),
            ],
        )?;
        if let Some(sha) = option_env!("REFLEX_GIT_SHA") {
            conn.execute(
                "INSERT OR REPLACE INTO statistics (key, value, updated_at) VALUES (?, ?, ?)",
                ["writer_git_sha", sha, &now.to_string()],
            )?;
        }

        // Store cache schema hash for automatic invalidation detection
        // This hash is computed at build time from cache-critical source files.
        //
        // `OR IGNORE`: only a NEW cache is stamped here. An existing cache keeps the
        // hash of the binary that last completed an index, until
        // `update_schema_hash` at the end of the next complete run. Stamping it here
        // meant the indexer's "schema changed → full rebuild" check could never fire.
        let schema_hash = env!("CACHE_SCHEMA_HASH");
        conn.execute(
            "INSERT OR IGNORE INTO statistics (key, value, updated_at) VALUES (?, ?, ?)",
            ["schema_hash", schema_hash, &now.to_string()],
        )?;

        // Initialize last_compaction timestamp (0 = never compacted)
        conn.execute(
            "INSERT OR IGNORE INTO statistics (key, value, updated_at) VALUES (?, ?, ?)",
            ["last_compaction", "0", &now.to_string()],
        )?;

        // Create config table
        conn.execute(
            "CREATE TABLE IF NOT EXISTS config (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )",
            [],
        )?;

        // Create branch tracking tables for git-aware indexing
        conn.execute(
            "CREATE TABLE IF NOT EXISTS file_branches (
                file_id INTEGER NOT NULL,
                branch_id INTEGER NOT NULL,
                hash TEXT NOT NULL,
                last_indexed INTEGER NOT NULL,
                PRIMARY KEY (file_id, branch_id),
                FOREIGN KEY (file_id) REFERENCES files(id) ON DELETE CASCADE,
                FOREIGN KEY (branch_id) REFERENCES branches(id) ON DELETE CASCADE
            )",
            [],
        )?;

        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_branch_lookup ON file_branches(branch_id, file_id)",
            [],
        )?;

        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_hash_lookup ON file_branches(hash)",
            [],
        )?;

        // Create branches metadata table
        conn.execute(
            "CREATE TABLE IF NOT EXISTS branches (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                commit_sha TEXT NOT NULL,
                last_indexed INTEGER NOT NULL,
                file_count INTEGER DEFAULT 0,
                is_dirty INTEGER DEFAULT 0
            )",
            [],
        )?;

        // Create file dependencies table for tracking imports/includes
        conn.execute(
            "CREATE TABLE IF NOT EXISTS file_dependencies (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_id INTEGER NOT NULL,
                imported_path TEXT NOT NULL,
                resolved_file_id INTEGER,
                import_type TEXT NOT NULL,
                line_number INTEGER NOT NULL,
                imported_symbols TEXT,
                resolved_package TEXT,
                resolved_member TEXT,
                FOREIGN KEY (file_id) REFERENCES files(id) ON DELETE CASCADE,
                FOREIGN KEY (resolved_file_id) REFERENCES files(id) ON DELETE SET NULL
            )",
            [],
        )?;

        // Which files make up each package an import can name (`go:<dir>`,
        // `jvm:<package>`, `cs:<namespace>`). A per-file fact, written when the file
        // is extracted and deleted with it, so adding a file to a package needs no
        // import to be resolved again.
        conn.execute(
            "CREATE TABLE IF NOT EXISTS package_members (
                package TEXT NOT NULL,
                member TEXT NOT NULL,
                file_id INTEGER NOT NULL,
                PRIMARY KEY (package, member, file_id),
                FOREIGN KEY (file_id) REFERENCES files(id) ON DELETE CASCADE
            ) WITHOUT ROWID",
            [],
        )?;

        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_package_members_file ON package_members(file_id)",
            [],
        )?;

        // The import graph: one row per (import, file it reaches). File-resolved
        // imports reach one file; package imports reach every member file
        // (`package` is the key they reached it by). A Python `from pkg import a`
        // that resolved to `pkg/__init__.py` also reaches `pkg/a.py` or
        // `pkg/a/__init__.py` when `a` is a submodule. Vendored files are neither
        // end of an edge (`crate::vendor`). Recreated every time: a view holds no
        // data, and `IF NOT EXISTS` would keep an older definition.
        conn.execute_batch(
            "DROP VIEW IF EXISTS import_edges;
             CREATE VIEW import_edges AS
             SELECT e.* FROM (
               SELECT id AS dep_id, file_id AS src, resolved_file_id AS dst, import_type,
                      NULL AS package
                 FROM file_dependencies
                WHERE resolved_file_id IS NOT NULL
               UNION ALL
               SELECT DISTINCT d.id, d.file_id, m.file_id, d.import_type, d.resolved_package
                 FROM file_dependencies d
                 JOIN package_members m
                   ON m.package = d.resolved_package
                  AND m.member = COALESCE(d.resolved_member, '')
                WHERE d.resolved_package IS NOT NULL
                  AND m.file_id != d.file_id
               UNION ALL
               SELECT DISTINCT d.id, d.file_id, sub.id, d.import_type, NULL
                 FROM file_dependencies d
                 JOIN files t ON t.id = d.resolved_file_id
                 JOIN json_each(d.imported_symbols) s
                 JOIN files sub
                   ON sub.path IN (substr(t.path, 1, length(t.path) - 11) || s.value || '.py',
                                   substr(t.path, 1, length(t.path) - 11) || s.value || '/__init__.py')
                WHERE d.imported_symbols IS NOT NULL
                  AND substr(t.path, -11) = '__init__.py'
                  AND (length(t.path) = 11 OR substr(t.path, -12, 1) = '/')
                  AND sub.id != d.file_id
             ) e
             JOIN files s ON s.id = e.src AND s.vendored = 0
             JOIN files t ON t.id = e.dst AND t.vendored = 0;",
        )?;

        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_deps_file ON file_dependencies(file_id)",
            [],
        )?;

        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_deps_resolved ON file_dependencies(resolved_file_id)",
            [],
        )?;

        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_deps_type ON file_dependencies(import_type)",
            [],
        )?;

        Self::migrate_dependency_columns(&conn)?;
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_deps_package ON file_dependencies(resolved_package)",
            [],
        )?;

        // Create file exports table for tracking barrel re-exports
        conn.execute(
            "CREATE TABLE IF NOT EXISTS file_exports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_id INTEGER NOT NULL,
                exported_symbol TEXT,
                source_path TEXT NOT NULL,
                resolved_source_id INTEGER,
                line_number INTEGER NOT NULL,
                FOREIGN KEY (file_id) REFERENCES files(id) ON DELETE CASCADE,
                FOREIGN KEY (resolved_source_id) REFERENCES files(id) ON DELETE SET NULL
            )",
            [],
        )?;

        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_exports_file ON file_exports(file_id)",
            [],
        )?;

        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_exports_resolved ON file_exports(resolved_source_id)",
            [],
        )?;

        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_exports_symbol ON file_exports(exported_symbol)",
            [],
        )?;

        conn.execute_batch("COMMIT")
            .context("Failed to commit meta.db schema transaction")?;

        log::debug!("Created meta.db with schema");
        Ok(())
    }

    /// Add the fingerprint columns to a `files` table written before 2.0.0.
    ///
    /// `CREATE TABLE IF NOT EXISTS` leaves an existing table alone, and the first
    /// non-`--force` `rfx index` on an old cache would otherwise fail its INSERT.
    /// The schema hash already forces that index to rebuild every row, so the
    /// columns only need to exist; their defaults are overwritten immediately.
    fn migrate_files_columns(conn: &Connection) -> Result<()> {
        const WANTED: [(&str, &str); 6] = [
            ("size", "INTEGER NOT NULL DEFAULT 0"),
            ("mtime_ns", "INTEGER NOT NULL DEFAULT 0"),
            ("hash", "TEXT NOT NULL DEFAULT ''"),
            ("dirty_at_index", "INTEGER NOT NULL DEFAULT 0"),
            ("walk_seq", "INTEGER NOT NULL DEFAULT 0"),
            ("vendored", "INTEGER NOT NULL DEFAULT 0"),
        ];
        let mut stmt = conn.prepare("SELECT name FROM pragma_table_info('files')")?;
        let present: std::collections::HashSet<String> = stmt
            .query_map([], |row| row.get::<_, String>(0))?
            .collect::<Result<_, _>>()?;
        for (name, decl) in WANTED {
            if !present.contains(name) {
                log::info!("meta.db: adding files.{} (older cache)", name);
                conn.execute(
                    &format!("ALTER TABLE files ADD COLUMN {} {}", name, decl),
                    [],
                )?;
            }
        }
        Ok(())
    }

    /// Add the package-resolution columns (2.2.0) to an older `file_dependencies`,
    /// for the same reason as [`Self::migrate_files_columns`]: the schema hash makes
    /// the next index write every row again, but the columns must exist first.
    fn migrate_dependency_columns(conn: &Connection) -> Result<()> {
        let mut stmt = conn.prepare("SELECT name FROM pragma_table_info('file_dependencies')")?;
        let present: std::collections::HashSet<String> = stmt
            .query_map([], |row| row.get::<_, String>(0))?
            .collect::<Result<_, _>>()?;
        for name in ["resolved_package", "resolved_member"] {
            if !present.contains(name) {
                log::info!(
                    "meta.db: adding file_dependencies.{} (pre-2.2.0 cache)",
                    name
                );
                conn.execute(
                    &format!("ALTER TABLE file_dependencies ADD COLUMN {} TEXT", name),
                    [],
                )?;
            }
        }
        Ok(())
    }

    /// `path → fingerprint` for exactly the given paths, in 900-path chunks.
    ///
    /// The git freshness path asks only about the paths `git status` (and the
    /// dirty-at-index set) name, never the whole table.
    pub fn fingerprints_for(&self, paths: &[&str]) -> Result<HashMap<String, FileFingerprint>> {
        let db_path = self.cache_path.join(META_DB);
        if paths.is_empty() || !db_path.exists() {
            return Ok(HashMap::new());
        }
        let conn = open_meta_db(&db_path).context("Failed to open meta.db")?;
        const BATCH_SIZE: usize = 900;
        let mut out = HashMap::with_capacity(paths.len());
        for chunk in paths.chunks(BATCH_SIZE) {
            let placeholders = chunk.iter().map(|_| "?").collect::<Vec<_>>().join(", ");
            let sql = format!(
                "SELECT path, size, mtime_ns, hash FROM files WHERE path IN ({})",
                placeholders
            );
            let mut stmt = conn.prepare(&sql)?;
            let rows = stmt.query_map(rusqlite::params_from_iter(chunk.iter()), |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    FileFingerprint {
                        size: row.get::<_, i64>(1)? as u64,
                        mtime_ns: row.get::<_, i64>(2)?,
                        hash: row.get::<_, String>(3)?,
                    },
                ))
            })?;
            for row in rows {
                let (path, fp) = row?;
                out.insert(path, fp);
            }
        }
        Ok(out)
    }

    /// Every indexed path with its fingerprint.
    ///
    /// Used outside git, where the tree is walked and every file compared; the
    /// query handle memoises the result until the index is rewritten.
    pub fn load_fingerprints(&self) -> Result<HashMap<String, FileFingerprint>> {
        let db_path = self.cache_path.join(META_DB);
        if !db_path.exists() {
            return Ok(HashMap::new());
        }
        let conn = open_meta_db(&db_path).context("Failed to open meta.db")?;
        let mut stmt = conn.prepare("SELECT path, size, mtime_ns, hash FROM files")?;
        let rows = stmt.query_map([], |row| {
            Ok((
                row.get::<_, String>(0)?,
                FileFingerprint {
                    size: row.get::<_, i64>(1)? as u64,
                    mtime_ns: row.get::<_, i64>(2)?,
                    hash: row.get::<_, String>(3)?,
                },
            ))
        })?;
        rows.collect::<Result<HashMap<_, _>, _>>()
            .context("Failed to read file fingerprints")
    }

    /// Initialize config.toml with defaults
    fn init_config_toml(&self) -> Result<()> {
        let config_path = self.cache_path.join(CONFIG_TOML);

        if config_path.exists() {
            return Ok(());
        }

        let default_config = r#"[index]
languages = []  # Empty = all supported languages
text_tier = true  # Also index docs, config and every other non-binary file
# "tracked" (default): every non-binary file that is not gitignored and not under a
#   dot-directory — ripgrep's defaults (hidden = true walks dot-directories). Lock and generated files are indexed but excluded from
#   searches unless asked for (include_locks / include_generated / lang).
# "allowlist": code plus a fixed docs/config extension list.
mode = "tracked"
hidden = false  # true also walks dot-directories (.githooks/), never .git/ or .reflex/
max_file_size = 10485760  # 10 MB
follow_symlinks = false

[index.include]
patterns = []

[index.exclude]
patterns = []

# Vendored code (gitignore rules): searchable, but not in the import graph. Reflex
# finds vendor/modules.txt, Composer, cargo vendor, node_modules, site-packages and
# third_party/ itself; "!dir/" marks a directory as project code.
[index.vendored]
patterns = []

[performance]
parallel_threads = 0  # 0 = auto (80% of available cores, max 32), or set a specific number
symbol_threads = 0  # background symbol pass; 0 = auto (50% of available cores, max 32)

# AI provider settings for `rfx ask` / `rfx pulse` live in ~/.reflex/config.toml
# (run `rfx llm config`), not here.
"#;

        std::fs::write(&config_path, default_config)?;

        log::debug!("Created default config.toml");
        Ok(())
    }

    /// Check if cache exists and is valid
    pub fn exists(&self) -> bool {
        self.cache_path.exists() && self.cache_path.join(META_DB).exists()
    }

    /// Validate cache integrity and detect corruption
    ///
    /// Performs basic integrity checks on the cache:
    /// - Verifies all required files exist
    /// - Checks SQLite database can be opened
    /// - Validates binary file headers (trigrams.bin, content.bin)
    ///
    /// Returns Ok(()) if cache is valid, Err with details if corrupted.
    pub fn validate(&self) -> Result<()> {
        let start = std::time::Instant::now();

        // Check if cache directory exists
        if !self.cache_path.exists() {
            anyhow::bail!(
                "Cache directory does not exist: {}",
                self.cache_path.display()
            );
        }

        // Check meta.db exists and can be opened
        let db_path = self.cache_path.join(META_DB);
        if !db_path.exists() {
            anyhow::bail!("Database file missing: {}", db_path.display());
        }

        // Try to open database
        let conn =
            open_meta_db(&db_path).context("Failed to open meta.db - database may be corrupted")?;

        // Verify schema exists
        let tables: Result<Vec<String>, _> = conn
            .prepare("SELECT name FROM sqlite_master WHERE type='table'")
            .and_then(|mut stmt| {
                stmt.query_map([], |row| row.get(0))
                    .map(|rows| rows.collect())
            })
            .and_then(|result| result);

        match tables {
            Ok(table_list) => {
                // Check for required tables
                let required_tables = vec![
                    "files",
                    "statistics",
                    "config",
                    "file_branches",
                    "branches",
                    "file_dependencies",
                    "file_exports",
                ];
                for table in &required_tables {
                    if !table_list.iter().any(|t| t == table) {
                        anyhow::bail!("Required table '{}' missing from database schema", table);
                    }
                }
            }
            Err(e) => {
                anyhow::bail!("Failed to read database schema: {}", e);
            }
        }

        // Run SQLite integrity check (fast quick_check)
        // Use quick_check instead of integrity_check for speed (<10ms vs 100ms+)
        let integrity_result: String =
            conn.query_row("PRAGMA quick_check", [], |row| row.get(0))?;

        if integrity_result != "ok" {
            log::warn!("Database integrity check failed: {}", integrity_result);
            anyhow::bail!(
                "Database integrity check failed: {}. Cache may be corrupted. \
                 Run 'rfx index' to rebuild cache.",
                integrity_result
            );
        }

        // The stores the manifest names (or the fixed names of a cache without
        // one); messages use the logical names.
        let summary = crate::snapshot::store_summary(&self.cache_path);

        // Check trigrams.bin if it exists
        let trigrams_path = summary.trigram_files[0].clone();
        if trigrams_path.exists() {
            use std::io::Read;

            match File::open(&trigrams_path) {
                Ok(mut file) => {
                    let mut header = [0u8; 4];
                    match file.read_exact(&mut header) {
                        Ok(_) => {
                            // Check magic bytes
                            if &header != b"RFTG" {
                                log::warn!(
                                    "trigrams.bin has invalid magic bytes - may be corrupted"
                                );
                                anyhow::bail!(
                                    "trigrams.bin appears to be corrupted (invalid magic bytes)"
                                );
                            }
                        }
                        Err(_) => {
                            anyhow::bail!("trigrams.bin is too small - appears to be corrupted");
                        }
                    }
                }
                Err(e) => {
                    anyhow::bail!("Failed to open trigrams.bin: {}", e);
                }
            }
        }

        // Check content.bin if it exists
        let content_path = summary.content_files[0].clone();
        if content_path.exists() {
            use std::io::Read;

            match File::open(&content_path) {
                Ok(mut file) => {
                    let mut header = [0u8; 4];
                    match file.read_exact(&mut header) {
                        Ok(_) => {
                            // Check magic bytes
                            if &header != b"RFCT" {
                                log::warn!(
                                    "content.bin has invalid magic bytes - may be corrupted"
                                );
                                anyhow::bail!(
                                    "content.bin appears to be corrupted (invalid magic bytes)"
                                );
                            }
                        }
                        Err(_) => {
                            anyhow::bail!("content.bin is too small - appears to be corrupted");
                        }
                    }
                }
                Err(e) => {
                    anyhow::bail!("Failed to open content.bin: {}", e);
                }
            }
        }

        // NOT checked here any more: the schema hash.
        //
        // `validate()` runs on EVERY search (query/mod.rs), and a bail here becomes
        // ReflexError::CacheCorrupted, which the MCP layer answers by force-rebuilding
        // the index. With several Reflex versions sharing one `.reflex/` — three
        // `rfx mcp` servers from three Claude Code sessions, in the field report —
        // each one saw a mismatch, each force-rebuilt, and they streamed into
        // content.bin concurrently. That is what produced `content.bin is too small`.
        //
        // A version mismatch is not corruption. Readers are now allowed through and
        // the mismatch surfaces via `get_index_status` as stale with
        // can_trust_results: false, naming the owner version. WRITERS refuse — see
        // `assert_writable`. Structural checks above (magic bytes, short files,
        // quick_check) still bail, because those really are corruption.

        log::debug!("Cache validation passed (took {:?})", start.elapsed());
        Ok(())
    }

    /// Get the path to the cache directory
    pub fn path(&self) -> &Path {
        &self.cache_path
    }

    /// Get the workspace root directory (parent of .reflex/)
    pub fn workspace_root(&self) -> PathBuf {
        self.cache_path
            .parent()
            .expect(".reflex directory should have a parent")
            .to_path_buf()
    }

    /// The config every index run in this workspace uses: `.reflex/config.toml`,
    /// with `languages` replaced by `languages` when it is not empty, else by the
    /// `--languages` of the last `rfx index` run that passed one.
    ///
    /// `rfx index`, automatic updates, `index_project`, `POST /index`, `rfx watch`
    /// and interactive mode all start here, so they index the same file set the
    /// freshness check expects.
    pub fn effective_index_config(
        &self,
        languages: &[crate::models::Language],
    ) -> Result<crate::models::IndexConfig> {
        let mut config = self.load_index_config()?;
        if !languages.is_empty() {
            config.languages = languages.to_vec();
        } else if let Some(saved) = self.languages_override() {
            config.languages = saved;
        }
        Ok(config)
    }

    /// The `--languages` of the last `rfx index` run that passed one, if any.
    fn languages_override(&self) -> Option<Vec<crate::models::Language>> {
        let db_path = self.cache_path.join(META_DB);
        if !db_path.exists() {
            return None;
        }
        let conn = open_meta_db(&db_path).ok()?;
        let raw = crate::meta_update::get_statistic(&conn, LANGUAGES_OVERRIDE_KEY)
            .ok()
            .flatten()?;
        serde_json::from_str(&raw).ok()
    }

    /// Record the `--languages` of an `rfx index` run (empty: none was passed),
    /// so later automatic updates index the same languages.
    pub fn set_languages_override(&self, languages: &[crate::models::Language]) -> Result<()> {
        let conn = open_meta_db(self.cache_path.join(META_DB))?;
        if languages.is_empty() {
            conn.execute(
                "DELETE FROM statistics WHERE key = ?",
                [LANGUAGES_OVERRIDE_KEY],
            )?;
        } else {
            crate::meta_update::set_statistic(
                &conn,
                LANGUAGES_OVERRIDE_KEY,
                &serde_json::to_string(languages)?,
                chrono::Utc::now().timestamp(),
            )?;
        }
        Ok(())
    }

    /// Load IndexConfig from `.reflex/config.toml` if it exists.
    ///
    /// Returns `IndexConfig::default()` when the file is absent or a section
    /// is missing.  Parse errors are surfaced so the user gets a clear message
    /// rather than silently falling back to defaults.
    pub fn load_index_config(&self) -> Result<crate::models::IndexConfig> {
        use crate::models::{IndexConfig, Language};

        let config_path = self.cache_path.join(CONFIG_TOML);
        if !config_path.exists() {
            return Ok(IndexConfig::default());
        }

        let raw = std::fs::read_to_string(&config_path)
            .with_context(|| format!("Failed to read {}", config_path.display()))?;

        let toml_val: toml::Value = toml::from_str(&raw)
            .with_context(|| format!("Failed to parse {}", config_path.display()))?;

        let mut cfg = IndexConfig::default();

        if let Some(index_tbl) = toml_val.get("index") {
            if let Some(langs) = index_tbl.get("languages").and_then(|v| v.as_array()) {
                let parsed: Vec<Language> = langs
                    .iter()
                    .filter_map(|v| v.as_str())
                    .filter_map(|s| {
                        Language::from_name(s).or_else(|| {
                            log::warn!(
                                "Unknown language '{}' in config.toml [index] section — ignoring",
                                s
                            );
                            None
                        })
                    })
                    .collect();
                if !parsed.is_empty() {
                    cfg.languages = parsed;
                }
            }
            if let Some(text_tier) = index_tbl.get("text_tier").and_then(|v| v.as_bool()) {
                cfg.text_tier = text_tier;
            }
            if let Some(mode) = index_tbl.get("mode").and_then(|v| v.as_str()) {
                match crate::models::IndexMode::from_name(mode) {
                    Some(m) => cfg.mode = m,
                    None => log::warn!(
                        "Unknown [index] mode '{}' in config.toml (expected \"tracked\" or \
                         \"allowlist\") — using \"tracked\"",
                        mode
                    ),
                }
            }
            if let Some(hidden) = index_tbl.get("hidden").and_then(|v| v.as_bool()) {
                cfg.hidden = hidden;
            }

            if let Some(max_size) = index_tbl.get("max_file_size").and_then(|v| v.as_integer()) {
                cfg.max_file_size = max_size as usize;
            }
            if let Some(follow) = index_tbl.get("follow_symlinks").and_then(|v| v.as_bool()) {
                cfg.follow_symlinks = follow;
            }
            if let Some(include) = index_tbl
                .get("include")
                .and_then(|v| v.get("patterns"))
                .and_then(|v| v.as_array())
            {
                cfg.include_patterns = include
                    .iter()
                    .filter_map(|v| v.as_str().map(String::from))
                    .collect();
            }
            if let Some(exclude) = index_tbl
                .get("exclude")
                .and_then(|v| v.get("patterns"))
                .and_then(|v| v.as_array())
            {
                cfg.exclude_patterns = exclude
                    .iter()
                    .filter_map(|v| v.as_str().map(String::from))
                    .collect();
            }
            if let Some(vendored) = index_tbl
                .get("vendored")
                .and_then(|v| v.get("patterns"))
                .and_then(|v| v.as_array())
            {
                cfg.vendored_patterns = vendored
                    .iter()
                    .filter_map(|v| v.as_str().map(String::from))
                    .collect();
            }
        }

        if let Some(perf) = toml_val.get("performance")
            && let Some(threads) = perf.get("parallel_threads").and_then(|v| v.as_integer())
        {
            cfg.parallel_threads = threads as usize;
        }
        if let Some(perf) = toml_val.get("performance")
            && let Some(threads) = perf.get("symbol_threads").and_then(|v| v.as_integer())
        {
            cfg.symbol_threads = threads.max(0) as usize;
        }

        log::debug!("Loaded IndexConfig from config.toml: {:?}", cfg);
        Ok(cfg)
    }

    /// Clear the entire cache
    pub fn clear(&self) -> Result<()> {
        log::info!("Clearing cache at {:?}", self.cache_path);

        if !self.cache_path.exists() {
            return Ok(());
        }

        // No query in this process may keep serving from the files about to go.
        crate::query::invalidate_caches(&self.workspace_root());

        // Hold the workspace index lock while deleting so we never pull
        // content.bin out from under a running indexer. Everything except the
        // lock file goes while the lock is held; the lock file and the (now
        // empty) directory are removed afterwards, best-effort, so callers
        // that expect `.reflex/` to vanish keep working.
        let lock =
            crate::atomic_write::IndexLock::try_acquire(&self.cache_path)?.ok_or_else(|| {
                crate::errors::ReflexError::IndexLocked(
                    crate::atomic_write::IndexLock::lock_path(&self.cache_path)
                        .display()
                        .to_string(),
                )
            })?;

        for entry in std::fs::read_dir(&self.cache_path)? {
            let entry = entry?;
            let path = entry.path();
            if path.file_name().and_then(|n| n.to_str())
                == Some(crate::atomic_write::INDEX_LOCK_FILE)
            {
                continue;
            }
            if path.is_dir() {
                std::fs::remove_dir_all(&path)?;
            } else {
                std::fs::remove_file(&path)?;
            }
        }

        let lock_path = lock.path().to_path_buf();
        drop(lock);
        let _ = std::fs::remove_file(&lock_path);
        let _ = std::fs::remove_dir(&self.cache_path);

        Ok(())
    }

    /// Force SQLite WAL (Write-Ahead Log) checkpoint
    ///
    /// Ensures all data written in transactions is flushed to the main database file.
    /// This is critical when spawning background processes that open new connections,
    /// as they need to see the committed data immediately.
    ///
    /// Uses TRUNCATE mode to completely flush and reset the WAL file.
    pub fn checkpoint_wal(&self) -> Result<()> {
        let db_path = self.cache_path.join(META_DB);

        if !db_path.exists() {
            // No database to checkpoint
            return Ok(());
        }

        let conn = open_meta_db(&db_path).context("Failed to open meta.db for WAL checkpoint")?;

        // PRAGMA wal_checkpoint(TRUNCATE) forces a full checkpoint and truncates the WAL
        // This ensures background processes see all committed data
        // Note: Returns (busy, log_pages, checkpointed_pages) - use query instead of execute
        conn.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |row| {
            let busy: i64 = row.get(0)?;
            let log_pages: i64 = row.get(1)?;
            let checkpointed: i64 = row.get(2)?;
            log::debug!(
                "WAL checkpoint completed: busy={}, log_pages={}, checkpointed_pages={}",
                busy,
                log_pages,
                checkpointed
            );
            Ok(())
        })
        .context("Failed to execute WAL checkpoint")?;

        log::debug!("Executed WAL checkpoint (TRUNCATE) on meta.db");
        Ok(())
    }

    /// `path → (file_id, hash)` for every indexed file, in one query.
    ///
    /// What the background symbol pass needs to decide, without touching SQLite
    /// again, which files are already cached and which ids to write. The hash is
    /// `files.hash`, the hash of the bytes in the stores: a branch row's hash can
    /// name another version of the file once other branches' rows are kept.
    pub fn load_all_file_rows(&self) -> Result<HashMap<String, (i64, String)>> {
        let db_path = self.cache_path.join(META_DB);
        if !db_path.exists() {
            return Ok(HashMap::new());
        }
        let conn = open_meta_db(&db_path).context("Failed to open meta.db")?;
        let mut stmt = conn.prepare("SELECT path, id, hash FROM files")?;
        let rows: HashMap<String, (i64, String)> = stmt
            .query_map([], |row| {
                Ok((
                    row.get(0)?,
                    (row.get::<_, i64>(1)?, row.get::<_, String>(2)?),
                ))
            })?
            .collect::<Result<HashMap<_, _>, _>>()?;
        Ok(rows)
    }

    pub fn load_all_hashes(&self) -> Result<HashMap<String, String>> {
        let db_path = self.cache_path.join(META_DB);

        if !db_path.exists() {
            return Ok(HashMap::new());
        }

        let conn = open_meta_db(&db_path).context("Failed to open meta.db")?;

        // Get all hashes from file_branches, joined with files to get paths
        // If a file appears in multiple branches, we'll get multiple entries
        // (HashMap will keep the last one, which is fine for background indexer)
        let mut stmt = conn.prepare(
            "SELECT f.path, fb.hash
             FROM file_branches fb
             JOIN files f ON fb.file_id = f.id",
        )?;
        let hashes: HashMap<String, String> = stmt
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))?
            .collect::<Result<HashMap<_, _>, _>>()?;

        log::debug!(
            "Loaded {} file hashes across all branches from SQLite",
            hashes.len()
        );
        Ok(hashes)
    }

    /// Load file hashes for a specific branch from SQLite
    ///
    /// Used by indexer and query engine to get hashes for the current branch.
    /// This ensures branch-specific incremental indexing and symbol cache lookups.
    pub fn load_hashes_for_branch(&self, branch: &str) -> Result<HashMap<String, String>> {
        let db_path = self.cache_path.join(META_DB);

        if !db_path.exists() {
            return Ok(HashMap::new());
        }

        let conn = open_meta_db(&db_path).context("Failed to open meta.db")?;

        // Get hashes for specific branch only
        let mut stmt = conn.prepare(
            "SELECT f.path, fb.hash
             FROM file_branches fb
             JOIN files f ON fb.file_id = f.id
             JOIN branches b ON fb.branch_id = b.id
             WHERE b.name = ?",
        )?;
        let hashes: HashMap<String, String> = stmt
            .query_map([branch], |row| Ok((row.get(0)?, row.get(1)?)))?
            .collect::<Result<HashMap<_, _>, _>>()?;

        log::debug!(
            "Loaded {} file hashes for branch '{}' from SQLite",
            hashes.len(),
            branch
        );
        Ok(hashes)
    }

    /// `path → (file_id, hash)` for the given paths only, `hash` = `files.hash`.
    ///
    /// The symbol path used to load every hash on the branch (a three-way join over
    /// the whole index) and then look up every candidate's file id in a second
    /// query. A `--symbols` query touches tens of files; this asks for exactly
    /// those, in 900-path chunks, on a connection the caller already holds. The
    /// key is the hash of the stored bytes, so a checkout without a reindex can
    /// never cache one version's symbols under another version's hash.
    pub fn file_rows_on(
        conn: &Connection,
        paths: &[String],
    ) -> Result<HashMap<String, (i64, String)>> {
        const BATCH_SIZE: usize = 900;
        let mut out = HashMap::with_capacity(paths.len());
        for chunk in paths.chunks(BATCH_SIZE) {
            let placeholders = chunk.iter().map(|_| "?").collect::<Vec<_>>().join(", ");
            let sql = format!(
                "SELECT path, id, hash FROM files WHERE path IN ({})",
                placeholders
            );
            let mut stmt = conn.prepare(&sql)?;
            let rows = stmt.query_map(rusqlite::params_from_iter(chunk.iter()), |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, i64>(1)?,
                    row.get::<_, String>(2)?,
                ))
            })?;
            for row in rows {
                let (path, id, hash) = row?;
                out.insert(path, (id, hash));
            }
        }
        Ok(out)
    }

    /// Save file hashes for incremental indexing
    ///
    /// DEPRECATED: Hashes are now saved via record_branch_file() or batch_record_branch_files().
    /// This method is kept for backward compatibility but does nothing.
    #[deprecated(note = "Hashes are now stored in file_branches table via record_branch_file()")]
    pub fn save_hashes(&self, _hashes: &HashMap<String, String>) -> Result<()> {
        // No-op: hashes are now persisted to SQLite in record_branch_file()
        Ok(())
    }

    /// Update file metadata in the files table
    ///
    /// Note: File content hashes are stored separately in the file_branches table
    /// via record_branch_file() or batch_record_branch_files().
    pub fn update_file(&self, path: &str, language: &str, line_count: usize) -> Result<()> {
        let db_path = self.cache_path.join(META_DB);
        let conn = open_meta_db(&db_path).context("Failed to open meta.db for file update")?;

        let now = chrono::Utc::now().timestamp();

        conn.execute(
            "INSERT OR REPLACE INTO files (path, last_indexed, language, line_count)
             VALUES (?, ?, ?, ?)",
            [path, &now.to_string(), language, &line_count.to_string()],
        )?;

        Ok(())
    }

    /// Batch update multiple files in a single transaction for performance
    ///
    /// Note: File content hashes are stored separately in the file_branches table
    /// via batch_update_files_and_branch().
    pub fn batch_update_files(&self, files: &[(String, String, usize)]) -> Result<()> {
        let db_path = self.cache_path.join(META_DB);
        let mut conn = open_meta_db(&db_path).context("Failed to open meta.db for batch update")?;

        let now = chrono::Utc::now().timestamp();
        let now_str = now.to_string();

        // Use a transaction for batch inserts
        let tx = conn.transaction()?;

        for (path, language, line_count) in files {
            tx.execute(
                "INSERT OR REPLACE INTO files (path, last_indexed, language, line_count)
                 VALUES (?, ?, ?, ?)",
                [
                    path.as_str(),
                    &now_str,
                    language.as_str(),
                    &line_count.to_string(),
                ],
            )?;
        }

        tx.commit()?;
        Ok(())
    }

    /// Update statistics after indexing by calculating totals from database for a specific branch
    ///
    /// Counts only files indexed for the given branch, not all files across all branches.
    pub fn update_stats(&self, branch: &str) -> Result<()> {
        let db_path = self.cache_path.join(META_DB);
        let conn = open_meta_db(&db_path).context("Failed to open meta.db for stats update")?;
        Self::update_stats_on(&conn, branch)
    }

    /// Record `total_files` (and its `updated_at`, the "Last updated" time) as `n`:
    /// what [`Self::update_stats_on`] counts, for a caller that knows every file
    /// has its branch row.
    pub(crate) fn set_total_files_on(conn: &Connection, n: usize, now: i64) -> Result<()> {
        conn.execute(
            "INSERT OR REPLACE INTO statistics (key, value, updated_at) VALUES (?, ?, ?)",
            ["total_files", &n.to_string(), &now.to_string()],
        )?;
        Ok(())
    }

    /// [`Self::update_stats`] on an open connection (inside the caller's transaction).
    pub(crate) fn update_stats_on(conn: &Connection, branch: &str) -> Result<()> {
        // Count files for specific branch only (branch-aware statistics)
        let total_files: usize = conn
            .query_row(
                "SELECT COUNT(DISTINCT fb.file_id)
             FROM file_branches fb
             JOIN branches b ON fb.branch_id = b.id
             WHERE b.name = ?",
                [branch],
                |row| row.get(0),
            )
            .unwrap_or(0);

        let now = chrono::Utc::now().timestamp();

        conn.execute(
            "INSERT OR REPLACE INTO statistics (key, value, updated_at) VALUES (?, ?, ?)",
            ["total_files", &total_files.to_string(), &now.to_string()],
        )?;

        log::debug!(
            "Updated statistics for branch '{}': {} files",
            branch,
            total_files
        );
        Ok(())
    }

    /// Check if the stored schema hash matches the current binary's hash.
    /// Returns Ok(true) if they match, Ok(false) if they don't, Err on DB errors.
    pub fn check_schema_hash(&self) -> Result<bool> {
        let db_path = self.cache_path.join(META_DB);
        if !db_path.exists() {
            return Ok(false);
        }
        let conn = open_meta_db(&db_path)?;
        Self::check_schema_hash_on(&conn)
    }

    fn check_schema_hash_on(conn: &Connection) -> Result<bool> {
        let current = env!("CACHE_SCHEMA_HASH");
        let stored: Option<String> = conn
            .query_row(
                "SELECT value FROM statistics WHERE key = 'schema_hash'",
                [],
                |row| row.get(0),
            )
            .optional()?;
        Ok(stored.as_deref() == Some(current))
    }

    /// Whether this cache's dependency, export and symbol rows were written by
    /// this binary's extraction code (see `build.rs`, `EXTRACTION_HASH`).
    pub fn check_extraction_hash(&self) -> Result<bool> {
        let db_path = self.cache_path.join(META_DB);
        if !db_path.exists() {
            return Ok(false);
        }
        let conn = open_meta_db(&db_path)?;
        let stored: Option<String> = conn
            .query_row(
                "SELECT value FROM statistics WHERE key = 'extraction_hash'",
                [],
                |row| row.get(0),
            )
            .optional()?;
        Ok(stored.as_deref() == Some(env!("EXTRACTION_HASH")))
    }

    /// Stamp the extraction hash; called at the end of a complete index run.
    pub fn update_extraction_hash(&self) -> Result<()> {
        let conn = open_meta_db(self.cache_path.join(META_DB))
            .context("Failed to open meta.db for extraction hash update")?;
        Self::update_extraction_hash_on(&conn)
    }

    /// [`Self::update_extraction_hash`] on an open connection.
    pub(crate) fn update_extraction_hash_on(conn: &Connection) -> Result<()> {
        conn.execute(
            "INSERT OR REPLACE INTO statistics (key, value, updated_at) VALUES (?, ?, ?)",
            [
                "extraction_hash",
                env!("EXTRACTION_HASH"),
                &chrono::Utc::now().timestamp().to_string(),
            ],
        )?;
        Ok(())
    }

    /// Delete every symbol cache row; returns how many. A cache without the
    /// symbols table (no symbol pass has run) has nothing to delete.
    pub fn clear_symbol_cache(&self) -> Result<usize> {
        let db_path = self.cache_path.join(META_DB);
        if !db_path.exists() {
            return Ok(0);
        }
        let conn = open_meta_db(&db_path)?;
        let has_table: bool = conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'symbols'",
                [],
                |row| row.get::<_, i64>(0),
            )
            .map(|n| n > 0)?;
        if !has_table {
            return Ok(0);
        }
        Ok(conn.execute("DELETE FROM symbols", [])?)
    }

    /// Everything the freshness check reads from `meta.db`, on ONE connection.
    ///
    /// The per-query status check used to open three connections (`check_schema_hash`,
    /// `branch_exists`, `get_branch_info`); on a 35 MB database each open is not free.
    /// `branch` is `None` outside git, in which case only the schema is read.
    pub fn status_reads(&self, branch: Option<&str>) -> Result<StatusReads> {
        let db_path = self.cache_path.join(META_DB);
        if !db_path.exists() {
            return Ok(StatusReads {
                schema_ok: false,
                owner: None,
                branch_indexed: false,
                branch_info: None,
                dirty_at_index: Vec::new(),
                rule_files: None,
            });
        }
        let conn = open_meta_db(&db_path).context("Failed to open meta.db")?;

        let schema_ok = Self::check_schema_hash_on(&conn).unwrap_or(true);
        if !schema_ok {
            return Ok(StatusReads {
                schema_ok,
                owner: Self::cache_owner_on(&conn),
                branch_indexed: false,
                branch_info: None,
                dirty_at_index: Vec::new(),
                rule_files: None,
            });
        }

        let rule_files = crate::meta_update::get_statistic(&conn, crate::indexer::RULE_FILES_KEY)
            .ok()
            .flatten();
        let Some(branch) = branch else {
            return Ok(StatusReads {
                schema_ok,
                owner: None,
                branch_indexed: false,
                branch_info: None,
                dirty_at_index: Vec::new(),
                rule_files,
            });
        };

        let branch_indexed = Self::branch_exists_on(&conn, branch);
        // The `files` table (and content.bin) is global: the baseline is the tree
        // the LAST run indexed, whichever branch that was. Its row says which
        // commit and when. The current branch's own row is not the baseline:
        // after `checkout main` from an indexed side branch, main's row still
        // names main's commit, and comparing against it reported `fresh` while the
        // index held the side branch's files (2.0.3). Freshness is judged by file
        // content, so a branch switch that leaves every byte unchanged is fresh.
        let synced =
            crate::meta_update::get_statistic(&conn, crate::meta_update::SYNCED_BRANCH_KEY)
                .ok()
                .flatten();
        let branch_info = match synced
            .as_deref()
            .and_then(|b| Self::get_branch_info_on(&conn, b).ok())
        {
            Some(info) => Some(info),
            None if branch_indexed => Self::get_branch_info_on(&conn, branch).ok(),
            None => Self::latest_branch_info_on(&conn).ok(),
        };

        Ok(StatusReads {
            schema_ok,
            owner: None,
            branch_indexed,
            branch_info,
            dirty_at_index: Self::dirty_at_index_on(&conn).unwrap_or_default(),
            rule_files,
        })
    }

    /// Paths that `git status` listed when the index was last written.
    fn dirty_at_index_on(conn: &Connection) -> Result<Vec<String>> {
        let mut stmt = conn.prepare("SELECT path FROM files WHERE dirty_at_index = 1")?;
        let rows = stmt.query_map([], |row| row.get::<_, String>(0))?;
        Ok(rows.collect::<Result<Vec<_>, _>>()?)
    }

    /// Who wrote this cache: `(version, git_sha)`, when the cache records it.
    ///
    /// `None` for a cache written before 1.7.2, or none at all.
    pub fn cache_owner(&self) -> Option<(String, Option<String>)> {
        let db_path = self.cache_path.join(META_DB);
        if !db_path.exists() {
            return None;
        }
        let conn = open_meta_db(&db_path).ok()?;
        Self::cache_owner_on(&conn)
    }

    fn cache_owner_on(conn: &Connection) -> Option<(String, Option<String>)> {
        let get = |key: &str| -> Option<String> {
            conn.query_row("SELECT value FROM statistics WHERE key = ?", [key], |row| {
                row.get(0)
            })
            .optional()
            .ok()
            .flatten()
        };
        get("writer_version").map(|v| (v, get("writer_git_sha")))
    }

    /// Refuse to write a cache a DIFFERENT RELEASED VERSION owns.
    ///
    /// Cross-version writers into one `.reflex/` is a corruption vector: the field
    /// report had three `rfx mcp` servers at two versions sharing a cache, and 1.6.0
    /// had already produced `content.bin is too small`.
    ///
    /// Scoped deliberately narrowly, to the one case that is actually unsafe and
    /// actually detectable:
    ///
    /// * A differing SCHEMA HASH alone is NOT refused. It flips on any change to
    ///   cache-critical sources, so it fires for every user on every upgrade and for
    ///   every developer on every branch switch. A full rebuild is what it already
    ///   triggers, it happens under the workspace `IndexLock`, and it truncates the
    ///   binary stores — which is safe.
    /// * An UNSTAMPED cache is adopted, not refused. Everything written before 1.7.2
    ///   is unstamped, so refusing would break every upgrade.
    /// * A cache stamped by a different released version IS refused, because that is
    ///   the multi-version-sharing case, and only there can the error name who owns it.
    ///
    /// `force` (which clears the cache first) and `REFLEX_ALLOW_SCHEMA_REBUILD=1`
    /// always pass — taking ownership is what force means.
    pub fn assert_writable(&self, force: bool) -> Result<()> {
        if force || std::env::var("REFLEX_ALLOW_SCHEMA_REBUILD").is_ok() {
            return Ok(());
        }

        if !self.cache_path.join(META_DB).exists() {
            return Ok(());
        }

        let Some((owner_version, owner_sha)) = self.cache_owner() else {
            // Unstamped: written before 1.7.2. Adopt it.
            return Ok(());
        };

        if owner_version == env!("CARGO_PKG_VERSION") {
            return Ok(());
        }

        Err(crate::errors::ReflexError::CacheVersionMismatch {
            owner_version,
            owner_sha: owner_sha
                .map(|s| format!(" (sha {})", &s[..s.len().min(7)]))
                .unwrap_or_default(),
            this_version: env!("CARGO_PKG_VERSION").to_string(),
        }
        .into())
    }

    /// Update cache schema hash in statistics table
    ///
    /// This should be called after every index operation to ensure the cache
    /// is marked as compatible with the current binary version.
    pub fn update_schema_hash(&self) -> Result<()> {
        let db_path = self.cache_path.join(META_DB);
        let conn =
            open_meta_db(&db_path).context("Failed to open meta.db for schema hash update")?;
        Self::update_schema_hash_on(&conn)
    }

    /// [`Self::update_schema_hash`] on an open connection.
    pub(crate) fn update_schema_hash_on(conn: &Connection) -> Result<()> {
        let schema_hash = env!("CACHE_SCHEMA_HASH");
        let now = chrono::Utc::now().timestamp();

        conn.execute(
            "INSERT OR REPLACE INTO statistics (key, value, updated_at) VALUES (?, ?, ?)",
            ["schema_hash", schema_hash, &now.to_string()],
        )?;
        // Keep ownership in step with the hash, so a refusal can always name a version.
        conn.execute(
            "INSERT OR REPLACE INTO statistics (key, value, updated_at) VALUES (?, ?, ?)",
            [
                "writer_version",
                env!("CARGO_PKG_VERSION"),
                &now.to_string(),
            ],
        )?;
        if let Some(sha) = option_env!("REFLEX_GIT_SHA") {
            conn.execute(
                "INSERT OR REPLACE INTO statistics (key, value, updated_at) VALUES (?, ?, ?)",
                ["writer_git_sha", sha, &now.to_string()],
            )?;
        }

        log::debug!("Updated schema hash to: {}", schema_hash);
        Ok(())
    }

    /// Get list of all indexed files
    pub fn list_files(&self) -> Result<Vec<IndexedFile>> {
        let db_path = self.cache_path.join(META_DB);

        if !db_path.exists() {
            return Ok(Vec::new());
        }

        let conn = open_meta_db(&db_path).context("Failed to open meta.db")?;

        let mut stmt =
            conn.prepare("SELECT path, language, last_indexed FROM files ORDER BY path")?;

        let files = stmt
            .query_map([], |row| {
                let path: String = row.get(0)?;
                let language: String = row.get(1)?;
                let last_indexed: i64 = row.get(2)?;

                Ok(IndexedFile {
                    path,
                    language,
                    last_indexed: chrono::DateTime::from_timestamp(last_indexed, 0)
                        .unwrap_or_else(chrono::Utc::now)
                        .to_rfc3339(),
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;

        Ok(files)
    }

    /// Get statistics about the current cache
    ///
    /// Returns statistics for the current git branch if in a git repo,
    /// or global statistics if not in a git repo.
    pub fn stats(&self) -> Result<crate::models::IndexStats> {
        let db_path = self.cache_path.join(META_DB);

        if !db_path.exists() {
            // Cache not initialized
            return Ok(crate::models::IndexStats {
                total_files: 0,
                index_size_bytes: 0,
                last_updated: chrono::Utc::now().to_rfc3339(),
                files_by_language: std::collections::HashMap::new(),
                lines_by_language: std::collections::HashMap::new(),
                ..Default::default()
            });
        }

        // Determine current branch for branch-aware statistics
        let workspace_root = self.workspace_root();
        let current_branch = if crate::git::is_git_repo(&workspace_root) {
            crate::git::get_git_state(&workspace_root)
                .ok()
                .map(|state| state.branch)
        } else {
            Some("_default".to_string())
        };
        self.stats_on_branch(current_branch)
    }

    /// [`stats`](Self::stats) for a branch the caller already knows (`"_default"`
    /// outside git), without running git again.
    pub fn stats_on_branch(
        &self,
        current_branch: Option<String>,
    ) -> Result<crate::models::IndexStats> {
        let db_path = self.cache_path.join(META_DB);
        if !db_path.exists() {
            return self.stats();
        }
        let conn = open_meta_db(&db_path).context("Failed to open meta.db")?;

        log::debug!("stats(): current_branch = {:?}", current_branch);

        // Read total files (branch-aware)
        let total_files: usize = if let Some(ref branch) = current_branch {
            log::debug!("stats(): Counting files for branch '{}'", branch);

            // Debug: Check all branches (two full scans: only when debug is on)
            let debug = log::log_enabled!(log::Level::Debug);
            let branches: Vec<(i64, String, i64)> = if !debug {
                Vec::new()
            } else {
                conn.prepare("SELECT id, name, file_count FROM branches")
                    .and_then(|mut stmt| {
                        stmt.query_map([], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))
                            .map(|rows| rows.collect())
                    })
                    .and_then(|result| result)
                    .unwrap_or_default()
            };

            for (id, name, count) in &branches {
                log::debug!(
                    "stats(): Branch ID={}, Name='{}', FileCount={}",
                    id,
                    name,
                    count
                );
            }

            // Debug: Count file_branches per branch
            let fb_counts: Vec<(String, i64)> = if !debug {
                Vec::new()
            } else {
                conn.prepare(
                    "SELECT b.name, COUNT(*) FROM file_branches fb
                 JOIN branches b ON fb.branch_id = b.id
                 GROUP BY b.name",
                )
                .and_then(|mut stmt| {
                    stmt.query_map([], |row| Ok((row.get(0)?, row.get(1)?)))
                        .map(|rows| rows.collect())
                })
                .and_then(|result| result)
                .unwrap_or_default()
            };

            for (name, count) in &fb_counts {
                log::debug!(
                    "stats(): file_branches count for branch '{}': {}",
                    name,
                    count
                );
            }

            // Count files for current branch only
            let count: usize = conn
                .query_row(
                    "SELECT COUNT(DISTINCT fb.file_id)
                 FROM file_branches fb
                 JOIN branches b ON fb.branch_id = b.id
                 WHERE b.name = ?",
                    [branch],
                    |row| row.get(0),
                )
                .unwrap_or(0);

            log::debug!("stats(): Query returned total_files = {}", count);
            count
        } else {
            // No branch info - should not happen, but return 0
            log::warn!("stats(): No current_branch detected!");
            0
        };

        // Read last updated timestamp
        let last_updated: String = conn
            .query_row(
                "SELECT updated_at FROM statistics WHERE key = 'total_files'",
                [],
                |row| {
                    let timestamp: i64 = row.get(0)?;
                    Ok(chrono::DateTime::from_timestamp(timestamp, 0)
                        .unwrap_or_else(chrono::Utc::now)
                        .to_rfc3339())
                },
            )
            .unwrap_or_else(|_| chrono::Utc::now().to_rfc3339());

        let (index_size_bytes, trigram_index_bytes, corpus_bytes) = self.store_sizes();

        // Get file count breakdown by language (branch-aware if possible)
        let mut files_by_language = std::collections::HashMap::new();
        if let Some(ref branch) = current_branch {
            // Query files for current branch only
            let mut stmt = conn.prepare(
                "SELECT f.language, COUNT(DISTINCT f.id)
                 FROM files f
                 JOIN file_branches fb ON f.id = fb.file_id
                 JOIN branches b ON fb.branch_id = b.id
                 WHERE b.name = ?
                 GROUP BY f.language",
            )?;
            let lang_counts = stmt.query_map([branch], |row| {
                let language: String = row.get(0)?;
                let count: i64 = row.get(1)?;
                Ok((language, count as usize))
            })?;

            for result in lang_counts {
                let (language, count) = result?;
                files_by_language.insert(language, count);
            }
        } else {
            // Fallback: query all files
            let mut stmt =
                conn.prepare("SELECT language, COUNT(*) FROM files GROUP BY language")?;
            let lang_counts = stmt.query_map([], |row| {
                let language: String = row.get(0)?;
                let count: i64 = row.get(1)?;
                Ok((language, count as usize))
            })?;

            for result in lang_counts {
                let (language, count) = result?;
                files_by_language.insert(language, count);
            }
        }

        // Get line count breakdown by language (branch-aware if possible)
        let mut lines_by_language = std::collections::HashMap::new();
        if let Some(ref branch) = current_branch {
            // Query lines for current branch only
            let mut stmt = conn.prepare(
                "SELECT f.language, SUM(f.line_count)
                 FROM files f
                 JOIN file_branches fb ON f.id = fb.file_id
                 JOIN branches b ON fb.branch_id = b.id
                 WHERE b.name = ?
                 GROUP BY f.language",
            )?;
            let line_counts = stmt.query_map([branch], |row| {
                let language: String = row.get(0)?;
                let count: i64 = row.get(1)?;
                Ok((language, count as usize))
            })?;

            for result in line_counts {
                let (language, count) = result?;
                lines_by_language.insert(language, count);
            }
        } else {
            // Fallback: query all files
            let mut stmt =
                conn.prepare("SELECT language, SUM(line_count) FROM files GROUP BY language")?;
            let line_counts = stmt.query_map([], |row| {
                let language: String = row.get(0)?;
                let count: i64 = row.get(1)?;
                Ok((language, count as usize))
            })?;

            for result in line_counts {
                let (language, count) = result?;
                lines_by_language.insert(language, count);
            }
        }

        Ok(crate::models::IndexStats {
            total_files,
            index_size_bytes,
            last_updated,
            files_by_language,
            lines_by_language,
            corpus_bytes,
            trigram_index_bytes,
            ..Default::default()
        })
    }

    /// On-disk size of the cache, of its trigram stores, and the live corpus
    /// bytes (see `stats_on_branch`).
    pub(crate) fn store_sizes(&self) -> (u64, u64, u64) {
        // Calculate total cache size (all binary files)
        let mut index_size_bytes: u64 = 0;
        let mut trigram_index_bytes: u64 = 0;

        let summary = crate::snapshot::store_summary(&self.cache_path);
        for file_path in [
            self.cache_path.join(META_DB),
            self.cache_path.join(CONFIG_TOML),
        ]
        .iter()
        .chain(summary.files())
        {
            if let Ok(metadata) = std::fs::metadata(file_path) {
                index_size_bytes += metadata.len();
            }
        }
        for file_path in &summary.trigram_files {
            if let Ok(metadata) = std::fs::metadata(file_path) {
                trigram_index_bytes += metadata.len();
            }
        }

        // Raw corpus size: the manifest records the live text bytes. A cache
        // without one: content.bin stores the concatenated file bytes directly
        // after its 32-byte header, and `index_offset` (bytes 16..24) marks where
        // they end. Read just the header; never load the store.
        let corpus_bytes: u64 = summary.live_corpus_bytes.unwrap_or_else(|| {
            use std::io::Read;
            std::fs::File::open(&summary.content_files[0])
                .ok()
                .and_then(|mut f| {
                    let mut header = [0u8; 32];
                    f.read_exact(&mut header).ok()?;
                    if &header[..4] != b"RFCT" {
                        return None;
                    }
                    let index_offset = u64::from_le_bytes(header[16..24].try_into().ok()?);
                    Some(index_offset.saturating_sub(32))
                })
                .unwrap_or(0)
        });

        (index_size_bytes, trigram_index_bytes, corpus_bytes)
    }

    /// [`Self::stats_on_branch`] for a branch whose `file_branches` rows name every
    /// file (the index run just synced them): the same numbers from `files` alone,
    /// one scan instead of three joins.
    pub(crate) fn stats_synced(&self) -> Result<crate::models::IndexStats> {
        let conn = open_meta_db(self.cache_path.join(META_DB)).context("Failed to open meta.db")?;
        let mut files_by_language = std::collections::HashMap::new();
        let mut lines_by_language = std::collections::HashMap::new();
        let mut total_files = 0usize;
        {
            let mut stmt = conn.prepare(
                "SELECT language, COUNT(*), SUM(line_count) FROM files GROUP BY language",
            )?;
            let rows = stmt.query_map([], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, i64>(1)? as usize,
                    row.get::<_, i64>(2)? as usize,
                ))
            })?;
            for row in rows {
                let (language, files, lines) = row?;
                total_files += files;
                files_by_language.insert(language.clone(), files);
                lines_by_language.insert(language, lines);
            }
        }
        let last_updated: String = conn
            .query_row(
                "SELECT updated_at FROM statistics WHERE key = 'total_files'",
                [],
                |row| {
                    let timestamp: i64 = row.get(0)?;
                    Ok(chrono::DateTime::from_timestamp(timestamp, 0)
                        .unwrap_or_else(chrono::Utc::now)
                        .to_rfc3339())
                },
            )
            .unwrap_or_else(|_| chrono::Utc::now().to_rfc3339());
        let (index_size_bytes, trigram_index_bytes, corpus_bytes) = self.store_sizes();
        Ok(crate::models::IndexStats {
            total_files,
            index_size_bytes,
            last_updated,
            files_by_language,
            lines_by_language,
            corpus_bytes,
            trigram_index_bytes,
            ..Default::default()
        })
    }

    // ===== Branch-aware indexing methods =====

    /// Get or create a branch ID by name
    ///
    /// Returns the numeric branch ID, creating a new entry if needed.
    pub(crate) fn get_or_create_branch_id(
        &self,
        conn: &Connection,
        branch_name: &str,
        commit_sha: Option<&str>,
    ) -> Result<i64> {
        // Try to get existing branch
        let existing_id: Option<i64> = conn
            .query_row(
                "SELECT id FROM branches WHERE name = ?",
                [branch_name],
                |row| row.get(0),
            )
            .optional()?;

        if let Some(id) = existing_id {
            return Ok(id);
        }

        // Create new branch entry
        let now = chrono::Utc::now().timestamp();
        conn.execute(
            "INSERT INTO branches (name, commit_sha, last_indexed, file_count, is_dirty)
             VALUES (?, ?, ?, 0, 0)",
            [
                branch_name,
                commit_sha.unwrap_or("unknown"),
                &now.to_string(),
            ],
        )?;

        // Get the ID we just created
        let id: i64 = conn.last_insert_rowid();
        Ok(id)
    }

    /// Record a file's hash for a specific branch
    pub fn record_branch_file(
        &self,
        path: &str,
        branch: &str,
        hash: &str,
        commit_sha: Option<&str>,
    ) -> Result<()> {
        let db_path = self.cache_path.join(META_DB);
        let conn =
            open_meta_db(&db_path).context("Failed to open meta.db for branch file recording")?;

        // Lookup file_id from path
        let file_id: i64 = conn
            .query_row("SELECT id FROM files WHERE path = ?", [path], |row| {
                row.get(0)
            })
            .context(format!("File not found in index: {}", path))?;

        // Get or create branch_id
        let branch_id = self.get_or_create_branch_id(&conn, branch, commit_sha)?;

        let now = chrono::Utc::now().timestamp();

        // Insert using proper INTEGER types (not strings!)
        conn.execute(
            "INSERT OR REPLACE INTO file_branches (file_id, branch_id, hash, last_indexed)
             VALUES (?, ?, ?, ?)",
            rusqlite::params![file_id, branch_id, hash, now],
        )?;

        Ok(())
    }

    /// Batch record multiple files for a specific branch in a single transaction
    ///
    /// IMPORTANT: Files must already exist in the `files` table before calling this method.
    /// For atomic insertion of both files and branch hashes, use `batch_update_files_and_branch()` instead.
    pub fn batch_record_branch_files(
        &self,
        files: &[(String, String)], // (path, hash)
        branch: &str,
        commit_sha: Option<&str>,
    ) -> Result<()> {
        log::info!(
            "batch_record_branch_files: Processing {} files for branch '{}'",
            files.len(),
            branch
        );

        let db_path = self.cache_path.join(META_DB);
        let mut conn =
            open_meta_db(&db_path).context("Failed to open meta.db for batch branch recording")?;

        let now = chrono::Utc::now().timestamp();

        // Use a transaction for batch inserts
        let tx = conn.transaction()?;

        // Get or create branch_id (use transaction connection)
        let branch_id = self.get_or_create_branch_id(&tx, branch, commit_sha)?;
        log::debug!("Got branch_id={} for branch '{}'", branch_id, branch);

        let mut inserted = 0;
        for (path, hash) in files {
            // Lookup file_id from path
            log::trace!("Looking up file_id for path: {}", path);
            let file_id: i64 = tx
                .query_row(
                    "SELECT id FROM files WHERE path = ?",
                    [path.as_str()],
                    |row| row.get(0),
                )
                .context(format!("File not found in index: {}", path))?;
            log::trace!("Found file_id={} for path: {}", file_id, path);

            // Insert using proper INTEGER types (not strings!)
            tx.execute(
                "INSERT OR REPLACE INTO file_branches (file_id, branch_id, hash, last_indexed)
                 VALUES (?, ?, ?, ?)",
                rusqlite::params![file_id, branch_id, hash.as_str(), now],
            )?;
            inserted += 1;
        }

        log::info!("Inserted {} file_branches entries", inserted);
        tx.commit()?;
        log::info!("Transaction committed successfully");
        Ok(())
    }

    /// Get all files indexed for a specific branch
    ///
    /// Returns a HashMap of path → hash for all files in the branch.
    pub fn get_branch_files(&self, branch: &str) -> Result<HashMap<String, String>> {
        let db_path = self.cache_path.join(META_DB);

        if !db_path.exists() {
            return Ok(HashMap::new());
        }

        let conn = open_meta_db(&db_path).context("Failed to open meta.db")?;

        let mut stmt = conn.prepare(
            "SELECT f.path, fb.hash
             FROM file_branches fb
             JOIN files f ON fb.file_id = f.id
             JOIN branches b ON fb.branch_id = b.id
             WHERE b.name = ?",
        )?;
        let files: HashMap<String, String> = stmt
            .query_map([branch], |row| Ok((row.get(0)?, row.get(1)?)))?
            .collect::<Result<HashMap<_, _>, _>>()?;

        log::debug!(
            "Loaded {} files for branch '{}' from file_branches table",
            files.len(),
            branch
        );
        Ok(files)
    }

    /// Check if a branch has any indexed files
    ///
    /// Fast existence check using LIMIT 1 for O(1) performance.
    pub fn branch_exists(&self, branch: &str) -> Result<bool> {
        let db_path = self.cache_path.join(META_DB);

        if !db_path.exists() {
            return Ok(false);
        }

        let conn = open_meta_db(&db_path).context("Failed to open meta.db")?;
        Ok(Self::branch_exists_on(&conn, branch))
    }

    fn branch_exists_on(conn: &Connection, branch: &str) -> bool {
        let count: i64 = conn
            .query_row(
                "SELECT COUNT(*)
                 FROM file_branches fb
                 JOIN branches b ON fb.branch_id = b.id
                 WHERE b.name = ?
                 LIMIT 1",
                [branch],
                |row| row.get(0),
            )
            .unwrap_or(0);
        count > 0
    }

    /// Get branch metadata (commit, last_indexed, file_count, dirty status)
    pub fn get_branch_info(&self, branch: &str) -> Result<BranchInfo> {
        let db_path = self.cache_path.join(META_DB);

        if !db_path.exists() {
            anyhow::bail!("Database not initialized");
        }

        let conn = open_meta_db(&db_path).context("Failed to open meta.db")?;
        Self::get_branch_info_on(&conn, branch)
    }

    /// The most recently written branch row, whatever its name.
    pub(crate) fn latest_branch_info_on(conn: &Connection) -> Result<BranchInfo> {
        let info = conn.query_row(
            "SELECT name, commit_sha, last_indexed, file_count, is_dirty FROM branches
             ORDER BY last_indexed DESC LIMIT 1",
            [],
            |row| {
                Ok(BranchInfo {
                    branch: row.get(0)?,
                    commit_sha: row.get(1)?,
                    last_indexed: row.get(2)?,
                    file_count: row.get(3)?,
                    is_dirty: row.get::<_, i64>(4)? != 0,
                })
            },
        )?;
        Ok(info)
    }

    fn get_branch_info_on(conn: &Connection, branch: &str) -> Result<BranchInfo> {
        let info = conn.query_row(
            "SELECT commit_sha, last_indexed, file_count, is_dirty FROM branches WHERE name = ?",
            [branch],
            |row| {
                Ok(BranchInfo {
                    branch: branch.to_string(),
                    commit_sha: row.get(0)?,
                    last_indexed: row.get(1)?,
                    file_count: row.get(2)?,
                    is_dirty: row.get::<_, i64>(3)? != 0,
                })
            },
        )?;

        Ok(info)
    }

    /// Update branch metadata after indexing
    ///
    /// Uses UPDATE instead of INSERT OR REPLACE to preserve branch_id and prevent
    /// CASCADE DELETE on file_branches table.
    pub fn update_branch_metadata(
        &self,
        branch: &str,
        commit_sha: Option<&str>,
        file_count: usize,
        is_dirty: bool,
    ) -> Result<()> {
        let db_path = self.cache_path.join(META_DB);
        let conn =
            open_meta_db(&db_path).context("Failed to open meta.db for branch metadata update")?;
        Self::update_branch_metadata_on(&conn, branch, commit_sha, file_count, is_dirty)
    }

    /// [`Self::update_branch_metadata`] on an open connection.
    pub(crate) fn update_branch_metadata_on(
        conn: &Connection,
        branch: &str,
        commit_sha: Option<&str>,
        file_count: usize,
        is_dirty: bool,
    ) -> Result<()> {
        let now = chrono::Utc::now().timestamp();
        let is_dirty_int = if is_dirty { 1 } else { 0 };

        // Try UPDATE first to preserve branch_id (prevents CASCADE DELETE)
        let rows_updated = conn.execute(
            "UPDATE branches
             SET commit_sha = ?, last_indexed = ?, file_count = ?, is_dirty = ?
             WHERE name = ?",
            rusqlite::params![
                commit_sha.unwrap_or("unknown"),
                now,
                file_count,
                is_dirty_int,
                branch
            ],
        )?;

        // If no rows updated (branch doesn't exist yet), INSERT new one
        if rows_updated == 0 {
            conn.execute(
                "INSERT INTO branches (name, commit_sha, last_indexed, file_count, is_dirty)
                 VALUES (?, ?, ?, ?, ?)",
                rusqlite::params![
                    branch,
                    commit_sha.unwrap_or("unknown"),
                    now,
                    file_count,
                    is_dirty_int
                ],
            )?;
        }

        log::debug!(
            "Updated branch metadata for '{}': commit={}, files={}, dirty={}",
            branch,
            commit_sha.unwrap_or("unknown"),
            file_count,
            is_dirty
        );
        Ok(())
    }

    /// Find a file with a specific hash (for symbol reuse optimization)
    ///
    /// Returns the path and branch where this hash was first seen,
    /// enabling reuse of parsed symbols across branches.
    pub fn find_file_with_hash(&self, hash: &str) -> Result<Option<(String, String)>> {
        let db_path = self.cache_path.join(META_DB);

        if !db_path.exists() {
            return Ok(None);
        }

        let conn = open_meta_db(&db_path).context("Failed to open meta.db")?;

        let result = conn
            .query_row(
                "SELECT f.path, b.name
                 FROM file_branches fb
                 JOIN files f ON fb.file_id = f.id
                 JOIN branches b ON fb.branch_id = b.id
                 WHERE fb.hash = ?
                 LIMIT 1",
                [hash],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()?;

        Ok(result)
    }

    /// Get file ID by path
    ///
    /// Returns the integer ID for a file path, or None if not found.
    pub fn get_file_id(&self, path: &str) -> Result<Option<i64>> {
        let db_path = self.cache_path.join(META_DB);

        if !db_path.exists() {
            return Ok(None);
        }

        let conn = open_meta_db(&db_path).context("Failed to open meta.db")?;

        let result = conn
            .query_row("SELECT id FROM files WHERE path = ?", [path], |row| {
                row.get(0)
            })
            .optional()?;

        Ok(result)
    }

    /// Batch get file IDs for multiple paths
    ///
    /// Returns a HashMap of path → file_id for all found paths.
    /// Paths not in the database are omitted from the result.
    ///
    /// Automatically chunks large batches to avoid SQLite parameter limits (999 max).
    pub fn batch_get_file_ids(&self, paths: &[String]) -> Result<HashMap<String, i64>> {
        let db_path = self.cache_path.join(META_DB);

        if !db_path.exists() {
            return Ok(HashMap::new());
        }

        let conn = open_meta_db(&db_path).context("Failed to open meta.db")?;

        // SQLite has a limit of 999 parameters by default
        // Chunk requests to stay well under that limit
        const BATCH_SIZE: usize = 900;

        let mut results = HashMap::new();

        for chunk in paths.chunks(BATCH_SIZE) {
            // Build IN clause for this chunk
            let placeholders = chunk.iter().map(|_| "?").collect::<Vec<_>>().join(", ");

            let query = format!(
                "SELECT path, id FROM files WHERE path IN ({})",
                placeholders
            );

            let params: Vec<&str> = chunk.iter().map(|s| s.as_str()).collect();
            let mut stmt = conn.prepare(&query)?;

            let chunk_results = stmt
                .query_map(rusqlite::params_from_iter(params), |row| {
                    Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?))
                })?
                .collect::<Result<HashMap<_, _>, _>>()?;

            results.extend(chunk_results);
        }

        log::debug!(
            "Batch loaded {} file IDs (out of {} requested, {} chunks)",
            results.len(),
            paths.len(),
            paths.len().div_ceil(BATCH_SIZE)
        );
        Ok(results)
    }

    // ===== Cache compaction methods =====

    /// Check if cache compaction should run
    ///
    /// Returns true if 24+ hours have passed since last compaction (or never compacted).
    /// Compaction threshold: 86400 seconds (24 hours)
    pub fn should_compact(&self) -> Result<bool> {
        let db_path = self.cache_path.join(META_DB);

        if !db_path.exists() {
            // No database means no compaction needed
            return Ok(false);
        }

        let conn = open_meta_db(&db_path).context("Failed to open meta.db for compaction check")?;

        // Get last_compaction timestamp (defaults to "0" if not found)
        let last_compaction: i64 = conn
            .query_row(
                "SELECT value FROM statistics WHERE key = 'last_compaction'",
                [],
                |row| {
                    let value: String = row.get(0)?;
                    Ok(value.parse::<i64>().unwrap_or(0))
                },
            )
            .unwrap_or(0);

        // Get current timestamp
        let now = chrono::Utc::now().timestamp();

        // Compaction threshold: 24 hours (86400 seconds)
        const COMPACTION_THRESHOLD_SECS: i64 = 86400;

        let elapsed_secs = now - last_compaction;
        let should_run = elapsed_secs >= COMPACTION_THRESHOLD_SECS;

        log::debug!(
            "Compaction check: last={}, now={}, elapsed={}s, should_compact={}",
            last_compaction,
            now,
            elapsed_secs,
            should_run
        );

        Ok(should_run)
    }

    /// Update last_compaction timestamp in statistics table
    ///
    /// Called after successful compaction to record when it ran.
    pub fn update_compaction_timestamp(&self) -> Result<()> {
        let db_path = self.cache_path.join(META_DB);
        let conn = open_meta_db(&db_path)
            .context("Failed to open meta.db for compaction timestamp update")?;

        let now = chrono::Utc::now().timestamp();

        conn.execute(
            "INSERT OR REPLACE INTO statistics (key, value, updated_at) VALUES (?, ?, ?)",
            ["last_compaction", &now.to_string(), &now.to_string()],
        )?;

        log::debug!("Updated last_compaction timestamp to: {}", now);
        Ok(())
    }

    /// Compact the cache by removing deleted files and reclaiming disk space
    ///
    /// This operation:
    /// 1. Identifies files in the database that no longer exist on disk
    /// 2. Deletes those files from all database tables (CASCADE handles related data)
    /// 3. Runs VACUUM to reclaim disk space from deleted rows
    /// 4. Updates the last_compaction timestamp
    ///
    /// Returns a CompactionReport with statistics about the operation.
    /// Safe to run concurrently with queries (uses SQLite transactions).
    pub fn compact(&self) -> Result<crate::models::CompactionReport> {
        let start_time = std::time::Instant::now();
        log::info!("Starting cache compaction...");

        // Get initial cache size
        let size_before = self.calculate_cache_size()?;

        // Deleted files are NOT removed here. An index run removes a file's row
        // and tombstones it in the stores in one publish; removing only the row
        // left the stores returning the file while the freshness check (which
        // compares rows with the disk) could no longer see the deletion.
        let free_pages: i64 = {
            let conn = open_meta_db(self.cache_path.join(META_DB))?;
            conn.query_row("PRAGMA freelist_count", [], |r| r.get(0))
                .unwrap_or(0)
        };
        if free_pages > 0 {
            self.vacuum_database()?;
            log::info!("Completed VACUUM operation ({} free pages)", free_pages);
        }

        let size_after = self.calculate_cache_size()?;
        let space_saved = size_before.saturating_sub(size_after);
        self.update_compaction_timestamp()?;
        let duration_ms = start_time.elapsed().as_millis() as u64;
        log::info!(
            "Cache compaction completed: {} bytes saved, took {}ms",
            space_saved,
            duration_ms
        );

        Ok(crate::models::CompactionReport {
            files_removed: 0,
            space_saved_bytes: space_saved,
            duration_ms,
        })
    }

    /// Run VACUUM on SQLite database to reclaim disk space
    ///
    /// VACUUM rebuilds the database file, removing free pages and compacting the file.
    /// This can take several seconds on large databases but significantly reduces disk usage.
    fn vacuum_database(&self) -> Result<()> {
        let db_path = self.cache_path.join(META_DB);
        let conn = open_meta_db(&db_path).context("Failed to open meta.db for VACUUM")?;

        // VACUUM cannot run inside a transaction
        // It rebuilds the entire database file
        conn.execute("VACUUM", [])?;

        log::debug!("VACUUM completed successfully");
        Ok(())
    }

    /// Calculate total cache size in bytes
    ///
    /// Sums up the size of all cache files:
    /// - meta.db (SQLite database)
    /// - trigrams.bin (inverted index)
    /// - content.bin (file contents)
    /// - config.toml (configuration)
    fn calculate_cache_size(&self) -> Result<u64> {
        let mut total_size: u64 = 0;

        let summary = crate::snapshot::store_summary(&self.cache_path);
        for file_path in [
            self.cache_path.join(META_DB),
            self.cache_path.join(CONFIG_TOML),
        ]
        .iter()
        .chain(summary.files())
        {
            if let Ok(metadata) = std::fs::metadata(file_path) {
                total_size += metadata.len();
            }
        }

        Ok(total_size)
    }
}

/// Result of [`CacheManager::status_reads`].
#[derive(Debug, Clone)]
pub struct StatusReads {
    /// The stored schema hash matches this binary.
    pub schema_ok: bool,
    /// `(version, git_sha)` of the writer, read only when `schema_ok` is false.
    pub owner: Option<(String, Option<String>)>,
    /// The current branch has indexed files.
    pub branch_indexed: bool,
    /// Branch metadata, when the branch is indexed.
    pub branch_info: Option<BranchInfo>,
    /// Paths `git status` listed when the index was written. They must be
    /// re-checked by content even when git now reports them clean.
    pub dirty_at_index: Vec<String>,
    /// The rule-file record of the last index run (`indexer::RULE_FILES_KEY`),
    /// when the schema matches.
    pub rule_files: Option<String>,
}

/// One `files` row as the indexer writes it.
#[derive(Debug, Clone)]
pub struct FileRow {
    /// Workspace-relative path with forward slashes.
    pub path: String,
    /// blake3 of the bytes written to content.bin.
    pub hash: String,
    /// `format!("{:?}", Language)`.
    pub language: String,
    pub line_count: usize,
    pub size: u64,
    /// See [`mtime_ns`]; `0` when unknown, which forces a hash on the next check.
    pub mtime_ns: i64,
    /// `git status` listed this path when it was indexed.
    pub dirty: bool,
    /// Position in walk order (see [`WALK_SEQ_GAP`]). Every output that used to
    /// list files by `files.id` sorts by this instead: a full build numbers files
    /// in walk order, and ids stay stable across updates.
    pub walk_seq: i64,
}

/// Spacing of `files.walk_seq` in a full build (`position * WALK_SEQ_GAP`), so a
/// file added later can take a value between its neighbours without renumbering.
pub const WALK_SEQ_GAP: i64 = 1 << 20;

/// What freshness compares a file on disk against.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileFingerprint {
    pub size: u64,
    pub mtime_ns: i64,
    pub hash: String,
}

impl FileFingerprint {
    /// Whether `md` describes a file that has not been touched since indexing.
    ///
    /// A mismatch is not proof of change (a `touch`, an edit reverted byte for
    /// byte); the caller then hashes. `mtime_ns == 0` means "unknown", never equal.
    pub fn stat_matches(&self, md: &std::fs::Metadata) -> bool {
        self.mtime_ns != 0 && self.size == md.len() && self.mtime_ns == mtime_ns(md)
    }
}

/// Modification time as nanoseconds since the Unix epoch, `0` when unavailable.
/// The size and mtime a walk records for a file: all that change detection and a
/// stored fingerprint need (24 bytes, where a `Metadata` is ~150; a walk keeps one
/// per file).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FileStat {
    len: u64,
    modified: Option<std::time::SystemTime>,
}

impl FileStat {
    pub fn of(md: &std::fs::Metadata) -> Self {
        Self {
            len: md.len(),
            modified: md.modified().ok(),
        }
    }

    pub fn size(&self) -> u64 {
        self.len
    }

    /// See [`mtime_ns`].
    pub fn mtime_ns(&self) -> i64 {
        self.modified
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_nanos().min(i64::MAX as u128) as i64)
            .unwrap_or(0)
    }

    /// See [`recorded_mtime_ns`].
    pub fn recorded_mtime_ns(&self, run_start: std::time::SystemTime) -> i64 {
        match self.modified {
            Some(t) if t < run_start => self.mtime_ns(),
            _ => 0,
        }
    }
}

pub fn mtime_ns(md: &std::fs::Metadata) -> i64 {
    md.modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos().min(i64::MAX as u128) as i64)
        .unwrap_or(0)
}

/// The mtime to record for a file read during an index run that began at `run_start`.
///
/// A write landing in the same clock tick as the read could leave the index with the
/// old bytes and the new mtime (git's "racy" case). A file modified at or after the
/// run started records `0`, so the next status check hashes it instead of trusting
/// the stat.
pub fn recorded_mtime_ns(md: &std::fs::Metadata, run_start: std::time::SystemTime) -> i64 {
    match md.modified() {
        Ok(t) if t < run_start => mtime_ns(md),
        _ => 0,
    }
}

/// Branch metadata information
#[derive(Debug, Clone)]
pub struct BranchInfo {
    pub branch: String,
    pub commit_sha: String,
    pub last_indexed: i64,
    pub file_count: usize,
    pub is_dirty: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn test_cache_init() {
        let temp = TempDir::new().unwrap();
        let cache = CacheManager::new(temp.path());

        assert!(!cache.exists());
        cache.init().unwrap();
        assert!(cache.exists());
        assert!(cache.path().exists());

        // Verify all expected files were created
        assert!(cache.path().join(META_DB).exists());
        assert!(cache.path().join(CONFIG_TOML).exists());
        assert!(cache.path().join(GITIGNORE).exists());
    }

    #[test]
    fn gitignore_ignores_everything_and_is_never_overwritten() {
        let temp = TempDir::new().unwrap();
        let cache = CacheManager::new(temp.path());
        cache.init().unwrap();
        let path = cache.path().join(GITIGNORE);
        let body = std::fs::read_to_string(&path).unwrap();
        assert_eq!(body.lines().last(), Some("*"), "{body}");
        assert!(
            body.lines().all(|l| l == "*" || l.starts_with('#')),
            "{body}"
        );

        // A file the user changed stays as they left it.
        std::fs::write(&path, "meta.db\n").unwrap();
        cache.init().unwrap();
        cache.ensure_config().unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "meta.db\n");

        // A cache from before this file existed gets it on its next run.
        std::fs::remove_file(&path).unwrap();
        cache.ensure_config().unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), GITIGNORE_BODY);
    }

    #[test]
    fn test_cache_init_idempotent() {
        let temp = TempDir::new().unwrap();
        let cache = CacheManager::new(temp.path());

        // Initialize twice - should not error
        cache.init().unwrap();
        cache.init().unwrap();

        assert!(cache.exists());
    }

    #[test]
    fn test_cache_clear() {
        let temp = TempDir::new().unwrap();
        let cache = CacheManager::new(temp.path());

        cache.init().unwrap();
        assert!(cache.exists());

        cache.clear().unwrap();
        assert!(!cache.exists());
    }

    #[test]
    fn test_cache_clear_nonexistent() {
        let temp = TempDir::new().unwrap();
        let cache = CacheManager::new(temp.path());

        // Clearing non-existent cache should not error
        assert!(!cache.exists());
        cache.clear().unwrap();
        assert!(!cache.exists());
    }

    #[test]
    fn test_load_all_hashes_empty() {
        let temp = TempDir::new().unwrap();
        let cache = CacheManager::new(temp.path());

        cache.init().unwrap();
        let hashes = cache.load_all_hashes().unwrap();
        assert_eq!(hashes.len(), 0);
    }

    #[test]
    fn test_load_all_hashes_before_init() {
        let temp = TempDir::new().unwrap();
        let cache = CacheManager::new(temp.path());

        // Loading hashes before init should return empty map
        let hashes = cache.load_all_hashes().unwrap();
        assert_eq!(hashes.len(), 0);
    }

    #[test]
    fn test_load_hashes_for_branch_empty() {
        let temp = TempDir::new().unwrap();
        let cache = CacheManager::new(temp.path());

        cache.init().unwrap();
        let hashes = cache.load_hashes_for_branch("main").unwrap();
        assert_eq!(hashes.len(), 0);
    }

    #[test]
    fn test_update_file() {
        let temp = TempDir::new().unwrap();
        let cache = CacheManager::new(temp.path());

        cache.init().unwrap();
        cache.update_file("src/main.rs", "rust", 100).unwrap();

        // Verify file was stored (check via list_files)
        let files = cache.list_files().unwrap();
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].path, "src/main.rs");
        assert_eq!(files[0].language, "rust");
    }

    #[test]
    fn test_update_file_multiple() {
        let temp = TempDir::new().unwrap();
        let cache = CacheManager::new(temp.path());

        cache.init().unwrap();
        cache.update_file("src/main.rs", "rust", 100).unwrap();
        cache.update_file("src/lib.rs", "rust", 200).unwrap();
        cache.update_file("README.md", "markdown", 50).unwrap();

        // Verify files were stored
        let files = cache.list_files().unwrap();
        assert_eq!(files.len(), 3);
    }

    #[test]
    fn test_update_file_replace() {
        let temp = TempDir::new().unwrap();
        let cache = CacheManager::new(temp.path());

        cache.init().unwrap();
        cache.update_file("src/main.rs", "rust", 100).unwrap();
        cache.update_file("src/main.rs", "rust", 150).unwrap();

        // Second update should replace the first
        let files = cache.list_files().unwrap();
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].path, "src/main.rs");
    }

    #[test]
    fn test_batch_update_files() {
        let temp = TempDir::new().unwrap();
        let cache = CacheManager::new(temp.path());

        cache.init().unwrap();

        let files = vec![
            ("src/main.rs".to_string(), "rust".to_string(), 100),
            ("src/lib.rs".to_string(), "rust".to_string(), 200),
            ("test.py".to_string(), "python".to_string(), 50),
        ];

        cache.batch_update_files(&files).unwrap();

        // Verify files were stored
        let stored_files = cache.list_files().unwrap();
        assert_eq!(stored_files.len(), 3);
    }

    #[test]
    fn test_update_stats() {
        let temp = TempDir::new().unwrap();
        let cache = CacheManager::new(temp.path());

        cache.init().unwrap();
        cache.update_file("src/main.rs", "rust", 100).unwrap();
        cache.update_file("src/lib.rs", "rust", 200).unwrap();

        // Record files for a test branch
        cache
            .record_branch_file("src/main.rs", "_default", "hash1", None)
            .unwrap();
        cache
            .record_branch_file("src/lib.rs", "_default", "hash2", None)
            .unwrap();
        cache.update_stats("_default").unwrap();

        let stats = cache.stats().unwrap();
        assert_eq!(stats.total_files, 2);
    }

    #[test]
    fn test_stats_empty_cache() {
        let temp = TempDir::new().unwrap();
        let cache = CacheManager::new(temp.path());

        cache.init().unwrap();
        let stats = cache.stats().unwrap();

        assert_eq!(stats.total_files, 0);
        assert_eq!(stats.files_by_language.len(), 0);
    }

    #[test]
    fn test_stats_before_init() {
        let temp = TempDir::new().unwrap();
        let cache = CacheManager::new(temp.path());

        // Stats before init should return zeros
        let stats = cache.stats().unwrap();
        assert_eq!(stats.total_files, 0);
    }

    #[test]
    fn test_stats_by_language() {
        let temp = TempDir::new().unwrap();
        let cache = CacheManager::new(temp.path());

        cache.init().unwrap();
        cache.update_file("main.rs", "Rust", 100).unwrap();
        cache.update_file("lib.rs", "Rust", 200).unwrap();
        cache.update_file("script.py", "Python", 50).unwrap();
        cache.update_file("test.py", "Python", 80).unwrap();

        // Record files for a test branch
        cache
            .record_branch_file("main.rs", "_default", "hash1", None)
            .unwrap();
        cache
            .record_branch_file("lib.rs", "_default", "hash2", None)
            .unwrap();
        cache
            .record_branch_file("script.py", "_default", "hash3", None)
            .unwrap();
        cache
            .record_branch_file("test.py", "_default", "hash4", None)
            .unwrap();
        cache.update_stats("_default").unwrap();

        let stats = cache.stats().unwrap();
        assert_eq!(stats.files_by_language.get("Rust"), Some(&2));
        assert_eq!(stats.files_by_language.get("Python"), Some(&2));
        assert_eq!(stats.lines_by_language.get("Rust"), Some(&300)); // 100 + 200
        assert_eq!(stats.lines_by_language.get("Python"), Some(&130)); // 50 + 80
    }

    #[test]
    fn test_list_files_empty() {
        let temp = TempDir::new().unwrap();
        let cache = CacheManager::new(temp.path());

        cache.init().unwrap();
        let files = cache.list_files().unwrap();
        assert_eq!(files.len(), 0);
    }

    #[test]
    fn test_list_files() {
        let temp = TempDir::new().unwrap();
        let cache = CacheManager::new(temp.path());

        cache.init().unwrap();
        cache.update_file("src/main.rs", "rust", 100).unwrap();
        cache.update_file("src/lib.rs", "rust", 200).unwrap();

        let files = cache.list_files().unwrap();
        assert_eq!(files.len(), 2);

        // Files should be sorted by path
        assert_eq!(files[0].path, "src/lib.rs");
        assert_eq!(files[1].path, "src/main.rs");

        assert_eq!(files[0].language, "rust");
    }

    #[test]
    fn test_list_files_before_init() {
        let temp = TempDir::new().unwrap();
        let cache = CacheManager::new(temp.path());

        // Listing files before init should return empty vec
        let files = cache.list_files().unwrap();
        assert_eq!(files.len(), 0);
    }

    #[test]
    fn test_branch_exists() {
        let temp = TempDir::new().unwrap();
        let cache = CacheManager::new(temp.path());

        cache.init().unwrap();

        assert!(!cache.branch_exists("main").unwrap());

        // Add file to index first (required for record_branch_file)
        cache.update_file("src/main.rs", "rust", 100).unwrap();
        cache
            .record_branch_file("src/main.rs", "main", "hash1", Some("commit123"))
            .unwrap();

        assert!(cache.branch_exists("main").unwrap());
        assert!(!cache.branch_exists("feature-branch").unwrap());
    }

    #[test]
    fn test_record_branch_file() {
        let temp = TempDir::new().unwrap();
        let cache = CacheManager::new(temp.path());

        cache.init().unwrap();
        // Add file to index first (required for record_branch_file)
        cache.update_file("src/main.rs", "rust", 100).unwrap();
        cache
            .record_branch_file("src/main.rs", "main", "hash1", Some("commit123"))
            .unwrap();

        let files = cache.get_branch_files("main").unwrap();
        assert_eq!(files.len(), 1);
        assert_eq!(files.get("src/main.rs"), Some(&"hash1".to_string()));
    }

    #[test]
    fn test_get_branch_files_empty() {
        let temp = TempDir::new().unwrap();
        let cache = CacheManager::new(temp.path());

        cache.init().unwrap();
        let files = cache.get_branch_files("nonexistent").unwrap();
        assert_eq!(files.len(), 0);
    }

    #[test]
    fn test_batch_record_branch_files() {
        let temp = TempDir::new().unwrap();
        let cache = CacheManager::new(temp.path());

        cache.init().unwrap();

        // Add files to index first (required for batch_record_branch_files)
        let file_metadata = vec![
            ("src/main.rs".to_string(), "rust".to_string(), 100),
            ("src/lib.rs".to_string(), "rust".to_string(), 200),
            ("README.md".to_string(), "markdown".to_string(), 50),
        ];
        cache.batch_update_files(&file_metadata).unwrap();

        let files = vec![
            ("src/main.rs".to_string(), "hash1".to_string()),
            ("src/lib.rs".to_string(), "hash2".to_string()),
            ("README.md".to_string(), "hash3".to_string()),
        ];

        cache
            .batch_record_branch_files(&files, "main", Some("commit123"))
            .unwrap();

        let branch_files = cache.get_branch_files("main").unwrap();
        assert_eq!(branch_files.len(), 3);
        assert_eq!(branch_files.get("src/main.rs"), Some(&"hash1".to_string()));
        assert_eq!(branch_files.get("src/lib.rs"), Some(&"hash2".to_string()));
        assert_eq!(branch_files.get("README.md"), Some(&"hash3".to_string()));
    }

    #[test]
    fn test_update_branch_metadata() {
        let temp = TempDir::new().unwrap();
        let cache = CacheManager::new(temp.path());

        cache.init().unwrap();
        cache
            .update_branch_metadata("main", Some("commit123"), 10, false)
            .unwrap();

        let info = cache.get_branch_info("main").unwrap();
        assert_eq!(info.branch, "main");
        assert_eq!(info.commit_sha, "commit123");
        assert_eq!(info.file_count, 10);
        assert!(!info.is_dirty);
    }

    #[test]
    fn test_update_branch_metadata_dirty() {
        let temp = TempDir::new().unwrap();
        let cache = CacheManager::new(temp.path());

        cache.init().unwrap();
        cache
            .update_branch_metadata("feature", Some("commit456"), 5, true)
            .unwrap();

        let info = cache.get_branch_info("feature").unwrap();
        assert!(info.is_dirty);
    }

    #[test]
    fn test_find_file_with_hash() {
        let temp = TempDir::new().unwrap();
        let cache = CacheManager::new(temp.path());

        cache.init().unwrap();
        // Add file to index first (required for record_branch_file)
        cache.update_file("src/main.rs", "rust", 100).unwrap();
        cache
            .record_branch_file("src/main.rs", "main", "unique_hash", Some("commit123"))
            .unwrap();

        let result = cache.find_file_with_hash("unique_hash").unwrap();
        assert!(result.is_some());

        let (path, branch) = result.unwrap();
        assert_eq!(path, "src/main.rs");
        assert_eq!(branch, "main");
    }

    #[test]
    fn test_find_file_with_hash_not_found() {
        let temp = TempDir::new().unwrap();
        let cache = CacheManager::new(temp.path());

        cache.init().unwrap();

        let result = cache.find_file_with_hash("nonexistent_hash").unwrap();
        assert!(result.is_none());
    }

    #[test]
    fn test_config_toml_created() {
        let temp = TempDir::new().unwrap();
        let cache = CacheManager::new(temp.path());

        cache.init().unwrap();

        let config_path = cache.path().join(CONFIG_TOML);
        let config_content = std::fs::read_to_string(&config_path).unwrap();

        // Verify config contains expected sections
        assert!(config_content.contains("[index]"));
        assert!(config_content.contains("[performance]"));
        assert!(config_content.contains("max_file_size"));
        assert!(config_content.contains("symbol_threads"));
        // Keys nothing reads must not be advertised.
        for dead in [
            "[search]",
            "default_limit",
            "fuzzy_threshold",
            "compression_level",
            "[semantic]",
        ] {
            assert!(
                !config_content.contains(dead),
                "template advertises unused {dead}"
            );
        }
    }

    #[test]
    fn test_meta_db_schema() {
        let temp = TempDir::new().unwrap();
        let cache = CacheManager::new(temp.path());

        cache.init().unwrap();

        let db_path = cache.path().join(META_DB);
        let conn = open_meta_db(&db_path).unwrap();

        // Verify tables exist
        let tables: Vec<String> = conn
            .prepare("SELECT name FROM sqlite_master WHERE type='table'")
            .unwrap()
            .query_map([], |row| row.get(0))
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();

        assert!(tables.contains(&"files".to_string()));
        assert!(tables.contains(&"statistics".to_string()));
        assert!(tables.contains(&"config".to_string()));
        assert!(tables.contains(&"file_branches".to_string()));
        assert!(tables.contains(&"branches".to_string()));
        assert!(tables.contains(&"file_dependencies".to_string()));
        assert!(tables.contains(&"file_exports".to_string()));
    }

    #[test]
    fn test_concurrent_file_updates() {
        use std::thread;

        let temp = TempDir::new().unwrap();
        let cache_path = temp.path().to_path_buf();

        let cache = CacheManager::new(&cache_path);
        cache.init().unwrap();

        // Spawn multiple threads updating different files
        let handles: Vec<_> = (0..10)
            .map(|i| {
                let path = cache_path.clone();
                thread::spawn(move || {
                    let cache = CacheManager::new(&path);
                    cache
                        .update_file(&format!("file_{}.rs", i), "rust", i * 10)
                        .unwrap();
                })
            })
            .collect();

        for handle in handles {
            handle.join().unwrap();
        }

        let cache = CacheManager::new(&cache_path);
        let files = cache.list_files().unwrap();
        assert_eq!(files.len(), 10);
    }

    // ===== Corruption Detection Tests =====

    #[test]
    fn test_validate_corrupted_database() {
        use std::io::Write;

        let temp = TempDir::new().unwrap();
        let cache = CacheManager::new(temp.path());

        cache.init().unwrap();

        // Corrupt the database by overwriting it with invalid data
        let db_path = cache.path().join(META_DB);
        let mut file = File::create(&db_path).unwrap();
        file.write_all(b"CORRUPTED DATA").unwrap();

        // Validation should fail due to database corruption
        let result = cache.validate();
        assert!(result.is_err());
        let err_msg = result.unwrap_err().to_string();
        eprintln!("Error message: {}", err_msg);
        assert!(err_msg.contains("corrupted") || err_msg.contains("not a database"));
    }

    #[test]
    fn test_validate_corrupted_trigrams() {
        use std::io::Write;

        let temp = TempDir::new().unwrap();
        let cache = CacheManager::new(temp.path());

        cache.init().unwrap();

        // Create trigrams.bin with invalid magic bytes
        let trigrams_path = cache.path().join("trigrams.bin");
        let mut file = File::create(&trigrams_path).unwrap();
        file.write_all(b"BADM").unwrap(); // Wrong magic bytes (should be "RFTG")

        // Validation should fail due to invalid magic bytes
        let result = cache.validate();
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(err.contains("trigrams.bin") && err.contains("corrupted"));
    }

    #[test]
    fn test_validate_corrupted_content() {
        use std::io::Write;

        let temp = TempDir::new().unwrap();
        let cache = CacheManager::new(temp.path());

        cache.init().unwrap();

        // Create content.bin with invalid magic bytes
        let content_path = cache.path().join("content.bin");
        let mut file = File::create(&content_path).unwrap();
        file.write_all(b"BADM").unwrap(); // Wrong magic bytes (should be "RFCT")

        // Validation should fail due to invalid magic bytes
        let result = cache.validate();
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(err.contains("content.bin") && err.contains("corrupted"));
    }

    #[test]
    fn test_validate_missing_schema_table() {
        let temp = TempDir::new().unwrap();
        let cache = CacheManager::new(temp.path());

        cache.init().unwrap();

        // Drop a required table to simulate schema corruption
        let db_path = cache.path().join(META_DB);
        let conn = open_meta_db(&db_path).unwrap();
        conn.execute("DROP TABLE files", []).unwrap();

        // Validation should fail due to missing required table
        let result = cache.validate();
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(err.contains("files") && err.contains("missing"));
    }

    #[test]
    fn effective_config_uses_the_saved_languages_until_a_run_clears_them() {
        use crate::models::Language;
        let temp = TempDir::new().unwrap();
        let cache = CacheManager::new(temp.path());
        cache.init().unwrap();
        assert!(
            cache
                .effective_index_config(&[])
                .unwrap()
                .languages
                .is_empty()
        );

        cache.set_languages_override(&[Language::Rust]).unwrap();
        assert_eq!(
            cache.effective_index_config(&[]).unwrap().languages,
            vec![Language::Rust]
        );
        // An explicit list wins over the saved one.
        assert_eq!(
            cache
                .effective_index_config(&[Language::Go])
                .unwrap()
                .languages,
            vec![Language::Go]
        );

        cache.set_languages_override(&[]).unwrap();
        assert!(
            cache
                .effective_index_config(&[])
                .unwrap()
                .languages
                .is_empty()
        );
    }
}
