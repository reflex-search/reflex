//! TypeScript configuration file parser
//!
//! Parses tsconfig.json files to extract path alias mappings from compilerOptions.paths.
//! These mappings are used to resolve non-relative imports in TypeScript/JavaScript/Vue files.
//!
//! Example tsconfig.json:
//! ```json
//! {
//!   "compilerOptions": {
//!     "baseUrl": ".",
//!     "paths": {
//!       "~/*": ["./src/*"],
//!       "@packages/*": ["../../packages/*"]
//!     }
//!   }
//! }
//! ```

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// The names one `tsconfig.json` or `jsconfig.json` gives to project files: its own, those
/// of the configs it extends, and those of the configs it only refers to.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PathAliasMap {
    /// Alias pattern → target paths. They start as the config's own path does: at the
    /// index root, or absolute.
    /// Example: "@packages/*" => ["packages/*"]
    pub aliases: BTreeMap<String, Vec<String>>,
    /// The directory a bare import (`components/Button`) is looked for in
    pub base_url: Option<String>,
    /// Directory containing the tsconfig.json file
    pub config_dir: PathBuf,
}

/// TypeScript compiler options (subset)
#[derive(Debug, Default, Deserialize)]
struct CompilerOptions {
    #[serde(rename = "baseUrl")]
    base_url: Option<String>,
    paths: Option<BTreeMap<String, Vec<String>>>,
}

/// TypeScript configuration file structure (subset)
#[derive(Debug, Deserialize)]
struct TsConfig {
    #[serde(rename = "compilerOptions")]
    compiler_options: Option<CompilerOptions>,
    extends: Option<Extends>,
    #[serde(default)]
    references: Vec<Reference>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum Extends {
    One(String),
    Many(Vec<String>),
}

#[derive(Debug, Deserialize)]
struct Reference {
    path: String,
}

/// The options in force after `extends`, with each path read from its config's folder.
#[derive(Debug, Default)]
struct Options {
    base_url: Option<PathBuf>,
    /// `paths` and the directory of the config that sets them.
    paths: Option<(PathBuf, BTreeMap<String, Vec<String>>)>,
    references: Vec<PathBuf>,
}

/// Reads one config and those it extends.
struct Reader<'a> {
    /// Finds a config extended by package name (`@repo/tsconfig/base.json`).
    package_dir: &'a dyn Fn(&Path, &str) -> Option<PathBuf>,
    /// The directory `${configDir}` stands for: the config that is read, not extended.
    config_dir: PathBuf,
    /// The configs being read: one that extends itself is left.
    open: Vec<PathBuf>,
}

impl Reader<'_> {
    fn read(&mut self, path: &Path) -> Result<Options> {
        let content = std::fs::read_to_string(path)
            .with_context(|| format!("Failed to read {}", path.display()))?;
        // JSON5: comments and trailing commas are allowed
        let config: TsConfig = json5::from_str(&content)
            .with_context(|| format!("Failed to parse {}", path.display()))?;
        let dir = path
            .parent()
            .ok_or_else(|| anyhow::anyhow!("Invalid config path"))?;

        let mut options = Options::default();
        let extends = match config.extends {
            Some(Extends::One(one)) => vec![one],
            Some(Extends::Many(many)) => many,
            None => Vec::new(),
        };
        self.open.push(path.to_path_buf());
        for name in extends {
            let Some(base) = self.extended(dir, &name).filter(|p| !self.open.contains(p)) else {
                log::debug!("{}: \"extends\": \"{name}\" not found", path.display());
                continue;
            };
            match self.read(&base) {
                Ok(base) => {
                    options.base_url = base.base_url.or(options.base_url);
                    options.paths = base.paths.or(options.paths);
                }
                Err(e) => log::warn!("{}: {e:#}", path.display()),
            }
        }
        self.open.pop();

        let own = config.compiler_options.unwrap_or_default();
        if let Some(base_url) = own.base_url {
            options.base_url = Some(self.place(dir, &base_url));
        }
        if let Some(paths) = own.paths {
            options.paths = Some((dir.to_path_buf(), paths));
        }
        // `references` are not inherited
        options.references = config
            .references
            .iter()
            .map(|r| self.place(dir, &r.path))
            .collect();
        Ok(options)
    }

    fn place(&self, dir: &Path, path: &str) -> PathBuf {
        match path.strip_prefix("${configDir}") {
            Some(rest) => folded(&self.config_dir.join(rest.trim_start_matches('/'))),
            None => folded(&dir.join(path)),
        }
    }

    /// The file `"extends": name` names in a config of `dir`.
    fn extended(&self, dir: &Path, name: &str) -> Option<PathBuf> {
        let relative = name.starts_with("./") || name.starts_with("../");
        let path = if relative || Path::new(name).is_absolute() || matches!(name, "." | "..") {
            self.place(dir, name)
        } else {
            (self.package_dir)(dir, name)?
        };
        let with_json = PathBuf::from(format!("{}.json", crate::index_path::slash(&path)));
        [path.clone(), with_json, path.join("tsconfig.json")]
            .into_iter()
            .find(|p| p.is_file())
    }

    /// Add the names of `options` to `map`; a name it has stays.
    fn add(&self, map: &mut PathAliasMap, options: &Options) {
        if let Some((dir, paths)) = &options.paths {
            let base = options.base_url.as_ref().unwrap_or(dir);
            for (pattern, targets) in paths {
                let targets: Vec<String> = targets
                    .iter()
                    .map(|t| crate::index_path::slash(&self.place(base, t)))
                    // An installed package is not the project's
                    .filter(|t| !t.split('/').any(|part| part == "node_modules"))
                    .collect();
                if !targets.is_empty() {
                    map.aliases.entry(pattern.clone()).or_insert(targets);
                }
            }
        }
        if map.base_url.is_none() {
            map.base_url = options.base_url.as_deref().map(crate::index_path::slash);
        }
    }
}

/// `path` with `.` and `..` folded, without reading the disk. A relative one that climbs
/// above its start keeps those `..`: it is outside the index.
fn folded(path: &Path) -> PathBuf {
    use std::path::Component;
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir
                if matches!(out.components().next_back(), Some(Component::Normal(_))) =>
            {
                out.pop();
            }
            Component::ParentDir if out.has_root() => {}
            _ => out.push(component),
        }
    }
    out
}

impl PathAliasMap {
    /// Parse a tsconfig.json file and extract path aliases
    pub fn from_file(tsconfig_path: impl AsRef<Path>) -> Result<Self> {
        Self::read(tsconfig_path.as_ref(), &|_, _| None)
    }

    /// [`Self::from_file`]; `package_dir` finds the path of a config that is extended by
    /// package name, for a config in the given directory.
    pub fn read(path: &Path, package_dir: &dyn Fn(&Path, &str) -> Option<PathBuf>) -> Result<Self> {
        let config_dir = path
            .parent()
            .ok_or_else(|| anyhow::anyhow!("Invalid tsconfig.json path"))?
            .to_path_buf();
        let mut reader = Reader {
            package_dir,
            config_dir: config_dir.clone(),
            open: Vec::new(),
        };
        let mut map = Self {
            aliases: BTreeMap::new(),
            base_url: None,
            config_dir,
        };
        let options = reader.read(path)?;
        reader.add(&mut map, &options);
        if map.aliases.is_empty() && map.base_url.is_none() {
            // `{"files": [], "references": [{"path": "./tsconfig.app.json"}]}`: the options
            // are in the configs it names. One that names a directory's own config is
            // skipped: the files there find it themselves.
            // shortcut: every file gets the names of all of them; which config holds a
            // file (`include`) matters only when two give one name different targets.
            for reference in &options.references {
                if !reference.is_file() || reference.ends_with("tsconfig.json") {
                    continue;
                }
                match reader.read(reference) {
                    Ok(options) => reader.add(&mut map, &options),
                    Err(e) => log::warn!("{}: {e:#}", path.display()),
                }
            }
        }
        Ok(map)
    }

    /// Find the nearest tsconfig.json for a given source file
    ///
    /// Walks up the directory tree from the source file until it finds a tsconfig.json.
    /// Returns None if no tsconfig.json is found.
    pub fn find_nearest_tsconfig(source_file: &Path) -> Option<PathBuf> {
        let mut current_dir = source_file.parent()?;

        loop {
            let tsconfig_path = current_dir.join("tsconfig.json");
            if tsconfig_path.exists() {
                return Some(tsconfig_path);
            }

            // Also check for .nuxt/tsconfig.json (Nuxt-generated)
            let nuxt_tsconfig = current_dir.join(".nuxt/tsconfig.json");
            if nuxt_tsconfig.exists() {
                return Some(nuxt_tsconfig);
            }

            // Move up one directory
            current_dir = current_dir.parent()?;
        }
    }

    /// The alias that `import_path` uses, as TypeScript picks it: a pattern equal to
    /// the import first, else the `*` pattern with the longest prefix
    /// (`@/components/*` over `@/*`). The prefix keeps its `/`: `@/*` does not match
    /// `@tanstack/query`. Returns the text before the `*`, the pattern's targets and the
    /// text the `*` matched (`None` for an exact pattern).
    fn matching_alias<'a>(
        &'a self,
        import_path: &'a str,
    ) -> Option<(&'a str, &'a [String], Option<&'a str>)> {
        if let Some(targets) = self.aliases.get(import_path)
            && !import_path.contains('*')
        {
            return Some((import_path, targets, None));
        }
        self.aliases
            .iter()
            .filter_map(|(pattern, targets)| {
                let (prefix, suffix) = pattern.split_once('*')?;
                let star = import_path.strip_prefix(prefix)?.strip_suffix(suffix)?;
                Some((prefix, targets.as_slice(), Some(star)))
            })
            .max_by_key(|(prefix, _, _)| prefix.len())
    }

    /// Whether `import_path` is a project name by its text alone: an alias equal to it, or
    /// one that ends at a `/` (`@/*`). A wider one (`*`, `@app*`) and `baseUrl` also match
    /// the names of installed packages: there the file decides ([`Self::needs_the_file`]).
    pub fn names_project(&self, import_path: &str) -> bool {
        self.matching_alias(import_path)
            .is_some_and(|(prefix, _, star)| star.is_none() || prefix.ends_with('/'))
    }

    /// Whether some import is a project name only when it reaches an indexed file.
    pub fn needs_the_file(&self) -> bool {
        self.base_url.is_some()
            || self.aliases.keys().any(|pattern| {
                pattern
                    .split_once('*')
                    .is_some_and(|(prefix, _)| !prefix.ends_with('/'))
            })
    }

    /// The paths `import_path` stands for ([`Self::matching_alias`]), best first; empty
    /// when it matches no alias.
    ///
    /// Example:
    /// - Alias: `@packages/*` => `../../packages/*`
    /// - Import: `@packages/ui/stores/auth`
    /// - Resolves to: `../../packages/ui/stores/auth`
    pub fn resolve_alias(&self, import_path: &str) -> Vec<String> {
        let Some((_, targets, star)) = self.matching_alias(import_path) else {
            return Vec::new();
        };
        targets
            .iter()
            .map(|target| match star {
                None => target.clone(),
                Some(star) if target.contains('*') => target.replacen('*', star, 1),
                // No wildcard in the target: the matched text is joined to it
                // (`..` + `ui/stores/auth` => `../ui/stores/auth`).
                Some("") => target.clone(),
                Some(star) => format!("{}/{}", target.trim_end_matches('/'), star),
            })
            .collect()
    }
}

/// Find and parse all tsconfig.json files in a project directory
///
/// Walks the directory tree to discover all tsconfig.json files (including .nuxt/tsconfig.json)
/// and returns a HashMap mapping each tsconfig directory to its PathAliasMap.
///
/// This supports monorepos with multiple tsconfig.json files in different directories.
/// Respects .gitignore rules to skip node_modules and other ignored directories.
pub fn parse_all_tsconfigs(
    root: &Path,
) -> Result<std::collections::HashMap<PathBuf, PathAliasMap>> {
    log::debug!("Starting tsconfig discovery in {}", root.display());
    let mut paths = Vec::new();

    // Walk directory tree respecting .gitignore
    for entry in crate::walk_order::walk_builder(root)
        .follow_links(false)
        .build()
        .filter_map(|e| e.ok())
    {
        let path = entry.path();

        if matches!(
            path.file_name().and_then(|n| n.to_str()),
            Some("tsconfig.json" | "jsconfig.json")
        ) {
            paths.push(path.to_path_buf());
        }
    }
    parse_tsconfigs_from(&paths, &|_, _| None)
}

/// [`parse_all_tsconfigs`] for config paths already found (in walk order). Of two
/// in one directory the last counts.
pub fn parse_tsconfigs_from(
    paths: &[PathBuf],
    package_dir: &dyn Fn(&Path, &str) -> Option<PathBuf>,
) -> Result<std::collections::HashMap<PathBuf, PathAliasMap>> {
    use std::collections::HashMap;

    let mut tsconfigs = HashMap::new();
    let mut file_count = 0;
    for path in paths {
        file_count += 1;
        log::debug!(
            "Found tsconfig.json file #{}: {}",
            file_count,
            path.display()
        );

        // Parse the tsconfig file
        match PathAliasMap::read(path, package_dir) {
            Ok(alias_map) => {
                // Store using the directory containing the tsconfig as key
                let config_dir = alias_map.config_dir.clone();
                log::debug!(
                    "  Parsed successfully: base_url={:?}, {} aliases",
                    alias_map.base_url,
                    alias_map.aliases.len()
                );
                // The walk is by name: `tsconfig.json` comes after `jsconfig.json`
                tsconfigs.insert(config_dir, alias_map);
            }
            Err(e) => {
                log::warn!("{e:#}");
            }
        }
    }

    log::debug!(
        "Tsconfig discovery complete: found {} files, parsed {} successfully",
        file_count,
        tsconfigs.len()
    );
    Ok(tsconfigs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    #[test]
    fn test_parse_tsconfig_with_paths() {
        let temp = TempDir::new().unwrap();
        let tsconfig_path = temp.path().join("tsconfig.json");

        let tsconfig_content = r#"{
            "compilerOptions": {
                "baseUrl": ".",
                "paths": {
                    "~/*": ["./src/*"],
                    "@packages/*": ["../../packages/*"]
                }
            }
        }"#;

        fs::write(&tsconfig_path, tsconfig_content).unwrap();

        let alias_map = PathAliasMap::from_file(&tsconfig_path).unwrap();

        assert_eq!(
            alias_map.base_url,
            Some(crate::index_path::slash(temp.path()))
        );
        assert_eq!(alias_map.aliases.len(), 2);
        assert!(alias_map.aliases.contains_key("~/*"));
        assert!(alias_map.aliases.contains_key("@packages/*"));
    }

    #[test]
    fn test_resolve_wildcard_alias() {
        let temp = TempDir::new().unwrap();
        let alias_map = PathAliasMap {
            aliases: BTreeMap::from([(
                "@packages/*".to_string(),
                vec!["../../packages/*".to_string()],
            )]),
            base_url: Some(".".to_string()),
            config_dir: temp.path().to_path_buf(),
        };

        // Test wildcard alias resolution
        let resolved = alias_map.resolve_alias("@packages/ui/stores/auth");
        assert_eq!(resolved, ["../../packages/ui/stores/auth"]);
    }

    #[test]
    fn test_resolve_exact_alias() {
        let temp = TempDir::new().unwrap();
        let alias_map = PathAliasMap {
            aliases: BTreeMap::from([("~".to_string(), vec!["./src".to_string()])]),
            base_url: None,
            config_dir: temp.path().to_path_buf(),
        };

        // Test exact alias resolution
        let resolved = alias_map.resolve_alias("~");
        assert_eq!(resolved, ["./src"]);
    }

    /// TypeScript's rule: an exact pattern first, else the longest `…/*` prefix. The
    /// loop over a HashMap took the first match, so one project resolved
    /// `@/components/Button` to either file from one build to the next (2026-12-09:
    /// 5 graphs in 12 builds), and `@/*` claimed `@tanstack/query`.
    #[test]
    fn the_longest_alias_prefix_wins() {
        let map = PathAliasMap {
            aliases: BTreeMap::from([
                ("@/*".to_string(), vec!["src/*".to_string()]),
                (
                    "@/components/*".to_string(),
                    vec!["src/ui/components/*".to_string()],
                ),
                ("@/config".to_string(), vec!["src/config/index".to_string()]),
                ("@lib/*".to_string(), vec!["src/lib/*".to_string()]),
                ("@lib/core/*".to_string(), vec!["src/core/*".to_string()]),
            ]),
            base_url: None,
            config_dir: PathBuf::new(),
        };
        let resolve = |s: &str| map.resolve_alias(s).into_iter().next();
        assert_eq!(
            resolve("@/components/Button").as_deref(),
            Some("src/ui/components/Button")
        );
        assert_eq!(resolve("@/hooks/use").as_deref(), Some("src/hooks/use"));
        assert_eq!(
            resolve("@lib/core/index").as_deref(),
            Some("src/core/index")
        );
        assert_eq!(resolve("@lib/x").as_deref(), Some("src/lib/x"));
        assert_eq!(resolve("@/config").as_deref(), Some("src/config/index"));
        // The prefix keeps its `/`: a scoped package is no alias.
        assert_eq!(resolve("@tanstack/query"), None);
        assert_eq!(resolve("@library/x"), None);
        assert_eq!(resolve("@"), None);
    }

    #[test]
    fn test_no_match() {
        let temp = TempDir::new().unwrap();
        let alias_map = PathAliasMap {
            aliases: BTreeMap::from([(
                "@packages/*".to_string(),
                vec!["../../packages/*".to_string()],
            )]),
            base_url: None,
            config_dir: temp.path().to_path_buf(),
        };

        // Import doesn't match any alias
        let resolved = alias_map.resolve_alias("./relative/path");
        assert!(resolved.is_empty());
    }

    #[test]
    fn test_find_nearest_tsconfig() {
        let temp = TempDir::new().unwrap();

        // Create directory structure: temp/src/components/
        let src_dir = temp.path().join("src");
        let components_dir = src_dir.join("components");
        fs::create_dir_all(&components_dir).unwrap();

        // Create tsconfig.json in temp/
        let tsconfig_path = temp.path().join("tsconfig.json");
        fs::write(&tsconfig_path, "{}").unwrap();

        // Create a source file in components/
        let source_file = components_dir.join("Button.tsx");
        fs::write(&source_file, "export const Button = () => {}").unwrap();

        // Should find the tsconfig.json in temp/
        let found = PathAliasMap::find_nearest_tsconfig(&source_file);
        assert_eq!(found, Some(tsconfig_path));
    }

    #[test]
    fn a_path_above_the_start_stays_outside() {
        let fold = |p: &str| crate::index_path::slash(&folded(Path::new(p)));
        assert_eq!(fold("./app/../lib/./*"), "lib/*");
        assert_eq!(fold("./../shared/*"), "../shared/*");
        assert_eq!(fold("a/../../../b"), "../../b");
    }
}
