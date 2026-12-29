//! `package.json` files: the packages of a workspace that import each other by name
//! (npm, yarn, bun and pnpm workspaces), a package that imports itself by name, and the
//! `#` names of `"imports"`.
//!
//! Paths are relative to the index root, `/`-separated.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::index_path::{fold_path, parent_dir, rel_slash};

/// Order of the conditions of `"exports"` and `"imports"`: a source first, then the
/// entry most importers get. The others follow by name.
const CONDITIONS: &[&str] = &["source", "types", "import", "module", "default"];

/// Directories a build writes. Their files are seldom indexed: the source is looked for.
const OUTPUT_DIRS: &[&str] = &[
    "build", "cjs", "dist", "dts", "es", "esm", "lib", "mjs", "out", "types", "typings",
];

#[derive(Debug, Default)]
struct JsPackage {
    name: String,
    /// `source`, `types`, `typings`, `module`, `main`: the entry without `"exports"`.
    entries: Vec<String>,
    exports: Value,
    imports: Value,
}

/// The project's own packages. Its `Debug` text is part of the config digest.
#[derive(Debug, Default)]
pub struct JsPackages {
    /// By directory.
    packages: BTreeMap<String, JsPackage>,
    /// Workspace directory → its members, name → directory.
    workspaces: BTreeMap<String, BTreeMap<String, String>>,
}

impl JsPackages {
    /// Read the `package.json` and `pnpm-workspace.yaml` files a walk found.
    pub fn parse(root: &Path, files: &[PathBuf]) -> Self {
        let mut packages = BTreeMap::new();
        let mut globs: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for path in files {
            let rel = rel_slash(root, path);
            let dir = parent_dir(&rel).to_string();
            let Ok(text) = std::fs::read_to_string(path) else {
                continue;
            };
            let text = text.trim_start_matches('\u{feff}');
            if rel.ends_with(".yaml") {
                globs.entry(dir).or_default().extend(pnpm_globs(text));
                continue;
            }
            let json: Value = match serde_json::from_str(text) {
                Ok(json) => json,
                Err(e) => {
                    log::warn!("Failed to parse {rel}: {e}");
                    continue;
                }
            };
            // `["packages/*"]`, or `{"packages": ["packages/*"]}`
            let workspaces = &json["workspaces"];
            let list = workspaces.as_array().or(workspaces["packages"].as_array());
            globs
                .entry(dir.clone())
                .or_default()
                .extend(list.into_iter().flatten().filter_map(text_of));
            let entries = ["source", "types", "typings", "module", "main"];
            packages.insert(
                dir,
                JsPackage {
                    name: text_of(&json["name"]).unwrap_or_default(),
                    entries: entries.iter().filter_map(|k| text_of(&json[*k])).collect(),
                    exports: json["exports"].clone(),
                    imports: json["imports"].clone(),
                },
            );
        }
        let workspaces = globs
            .into_iter()
            .filter(|(_, globs)| !globs.is_empty())
            .map(|(dir, globs)| {
                let members = members(&dir, &globs, &packages);
                (dir, members)
            })
            .collect();
        Self {
            packages,
            workspaces,
        }
    }

    /// Whether `import`, written in the file `importer`, names a part of the project.
    pub fn names_project(&self, importer: &str, import: &str) -> bool {
        if import.starts_with('#') {
            return !self.hash_targets(importer, import).is_empty();
        }
        self.package_of(importer, import).is_some()
    }

    /// The paths `import` can name, best first, with or without an extension.
    pub fn candidates(&self, importer: &str, import: &str) -> Vec<String> {
        if import.starts_with('#') {
            return self.hash_targets(importer, import);
        }
        let Some((dir, package, subpath)) = self.package_of(importer, import) else {
            return Vec::new();
        };
        let key = if subpath.is_empty() {
            ".".to_string()
        } else {
            format!("./{subpath}")
        };
        let mut targets = map_targets(&package.exports, &key);
        if subpath.is_empty() {
            targets.extend(package.entries.iter().cloned());
            targets.push("index".into());
        } else {
            targets.push(subpath.into());
        }
        let sources: Vec<String> = targets.iter().flat_map(|t| source_guesses(t)).collect();
        targets.extend(sources);
        targets.iter().filter_map(|t| fold_path(dir, t)).collect()
    }

    /// The directory of the project package `import` starts with, for a config that is
    /// `extend`ed by package name, and the rest of the path.
    pub fn directory_of<'a>(&self, importer: &str, import: &'a str) -> Option<(&str, &'a str)> {
        self.package_of(importer, import)
            .map(|(dir, _, subpath)| (dir, subpath))
    }

    /// The files `"imports"` of the nearest `package.json` gives a `#` name.
    fn hash_targets(&self, importer: &str, import: &str) -> Vec<String> {
        let Some((dir, package)) = self.nearest(importer) else {
            return Vec::new();
        };
        let mut targets = map_targets(&package.imports, import);
        // Another target is the name of a package (`"#dep": "lodash"`)
        targets.retain(|t| t.starts_with("./"));
        let sources: Vec<String> = targets.iter().flat_map(|t| source_guesses(t)).collect();
        targets.extend(sources);
        targets.iter().filter_map(|t| fold_path(dir, t)).collect()
    }

    fn nearest(&self, importer: &str) -> Option<(&str, &JsPackage)> {
        let mut dir = parent_dir(importer);
        loop {
            if let Some((dir, package)) = self.packages.get_key_value(dir) {
                return Some((dir, package));
            }
            if dir.is_empty() {
                return None;
            }
            dir = parent_dir(dir);
        }
    }

    /// The project package `import` names and the rest of the import: the importer's own
    /// (Node allows that with `"exports"`), else a member of the nearest workspace.
    fn package_of<'a>(
        &self,
        importer: &str,
        import: &'a str,
    ) -> Option<(&str, &JsPackage, &'a str)> {
        let (name, subpath) = split_name(import)?;
        if let Some((dir, own)) = self.nearest(importer)
            && own.name == name
            && !own.exports.is_null()
        {
            return Some((dir, own, subpath));
        }
        let mut at = parent_dir(importer);
        loop {
            if let Some(dir) = self.workspaces.get(at).and_then(|m| m.get(name)) {
                return Some((dir, self.packages.get(dir)?, subpath));
            }
            if at.is_empty() {
                return None;
            }
            at = parent_dir(at);
        }
    }
}

fn text_of(value: &Value) -> Option<String> {
    value.as_str().map(str::to_string)
}

/// `@scope/name/sub/path` → (`@scope/name`, `sub/path`).
fn split_name(import: &str) -> Option<(&str, &str)> {
    let from = if import.starts_with('@') {
        import.find('/')? + 1
    } else {
        0
    };
    let end = import
        .get(from..)?
        .find('/')
        .map_or(import.len(), |i| from + i);
    let (name, rest) = import.split_at(end);
    Some((name, rest.trim_start_matches('/')))
}

/// `packages:` of a `pnpm-workspace.yaml`: `- "apps/*"` lines, or `["apps/*", "web"]`.
fn pnpm_globs(text: &str) -> Vec<String> {
    let mut globs = Vec::new();
    let mut inside = false;
    for line in text.lines() {
        // A key at the left edge starts or ends the list
        let mut items = line;
        if !line.starts_with([' ', '\t', '-', '#', ']']) && !line.trim().is_empty() {
            let Some(rest) = line.strip_prefix("packages:") else {
                inside = false;
                continue;
            };
            inside = true;
            items = rest;
        }
        if !inside || items.trim_start().starts_with('#') {
            continue;
        }
        let items = items.split_once(" #").map_or(items, |(before, _)| before);
        globs.extend(
            items
                .split(',')
                .map(|item| {
                    item.trim()
                        .trim_start_matches(['[', '-'])
                        .trim_end_matches(']')
                        .trim()
                        .trim_matches(['"', '\''])
                })
                .filter(|item| !item.is_empty())
                .map(str::to_string),
        );
    }
    globs
}

/// The packages under `root` that `globs` select (`!glob` leaves out), by name. Of two
/// with one name the first directory counts.
fn members(
    root: &str,
    globs: &[String],
    packages: &BTreeMap<String, JsPackage>,
) -> BTreeMap<String, String> {
    let matcher = |glob: &str| {
        let glob = glob.trim_start_matches("./").trim_end_matches('/');
        globset::GlobBuilder::new(glob)
            .literal_separator(true)
            .build()
            .map(|g| g.compile_matcher())
            .map_err(|e| log::warn!("Workspace pattern {glob}: {e}"))
            .ok()
    };
    let (out, of): (Vec<&String>, Vec<&String>) = globs.iter().partition(|g| g.starts_with('!'));
    let of: Vec<_> = of.iter().filter_map(|g| matcher(g)).collect();
    let out: Vec<_> = out.iter().filter_map(|g| matcher(&g[1..])).collect();
    let mut members = BTreeMap::new();
    for (dir, package) in packages {
        let below = if root.is_empty() {
            Some(dir.as_str())
        } else {
            dir.strip_prefix(root).and_then(|d| d.strip_prefix('/'))
        };
        let Some(below) = below.filter(|d| !d.is_empty()) else {
            continue;
        };
        if !package.name.is_empty()
            && of.iter().any(|g| g.is_match(below))
            && !out.iter().any(|g| g.is_match(below))
        {
            members
                .entry(package.name.clone())
                .or_insert_with(|| dir.clone());
        }
    }
    members
}

/// The targets an `"exports"` or `"imports"` value gives `key` (`.`, `./button`,
/// `#util`): the key itself, else the `*` key with the longest prefix.
fn map_targets(map: &Value, key: &str) -> Vec<String> {
    let by_key = map
        .as_object()
        .filter(|m| m.keys().any(|k| k.starts_with(['.', '#'])));
    let mut found = Vec::new();
    let Some(by_key) = by_key else {
        // `"exports": "./index.js"`, or conditions alone: the package itself
        if key == "." {
            flatten(map, &mut found);
        }
        return found;
    };
    if let Some(value) = by_key.get(key) {
        flatten(value, &mut found);
        return found;
    }
    let best = by_key
        .iter()
        .filter_map(|(pattern, value)| {
            let (prefix, suffix) = pattern.split_once('*')?;
            let star = key.strip_prefix(prefix)?.strip_suffix(suffix)?;
            Some((prefix.len(), star, value))
        })
        .max_by_key(|(len, _, _)| *len);
    if let Some((_, star, value)) = best {
        flatten(value, &mut found);
        for target in &mut found {
            *target = target.replace('*', star);
        }
    }
    found
}

/// Every path in a target: one path, a list, or conditions.
fn flatten(value: &Value, into: &mut Vec<String>) {
    match value {
        Value::String(path) => into.push(path.clone()),
        Value::Array(items) => items.iter().for_each(|v| flatten(v, into)),
        Value::Object(conditions) => {
            let first = CONDITIONS.iter().filter_map(|c| conditions.get(*c));
            let rest = conditions
                .iter()
                .filter(|(c, _)| !CONDITIONS.contains(&c.as_str()));
            first
                .chain(rest.map(|(_, v)| v))
                .for_each(|v| flatten(v, into));
        }
        _ => {}
    }
}

/// Where the source of a built file usually is: `./dist/esm/button.d.ts` →
/// `src/esm/button`, `esm/button`, `src/button`, `button`.
fn source_guesses(target: &str) -> Vec<String> {
    let target = target.trim_start_matches("./");
    let mut rest = [
        ".d.ts", ".d.mts", ".d.cts", ".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx", ".mts", ".cts",
    ]
    .iter()
    .find_map(|ext| target.strip_suffix(ext))
    .unwrap_or(target);
    let mut guesses = Vec::new();
    while let Some((dir, below)) = rest.split_once('/')
        && OUTPUT_DIRS.contains(&dir)
    {
        rest = below;
        guesses.extend([format!("src/{rest}"), rest.to_string()]);
    }
    if guesses.is_empty() {
        guesses.extend([format!("src/{rest}"), rest.to_string()]);
    }
    guesses
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_package_name_is_split_from_its_subpath() {
        assert_eq!(split_name("@a/b/c/d"), Some(("@a/b", "c/d")));
        assert_eq!(split_name("lodash/fp"), Some(("lodash", "fp")));
        assert_eq!(split_name("@a/b"), Some(("@a/b", "")));
        assert_eq!(split_name("@a"), None);
        assert_eq!(split_name("@é/x"), Some(("@é/x", "")));
    }

    #[test]
    fn exports_give_targets_by_key_then_by_the_longest_pattern() {
        let map = json!({
            ".": {"require": "./r.cjs", "import": {"types": "./i.d.ts", "default": "./i.js"}},
            "./*": "./dist/*.js",
            "./icons/*": ["./icons/*.js", null],
            "./internal/x": null
        });
        assert_eq!(map_targets(&map, "."), ["./i.d.ts", "./i.js", "./r.cjs"]);
        assert_eq!(map_targets(&map, "./a/b"), ["./dist/a/b.js"]);
        assert_eq!(map_targets(&map, "./icons/x"), ["./icons/x.js"]);
        assert!(map_targets(&map, "./internal/x").is_empty());
        assert_eq!(map_targets(&json!("./m.js"), "."), ["./m.js"]);
        assert!(map_targets(&json!({"default": "./m.js"}), "./sub").is_empty());
        assert!(map_targets(&Value::Null, ".").is_empty());
    }

    #[test]
    fn a_pnpm_list_is_read_in_both_forms() {
        let block = "catalog:\n  - no\npackages:\n  # all\n  - 'apps/*' # sites\n\n- \"!x/y\"\n  - web\nonly:\n  - no\n";
        assert_eq!(pnpm_globs(block), ["apps/*", "!x/y", "web"]);
        assert_eq!(pnpm_globs("packages: [\"a/*\", b]\n"), ["a/*", "b"]);
    }

    #[test]
    fn a_built_file_leads_to_its_source() {
        assert_eq!(
            source_guesses("./dist/lib/a/b.d.ts"),
            ["src/lib/a/b", "lib/a/b", "src/a/b", "a/b"]
        );
        assert_eq!(source_guesses("dist/src/index.js")[1], "src/index");
        assert_eq!(source_guesses("lib"), ["src/lib", "lib"]);
    }
}
