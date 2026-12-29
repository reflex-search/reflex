//! The import forms of the parity table (`src/parity.rs`, `ImportForms`), held to answers.
//!
//! Each column has one probe per language, the same case in every language that has the
//! form (`import_probes/<column>.rs`): a small project, the importing file, and every row
//! `get_dependencies` must give for it, as (the import as written, `import_type`, the
//! files it reaches). No other row: a form read twice is as wrong as one not read. A
//! `Yes` cell can list other spellings of its form (`spellings`), each held the same way.
//!
//! The single `imports` cell said yes in every language while 4 fixes found forms it did
//! not see (#123, #126: `import a as b`, `use crate::{a::b}`, a split `@import(`, the
//! Python stdlib list). The cell decides what the probe must do:
//! - `Yes`: the probe exists and passes.
//! - `Gap`: a probe is optional; when there is one, it fails. A gap probe that passes
//!   means the gap is closed: set the cell to `Yes` and lower `GAPS`.
//! - `NotApplicable`: no probe (the language has no such form).

use reflex::models::Language;
use reflex::parity::{self, Cell, ImportForms};
use reflex::{CacheManager, IndexConfig, Indexer};
use serde_json::{Value, json};

#[path = "import_probes/aliases.rs"]
mod aliases;
#[path = "import_probes/groups.rs"]
mod groups;
#[path = "import_probes/internal.rs"]
mod internal;
#[path = "import_probes/package_roots.rs"]
mod package_roots;
#[path = "import_probes/split_lines.rs"]
mod split_lines;
#[path = "import_probes/stdlib.rs"]
mod stdlib;

/// The build file each language's projects have: the resolver reads them.
pub const CARGO: (&str, &str) = ("Cargo.toml", "[package]\nname = \"p\"\n");
pub const GO_MOD: (&str, &str) = ("go.mod", "module example.com/m\n\ngo 1.22\n");
pub const PYPROJECT: (&str, &str) = ("pyproject.toml", "[project]\nname = \"pkg\"\n");
pub const POM: (&str, &str) = (
    "pom.xml",
    "<project>\n  <groupId>org.acme</groupId>\n  <artifactId>x</artifactId>\n</project>\n",
);
pub const GRADLE: (&str, &str) = ("build.gradle.kts", "group = \"org.acme\"\n");
pub const COMPOSER: (&str, &str) = (
    "composer.json",
    "{\"autoload\": {\"psr-4\": {\"App\\\\\": \"src/\"}}}\n",
);
pub const GEMSPEC: (&str, &str) = (
    "x.gemspec",
    "Gem::Specification.new do |s|\n  s.name = 'x'\nend\n",
);
pub const GEMFILE: (&str, &str) = ("Gemfile", "source 'https://rubygems.org'\n");
pub const PACKAGE_SWIFT: (&str, &str) = (
    "Package.swift",
    "// swift-tools-version:5.9\nimport PackageDescription\nlet package = Package(name: \"P\", \
     targets: [.target(name: \"Core\"), .target(name: \"App\", dependencies: [\"Core\"])])\n",
);

/// One row of `get_dependencies`: the import as written, its `import_type`, the files it
/// reaches.
pub type Row = (&'static str, &'static str, Vec<&'static str>);

/// One probe: a project, the importing file, and its rows.
pub struct Probe {
    pub files: Vec<(&'static str, &'static str)>,
    pub importer: &'static str,
    pub rows: Vec<Row>,
}

impl Probe {
    /// Ok when `get_dependencies` gives exactly the probe's rows; otherwise what it gives.
    /// Over an index of the library, whose root is absolute here, and one of `rfx index`,
    /// whose root is `.`: a config path joined to the root twice was right in the first.
    fn holds(&self) -> Result<(), String> {
        self.holds_over("the library", |root| {
            Indexer::new(CacheManager::new(root), IndexConfig::default())
                .index(root, false)
                .expect("index");
        })?;
        self.holds_over("`rfx index`", |root| {
            let status = std::process::Command::new(env!("CARGO_BIN_EXE_rfx"))
                .args(["index", "--quiet"])
                .current_dir(root)
                .status()
                .expect("rfx index");
            assert!(status.success());
        })
    }

    fn holds_over(&self, by: &str, index: impl Fn(&std::path::Path)) -> Result<(), String> {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        for (path, text) in &self.files {
            let p = root.join(path);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, text).unwrap();
        }
        index(root);
        let answer = reflex::mcp::call_tool_data(
            "get_dependencies",
            json!({"path": self.importer}),
            root,
            None,
        )
        .unwrap_or_else(|e| panic!("{}: get_dependencies failed: {e}", self.importer));
        let mut got: Vec<(String, String, Vec<String>)> = answer["dependencies"]
            .as_array()
            .unwrap_or_else(|| panic!("{}: no dependencies: {answer}", self.importer))
            .iter()
            .map(|d| {
                let text = |v: &Value| v.as_str().unwrap_or_default().to_string();
                let mut reached: Vec<String> = d["resolved_paths"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .map(text)
                    .collect();
                reached.sort();
                (text(&d["path"]), text(&d["import_type"]), reached)
            })
            .collect();
        got.sort();
        let mut want: Vec<(String, String, Vec<String>)> = self
            .rows
            .iter()
            .map(|(path, kind, reached)| {
                let mut reached: Vec<String> = reached.iter().map(|s| s.to_string()).collect();
                reached.sort();
                (path.to_string(), kind.to_string(), reached)
            })
            .collect();
        want.sort();
        if got == want {
            Ok(())
        } else {
            Err(format!(
                "{}: rows {got:?} over an index by {by}, want {want:?}",
                self.importer
            ))
        }
    }
}

/// Other spellings of a column's form in one language, beside its probe (a Go import in a
/// raw string): a label and a probe each. Only a `Yes` cell has them, and each must pass.
type Spellings = fn(Language) -> Vec<(&'static str, Probe)>;

fn no_spellings(_: Language) -> Vec<(&'static str, Probe)> {
    Vec::new()
}

/// Hold one column to its probes in every language.
fn check(
    column: &str,
    file: &str,
    cell_of: fn(&ImportForms) -> Cell,
    probe_of: fn(Language) -> Option<Probe>,
    spellings_of: Spellings,
) {
    let mut failures = Vec::new();
    for lang in parity::LANGUAGES {
        let cell = cell_of(&parity::row(lang).unwrap().import_forms);
        let spellings = spellings_of(lang);
        if !spellings.is_empty() && cell != Cell::Yes {
            failures.push(format!(
                "{lang:?}: {column} is {cell:?} and has other spellings. Only a Yes cell has \
                 them: move the case to the probe, or remove it"
            ));
            continue;
        }
        for (spelling, probe) in spellings {
            if let Err(e) = probe.holds() {
                failures.push(format!("{lang:?} ({spelling}): {column} is Yes, and {e}"));
            }
        }
        let probe = match (cell, probe_of(lang)) {
            (Cell::Yes, None) => {
                failures.push(format!(
                    "{lang:?}: {column} is Yes and has no probe. Write one in \
                     tests/import_probes/{file}.rs"
                ));
                continue;
            }
            (Cell::NotApplicable(why), Some(_)) => {
                failures.push(format!(
                    "{lang:?}: {column} is NotApplicable ({why}) and has a probe. Remove the \
                     probe, or decide the cell again in src/parity.rs"
                ));
                continue;
            }
            (_, None) => continue,
            (_, Some(p)) => p,
        };
        match (cell, probe.holds()) {
            (Cell::Yes, Err(e)) => failures.push(format!("{lang:?}: {column} is Yes, and {e}")),
            (Cell::Gap(why), Ok(())) => failures.push(format!(
                "{lang:?}: {column} is Gap ({why}), and its probe passes: the gap is closed. \
                 Set the cell to Yes and lower GAPS in src/parity.rs"
            )),
            (Cell::Gap(_), Err(e)) => eprintln!("{lang:?}: {column} is a gap, as expected: {e}"),
            _ => {}
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}

/// Every column of `parity::ImportForms` has a test below: a new column does not compile
/// here until it is listed.
#[allow(dead_code)]
fn every_column_has_a_test(f: &ImportForms) {
    let ImportForms {
        internal: _,
        aliases: _,
        groups: _,
        split_lines: _,
        stdlib: _,
        package_roots: _,
    } = *f;
}

#[test]
fn internal() {
    check(
        "internal imports",
        "internal",
        |f| f.internal,
        internal::probe,
        internal::spellings,
    );
}

#[test]
fn aliases() {
    check(
        "aliases",
        "aliases",
        |f| f.aliases,
        aliases::probe,
        aliases::spellings,
    );
}

#[test]
fn groups() {
    check(
        "groups",
        "groups",
        |f| f.groups,
        groups::probe,
        no_spellings,
    );
}

#[test]
fn split_lines() {
    check(
        "split lines",
        "split_lines",
        |f| f.split_lines,
        split_lines::probe,
        no_spellings,
    );
}

#[test]
fn stdlib() {
    check(
        "stdlib",
        "stdlib",
        |f| f.stdlib,
        stdlib::probe,
        no_spellings,
    );
}

#[test]
fn package_roots() {
    check(
        "package roots",
        "package_roots",
        |f| f.package_roots,
        package_roots::probe,
        no_spellings,
    );
}
