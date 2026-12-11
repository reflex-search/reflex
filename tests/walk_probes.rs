//! The walk's columns of the parity table (`src/parity.rs`), held to answers.
//!
//! The parity table's own test checks which `bind::Spec` methods a binder overrides. This
//! file checks that the construct changes what `find_references` with `at` and `tests`
//! answers. Each column has one probe per language, the same case in every language that
//! has the construct (`walk_probes/<column>.rs`). A probe is a small project, the target
//! the walk starts from, and what the walk must show when it reads the construct. A
//! `Yes` cell can also list other spellings of the construct (`spellings`: NUnit's
//! `[SetUp]` beside xUnit's constructor), each held to the same answer.
//!
//! The cell decides what the probe must do:
//! - `Yes`: the probe exists and passes.
//! - `Gap`: a probe is optional; when there is one, it fails (the walk does not read the
//!   construct yet). A gap probe that passes means the gap is closed: set the cell to `Yes`.
//! - `NotApplicable`: no probe (the language has no such construct).

use std::path::Path;

use reflex::models::Language;
use reflex::parity::{self, Cell, Walk};
use reflex::{CacheManager, IndexConfig, Indexer};
use serde_json::{Value, json};

#[path = "walk_probes/bound_names.rs"]
mod bound_names;
#[path = "walk_probes/class_hops.rs"]
mod class_hops;
#[path = "walk_probes/dispatch.rs"]
mod dispatch;
#[path = "walk_probes/guards.rs"]
mod guards;
#[path = "walk_probes/hooks.rs"]
mod hooks;
#[path = "walk_probes/implicit_calls.rs"]
mod implicit_calls;
#[path = "walk_probes/settings.rs"]
mod settings;
#[path = "walk_probes/setup_blocks.rs"]
mod setup_blocks;
#[path = "walk_probes/setup_code.rs"]
mod setup_code;
#[path = "walk_probes/string_uses.rs"]
mod string_uses;

/// One probe: a project, the walk's start, and what the walk must show.
pub struct Probe {
    /// Path (relative to the root) and text of each file.
    pub files: Vec<(&'static str, String)>,
    /// The name the walk starts from (`find_references`' `pattern`).
    pub target: &'static str,
    /// The file that defines the target, and a text on the definition's line: the first
    /// line that contains it is `at`.
    pub at: (&'static str, &'static str),
    /// Ok when the walk's JSON (`rfx refs --json` with `--at` and `--tests`) shows the
    /// construct; otherwise what it shows instead.
    pub shows: fn(&Value) -> Result<(), String>,
}

impl Probe {
    /// Write the project in a temp dir, index it, and run the walk.
    pub fn walk(&self) -> Value {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        for (path, text) in &self.files {
            let p = root.join(path);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, text).unwrap();
        }
        let (path, needle) = self.at;
        let line = line_of(&self.files, path, needle);
        Indexer::new(CacheManager::new(root), IndexConfig::default())
            .index(root, false)
            .expect("index");
        call(root, self.target, &format!("{path}:{line}"))
    }
}

fn call(root: &Path, target: &str, at: &str) -> Value {
    reflex::mcp::call_tool_data(
        "find_references",
        json!({"pattern": target, "at": at, "tests": true}),
        root,
        None,
    )
    .unwrap_or_else(|e| json!({"error": e.to_string()}))
}

/// The 1-based line of `path` that first contains `needle`.
pub fn line_of(files: &[(&'static str, String)], path: &str, needle: &str) -> usize {
    let (_, text) = files
        .iter()
        .find(|(p, _)| *p == path)
        .unwrap_or_else(|| panic!("no file {path} in the probe"));
    text.lines()
        .position(|l| l.contains(needle))
        .unwrap_or_else(|| panic!("no line of {path} contains {needle:?}"))
        + 1
}

/// The walk's function named `name` (`functions[]`), if the walk reached it.
pub fn function<'a>(walk: &'a Value, name: &str) -> Option<&'a Value> {
    walk["functions"]
        .as_array()?
        .iter()
        .find(|f| f["fn"].as_str() == Some(name))
}

/// The names of the tests the walk lists (`tests`: `{path: [[line, name, …]]}`).
pub fn test_names(walk: &Value) -> Vec<String> {
    let mut out: Vec<String> = walk["tests"]
        .as_object()
        .into_iter()
        .flat_map(|o| o.values())
        .filter_map(Value::as_array)
        .flatten()
        .filter_map(|row| row[1].as_str().map(str::to_string))
        .collect();
    out.sort();
    out
}

/// Other spellings of a column's construct in one language, beside its probe (NUnit's
/// `[SetUp]` beside xUnit's constructor): a label and a probe each. Only a `Yes` cell
/// has them, and each must pass.
type Spellings = fn(Language) -> Vec<(&'static str, Probe)>;

fn no_spellings(_: Language) -> Vec<(&'static str, Probe)> {
    Vec::new()
}

/// Hold one column to its probes in every language the walk reads.
fn check(
    column: &str,
    file: &str,
    cell_of: fn(&Walk) -> Cell,
    probe_of: fn(Language) -> Option<Probe>,
    spellings_of: Spellings,
) {
    let mut failures = Vec::new();
    for lang in parity::LANGUAGES {
        let Some(w) = parity::walk(lang) else {
            continue;
        };
        let cell = cell_of(w);
        let spellings = spellings_of(lang);
        if !spellings.is_empty() && cell != Cell::Yes {
            failures.push(format!(
                "{lang:?}: {column} is {cell:?} and has other spellings. Only a Yes cell has \
                 them: move the case to the probe, or remove it"
            ));
            continue;
        }
        for (spelling, probe) in spellings {
            let walk = probe.walk();
            if let Err(e) = (probe.shows)(&walk) {
                failures.push(format!(
                    "{lang:?} ({spelling}): {column} is Yes, and the walk does not show it: \
                     {e}\nwalk: {walk:#}"
                ));
            }
        }
        let probe = probe_of(lang);
        let probe = match (cell, probe) {
            (Cell::Yes, None) => {
                failures.push(format!(
                    "{lang:?}: {column} is Yes and has no probe. Write one in \
                     tests/walk_probes/{file}.rs"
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
        let walk = probe.walk();
        match (cell, (probe.shows)(&walk)) {
            (Cell::Yes, Err(e)) => failures.push(format!(
                "{lang:?}: {column} is Yes, and the walk does not show it: {e}\nwalk: {walk:#}"
            )),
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

/// Every column of `parity::Walk` has a test below: a new column does not compile here
/// until it is listed.
#[allow(dead_code)]
fn every_column_has_a_test(w: &Walk) {
    let Walk {
        guards: _,
        bound_names: _,
        settings: _,
        hooks: _,
        setup_blocks: _,
        setup_code: _,
        dispatch: _,
        implicit_calls: _,
        string_uses: _,
        class_hops: _,
    } = *w;
}

#[test]
fn guards() {
    check(
        "guards",
        "guards",
        |w| w.guards,
        guards::probe,
        no_spellings,
    );
}

#[test]
fn bound_names() {
    check(
        "bound names",
        "bound_names",
        |w| w.bound_names,
        bound_names::probe,
        no_spellings,
    );
}

#[test]
fn settings() {
    check(
        "settings",
        "settings",
        |w| w.settings,
        settings::probe,
        no_spellings,
    );
}

#[test]
fn hooks() {
    check(
        "hooks",
        "hooks",
        |w| w.hooks,
        hooks::probe,
        hooks::spellings,
    );
}

#[test]
fn setup_blocks() {
    check(
        "setup blocks",
        "setup_blocks",
        |w| w.setup_blocks,
        setup_blocks::probe,
        setup_blocks::spellings,
    );
}

#[test]
fn setup_code() {
    check(
        "setup code",
        "setup_code",
        |w| w.setup_code,
        setup_code::probe,
        no_spellings,
    );
}

#[test]
fn dispatch() {
    check(
        "dispatch",
        "dispatch",
        |w| w.dispatch,
        dispatch::probe,
        no_spellings,
    );
}

#[test]
fn implicit_calls() {
    check(
        "implicit calls",
        "implicit_calls",
        |w| w.implicit_calls,
        implicit_calls::probe,
        no_spellings,
    );
}

#[test]
fn string_uses() {
    check(
        "string uses",
        "string_uses",
        |w| w.string_uses,
        string_uses::probe,
        no_spellings,
    );
}

#[test]
fn class_hops() {
    check(
        "class hops",
        "class_hops",
        |w| w.class_hops,
        class_hops::probe,
        no_spellings,
    );
}
