//! The binder and the `tests` walk: one engine, one spec per language
//! (`.context/MULTI_LANGUAGE_PLAN.md`).
//!
//! - [`model`]: what every spec answers in the same shape (verdicts, the definition
//!   at `at`, the function a line is in, guards).
//! - [`Spec`]: what one language provides, by level. L1: the function and the test a
//!   line is in. L2: `--at` (which lines use one definition). L3: the `tests` walk
//!   with guards and settings.
//! - `rust`: the Rust spec, the first one (every level).
//! - `go`: the Go spec (L1 from its table, L2, L3).
//! - `ts`: the TypeScript / JavaScript spec (L1 from its table, L2, L3).
//! - `py`: the Python spec (L1 from its table, L2, L3).
//! - `java`: the Java spec (L1 from its table, L2, L3).
//! - `csharp`: the C# spec (L1, L2, L3).
//! - `php`: the PHP spec (L1 from its table, L2, L3).
//! - `ruby`: the Ruby spec (L1 from its table, L2, L3), with `ruby_core` (core method names).
//! - `c`: the C spec (L1 from its table, L2 by linkage, L3).
//! - `cpp`: the C++ spec (L1 from its table, L2 by class and namespace, L3 with gtest fixtures).
//! - `zig`: the Zig spec (L1 from its table, L2 by a resolver of Zig's names and types).
//! - `table`: L1 for the other languages with a grammar, from a table per language.
//! - `walk`: the `tests` walk, on top of a spec.
//!
//! The front ends call the functions of this module; they pick the spec from each
//! file's language.
//!
//! Text is cut with [`cut::Cut`], never `s[a..b]` (`clippy::string_slice` is denied
//! here): a byte offset inside a wide char panicked and failed the whole call. Word
//! edges are read by char, through [`word`] (`中stats` does not name `stats`).
#![deny(clippy::string_slice)]

mod c;
mod cpp;
mod csharp;
pub(crate) mod cut;
mod go;
mod java;
mod kotlin;
mod model;
mod php;
mod py;
mod ruby;
mod ruby_core;
mod rust;
pub(crate) mod settings;
mod table;
mod trees;
mod ts;
pub(crate) mod up;
pub(crate) mod walk;
mod word;
mod zig;

pub use trees::keep_parsed_files;

use anyhow::{Result, bail};
use std::collections::HashSet;
use std::path::Path;

use crate::models::Language;

pub use model::*;
// The Rust spec's readers. The setting check of the walk (`unset`) reads each language
// through its spec (`Spec::settings`, `Spec::guard_parts_outer`, `Spec::bound_names`).
pub use rust::{
    bodies_set, bound_names, call_args, calls_fn, declares, fn_expr, fn_params, fn_tail,
    guard_parts, guard_parts_outer, guards, impl_of, let_value, line_sets, names_in_string,
    names_word, sets_word, true_variants,
};

/// What one language gives the binder and the walk. A language implements the levels
/// it has; the defaults say "not for this language". [`crate::parity`] says which
/// language has what, and its tests hold each override to that table.
pub trait Spec: Sync {
    /// The language of the files this spec reads.
    fn language(&self) -> Language;

    /// L1: for each line (all of this spec's language), the function it is in, whether
    /// that function is a test, and whether the line defines a function named `name`.
    fn enclosing_fns(&self, root: &Path, name: &str, lines: &[(String, usize)]) -> Vec<LineFn>;

    /// L1: whether each line is test code that is not itself a test function (a test
    /// helper): the walk goes on past a hub through these.
    fn in_test_code(&self, root: &Path, lines: &[(String, usize)]) -> Vec<bool>;

    /// L1: whether the body of the function named on each line mentions one of
    /// `words` as a whole identifier.
    fn bodies_name(&self, root: &Path, lines: &[(String, usize)], words: &[String]) -> Vec<bool>;

    /// L1: [`Spec::bodies_name`] for several word groups at once (at most 64): bit `g`
    /// of each answer says the body names a word of `groups[g]`.
    fn bodies_name_groups(
        &self,
        root: &Path,
        lines: &[(String, usize)],
        groups: &[Vec<String>],
    ) -> Vec<u64> {
        let mut out = vec![0u64; lines.len()];
        for (g, words) in groups.iter().enumerate() {
            for (o, hit) in out.iter_mut().zip(self.bodies_name(root, lines, words)) {
                if hit {
                    *o |= 1 << g;
                }
            }
        }
        out
    }

    /// L2: sort `lines` (code lines that name `name`) by what they refer to, for the
    /// function `name` defined at `at` (`path:line`).
    fn bind(
        &self,
        _root: &Path,
        at: &str,
        _name: &str,
        _lines: &[(String, usize)],
        _type_defs: &dyn Fn(&str) -> Vec<(String, usize)>,
    ) -> Result<Binding> {
        let (at_path, _) = parse_at(at)?;
        bail!(cannot_bind(&at_path))
    }

    /// Parsed files are kept per thread across calls (a tests walk asks about the same
    /// files hundreds of times). [`enclosing_fns`] then stays on the calling thread;
    /// otherwise it parses each file on its own rayon task.
    fn keeps_files_per_thread(&self) -> bool {
        false
    }

    /// L2: a regex for the lines that define a type named `t` (`type_defs` of
    /// [`Spec::bind`]); None when the language has no such lines.
    fn type_def_pattern(&self, _t: &str) -> Option<String> {
        None
    }

    /// L3: for each line, the condition around its first `name` and the early exits
    /// before it ([`GuardParts`]), with the conditions around the innermost one
    /// (nearest first).
    fn guard_parts_outer(
        &self,
        _root: &Path,
        _name: &str,
        lines: &[(String, usize)],
    ) -> Vec<(GuardParts, Vec<Guard>)> {
        vec![Default::default(); lines.len()]
    }

    /// L3: the tests a use of `name` in setup code serves, as (name, line): a use no function
    /// holds that runs for tests it is not in (TypeScript: `describe` level, a
    /// `beforeEach` hook). The walk takes each as a caller of that line.
    fn setup_tests(
        &self,
        _root: &Path,
        _name: &str,
        _path: &str,
        _line: usize,
    ) -> Vec<(String, usize)> {
        Vec::new()
    }

    /// L3: the readers of the setting check (`unset`): which names a guard needs on and
    /// what a function's text sets, in this language's syntax. None: the walk leaves
    /// out no test for a setting it never sets.
    fn settings(&self) -> Option<&'static dyn settings::Settings> {
        None
    }

    /// L3: the names the function defined at `path:line` binds (parameters, locals): a
    /// guard word that is one of them is not a setting a test makes.
    fn bound_names(&self, _root: &Path, _path: &str, _line: usize) -> HashSet<String> {
        HashSet::new()
    }

    /// L3: the words of the definition's type `impl_type` (defined in `def_path`) that
    /// mark a test as likely (its body names them): the type and its snake_case form.
    fn type_words(&self, _root: &Path, _def_path: &str, impl_type: &str) -> Vec<String> {
        vec![impl_type.to_string(), walk::snake_case(impl_type)]
    }

    /// L3: more words for the guards `guards` (words `words`) of the function named on
    /// `path:line`: Kotlin's `if (operator == null)` in `MemberName.emit` reads a
    /// property of `MemberName`, so a test that names `MemberName` sets it up.
    fn guard_owner_words(
        &self,
        _root: &Path,
        _path: &str,
        _line: usize,
        _guards: &str,
        _words: &[String],
    ) -> Vec<String> {
        Vec::new()
    }

    /// L3: more guard words that say nothing about what a test sets up, past the
    /// walk's own (Rust) list: the language's keywords and common standard calls.
    fn guard_stop_words(&self) -> &'static [&'static str] {
        &[]
    }

    /// L3: more words whose lines may run method `name` without naming it (Python's
    /// `for x in obj` runs `__iter__`): the walk binds their lines too.
    fn implicit_words(&self, _name: &str) -> &'static [&'static str] {
        &[]
    }

    /// L3: the words a test, or a function above the call, must name for a call through
    /// an interface or base type to run the function defined at `callee_at`
    /// (`path:line`): the runtime types that inherit it and the project functions that
    /// create them. None: any test may (a type the project creates by default).
    fn dispatch_needs(&self, _root: &Path, _callee_at: &str) -> Option<Vec<String>> {
        None
    }

    /// L3: for each test (`path:line` of its name), bit `g` says the code that runs
    /// before it (C#: its class's instance field initializers and constructors) names a
    /// word of `groups[g]` (at most 64). A test class's `deserializer = new
    /// DeserializerBuilder().Build()` field sets up every test in it.
    fn setup_groups(
        &self,
        _root: &Path,
        tests: &[(String, usize)],
        _groups: &[Vec<String>],
    ) -> Vec<u64> {
        vec![0; tests.len()]
    }

    /// L3: the function whose name is on `path:line` is a hook the test runner calls
    /// around tests (JUnit `@BeforeEach`): the tests it runs for, which the walk takes
    /// as its callers. None: not a hook.
    fn hook_tests(&self, _root: &Path, _path: &str, _line: usize) -> Option<Vec<(String, usize)>> {
        None
    }

    /// L3: the deepest caller level the tests walk goes to.
    fn walk_depth(&self) -> usize {
        8
    }

    /// L3: a hub counts its distinct callers the walk has not seen, not its uses.
    fn hub_by_callers(&self) -> bool {
        false
    }

    /// L3: a method with no sure use runs on an object of its class that some code made
    /// and passed on: the walk goes on from the functions that name the class, as for a
    /// method of a Rust trait impl. Python: `C(...)` runs `C.__init__`; a hook fetched by
    /// `getattr` (rich's `__rich__`) or called by a library (`logging` calls `emit`).
    fn hops_by_class(&self) -> bool {
        false
    }

    /// L3: the most functions the tests walk visits (tests not counted).
    fn walk_functions(&self) -> usize {
        walk::WALK_FUNCTIONS
    }
}

/// A file's language for bind: [`Language::from_path`], with a `.h` file's bytes read
/// ([`Language::from_path_and_content`]: a C++ header is C++). The verdict is cached per
/// file until its size or mtime changes.
pub fn lang_of(root: &Path, path: &str) -> Language {
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::path::PathBuf;
    type Stamp = (Option<std::time::SystemTime>, u64);
    thread_local! {
        static HEADERS: RefCell<HashMap<PathBuf, (Stamp, Language)>> = RefCell::new(HashMap::new());
    }
    let lang = Language::from_path(Path::new(path));
    if lang != Language::C || !path.ends_with(".h") {
        return lang;
    }
    let full = root.join(path);
    let meta = std::fs::metadata(&full).ok();
    let stamp: Stamp = (
        meta.as_ref().and_then(|m| m.modified().ok()),
        meta.as_ref().map_or(0, |m| m.len()),
    );
    HEADERS.with(|h| {
        if let Some(&(s, l)) = h.borrow().get(&full)
            && s == stamp
        {
            return l;
        }
        let l = std::fs::read(&full)
            .map(|b| Language::from_path_and_content(Path::new(path), &b))
            .unwrap_or(lang);
        let mut h = h.borrow_mut();
        if h.len() > 20_000 {
            h.clear();
        }
        h.insert(full, (stamp, l));
        l
    })
}

/// The spec for a file, by its language ([`lang_of`]); None when the language has none yet.
pub fn spec_for(root: &Path, path: &str) -> Option<&'static dyn Spec> {
    match lang_of(root, path) {
        Language::Rust => Some(&rust::RUST),
        Language::Go => Some(&go::GO),
        Language::Python => Some(&py::PYTHON),
        Language::TypeScript => Some(&ts::TYPESCRIPT),
        Language::JavaScript => Some(&ts::JAVASCRIPT),
        Language::Java => Some(&java::JAVA),
        Language::Kotlin => Some(&kotlin::KOTLIN),
        Language::CSharp => Some(&csharp::CSHARP),
        Language::PHP => Some(&php::PHP),
        Language::Ruby => Some(&ruby::RUBY),
        Language::C => Some(&c::C),
        Language::Cpp => Some(&cpp::CPP),
        Language::Zig => Some(&zig::ZIG),
        Language::Vue
        | Language::Svelte
        | Language::Swift
        | Language::Text
        | Language::Lock
        | Language::Generated
        | Language::Unknown => None,
    }
}

/// The `at` error for a definition in a language no spec binds.
fn cannot_bind(at_path: &str) -> String {
    format!(
        "at: only {} definitions can be bound for now ({at_path})",
        crate::parity::names(|r| r.walk().is_some())
    )
}

/// Run `f` once per spec on that spec's lines, and put each answer back in input
/// order. Lines with no spec get `T::default()`.
fn by_spec<T: Clone + Default>(
    root: &Path,
    lines: &[(String, usize)],
    f: impl Fn(&dyn Spec, &[(String, usize)]) -> Vec<T>,
) -> Vec<T> {
    let mut out = vec![T::default(); lines.len()];
    let mut groups: Vec<(&'static dyn Spec, Vec<usize>)> = Vec::new();
    for (i, (p, _)) in lines.iter().enumerate() {
        let Some(s) = spec_for(root, p) else { continue };
        match groups
            .iter_mut()
            .find(|(g, _)| g.language() == s.language())
        {
            Some((_, idx)) => idx.push(i),
            None => groups.push((s, vec![i])),
        }
    }
    for (s, idx) in groups {
        let mine: Vec<(String, usize)> = idx.iter().map(|&i| lines[i].clone()).collect();
        for (i, v) in idx.into_iter().zip(f(s, &mine)) {
            out[i] = v;
        }
    }
    out
}

/// [`LineFn`] for each line (default: no spec for its language, or the file cannot be
/// read). Each file is parsed on its own rayon task unless the spec keeps parsed files
/// per thread: a common name's uses span many files (tokio `poll_read`: 54), and one
/// after another they cost 2–8× the search (2026-12-04).
pub fn enclosing_fns(root: &Path, name: &str, lines: &[(String, usize)]) -> Vec<LineFn> {
    by_spec(root, lines, |s, l| {
        if s.keeps_files_per_thread() {
            s.enclosing_fns(root, name, l)
        } else {
            by_file_parallel(l, |f| s.enclosing_fns(root, name, f))
        }
    })
}

/// Run `f` on each file's lines in parallel (rayon's current pool), and put each answer
/// back in input order. One file: `f` runs on the calling thread.
fn by_file_parallel<T: Clone + Default + Send>(
    lines: &[(String, usize)],
    f: impl Fn(&[(String, usize)]) -> Vec<T> + Sync,
) -> Vec<T> {
    use rayon::prelude::*;
    let mut files: Vec<Vec<usize>> = Vec::new();
    let mut slot: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    for (i, (p, _)) in lines.iter().enumerate() {
        let k = *slot.entry(p.as_str()).or_insert_with(|| {
            files.push(Vec::new());
            files.len() - 1
        });
        files[k].push(i);
    }
    if files.len() < 2 {
        return f(lines);
    }
    let answers: Vec<Vec<T>> = files
        .par_iter()
        .map(|idx| f(&idx.iter().map(|&i| lines[i].clone()).collect::<Vec<_>>()))
        .collect();
    let mut out = vec![T::default(); lines.len()];
    for (idx, answer) in files.iter().zip(answers) {
        for (&i, v) in idx.iter().zip(answer) {
            out[i] = v;
        }
    }
    out
}

/// [`Spec::in_test_code`] for each line (false: no spec).
pub fn in_test_code(root: &Path, lines: &[(String, usize)]) -> Vec<bool> {
    by_spec(root, lines, |s, l| s.in_test_code(root, l))
}

/// [`Spec::bodies_name`] for each line (false: no spec).
pub fn bodies_name(root: &Path, lines: &[(String, usize)], words: &[String]) -> Vec<bool> {
    by_spec(root, lines, |s, l| s.bodies_name(root, l, words))
}

/// [`Spec::bodies_name_groups`] for each line (0: no spec).
pub fn bodies_name_groups(
    root: &Path,
    lines: &[(String, usize)],
    groups: &[Vec<String>],
) -> Vec<u64> {
    by_spec(root, lines, |s, l| s.bodies_name_groups(root, l, groups))
}

/// [`Spec::setup_groups`] for each test (0: no spec).
pub fn setup_groups(root: &Path, tests: &[(String, usize)], groups: &[Vec<String>]) -> Vec<u64> {
    by_spec(root, tests, |s, l| s.setup_groups(root, l, groups))
}

/// [`Spec::bind`], by the spec of the file at `at`.
pub fn bind(
    root: &Path,
    at: &str,
    name: &str,
    lines: &[(String, usize)],
    type_defs: &dyn Fn(&str) -> Vec<(String, usize)>,
) -> Result<Binding> {
    let (at_path, _) = parse_at(at)?;
    match spec_for(root, &at_path) {
        Some(s) => s.bind(root, at, name, lines, type_defs),
        None => bail!(cannot_bind(&at_path)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lines(rows: &[(&str, usize)]) -> Vec<(String, usize)> {
        rows.iter().map(|(p, l)| (p.to_string(), *l)).collect()
    }

    #[test]
    fn by_file_parallel_gives_each_call_one_file_and_keeps_input_order() {
        let rows = lines(&[
            ("a.rs", 3),
            ("b.rs", 1),
            ("a.rs", 9),
            ("c.rs", 2),
            ("b.rs", 7),
        ]);
        let got = by_file_parallel(&rows, |f| {
            assert!(
                f.iter().all(|(p, _)| *p == f[0].0),
                "two files in one call: {f:?}"
            );
            f.iter().map(|(p, l)| format!("{p}:{l}")).collect()
        });
        let want: Vec<String> = rows.iter().map(|(p, l)| format!("{p}:{l}")).collect();
        assert_eq!(got, want);
    }

    #[test]
    fn enclosing_fns_across_files_matches_one_line_at_a_time() {
        let dir = tempfile::tempdir().unwrap();
        let files = [
            (
                "a.rs",
                "fn helper() -> u32 {\n    assert_eq!(target(1), 2);\n    target(3)\n}\n\n#[test]\nfn checks_target() {\n    assert!(target(0) == 1);\n}\n\npub fn target(x: u32) -> u32 {\n    x + 1\n}\n",
            ),
            (
                "b.rs",
                "macro_rules! call_target {\n    () => { target(5) };\n}\n\nfn other() {\n    println!(\"{}\", target(4));\n}\n",
            ),
            (
                "c.go",
                "package p\n\nfunc target() int { return 1 }\n\nfunc useIt() int {\n\treturn target()\n}\n",
            ),
        ];
        for (p, src) in files {
            std::fs::write(dir.path().join(p), src).unwrap();
        }
        let root = dir.path();
        let rows = lines(&[
            ("a.rs", 2),
            ("c.go", 6),
            ("b.rs", 6),
            ("a.rs", 8),
            ("b.rs", 2),
            ("a.rs", 11),
            ("c.go", 3),
            ("a.rs", 3),
        ]);
        let got: Vec<String> = enclosing_fns(root, "target", &rows)
            .iter()
            .map(|f| format!("{f:?}"))
            .collect();
        let one_by_one: Vec<String> = rows
            .iter()
            .map(|row| {
                let spec = spec_for(root, &row.0).expect("a spec");
                format!(
                    "{:?}",
                    spec.enclosing_fns(root, "target", std::slice::from_ref(row))[0]
                )
            })
            .collect();
        assert_eq!(got, one_by_one);

        let callers: Vec<Option<String>> = enclosing_fns(root, "target", &rows)
            .into_iter()
            .map(|f| f.caller)
            .collect();
        let name = |s: &str| Some(s.to_string());
        assert_eq!(callers[0], name("helper"), "a use inside assert_eq!(…)");
        assert_eq!(callers[1], name("useIt"));
        assert_eq!(callers[2], name("other"), "a use inside println!(…)");
        assert_eq!(callers[3], name("checks_target"));
        assert_eq!(callers[4], name("macro_rules! call_target"));
        assert_eq!(callers[7], name("helper"));
    }
}
