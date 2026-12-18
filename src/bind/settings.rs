//! The readers of the setting check (`unset` in the tests walk, `walk::unset_tests`):
//! which names a guard needs on, and what in a function's text sets them, in one
//! language's syntax. The check itself (which test passes the guards on which path,
//! who passes a parameter on, who calls a setter) is language-neutral and lives in
//! `walk`. A language gets it by giving these readers (`Spec::settings`); each one
//! lives next to its spec (`rust/settings.rs`, `py/settings.rs`).
//!
//! A reader with a default says "the language has no such construct": the check reads
//! nothing there, and keeps the tests it would have judged by it.

use std::collections::BTreeSet;
use std::path::Path;

use super::cut::Cut;
use super::model::Setter;

/// The walk's search for one name: every code line (`path`, line) that names it.
pub type Rows<'a> = &'a dyn Fn(&str) -> Vec<(String, usize)>;

/// The text readers one language gives the setting check.
pub trait Settings: Sync {
    /// The names a guard needs on (`if c.term`, `unless c.term.is_none()`), each with
    /// whether it stands alone (`enabled`: only such a name can be a parameter or a
    /// local of the function) and whether it is a call with arguments (a computation,
    /// which a test does not set; what it reads may be a setting). A setting is off by
    /// default, so a test that never sets it does not pass the guard.
    fn set_words(&self, guard: &str) -> Vec<(String, bool, bool)>;

    /// What a call passes as an argument: the last name it reads and whether that
    /// stands alone (a parameter of the caller, passed on). None for anything else: a
    /// literal, a negation, a comparison, a computation.
    fn passed_name(&self, arg: &str) -> Option<(String, bool)>;

    /// For each line (a function's name), whether the function's text sets each of
    /// `words`, up to the line `until[i]` when given. A call of one of `setters[i]`
    /// sets `words[i]` too, with an argument that is not off when the setter takes one.
    fn bodies_set(
        &self,
        root: &Path,
        lines: &[(String, usize)],
        until: &[Option<usize>],
        words: &[String],
        setters: &[Vec<Setter>],
    ) -> Vec<Vec<bool>>;

    /// Whether `line` gives `w` a value that is not off, outside a function's
    /// signature (a parameter's default sets nothing).
    fn line_sets(&self, line: &str, w: &str) -> bool;

    /// Whether `body` calls the function `f`, not defines it.
    fn calls_fn(&self, body: &str, f: &str) -> bool;

    /// Whether `line` declares `w` with a type, as a parameter or a field: such a word
    /// names fields of many types.
    fn declares(&self, line: &str, w: &str) -> bool;

    /// The parameters of the function named on `path:line`, in order and without its
    /// object, and whether it takes one (`self`).
    fn fn_params(&self, root: &Path, path: &str, line: usize) -> Option<(bool, Vec<String>)>;

    /// The argument that the first call of `name` on `path:line` (the call may go on
    /// over the next lines) passes for parameter `i`, named `param`, of a function
    /// that takes its object or not (`has_self`).
    fn call_arg(
        &self,
        root: &Path,
        path: &str,
        line: usize,
        name: &str,
        param: (usize, &str),
        has_self: bool,
    ) -> Option<String>;

    /// The type that holds the function named on `path:line` as a method (`""` when
    /// the language cannot name it), or None for a free function.
    fn owner_of(&self, root: &Path, path: &str, line: usize) -> Option<String>;

    /// Whether `w` on `line` is reached through the function's own object: a value
    /// given to it (`direct`: `self.config.w = ..`), else a call (`self.w(..)`).
    fn on_self(&self, line: &str, w: &str, direct: bool) -> bool;

    /// How code calls the setter `f`, a method of `owner` or a free function.
    fn setter_name(&self, owner: Option<&str>, f: &str, has_self: bool) -> String;

    /// The function's own name in a setter's name (`RegexMatcher::new` → `new`).
    fn bare_name<'a>(&self, name: &'a str) -> &'a str;

    /// The value of the last assignment to the local `name` in the function on
    /// `path:from`, before line `until`. A guard on the local needs what it reads.
    fn let_value(
        &self,
        _root: &Path,
        _path: &str,
        _from: usize,
        _until: usize,
        _name: &str,
    ) -> Option<String> {
        None
    }

    /// The expression that the function `name` of `path` is, when its body is one
    /// expression. A guard that calls it needs what the expression needs.
    fn fn_expr(&self, _root: &Path, _path: &str, _name: &str) -> Option<String> {
        None
    }

    /// The function a caller names to run the setter `name` defined at `line`: itself
    /// (Rust), or the function it is nested in (a Python decorator's inner function).
    fn setter_at(&self, _root: &Path, _path: &str, name: String, line: usize) -> (String, usize) {
        (name, line)
    }

    /// Whether `w` can be on in a test that never sets it: a default that is on, or a
    /// collection the code fills. Such a word is no setting.
    fn on_unset(&self, _root: &Path, _w: &str, _rows: Rows) -> bool {
        false
    }

    /// Whether the guard `g` needs the collection `w` not empty: what fills it decides
    /// ([`Settings::fill_need`]).
    fn needs_filled(&self, _g: &str, _w: &str) -> bool {
        false
    }

    /// What a collection that must not be empty needs: the conditions of the lines in
    /// the walk's `files` that fill it, as clauses that each need one of their words.
    fn fill_need(
        &self,
        _root: &Path,
        _w: &str,
        _rows: Rows,
        _files: &BTreeSet<&str>,
    ) -> Option<Vec<Vec<String>>> {
        None
    }

    /// What a field needs when the walk's files build it from a local that is on only
    /// under a condition, as clauses; `here` is the guard's file.
    fn local_need(
        &self,
        _root: &Path,
        _w: &str,
        _here: &str,
        _rows: Rows,
        _files: &BTreeSet<&str>,
    ) -> Option<Vec<Vec<String>>> {
        None
    }

    /// The variant of a project enum that a match arm or a pattern guard tests: the
    /// conditions its constructions run under are what the arm needs.
    fn variant_of(&self, _g: &str) -> Option<String> {
        None
    }

    /// The short flag a command-line parser gives the field `w`: a test that passes it
    /// sets `w`.
    fn short_flag(&self, _root: &Path, _w: &str, _rows: Rows) -> Option<char> {
        None
    }
}

/// The last name of `x.y.w`, `x.w()`, `x.w(a)?`: `w`, whether it stands alone, and
/// whether it is a call with arguments.
pub(crate) fn last_name(x: &str) -> Option<(String, bool, bool)> {
    let mut x = x.trim().trim_end_matches('?');
    let mut args = false;
    if x.ends_with(')') {
        let mut depth = 0i32;
        let mut open = None;
        for (i, c) in x.char_indices().rev() {
            match c {
                ')' => depth += 1,
                '(' => {
                    depth -= 1;
                    if depth == 0 {
                        open = Some(i);
                        break;
                    }
                }
                _ => {}
            }
        }
        let open = open?;
        args = !x.cut(open + 1..x.len() - 1).trim().is_empty();
        x = x.cut(..open);
    }
    // The byte after the last non-name char: that char can be wider than one byte (`…`).
    let start = x
        .char_indices()
        .rfind(|&(_, c)| !(c.is_alphanumeric() || c == '_'))
        .map_or(0, |(i, c)| i + c.len_utf8());
    let w = x.cut(start..);
    (!w.is_empty() && !w.starts_with(|c: char| c.is_ascii_digit()))
        .then(|| (w.to_string(), start == 0, args))
}

/// The last field a chain on `self` reads, when every step is a field or a call with
/// no arguments: `self.config().colors.matched()` → `colors`. The last is the setting:
/// `self.config.colors` reads `config` too, which every build copies.
pub(crate) fn self_field(v: &str) -> Option<String> {
    let rest = v.trim().trim_start_matches('&').strip_prefix("self.")?;
    let mut out = None;
    for step in rest.split('.') {
        let name = step.strip_suffix("()").unwrap_or(step);
        if name.is_empty() || !name.chars().all(|c| c.is_alphanumeric() || c == '_') {
            return None;
        }
        if name.len() == step.len() {
            out = Some(name.to_string());
        }
    }
    out
}

/// Whether `w` on `line` is reached through `self`: `self.config.w = ..`, `self.w(..)`.
pub(crate) fn self_path_before(line: &str, w: &str) -> bool {
    let word = |c: char| c.is_alphanumeric() || c == '_';
    line.match_indices(w).any(|(i, _)| {
        let before = line.cut(..i);
        if !before.ends_with('.') || line.cut(i + w.len()..).starts_with(word) {
            return false;
        }
        // The byte after the char found: it can be wider than one byte (`…`).
        let start = before
            .char_indices()
            .rfind(|&(_, c)| !(word(c) || c == '.'))
            .map_or(0, |(k, c)| k + c.len_utf8());
        before.cut(start..).starts_with("self.")
    })
}

/// `e` split on `op` outside brackets.
pub(crate) fn split_top<'a>(e: &'a str, op: &str) -> Vec<&'a str> {
    let mut out = Vec::new();
    let (mut depth, mut start) = (0i32, 0usize);
    let b = e.as_bytes();
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth -= 1,
            // Bytes, not `e[i..]`: `i` can be inside a wide char (`…`). `op` is ASCII,
            // so a match starts on a char boundary.
            _ if depth == 0 && b[i..].starts_with(op.as_bytes()) => {
                out.push(e.cut(start..i));
                i += op.len();
                start = i;
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    out.push(e.cut(start..));
    out
}

/// `(x)` → `x`, when the brackets hold all of it.
pub(crate) fn unwrap_parens(e: &str) -> &str {
    let e = e.trim();
    if e.starts_with('(') && e.ends_with(')') && split_top(e.cut(1..e.len() - 1), ")").len() == 1 {
        let inner = e.cut(1..e.len() - 1);
        let mut depth = 0i32;
        if inner.chars().all(|c| {
            match c {
                '(' => depth += 1,
                ')' => depth -= 1,
                _ => {}
            }
            depth >= 0
        }) {
            return unwrap_parens(inner);
        }
    }
    e
}
