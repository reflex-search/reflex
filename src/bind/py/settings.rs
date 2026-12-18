//! The Python readers of the setting check (`unset`, `bind::settings`).
//!
//! - Guards (`py::guard_of` text): `if c.term`, `if c.term is not None`, `unless
//!   c.term is None`, `else of if not c.term`, `c.term and`, each part of an `and`
//!   (of an `or` under a negation). A comparison, `not` (on the need side), `in` or a
//!   computation needs nothing a test can name.
//! - Sets: a keyword argument (`Cfg(term=1)`, `@click.command(epilog="x")`), an
//!   attribute (`c.term = 1`), a dict key (`{"term": 1}`), `setattr(c, "term", 1)`, a
//!   command-line flag (`"--term"`), a parameter of the function (a pytest fixture or
//!   `parametrize` value: unknown, so set), a call of a setter. `None`, `False`, `0`,
//!   `""` and empty containers are off.
//! - A constructor that stores an argument (`self.term = term`) is a setter called by
//!   its class's name (`Cfg(1)`).
//! - A word the library itself can turn on is no setting (`Settings::on_unset`): an
//!   on default (`def __init__(self, add_help=True)`, a class attribute), a value it
//!   computes or brings from elsewhere (`callback=f` in a decorator,
//!   `kwargs.setdefault("prompt", True)`). Python passes settings by keyword through
//!   many layers; a test that never names one may still turn it on through them.

use std::path::Path;

use tree_sitter::Node;

use super::{Kind, PyFile, is_py, load, method_kind, params, text, whole_def};
use crate::bind::cut::Cut;
use crate::bind::model::Setter;
use crate::bind::settings::{
    Rows, Settings, last_name, self_path_before, split_top, unwrap_parens,
};
use crate::bind::up::Climb;
use crate::bind::word;

/// The Python readers.
pub(crate) struct PySettings;

pub(crate) static PY_SETTINGS: PySettings = PySettings;

/// Lines a call's arguments or a value may go on over.
const CALL_LINES: usize = 30;
/// Lines an assigned value may go on over.
const VALUE_LINES: usize = 12;

impl Settings for PySettings {
    fn set_words(&self, guard: &str) -> Vec<(String, bool, bool)> {
        set_words(guard)
    }

    fn passed_name(&self, arg: &str) -> Option<(String, bool)> {
        let a = unwrap_parens(arg);
        if a.starts_with("not ") || a.starts_with('*') || compares(a) {
            return None;
        }
        let (x, alone, computed) = last_name(a)?;
        (!computed && !["None", "True", "False"].contains(&x.as_str())).then_some((x, alone))
    }

    fn bodies_set(
        &self,
        root: &Path,
        lines: &[(String, usize)],
        until: &[Option<usize>],
        words: &[String],
        setters: &[Vec<Setter>],
    ) -> Vec<Vec<bool>> {
        lines
            .iter()
            .enumerate()
            .map(|(k, (p, line))| {
                let Some(f) = load(root, p) else {
                    return vec![false; words.len()];
                };
                let Some(func) = func_at(&f, *line) else {
                    return vec![false; words.len()];
                };
                let whole = whole_def(func);
                let first = whole.start_position().row + 1;
                let body = text(whole, &f.src);
                let body = match until.get(k).copied().flatten() {
                    Some(e) if e >= first => body
                        .split('\n')
                        .take(e - first + 1)
                        .collect::<Vec<_>>()
                        .join("\n"),
                    _ => body.to_string(),
                };
                let own: Vec<String> = func
                    .child_by_field_name("parameters")
                    .map(|ps| {
                        params(ps)
                            .into_iter()
                            .map(|(id, _)| text(id, &f.src).to_string())
                            .collect()
                    })
                    .unwrap_or_default();
                words
                    .iter()
                    .enumerate()
                    .map(|(i, w)| {
                        own.iter().any(|x| x == w)
                            || sets_word(&body, w)
                            || setters.get(i).is_some_and(|s| {
                                s.iter().any(|(sf, args, file)| {
                                    if sf.starts_with('"') {
                                        body.contains(sf.as_str())
                                    } else if file.as_ref().is_some_and(|x| x != p) {
                                        false
                                    } else if *args {
                                        sets_word(&body, sf)
                                    } else {
                                        calls_fn(&body, sf)
                                    }
                                })
                            })
                    })
                    .collect()
            })
            .collect()
    }

    fn line_sets(&self, line: &str, w: &str) -> bool {
        let t = line.trim_start();
        if ["if ", "elif ", "while ", "assert "]
            .iter()
            .any(|k| t.starts_with(k))
        {
            return false;
        }
        // A signature sets nothing; a one-line body does (`def on(self): self.w = True`).
        let body = if t.starts_with("def ") || t.starts_with("async def ") {
            signature_end(t).map_or("", |i| t.cut(i + 1..))
        } else {
            line
        };
        sets_word(body, w)
    }

    fn calls_fn(&self, body: &str, f: &str) -> bool {
        calls_fn(body, f)
    }

    fn declares(&self, line: &str, w: &str) -> bool {
        line.trim_start()
            .strip_prefix(w)
            .and_then(|r| r.trim_start().strip_prefix(':'))
            .is_some_and(|v| {
                let v = v.trim_start();
                !v.is_empty() && !v.starts_with('=')
            })
    }

    fn fn_params(&self, root: &Path, path: &str, line: usize) -> Option<(bool, Vec<String>)> {
        let f = load(root, path)?;
        let func = func_at(&f, line)?;
        let names: Vec<String> = params(func.child_by_field_name("parameters")?)
            .into_iter()
            .map(|(id, _)| text(id, &f.src).to_string())
            .collect();
        let has_self = class_of(func).is_some()
            && method_kind(func, &f.src) != Kind::Static
            && !names.is_empty();
        Some((
            has_self,
            names.into_iter().skip(usize::from(has_self)).collect(),
        ))
    }

    /// A keyword argument by its name, else by position (`C.m(obj, …)` passes the
    /// object first). A splat before it (`*args`) or a `**kwargs` hides it: None.
    fn call_arg(
        &self,
        root: &Path,
        path: &str,
        line: usize,
        name: &str,
        (i, param): (usize, &str),
        has_self: bool,
    ) -> Option<String> {
        let src = std::fs::read_to_string(root.join(path)).ok()?;
        let text = src
            .split('\n')
            .skip(line.checked_sub(1)?)
            .take(CALL_LINES)
            .collect::<Vec<_>>()
            .join(" ");
        let (at, _) = text.match_indices(name).find(|(k, _)| {
            !word::word_before(&text, *k, &[])
                && text.cut(k + name.len()..).starts_with('(')
                && !text.cut(..*k).trim_end().ends_with("def")
        })?;
        let before = text.cut(..at);
        let class_call = before.strip_suffix('.').is_some_and(|b| {
            let start = b
                .char_indices()
                .rfind(|&(_, c)| !word::word_char(c))
                .map_or(0, |(k, c)| k + c.len_utf8());
            b.cut(start..).starts_with(|c: char| c.is_ascii_uppercase())
        });
        let args = call_args(text.cut(at + name.len()..))?;
        let mut positional = Vec::new();
        let mut splat = false;
        for a in &args {
            if let Some((k, v)) = keyword(a) {
                if k == param {
                    return Some(v.to_string());
                }
            } else if a.starts_with('*') {
                splat = true;
            } else if !splat {
                positional.push(a.as_str());
            }
        }
        if splat {
            return None;
        }
        positional
            .get(i + usize::from(class_call && has_self))
            .map(|a| a.to_string())
    }

    fn owner_of(&self, root: &Path, path: &str, line: usize) -> Option<String> {
        let f = load(root, path)?;
        let class = class_of(func_at(&f, line)?)?;
        Some(text(class.child_by_field_name("name")?, &f.src).to_string())
    }

    /// `self.w = …`, a subclass's `super().__init__(w=…)`; a call `self.w(…)`,
    /// `cls.w(…)`, `super().w(…)`.
    fn on_self(&self, line: &str, w: &str, direct: bool) -> bool {
        if direct {
            self_path_before(line, w) || line.contains("super().__init__(")
        } else {
            ["self.", "cls.", "super()."]
                .iter()
                .any(|o| line.contains(&format!("{o}{w}(")))
        }
    }

    /// A constructor is called by its class's name (`Cfg(…)`), and so is a context
    /// manager's `__enter__` (`with Live(…)`); a static method on its class
    /// (`Cfg.make(…)`).
    fn setter_name(&self, owner: Option<&str>, f: &str, has_self: bool) -> String {
        match owner {
            Some(c)
                if !c.is_empty()
                    && matches!(f, "__init__" | "__post_init__" | "__enter__" | "__aenter__") =>
            {
                c.to_string()
            }
            Some(c) if !c.is_empty() && !has_self => format!("{c}.{f}"),
            _ => f.to_string(),
        }
    }

    fn bare_name<'a>(&self, name: &'a str) -> &'a str {
        name.rsplit('.').next().unwrap_or(name)
    }

    /// A function nested in another (a decorator's inner function) is set up by the
    /// function a caller names: the outermost one in its class or module.
    fn setter_at(&self, root: &Path, path: &str, name: String, line: usize) -> (String, usize) {
        let outer = load(root, path).and_then(|f| {
            let mut func = func_at(&f, line)?;
            let mut moved = false;
            let mut cur = whole_def(func).up();
            while let Some(p) = cur {
                match p.kind() {
                    "function_definition" => {
                        func = p;
                        moved = true;
                    }
                    "class_definition" => break,
                    _ => {}
                }
                cur = p.up();
            }
            let n = text(func.child_by_field_name("name")?, &f.src).to_string();
            moved.then(|| (n, func.start_position().row + 1))
        });
        outer.unwrap_or((name, line))
    }

    fn let_value(
        &self,
        root: &Path,
        path: &str,
        from: usize,
        until: usize,
        name: &str,
    ) -> Option<String> {
        let src = std::fs::read_to_string(root.join(path)).ok()?;
        let rows: Vec<&str> = src.lines().collect();
        let mut out = None;
        let end = until.min(rows.len() + 1);
        let mut i = from.max(1);
        while i < end {
            if let Some(v) = assigned(rows[i - 1], name) {
                let mut v = v.to_string();
                let mut j = i;
                while !balanced(&v) && j < end - 1 && j - i < VALUE_LINES {
                    v.push(' ');
                    v.push_str(rows[j].trim());
                    j += 1;
                }
                out = Some(v.trim().to_string());
                i = j;
            }
            i += 1;
        }
        out
    }

    fn fn_expr(&self, root: &Path, path: &str, name: &str) -> Option<String> {
        let f = load(root, path)?;
        let mut stack = vec![f.tree.root_node()];
        while let Some(n) = stack.pop() {
            if n.kind() == "function_definition"
                && n.child_by_field_name("name")
                    .is_some_and(|x| text(x, &f.src) == name)
            {
                let body = n.child_by_field_name("body")?;
                let mut c = body.walk();
                let stmts: Vec<Node> = body
                    .named_children(&mut c)
                    .filter(|s| s.kind() != "comment")
                    .collect();
                let stmts = match stmts.first() {
                    Some(s) if docstring(*s) => &stmts[1..],
                    _ => &stmts[..],
                };
                let [ret] = stmts else { return None };
                if ret.kind() != "return_statement" {
                    return None;
                }
                let e = ret.named_child(0)?;
                return Some(
                    text(e, &f.src)
                        .split_whitespace()
                        .collect::<Vec<_>>()
                        .join(" "),
                );
            }
            let mut c = n.walk();
            stack.extend(n.named_children(&mut c));
        }
        None
    }

    /// Where the library gives `w` a value (outside test files): an attribute, a
    /// keyword argument, a parameter's default, a class or module attribute, a string
    /// key (`kwargs.setdefault("w", True)`, `d["w"] = v`, `{"w": v}`). Off values pass,
    /// and so does a value passed on under its own name (`self.w = w`, `w=w`) when the
    /// function never gives that name a value that is on. Anything else can turn `w`
    /// on with no test naming it.
    ///
    /// In test files, a fixture or a setup method (`setUp`) that sets `w` sets it for
    /// tests that never name it.
    fn on_unset(&self, root: &Path, w: &str, rows: Rows) -> bool {
        let mut lines = rows(w);
        lines.sort();
        lines.dedup();
        lines
            .iter()
            .filter(|(p, _)| is_py(p) && !aside(p))
            .any(|(p, l)| {
                load(root, p).is_some_and(|f| {
                    if test_path(p) {
                        setup_sets(&f, *l, w)
                    } else {
                        library_turns_on(&f, *l, w)
                    }
                })
            })
    }
}

/// Code no test runs through the library: examples, documentation, scripts, a
/// package's `__main__.py` (a demo).
fn aside(p: &str) -> bool {
    p.ends_with("/__main__.py")
        || p == "__main__.py"
        || p.split('/').any(|d| {
            matches!(
                d,
                "examples"
                    | "example"
                    | "docs"
                    | "doc"
                    | "benchmarks"
                    | "benches"
                    | "scripts"
                    | "tools"
            )
        })
}

/// A test file by pytest's names, or a file under a test directory.
fn test_path(p: &str) -> bool {
    let file = p.rsplit('/').next().unwrap_or(p);
    file.starts_with("test_")
        || file.ends_with("_test.py")
        || file == "conftest.py"
        || p.split('/')
            .any(|d| matches!(d, "tests" | "test" | "testing"))
}

/// Whether `line` of a test file sets `w` in a fixture or a setup method: code that
/// runs for tests whose bodies do not show it.
fn setup_sets(f: &PyFile, line: usize, w: &str) -> bool {
    let Some(func) = func_at(f, line) else {
        return false;
    };
    let name = func
        .child_by_field_name("name")
        .map_or("", |n| text(n, &f.src));
    let setup = matches!(
        name,
        "setUp"
            | "setUpClass"
            | "asyncSetUp"
            | "setup_method"
            | "setup_class"
            | "setup_function"
            | "setup_module"
            | "setup"
    ) || super::is_fixture(func, &f.src);
    setup
        && f.src
            .split('\n')
            .nth(line - 1)
            .is_some_and(|t| sets_word(t, w))
}

/// The innermost function whose text holds the first char of `line` (1-based).
fn func_at(f: &PyFile, line: usize) -> Option<Node<'_>> {
    let start: usize = f
        .src
        .split_inclusive('\n')
        .take(line.checked_sub(1)?)
        .map(str::len)
        .sum();
    let row = f.src.cut(start..).split('\n').next()?;
    let col = row.len() - row.trim_start().len();
    let mut cur = f
        .tree
        .root_node()
        .descendant_for_byte_range(start + col, start + col);
    while let Some(n) = cur {
        if n.kind() == "function_definition" {
            return Some(n);
        }
        cur = n.up();
    }
    None
}

/// The class whose body defines `func` as a method.
fn class_of(func: Node) -> Option<Node> {
    whole_def(func)
        .up()
        .filter(|b| b.kind() == "block")?
        .up()
        .filter(|c| c.kind() == "class_definition")
}

/// A docstring: a statement that is only a string.
fn docstring(s: Node) -> bool {
    s.kind() == "expression_statement" && s.named_child(0).is_some_and(|x| x.kind() == "string")
}

/// The byte of the `:` that ends a `def` line's signature (outside brackets).
fn signature_end(t: &str) -> Option<usize> {
    let mut depth = 0i32;
    t.char_indices().find_map(|(i, c)| {
        match c {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth -= 1,
            ':' if depth == 0 => return Some(i),
            _ => {}
        }
        None
    })
}

/// Whether the brackets of `v` are closed.
fn balanced(v: &str) -> bool {
    let mut depth = 0i32;
    for c in v.chars() {
        match c {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth -= 1,
            _ => {}
        }
    }
    depth <= 0
}

/// The value of `name = v` or `name: T = v` on a row (not `==`).
fn assigned<'a>(row: &'a str, name: &str) -> Option<&'a str> {
    let r = row.trim_start().strip_prefix(name)?;
    if r.starts_with(word::word_char) {
        return None;
    }
    let r = r.trim_start();
    let r = match r.strip_prefix(':') {
        Some(ann) => ann.split_once('=').map(|(_, v)| v)?,
        None => r.strip_prefix('=')?,
    };
    (!r.starts_with('=')).then_some(r)
}

/// A part of a guard that compares or computes: it needs nothing a test can name.
fn compares(p: &str) -> bool {
    [
        "==", "!=", "<", ">", " in ", " is ", " % ", " + ", " - ", " * ", " / ", " if ", "lambda",
        "\"", "'", "[",
    ]
    .iter()
    .any(|o| p.contains(o))
}

/// The names a guard needs on, as [`Settings::set_words`] says.
fn set_words(g: &str) -> Vec<(String, bool, bool)> {
    let (negated, c) = if let Some(c) = g.strip_prefix("else of if ") {
        (true, c)
    } else if let Some(c) = g.strip_prefix("unless ") {
        (true, c)
    } else if let Some(c) = g.strip_prefix("if ").or_else(|| g.strip_prefix("while ")) {
        (false, c)
    } else if let Some(c) = g.strip_suffix(" and") {
        (false, c)
    } else if let Some(c) = g.strip_suffix(" or") {
        (true, c)
    } else {
        return Vec::new();
    };
    let c = unwrap_parens(c);
    let (join, other) = if negated {
        (" or ", " and ")
    } else {
        (" and ", " or ")
    };
    if split_top(c, other).len() > 1 {
        return Vec::new();
    }
    split_top(c, join)
        .into_iter()
        .filter_map(|p| {
            let p = unwrap_parens(p);
            let x = if negated {
                p.strip_prefix("not ")
                    .map(unwrap_parens)
                    .or_else(|| p.strip_suffix(" is None"))?
            } else {
                if p.starts_with("not ") || p.ends_with(" is None") {
                    return None;
                }
                p.strip_suffix(" is not None").unwrap_or(p)
            };
            if compares(x) || x.starts_with("not ") {
                return None;
            }
            last_name(x)
        })
        .collect()
}

/// Whether `body` calls `f` (`f(`, `.f(`), not defines it.
fn calls_fn(body: &str, f: &str) -> bool {
    body.match_indices(f).any(|(i, _)| {
        !word::word_before(body, i, &[])
            && body.cut(i + f.len()..).starts_with('(')
            && !body.cut(..i).trim_end().ends_with("def")
    })
}

/// The arguments of a call, from the text right after its name (`(a, k=v)…`), split at
/// the top level; None when the call does not close.
fn call_args(rest: &str) -> Option<Vec<String>> {
    let open = rest.find('(')?;
    let mut depth = 0i32;
    let mut quote: Option<char> = None;
    let mut args = Vec::new();
    let mut from = open + 1;
    for (j, c) in rest.cut(open..).char_indices() {
        let j = open + j;
        if let Some(q) = quote {
            if c == q {
                quote = None;
            }
            continue;
        }
        match c {
            '"' | '\'' => quote = Some(c),
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => {
                depth -= 1;
                if depth == 0 {
                    let a = rest.cut(from..j).trim();
                    if !a.is_empty() {
                        args.push(a.to_string());
                    }
                    return Some(args);
                }
            }
            ',' if depth == 1 => {
                args.push(rest.cut(from..j).trim().to_string());
                from = j + 1;
            }
            _ => {}
        }
    }
    None
}

/// `k=v` (not `k==v`): the name and the value.
fn keyword(a: &str) -> Option<(&str, &str)> {
    let (k, v) = a.split_once('=')?;
    let k = k.trim();
    (!v.starts_with('=')
        && !k.is_empty()
        && k.chars().all(word::word_char)
        && !k.starts_with(|c: char| c.is_ascii_digit()))
    .then_some((k, v.trim()))
}

/// The head of a value: its text up to the first `,`, `;`, closing bracket or line end
/// outside brackets and strings.
fn head(v: &str) -> &str {
    let v = v.trim_start();
    let mut depth = 0i32;
    let mut quote: Option<char> = None;
    for (i, c) in v.char_indices() {
        if let Some(q) = quote {
            if c == q {
                quote = None;
            }
            continue;
        }
        match c {
            '"' | '\'' => quote = Some(c),
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' if depth == 0 => return v.cut(..i).trim(),
            ')' | ']' | '}' => depth -= 1,
            ',' | ';' | '\n' if depth == 0 => return v.cut(..i).trim(),
            _ => {}
        }
    }
    v.trim()
}

/// An off value: `None`, `False`, `0`, an empty string or container.
fn off(h: &str) -> bool {
    let h = unwrap_parens(h);
    matches!(
        h,
        "" | "None"
            | "False"
            | "0"
            | "0.0"
            | "\"\""
            | "''"
            | "[]"
            | "{}"
            | "()"
            | "set()"
            | "dict()"
            | "list()"
            | "tuple()"
    ) || h.starts_with("field(default=None")
        || h.starts_with("field(default=False")
        || h.starts_with("field(default_factory=")
}

/// Whether the value given to `w` is on: not off, and not a copy of `w` from another
/// place (`w=w`, `w=self.w`, `self.w = other.w`). `self.w = w` (`attr`) stores an
/// argument: on.
fn on(v: &str, w: &str, attr: bool) -> bool {
    let h = head(v);
    if off(h) {
        return false;
    }
    let same = h.trim_start_matches('_') == w.trim_start_matches('_');
    let copy = (!attr && same) || h.ends_with(&format!(".{w}"));
    !copy
}

/// Whether `body` gives `w` a value that is on (see the module doc).
fn sets_word(body: &str, w: &str) -> bool {
    if crate::bind::rust::flag_sets(body, w) {
        return true;
    }
    body.match_indices(w).any(|(i, _)| {
        if !word::whole(body, i, i + w.len(), &[]) {
            return false;
        }
        let before = body.cut(..i);
        let rest = body.cut(i + w.len()..);
        // A string key: `"w": v`, `setattr(x, "w", v)`, `d["w"] = v`.
        if let Some(q) = before
            .chars()
            .next_back()
            .filter(|c| matches!(c, '"' | '\''))
        {
            let Some(r) = rest.strip_prefix(q) else {
                return false;
            };
            let r = r.trim_start();
            if let Some(v) = r.strip_prefix(':').or_else(|| r.strip_prefix(',')) {
                return on(v, w, false);
            }
            if let Some(v) = r
                .strip_prefix(']')
                .map(str::trim_start)
                .and_then(|r| r.strip_prefix('='))
            {
                return !v.starts_with('=') && on(v, w, false);
            }
            return false;
        }
        let attr = before.ends_with('.');
        // A setter call (`Cfg(…)`, `.term(1)`), not its definition.
        if let Some(a) = rest.strip_prefix('(') {
            return !before.trim_end().ends_with("def") && on(a, "", false);
        }
        let r = rest.trim_start_matches([' ', '\t']);
        if let Some(ann) = r.strip_prefix(':') {
            // `w: T = v`: the value after the annotation, on its line.
            let line = ann.split('\n').next().unwrap_or("");
            return line
                .split_once('=')
                .is_some_and(|(_, v)| !v.starts_with('=') && on(v, w, attr));
        }
        r.strip_prefix('=')
            .is_some_and(|v| !v.starts_with('=') && on(v, w, attr))
    })
}

/// Whether the library line `line` of `f` gives `w` a value that can turn it on
/// ([`Settings::on_unset`]).
fn library_turns_on(f: &PyFile, line: usize, w: &str) -> bool {
    let src = &f.src;
    let Some(row) = line.checked_sub(1) else {
        return false;
    };
    let mut stack = vec![f.tree.root_node()];
    while let Some(n) = stack.pop() {
        if n.start_position().row > row || n.end_position().row < row || main_block(n, src) {
            continue;
        }
        let at_row = n.start_position().row == row;
        let named = |x: Node| text(x, src) == w;
        let quoted = |x: Node| {
            x.kind() == "string" && {
                let t = text(x, src);
                t.len() == w.len() + 2 && t.cut(1..t.len() - 1) == w
            }
        };
        let value = match n.kind() {
            // `x.w = v` and `w = v` where they run for every object (a class or module
            // body, a constructor), `x["w"] = v` anywhere. In another method it is a
            // setter, which a test names (`setters_of` finds it).
            "assignment" | "augmented_assignment" if at_row => {
                let left = n.child_by_field_name("left");
                let target = left.filter(|l| match l.kind() {
                    "attribute" => {
                        l.child_by_field_name("attribute").is_some_and(named)
                            && runs_unasked(n, src)
                    }
                    "subscript" => l.child_by_field_name("subscript").is_some_and(quoted),
                    "identifier" => named(*l) && runs_unasked(n, src),
                    _ => false,
                });
                target.map(|_| (innermost_value(n), n.kind() == "augmented_assignment"))
            }
            "keyword_argument" if n.child_by_field_name("name").is_some_and(named) => {
                n.child_by_field_name("value").map(|v| (Some(v), false))
            }
            "default_parameter" | "typed_default_parameter"
                if n.child_by_field_name("name").is_some_and(named) =>
            {
                // A default passes on nothing: only its own value counts.
                if let Some(v) = n.child_by_field_name("value")
                    && !off(text(v, src))
                {
                    return true;
                }
                None
            }
            "pair" if n.child_by_field_name("key").is_some_and(quoted) => {
                n.child_by_field_name("value").map(|v| (Some(v), false))
            }
            // `kwargs.setdefault("w", v)`, `setattr(x, "w", v)`, `d.get("w", v)`.
            "argument_list" => {
                let mut c = n.walk();
                let args: Vec<Node> = n.named_children(&mut c).collect();
                args.iter()
                    .position(|a| quoted(*a))
                    .and_then(|k| args.get(k + 1))
                    .filter(|v| v.kind() != "keyword_argument")
                    .map(|v| (Some(*v), false))
            }
            _ => None,
        };
        if let Some((v, augmented)) = value {
            if augmented {
                return true;
            }
            if let Some(v) = v
                && value_turns_on(f, v, w)
            {
                return true;
            }
        }
        let mut c = n.walk();
        stack.extend(n.named_children(&mut c));
    }
    false
}

/// `if __name__ == "__main__":`, a module's demo: it runs only as a script.
fn main_block(n: Node, src: &str) -> bool {
    n.kind() == "if_statement"
        && n.child_by_field_name("condition").is_some_and(|c| {
            matches!(
                text(c, src).split_whitespace().collect::<String>().as_str(),
                "__name__==\"__main__\"" | "__name__=='__main__'"
            )
        })
}

/// Whether the code at `n` runs with no call a test names: a class or module body, a
/// special method (`__init__`, `__enter__`, `__iter__`: Python calls them), a property.
fn runs_unasked(n: Node, src: &str) -> bool {
    let mut cur = n.up();
    while let Some(p) = cur {
        match p.kind() {
            "function_definition" => {
                let name = p.child_by_field_name("name").map_or("", |x| text(x, src));
                return (name.len() > 4 && name.starts_with("__") && name.ends_with("__"))
                    || super::decorator_names(p, src)
                        .iter()
                        .any(|d| matches!(d.as_str(), "property" | "cached_property" | "setter"));
            }
            "lambda" => return false,
            "class_definition" => return true,
            _ => cur = p.up(),
        }
    }
    true
}

/// The value at the end of `a = b = v`.
fn innermost_value(n: Node) -> Option<Node> {
    let mut v = n.child_by_field_name("right")?;
    while v.kind() == "assignment" {
        v = v.child_by_field_name("right")?;
    }
    Some(v)
}

/// The same setting read from elsewhere: `w` itself (passed on), `self.w`, `parent.w`
/// (`"w": self.w`, `w = parent.w`).
fn copied(f: &PyFile, v: Node, w: &str) -> bool {
    let same = |x: Node| text(x, &f.src).trim_start_matches('_') == w.trim_start_matches('_');
    match v.kind() {
        "identifier" => same(v),
        "attribute" => v.child_by_field_name("attribute").is_some_and(same),
        _ => false,
    }
}

/// Whether a value the library gives `w` can be on: not off, and not `w` passed on
/// from a function that never gives `w` an on value itself.
fn value_turns_on(f: &PyFile, v: Node, w: &str) -> bool {
    let src = &f.src;
    let t = text(v, src);
    if off(t) {
        return false;
    }
    if !copied(f, v, w) {
        return true;
    }
    if v.kind() == "attribute" {
        return false;
    }
    // Passed on: the function's own assignments of that name decide.
    let mut cur = v.up();
    while let Some(p) = cur {
        if p.kind() == "function_definition" {
            let Some(body) = p.child_by_field_name("body") else {
                return false;
            };
            let mut stack = vec![body];
            while let Some(n) = stack.pop() {
                if matches!(
                    n.kind(),
                    "function_definition" | "class_definition" | "lambda"
                ) {
                    continue;
                }
                if matches!(n.kind(), "assignment" | "augmented_assignment")
                    && n.child_by_field_name("left")
                        .is_some_and(|l| l.kind() == "identifier" && text(l, src) == t)
                    && (n.kind() == "augmented_assignment"
                        || innermost_value(n)
                            .is_some_and(|x| !off(text(x, src)) && !copied(f, x, w)))
                {
                    return true;
                }
                let mut c = n.walk();
                stack.extend(n.named_children(&mut c));
            }
            return false;
        }
        cur = p.up();
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(g: &str) -> Vec<String> {
        set_words(g).into_iter().map(|(w, ..)| w).collect()
    }

    #[test]
    fn set_words_read_python_guards() {
        assert_eq!(words("unless c.term is None"), ["term"]);
        assert_eq!(words("if c.term"), ["term"]);
        assert_eq!(words("if c.term is not None"), ["term"]);
        assert_eq!(words("else of if not self.epilog"), ["epilog"]);
        assert_eq!(words("else of if self.epilog is None"), ["epilog"]);
        assert_eq!(words("self.ctx is not None and"), ["ctx"]);
        assert_eq!(
            words("if self.prompt is not None and not ctx.resilient_parsing"),
            ["prompt"]
        );
        assert_eq!(
            words("unless not help_option_names or not self.add_help_option"),
            ["help_option_names", "add_help_option"]
        );
        assert_eq!(
            set_words("if enabled"),
            [("enabled".to_string(), true, false)]
        );
        assert_eq!(
            set_words("if self.include(label)"),
            [("include".to_string(), false, true)]
        );
        // Nothing a test can name: a negation on the need side, a comparison, `in`,
        // either side of an `or`, an `and` under a negation, a loop.
        assert!(words("if not self.chain").is_empty());
        assert!(words("unless self.is_bool_flag").is_empty());
        assert!(words("if c.term is None").is_empty());
        assert!(words("if exit_code != 0").is_empty());
        assert!(
            words("unless \"--\" not in args and _start_of_option(ctx, incomplete)").is_empty()
        );
        assert!(words("if self.name == \"-\"").is_empty());
        assert!(words("if a.x or b.y").is_empty());
        assert!(words("unless not args and self.no_args_is_help").is_empty());
        assert!(words("for x in self.items").is_empty());
        assert!(words("match x => case Foo()").is_empty());
        assert!(words("as a value: x = c.term").is_empty());
    }

    #[test]
    fn a_body_sets_by_keyword_attribute_key_and_flag() {
        for (body, w) in [
            ("mid(Cfg(term=1))", "term"),
            ("c.term = 2", "term"),
            ("@click.command(epilog=\"x\")", "epilog"),
            ("Cfg(**{\"term\": True})", "term"),
            ("monkeypatch.setattr(c, \"term\", 1)", "term"),
            ("d[\"term\"] = 1", "term"),
            ("runner.invoke(cli, [\"--show-default\"])", "show_default"),
            ("self.term = term", "term"),
            ("c.term: int = 1", "term"),
            ("Cfg(1)", "Cfg"),
        ] {
            assert!(sets_word(body, w), "{body} sets {w}");
        }
        for (body, w) in [
            ("mid(Cfg(term=None))", "term"),
            ("mid(Cfg())", "Cfg"),
            ("c.term = None", "term"),
            ("c.term = False", "term"),
            ("c.term = []", "term"),
            ("x = Cfg(term=term)", "term"),
            ("c.term = other.term", "term"),
            ("if c.term == 1:", "term"),
            ("c.terms = 1", "term"),
            ("def term(self, t):", "term"),
            ("{\"term\": None}", "term"),
            ("getattr(c, \"term\", None)", "term"),
        ] {
            assert!(!sets_word(body, w), "{body} does not set {w}");
        }
    }

    #[test]
    fn a_call_passes_by_keyword_or_position() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("a.py"),
            "mid(c, term=x.term)\nmid(c.term, 2)\nCfg.mid(obj, c.term)\nmid(*args)\nmid(\n    c,\n    c.term,\n)\n",
        )
        .unwrap();
        let r = dir.path();
        let arg = |line, i, param, has_self| {
            PY_SETTINGS.call_arg(r, "a.py", line, "mid", (i, param), has_self)
        };
        assert_eq!(arg(1, 1, "term", false).as_deref(), Some("x.term"));
        assert_eq!(arg(2, 0, "term", false).as_deref(), Some("c.term"));
        assert_eq!(arg(3, 0, "term", true).as_deref(), Some("c.term"));
        assert_eq!(arg(4, 0, "term", false), None);
        assert_eq!(arg(5, 1, "term", false).as_deref(), Some("c.term"));
        assert_eq!(
            PY_SETTINGS.passed_name("x.term"),
            Some(("term".to_string(), false))
        );
        assert_eq!(
            PY_SETTINGS.passed_name("term"),
            Some(("term".to_string(), true))
        );
        assert_eq!(PY_SETTINGS.passed_name("not x.term"), None);
        assert_eq!(PY_SETTINGS.passed_name("x.term == 1"), None);
        assert_eq!(PY_SETTINGS.passed_name("True"), None);
        assert_eq!(PY_SETTINGS.passed_name("f(x)"), None);
    }

    #[test]
    fn the_library_can_turn_a_word_on() {
        let dir = tempfile::tempdir().unwrap();
        let src = "class Cmd:\n\
                   \x20   hidden = False\n\
                   \x20   chain = True\n\
                   \x20   def __init__(self, epilog=None, add_help=True, name=None, no_args=None, norm=None, parent=None):\n\
                   \x20       self.epilog = epilog\n\
                   \x20       self.name = name or \"cli\"\n\
                   \x20       if no_args is None:\n\
                   \x20           no_args = not name\n\
                   \x20       self.no_args = no_args\n\
                   \x20       if norm is None and parent is not None:\n\
                   \x20           norm = parent.norm\n\
                   \x20       self.norm = norm\n\
                   \x20   def to_dict(self):\n\
                   \x20       return {\"epilog\": self.epilog}\n\
                   \x20   def result_callback(self):\n\
                   \x20       def decorator(f):\n\
                   \x20           self.result = f\n\
                   \x20       return decorator\n\
                   \x20   @property\n\
                   \x20   def size(self):\n\
                   \x20       self.cached = compute()\n\
                   \n\
                   def command(f):\n\
                   \x20   return Cmd(callback=f)\n\
                   \n\
                   def password(**kwargs):\n\
                   \x20   kwargs.setdefault(\"prompt\", True)\n\
                   \x20   kwargs.setdefault(\"hide\", None)\n\
                   \n\
                   if __name__ == \"__main__\":\n\
                   \x20   Cmd(hidden=True)\n";
        std::fs::write(dir.path().join("a.py"), src).unwrap();
        let r = dir.path();
        let rows = |w: &str| -> Vec<(String, usize)> {
            src.lines()
                .enumerate()
                .filter(|(_, l)| word::names(l, w))
                .map(|(i, _)| ("a.py".to_string(), i + 1))
                .collect()
        };
        let on = |w: &str| PY_SETTINGS.on_unset(r, w, &rows);
        assert!(!on("epilog"), "stored from its own parameter, default None");
        assert!(!on("hidden"), "a class attribute that is off, a demo block");
        assert!(on("chain"), "a class attribute that is on");
        assert!(on("add_help"), "a default that is on");
        assert!(on("name"), "a value the library computes");
        assert!(
            on("no_args"),
            "passed on after the function gives it a value"
        );
        assert!(on("callback"), "a decorator gives it the function");
        assert!(on("prompt"), "setdefault with an on value");
        assert!(!on("hide"), "setdefault with an off value");
        assert!(!on("norm"), "a copy of the parent's value");
        assert!(!on("result"), "set in a method: a setter a test names");
        assert!(on("cached"), "a property: Python calls it");
        // The examples set their own settings; no test runs them through the library.
        std::fs::create_dir(r.join("examples")).unwrap();
        std::fs::write(r.join("examples/x.py"), "@command(hidden=True)\n").unwrap();
        let with_example = |w: &str| -> Vec<(String, usize)> {
            let mut v = rows(w);
            v.push(("examples/x.py".to_string(), 1));
            v
        };
        assert!(!PY_SETTINGS.on_unset(r, "hidden", &with_example));
        // The setter a caller names: the method, not its inner function.
        assert_eq!(
            PY_SETTINGS.setter_at(r, "a.py", "decorator".to_string(), 16),
            ("result_callback".to_string(), 15)
        );
    }

    #[test]
    fn a_function_reads_its_parameters_and_one_expression() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("a.py"),
            "class C:\n\
             \x20   def m(self, a, b=1):\n\
             \x20       x = 1\n\
             \x20       x = self.cfg.term\n\
             \x20       return a\n\
             \x20   @staticmethod\n\
             \x20   def s(a):\n\
             \x20       pass\n\
             \x20   @property\n\
             \x20   def on(self):\n\
             \x20       \"\"\"Whether it is on.\"\"\"\n\
             \x20       return self._term is not None\n\
             def f(a, *rest):\n\
             \x20   pass\n",
        )
        .unwrap();
        let r = dir.path();
        let s = &PY_SETTINGS;
        assert_eq!(
            s.fn_params(r, "a.py", 2),
            Some((true, vec!["a".to_string(), "b".to_string()]))
        );
        assert_eq!(
            s.fn_params(r, "a.py", 7),
            Some((false, vec!["a".to_string()]))
        );
        assert_eq!(
            s.fn_params(r, "a.py", 13),
            Some((false, vec!["a".to_string(), "rest".to_string()]))
        );
        assert_eq!(s.owner_of(r, "a.py", 2).as_deref(), Some("C"));
        assert_eq!(s.owner_of(r, "a.py", 13), None);
        assert_eq!(
            s.let_value(r, "a.py", 2, 5, "x").as_deref(),
            Some("self.cfg.term")
        );
        assert_eq!(
            s.fn_expr(r, "a.py", "on").as_deref(),
            Some("self._term is not None")
        );
        assert_eq!(s.fn_expr(r, "a.py", "m"), None);
        assert_eq!(s.setter_name(Some("C"), "__init__", true), "C");
        assert_eq!(s.setter_name(Some("Live"), "__enter__", true), "Live");
        assert_eq!(s.setter_name(Some("C"), "s", false), "C.s");
        assert_eq!(s.setter_name(Some("C"), "m", true), "m");
        assert!(s.on_self("        self.term = term", "term", true));
        assert!(s.on_self("        super().__init__(term=1)", "term", true));
        assert!(!s.on_self("        other.term = 1", "term", true));
        assert!(s.line_sets("    def on(self): self.term = True", "term"));
        assert!(!s.line_sets("    def f(self, term=True):", "term"));
        assert!(!s.line_sets("        if self.term:", "term"));
    }
}
