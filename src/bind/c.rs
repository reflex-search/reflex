//! The C spec: L1 from the C table, L2 (`--at`: the uses of one function) from C's
//! linkage rules, L3 (the tests walk) (`.context/MULTI_LANGUAGE_PLAN.md`, step 6f).
//!
//! A use is the one the compiler and the linker would resolve:
//! - A function with internal linkage (`static`, or after a `static` prototype in its
//!   file) defined in a `.c` file: a bare `f` in that file. One defined in a header
//!   (`static inline`): a bare `f` in any file that defines no `f` of its own.
//! - An external function: a bare `f` in any file that neither defines `f` nor declares
//!   a `static f`. With several external definitions (one per program: each example's
//!   `main`), a file that defines none of them: `possible`.
//! - `f` in a `#define` body: as a bare `f` in the macro's file (the macro calls it
//!   where it is expanded).
//! - A prototype (`int f(void);`): a use that calls nothing (`import`), as a bare `f`.
//! - Never: a struct field (`s.f`, `s->f`, `.f = …`), another function's definition, a
//!   variable or parameter named `f` and the uses in its scope, a macro named `f`,
//!   `#ifdef f` / `defined(f)`.
//! - A C++ file: a bare `f` (not after `.`, `->` or `X::`) is `possible`.
//!
//! The walk goes up from each use's function. A use that stores `f` (`cb->f = f`, a
//! `{ .f = f }` initializer) runs nothing there: the walk does not go up from it.

use crate::bind::cut::Cut;
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::rc::Rc;

use super::up::{Climb, Indexed, ParseIndexed};
use anyhow::{Result, bail};
use tree_sitter::{Node, Parser};

use super::Spec;
use super::model::*;
use super::table;
use crate::models::Language;

pub(crate) struct CSpec;
pub(crate) static C: CSpec = CSpec;

/// One parsed C file.
struct CFile {
    src: String,
    tree: Indexed,
    stamp: (u64, u128),
    /// The byte where each line starts.
    starts: Vec<usize>,
    /// What the file says about each function name it defines or declares `static`.
    names: HashMap<String, Named>,
}

/// What a file says about the functions named `name`.
#[derive(Default, Clone)]
struct Named {
    /// Lines (1-based) of the function definitions named `name`, with `static`.
    defs: Vec<(usize, bool)>,
    /// A `static` prototype or definition of `name`.
    internal: bool,
}

/// The parsed files of one root (a walk binds dozens of functions of the same files).
struct Cx {
    root: PathBuf,
    parser: RefCell<Parser>,
    files: RefCell<HashMap<String, Option<Rc<CFile>>>>,
}

/// Most files a cached [`Cx`] keeps before the next call starts a new one.
const CX_FILES: usize = 4000;

thread_local! {
    static C_CX: RefCell<Option<Rc<Cx>>> = const { RefCell::new(None) };
}

fn stamp(p: &Path) -> Option<(u64, u128)> {
    let m = std::fs::metadata(p).ok()?;
    let t = m
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok());
    Some((m.len(), t.map_or(0, |d| d.as_nanos())))
}

fn shared_cx(root: &Path) -> Result<Rc<Cx>> {
    let kept = C_CX
        .with(|c| c.borrow().clone())
        .filter(|cx| cx.root == root && cx.files.borrow().len() <= CX_FILES);
    if let Some(cx) = kept {
        return Ok(cx);
    }
    let mut parser = Parser::new();
    parser.set_language(&tree_sitter_c::LANGUAGE.into())?;
    let cx = Rc::new(Cx {
        root: root.to_path_buf(),
        parser: RefCell::new(parser),
        files: RefCell::new(HashMap::new()),
    });
    C_CX.with(|c| *c.borrow_mut() = Some(cx.clone()));
    Ok(cx)
}

impl Cx {
    /// The parsed file, read again when its size or mtime changed. None for a file of
    /// another language (a C++ header too: [`is_c`]).
    fn file(&self, path: &str) -> Option<Rc<CFile>> {
        let full = self.root.join(path);
        let st = stamp(&full)?;
        if let Some(Some(f)) = self.files.borrow().get(path)
            && f.stamp == st
        {
            return Some(f.clone());
        }
        let src = is_c(&self.root, path)
            .then(|| std::fs::read_to_string(&full).ok())
            .flatten();
        let f = src.and_then(|src| {
            let tree = self.parser.borrow_mut().parse_indexed(&src)?;
            let starts = std::iter::once(0)
                .chain(src.match_indices('\n').map(|(i, _)| i + 1))
                .collect();
            let names = all_named(&tree, &src);
            Some(Rc::new(CFile {
                src,
                tree,
                stamp: st,
                starts,
                names,
            }))
        });
        self.files.borrow_mut().insert(path.to_string(), f.clone());
        f
    }
}

fn is_c(root: &Path, p: &str) -> bool {
    crate::bind::lang_of(root, p) == Language::C
}

fn is_cpp(root: &Path, p: &str) -> bool {
    crate::bind::lang_of(root, p) == Language::Cpp
}

fn text<'s>(n: Node, src: &'s str) -> &'s str {
    src.cut(n.byte_range())
}

/// The innermost name of a declarator (`*f(void)` → `f`).
fn declarator_name(mut d: Node) -> Option<Node> {
    loop {
        match d.kind() {
            "identifier" => return Some(d),
            "parenthesized_declarator" | "attributed_declarator" => d = d.named_child(0)?,
            _ => d = d.child_by_field_name("declarator")?,
        }
    }
}

/// Whether the declarator's name is held directly by a function declarator (a function,
/// not a pointer to one: `int (*f)(void)` is a variable).
fn declares_function(d: Node) -> bool {
    let Some(id) = declarator_name(d) else {
        return false;
    };
    id.up().is_some_and(|p| p.kind() == "function_declarator")
}

fn has_static(n: Node, src: &str) -> bool {
    let mut c = n.walk();
    n.children(&mut c)
        .any(|x| x.kind() == "storage_class_specifier" && text(x, src) == "static")
}

/// The declaration (function definition, declaration, parameter, field, typedef) whose
/// declarator `id` is the name of, with whether a function declarator holds `id`
/// directly. None: `id` is a use.
fn declared_by(id: Node) -> Option<(Node, bool)> {
    let func = id.up().is_some_and(|p| p.kind() == "function_declarator");
    let mut n = id;
    loop {
        let p = n.up()?;
        match p.kind() {
            "function_declarator"
            | "pointer_declarator"
            | "array_declarator"
            | "init_declarator" => {
                if p.child_by_field_name("declarator") != Some(n) {
                    return None;
                }
            }
            "parenthesized_declarator" | "attributed_declarator" => {}
            "function_definition"
            | "declaration"
            | "parameter_declaration"
            | "field_declaration"
            | "type_definition" => {
                let mut c = p.walk();
                let is_decl = p
                    .children_by_field_name("declarator", &mut c)
                    .any(|d| d == n);
                return is_decl.then_some((p, func));
            }
            _ => return None,
        }
        n = p;
    }
}

/// `decl` (a declaration) declares a variable (not a function) named `name`.
fn declares_var(decl: Node, src: &str, name: &str) -> bool {
    let mut c = decl.walk();
    decl.children_by_field_name("declarator", &mut c).any(|d| {
        declarator_name(d).is_some_and(|id| text(id, src) == name) && !declares_function(d)
    })
}

/// A variable or parameter named `name` is in scope at `id`.
fn shadowed(id: Node, src: &str, name: &str) -> bool {
    let pos = id.start_byte();
    let mut n = id;
    while let Some(p) = n.up() {
        match p.kind() {
            "compound_statement" => {
                let mut c = p.walk();
                if p.named_children(&mut c).any(|s| {
                    s.end_byte() <= pos && s.kind() == "declaration" && declares_var(s, src, name)
                }) {
                    return true;
                }
            }
            "for_statement" => {
                if let Some(i) = p.child_by_field_name("initializer")
                    && i.kind() == "declaration"
                    && declares_var(i, src, name)
                {
                    return true;
                }
            }
            "function_definition" => {
                if let Some(fd) = p
                    .child_by_field_name("declarator")
                    .and_then(declarator_name)
                    .and_then(|x| x.up())
                    && let Some(ps) = fd.child_by_field_name("parameters")
                {
                    let mut c = ps.walk();
                    if ps.named_children(&mut c).any(|q| {
                        q.kind() == "parameter_declaration"
                            && q.child_by_field_name("declarator")
                                .and_then(declarator_name)
                                .is_some_and(|x| text(x, src) == name)
                    }) {
                        return true;
                    }
                }
            }
            "translation_unit" => {
                let mut c = p.walk();
                return p
                    .named_children(&mut c)
                    .any(|s| s.kind() == "declaration" && declares_var(s, src, name));
            }
            _ => {}
        }
        n = p;
    }
    false
}

/// The function definitions named `name` in `f`, and whether `f` gives `name` internal
/// linkage.
fn named(f: &CFile, name: &str) -> Named {
    f.names.get(name).cloned().unwrap_or_default()
}

/// [`named`] for every function name a file defines or declares `static`.
fn all_named(tree: &Indexed, src: &str) -> HashMap<String, Named> {
    let mut out: HashMap<String, Named> = HashMap::new();
    let mut stack = vec![tree.root_node()];
    while let Some(n) = stack.pop() {
        match n.kind() {
            "function_definition" => {
                if let Some(id) = n
                    .child_by_field_name("declarator")
                    .and_then(declarator_name)
                {
                    let st = has_static(n, src);
                    let e = out.entry(text(id, src).to_string()).or_default();
                    e.defs.push((id.start_position().row + 1, st));
                    e.internal |= st;
                }
                continue;
            }
            "declaration" => {
                if has_static(n, src) {
                    let mut c = n.walk();
                    for d in n.children_by_field_name("declarator", &mut c) {
                        if declares_function(d)
                            && let Some(id) = declarator_name(d)
                        {
                            out.entry(text(id, src).to_string()).or_default().internal = true;
                        }
                    }
                }
                continue;
            }
            _ => {}
        }
        let mut c = n.walk();
        stack.extend(n.named_children(&mut c));
    }
    out
}

/// The byte of each whole-word `name` on 1-based `line` (`starts`: each line's byte).
fn words_on_line(src: &str, starts: &[usize], line: usize, name: &str) -> Vec<usize> {
    let Some(&start) = line.checked_sub(1).and_then(|i| starts.get(i)) else {
        return Vec::new();
    };
    if start >= src.len() {
        return Vec::new();
    }
    let row = src.cut(start..).split('\n').next().unwrap_or("");
    let b = row.as_bytes();
    let is_word = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    row.match_indices(name)
        .filter(|(s, _)| {
            let e = s + name.len();
            (*s == 0 || !is_word(b[s - 1])) && (e >= b.len() || !is_word(b[e]))
        })
        .map(|(s, _)| start + s)
        .collect()
}

/// What one whole-word `name` at byte `at` of a C file is.
enum Occ {
    /// A call or a value use; `stored`: the value goes into a field, an array or an
    /// initializer list.
    Use { stored: bool },
    /// In a `#define` body.
    Macro,
    /// A prototype.
    Prototype,
    /// A function definition, on its name line.
    Definition,
    /// Anything else: a field, a variable, a local in scope, a macro name, a comment.
    Other,
}

fn occurrence(f: &CFile, at: usize, name: &str) -> Occ {
    let Some(n) = f
        .tree
        .root_node()
        .descendant_for_byte_range(at, at + name.len())
    else {
        return Occ::Other;
    };
    match n.kind() {
        "identifier" => {}
        "preproc_arg" => {
            // A function-like macro whose parameter is `name` uses its argument.
            let params = n
                .up()
                .filter(|p| p.kind() == "preproc_function_def")
                .and_then(|p| p.child_by_field_name("parameters"));
            if let Some(ps) = params {
                let mut c = ps.walk();
                if ps.named_children(&mut c).any(|x| text(x, &f.src) == name) {
                    return Occ::Other;
                }
            }
            return Occ::Macro;
        }
        _ => return Occ::Other,
    }
    if let Some(p) = n.up()
        && (matches!(
            p.kind(),
            "preproc_defined" | "preproc_def" | "preproc_function_def"
        ) || (matches!(p.kind(), "preproc_ifdef") && p.child_by_field_name("name") == Some(n)))
    {
        return Occ::Other;
    }
    if let Some((decl, func)) = declared_by(n) {
        return match (decl.kind(), func) {
            ("function_definition", true) => Occ::Definition,
            ("declaration", true) => Occ::Prototype,
            _ => Occ::Other,
        };
    }
    if shadowed(n, &f.src, name) {
        return Occ::Other;
    }
    Occ::Use {
        stored: stored_value(n),
    }
}

/// `id` (a value) goes into a field, an array element or an initializer list, where
/// nothing calls it.
fn stored_value(id: Node) -> bool {
    let mut n = id;
    while let Some(p) = n.up() {
        match p.kind() {
            "parenthesized_expression" | "cast_expression" => n = p,
            "pointer_expression" => n = p, // `&f`
            "assignment_expression" => {
                return p.child_by_field_name("right") == Some(n)
                    && p.child_by_field_name("left").is_some_and(|l| {
                        matches!(l.kind(), "field_expression" | "subscript_expression")
                    });
            }
            "initializer_list" => return true,
            "initializer_pair" => return p.child_by_field_name("value") == Some(n),
            _ => return false,
        }
    }
    false
}

/// The definition of `name` on `at_line` of `f`: its node and `static`.
fn find_target<'t>(f: &'t CFile, name: &str, at_line: usize) -> Option<(Node<'t>, bool)> {
    let mut stack = vec![f.tree.root_node()];
    while let Some(n) = stack.pop() {
        if n.kind() == "function_definition" {
            if let Some(id) = n
                .child_by_field_name("declarator")
                .and_then(declarator_name)
                && text(id, &f.src) == name
                && id.start_position().row + 1 == at_line
            {
                return Some((n, has_static(n, &f.src)));
            }
            continue;
        }
        let mut c = n.walk();
        stack.extend(n.named_children(&mut c));
    }
    None
}

/// A C++ line: `name` not after `.`, `->` or `X::`.
fn cpp_bare(src_line: &str, name: &str) -> bool {
    let b = src_line.as_bytes();
    let is_word = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    src_line.match_indices(name).any(|(s, _)| {
        let e = s + name.len();
        if (s > 0 && is_word(b[s - 1])) || (e < b.len() && is_word(b[e])) {
            return false;
        }
        let before = src_line.cut(..s).trim_end();
        !(before.ends_with('.')
            || before.ends_with("->")
            || (before.ends_with("::") && before.cut(..before.len() - 2).ends_with(is_word_char)))
    })
}

fn is_word_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// Conditions kept around the innermost one, and early exits per use.
const OUTER_GUARDS: usize = 3;
const EXIT_GUARDS: usize = 3;

/// A node's text on one line, at most 100 characters.
fn flat(x: Node, src: &str) -> String {
    let t = text(x, src)
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if t.chars().count() > 100 {
        format!("{}…", t.chars().take(100).collect::<String>())
    } else {
        t
    }
}

/// A condition without its parentheses.
fn bare_cond(c: Node) -> Node {
    if c.kind() == "parenthesized_expression"
        && let Some(x) = c.named_child(0)
    {
        x
    } else {
        c
    }
}

/// The guard of a use (`go::guard_of` in C's syntax): the innermost `if` / `while` /
/// `for` condition, `switch … case`, `?:` or `&&` / `||` left side around it, the early
/// exits before it in each enclosing block (`if (C) return …;` → `unless C`), and up to
/// [`OUTER_GUARDS`] conditions around the innermost one. A `case` counts like an `if`:
/// C dispatches on a frame type or a parser state with `switch` (nghttp2's
/// `session_mem_recv`).
fn guard_of(n: Node, src: &str) -> (GuardParts, Vec<Guard>) {
    let mut cond: Option<Guard> = None;
    let mut exits: Vec<Guard> = Vec::new();
    let mut outer: Vec<Guard> = Vec::new();
    let push = |g: Guard, cond: &mut Option<Guard>, outer: &mut Vec<Guard>| {
        if cond.is_none() {
            *cond = Some(g);
        } else if outer.len() < OUTER_GUARDS {
            outer.push(g);
        }
    };
    let row = |x: Node| x.start_position().row + 1;
    // Not a call: the function is a value (a callback), and runs where it is called.
    let called = n.up().is_some_and(|p| {
        p.kind() == "call_expression" && p.child_by_field_name("function") == Some(n)
    });
    if !called {
        let mut up = n.up();
        while let Some(u) = up {
            match u.kind() {
                "assignment_expression"
                | "init_declarator"
                | "initializer_pair"
                | "initializer_list"
                | "return_statement" => {
                    cond = Some((row(u), format!("as a value: {}", flat(u, src))));
                    break;
                }
                "argument_list" => {
                    let call = u.up().unwrap_or(u);
                    cond = Some((row(u), format!("passed as a value: {}", flat(call, src))));
                    break;
                }
                "compound_statement"
                | "function_definition"
                | "expression_statement"
                | "declaration" => break,
                _ => up = u.up(),
            }
        }
    }
    let mut prev = n;
    let mut cur = n.up();
    while let Some(c) = cur {
        let full = cond.is_some() && outer.len() >= OUTER_GUARDS;
        match c.kind() {
            "function_definition" => break,
            "if_statement" if !full => {
                if let Some(cn) = c.child_by_field_name("condition")
                    && cn != prev
                {
                    let els = if c.child_by_field_name("alternative") == Some(prev) {
                        "else of "
                    } else {
                        ""
                    };
                    push(
                        (row(cn), format!("{els}if {}", flat(bare_cond(cn), src))),
                        &mut cond,
                        &mut outer,
                    );
                }
            }
            "while_statement" | "do_statement" | "for_statement" if !full => {
                if c.child_by_field_name("body") == Some(prev)
                    && let Some(cn) = c.child_by_field_name("condition")
                {
                    let kw = if c.kind() == "for_statement" {
                        "for"
                    } else {
                        "while"
                    };
                    push(
                        (row(cn), format!("{kw} {}", flat(bare_cond(cn), src))),
                        &mut cond,
                        &mut outer,
                    );
                }
            }
            "conditional_expression" if !full => {
                if let Some(cn) = c.child_by_field_name("condition")
                    && cn != prev
                {
                    let els = if c.child_by_field_name("alternative") == Some(prev) {
                        "else of "
                    } else {
                        ""
                    };
                    push(
                        (row(cn), format!("{els}if {}", flat(bare_cond(cn), src))),
                        &mut cond,
                        &mut outer,
                    );
                }
            }
            "case_statement" if !full => {
                let value = c.child_by_field_name("value");
                // The use is in the label (`case F():`), not under it.
                if value != Some(prev) {
                    let on = c
                        .up()
                        .and_then(|b| b.up())
                        .filter(|s| s.kind() == "switch_statement")
                        .and_then(|s| s.child_by_field_name("condition"))
                        .map(|v| format!("switch {}", flat(bare_cond(v), src)))
                        .unwrap_or_else(|| "switch".to_string());
                    let pat = value.map_or("default".to_string(), |v| flat(v, src));
                    push(
                        (row(c), format!("{on} => case {pat}")),
                        &mut cond,
                        &mut outer,
                    );
                }
            }
            "binary_expression" if cond.is_none() => {
                let op = c.child_by_field_name("operator").map(|o| text(o, src));
                if let Some(op @ ("&&" | "||")) = op
                    && c.child_by_field_name("right") == Some(prev)
                    && let Some(left) = c.child_by_field_name("left")
                {
                    cond = Some((row(left), format!("{} {op}", flat(left, src))));
                }
            }
            _ => {}
        }
        if matches!(c.kind(), "compound_statement" | "case_statement") {
            let mut s = prev.prev_named_sib();
            while let Some(x) = s
                && exits.len() < EXIT_GUARDS
            {
                if let Some(g) = exit_guard(x, src) {
                    exits.push(g);
                }
                s = x.prev_named_sib();
            }
        }
        prev = c;
        cur = c.up();
    }
    ((cond, exits), outer)
}

/// The guard an early exit before a line sets: `if (C) return …;` → `unless C`
/// (`if (!C)` → `if C`). `return`, `continue`, `break`, `goto`, `abort()`, `exit(…)`
/// exit.
fn exit_guard(x: Node, src: &str) -> Option<Guard> {
    if x.kind() != "if_statement" || x.child_by_field_name("alternative").is_some() {
        return None;
    }
    let body = x.child_by_field_name("consequence")?;
    let last = if body.kind() == "compound_statement" {
        let mut k = body.walk();
        body.named_children(&mut k)
            .filter(|c| c.kind() != "comment")
            .last()?
    } else {
        body
    };
    let exits = match last.kind() {
        "return_statement" | "continue_statement" | "break_statement" | "goto_statement" => true,
        "expression_statement" => last
            .named_child(0)
            .filter(|e| e.kind() == "call_expression")
            .and_then(|e| e.child_by_field_name("function"))
            .is_some_and(|f| matches!(text(f, src), "abort" | "exit" | "_exit")),
        _ => false,
    };
    if !exits {
        return None;
    }
    let c = bare_cond(x.child_by_field_name("condition")?);
    let g = match (
        c.kind(),
        c.child_by_field_name("operator").map(|o| text(o, src)),
    ) {
        ("unary_expression", Some("!")) => {
            format!("if {}", flat(c.child_by_field_name("argument")?, src))
        }
        _ => format!("unless {}", flat(c, src)),
    };
    Some((c.start_position().row + 1, g))
}

/// The function definition whose name is on 1-based `line`.
fn fn_at_line(f: &CFile, line: usize) -> Option<Node<'_>> {
    let mut stack = vec![f.tree.root_node()];
    while let Some(n) = stack.pop() {
        if n.start_position().row + 1 > line || n.end_position().row + 1 < line {
            continue;
        }
        if n.kind() == "function_definition" {
            let id = n
                .child_by_field_name("declarator")
                .and_then(declarator_name)?;
            return (id.start_position().row + 1 == line).then_some(n);
        }
        let mut c = n.walk();
        stack.extend(n.named_children(&mut c));
    }
    None
}

impl Spec for CSpec {
    fn language(&self) -> Language {
        Language::C
    }

    fn enclosing_fns(&self, root: &Path, name: &str, lines: &[(String, usize)]) -> Vec<LineFn> {
        table::C.enclosing_fns(root, name, lines)
    }

    fn in_test_code(&self, root: &Path, lines: &[(String, usize)]) -> Vec<bool> {
        table::C.in_test_code(root, lines)
    }

    fn bodies_name(&self, root: &Path, lines: &[(String, usize)], words: &[String]) -> Vec<bool> {
        table::C.bodies_name(root, lines, words)
    }

    fn bodies_name_groups(
        &self,
        root: &Path,
        lines: &[(String, usize)],
        groups: &[Vec<String>],
    ) -> Vec<u64> {
        table::C.bodies_name_groups(root, lines, groups)
    }

    fn guard_parts_outer(
        &self,
        root: &Path,
        name: &str,
        lines: &[(String, usize)],
    ) -> Vec<(GuardParts, Vec<Guard>)> {
        let Ok(cx) = shared_cx(root) else {
            return vec![Default::default(); lines.len()];
        };
        lines
            .iter()
            .map(|(p, line)| {
                let f = is_c(root, p).then(|| cx.file(p)).flatten();
                f.and_then(|f| {
                    words_on_line(&f.src, &f.starts, *line, name)
                        .into_iter()
                        .find_map(|b| {
                            let n = f
                                .tree
                                .root_node()
                                .descendant_for_byte_range(b, b + name.len())?;
                            (n.kind() == "identifier").then(|| guard_of(n, &f.src))
                        })
                })
                .unwrap_or_default()
            })
            .collect()
    }

    /// The parameters and locals of the function named on `path:line`.
    fn bound_names(&self, root: &Path, path: &str, line: usize) -> HashSet<String> {
        let mut out = HashSet::new();
        let Ok(cx) = shared_cx(root) else {
            return out;
        };
        let Some(f) = cx.file(path) else {
            return out;
        };
        let Some(func) = fn_at_line(&f, line) else {
            return out;
        };
        let mut stack = vec![func];
        while let Some(n) = stack.pop() {
            match n.kind() {
                "parameter_declaration" | "declaration" => {
                    let mut c = n.walk();
                    for d in n.children_by_field_name("declarator", &mut c) {
                        if !declares_function(d)
                            && let Some(id) = declarator_name(d)
                        {
                            out.insert(text(id, &f.src).to_string());
                        }
                    }
                }
                _ => {}
            }
            let mut c = n.walk();
            stack.extend(n.named_children(&mut c));
        }
        out
    }

    fn guard_stop_words(&self) -> &'static [&'static str] {
        &[
            "NULL", "sizeof", "int", "void", "char", "const", "unsigned", "signed", "long",
            "short", "size_t", "ssize_t", "uint8_t", "uint16_t", "uint32_t", "uint64_t", "int8_t",
            "int16_t", "int32_t", "int64_t", "struct", "union", "enum", "if", "switch", "case",
            "default", "value", "passed", "assert", "memcmp", "memcpy", "memset", "strlen",
            "strcmp", "strncmp", "free", "malloc",
        ]
    }

    fn bind(
        &self,
        root: &Path,
        at: &str,
        name: &str,
        lines: &[(String, usize)],
        _type_defs: &dyn Fn(&str) -> Vec<(String, usize)>,
    ) -> Result<Binding> {
        let (at_path, at_line) = parse_at(at)?;
        let cx = shared_cx(root)?;
        let Some(tf) = cx.file(&at_path) else {
            bail!("at: cannot read {at_path}")
        };
        let Some((node, def_static)) = find_target(&tf, name, at_line) else {
            bail!("at: no function `{name}` is defined at {at}");
        };
        let target_named = named(&tf, name);
        let internal = def_static || target_named.internal;
        let header = at_path.ends_with(".h");
        // What each C file among the lines says about `name`.
        let mut by_file: HashMap<&str, Named> = HashMap::new();
        for (p, _) in lines {
            if is_c(root, p)
                && *p != at_path
                && !by_file.contains_key(p.as_str())
                && let Some(f) = cx.file(p)
            {
                by_file.insert(p.as_str(), named(&f, name));
            }
        }
        let other_external = by_file
            .values()
            .filter(|n| n.defs.iter().any(|(_, st)| !st))
            .count();
        // A bare use in file `p`: whose is it?
        let visible = |p: &str| -> Verdict {
            if p == at_path {
                return Verdict::This;
            }
            if internal && !header {
                return Verdict::Other;
            }
            match by_file.get(p) {
                Some(n) if n.internal || !n.defs.is_empty() => Verdict::Other,
                _ if !internal && other_external > 0 => Verdict::Possible,
                _ => Verdict::This,
            }
        };
        let mut out = Vec::new();
        for (p, line) in lines {
            if *p == at_path && *line == at_line {
                continue;
            }
            let (mut verdict, mut import, mut stores) = (Verdict::Other, false, (0usize, 0usize));
            let mut lf = LineFn::default();
            if is_c(root, p) {
                if let Some(f) = cx.file(p) {
                    lf = table::C.enclosing_fn(p, &f.src, &f.tree, name, *line);
                    let mut protos = (0usize, 0usize);
                    for b in words_on_line(&f.src, &f.starts, *line, name) {
                        let v = match occurrence(&f, b, name) {
                            Occ::Use { stored } => {
                                let v = visible(p);
                                if v == Verdict::This {
                                    stores.0 += 1;
                                    stores.1 += usize::from(stored);
                                }
                                v
                            }
                            Occ::Macro => visible(p),
                            Occ::Prototype => {
                                let v = visible(p);
                                protos.0 += 1;
                                protos.1 += usize::from(v != Verdict::Other);
                                v
                            }
                            Occ::Definition | Occ::Other => Verdict::Other,
                        };
                        verdict = verdict.max(v);
                    }
                    // A line that only declares the function calls nothing.
                    import = protos.1 > 0 && stores.0 == 0;
                }
            } else if is_cpp(root, p)
                && let Ok(src) = std::fs::read_to_string(root.join(p))
                && let Some(row) = src.split('\n').nth(line.saturating_sub(1))
                && cpp_bare(row, name)
            {
                verdict = Verdict::Possible;
            }
            out.push(BoundLine {
                path: p.clone(),
                line: *line,
                verdict,
                caller: lf.caller,
                caller_line: lf.caller_line,
                caller_test: lf.caller_test,
                import,
                dispatch: false,
                stored: verdict == Verdict::This && stores.0 > 0 && stores.0 == stores.1,
            });
        }
        let first_row = node.start_position().row;
        let last_row = node.end_position().row;
        Ok(Binding {
            target: Def {
                path: at_path,
                line: at_line,
                impl_type: None,
                in_trait: false,
                trait_impl: None,
                has_self: false,
                free: true,
                krate: String::new(),
                module: Vec::new(),
                first_row,
                last_row,
            },
            lines: out,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bind_in(
        files: &[(&str, &str)],
        at: &str,
        name: &str,
    ) -> Vec<(String, usize, Verdict, bool, bool)> {
        let dir = tempfile::tempdir().unwrap();
        let mut lines = Vec::new();
        for (p, src) in files {
            let full = dir.path().join(p);
            std::fs::create_dir_all(full.parent().unwrap()).unwrap();
            std::fs::write(&full, src).unwrap();
            for (i, l) in src.lines().enumerate() {
                if l.contains(name) && !l.trim_start().starts_with("//") {
                    lines.push((p.to_string(), i + 1));
                }
            }
        }
        let b = C
            .bind(dir.path(), at, name, &lines, &|_| Vec::new())
            .unwrap();
        b.lines
            .into_iter()
            .map(|l| (l.path, l.line, l.verdict, l.import, l.stored))
            .collect()
    }

    #[test]
    fn a_static_function_is_its_files_own() {
        let a = "static int run(int x) {\n  return x;\n}\nint go(void) { return run(1); }\n";
        let b = "static int run(int x) {\n  return x + 1;\n}\nint stop(void) { return run(2); }\n";
        let c = "int other(void) { return run(3); }\n";
        let got = bind_in(&[("a.c", a), ("b.c", b), ("c.c", c)], "a.c:1", "run");
        assert_eq!(
            got,
            vec![
                ("a.c".into(), 4, Verdict::This, false, false),
                ("b.c".into(), 1, Verdict::Other, false, false),
                ("b.c".into(), 4, Verdict::Other, false, false),
                ("c.c".into(), 1, Verdict::Other, false, false),
            ]
        );
    }

    #[test]
    fn an_external_function_is_every_files_but_one_with_its_own() {
        let h = "int run(int x);\n#define RUN(x) run(x)\n";
        let a = "#include \"a.h\"\nint run(int x) {\n  return x;\n}\n";
        let b = "#include \"a.h\"\nint go(void) { return run(1) + RUN(2); }\n";
        let c = "static int run(int x) { return x; }\nint stop(void) { return run(2); }\n";
        let got = bind_in(
            &[("a.h", h), ("a.c", a), ("b.c", b), ("c.c", c)],
            "a.c:2",
            "run",
        );
        assert_eq!(
            got,
            vec![
                ("a.h".into(), 1, Verdict::This, true, false),
                ("a.h".into(), 2, Verdict::This, false, false),
                ("b.c".into(), 2, Verdict::This, false, false),
                ("c.c".into(), 1, Verdict::Other, false, false),
                ("c.c".into(), 2, Verdict::Other, false, false),
            ]
        );
    }

    #[test]
    fn a_call_runs_under_its_switch_case_and_the_exits_before_it() {
        let a = concat!(
            "int on_goaway(int x) { return x; }\n", // 1
            "int recv(int type, int rv) {\n",       // 2
            "  if (rv != 0) {\n",                   // 3
            "    return rv;\n",                     // 4
            "  }\n",                                // 5
            "  switch (type) {\n",                  // 6
            "  case GOAWAY:\n",                     // 7
            "    return on_goaway(1);\n",           // 8
            "  }\n",
            "  return 0;\n",
            "}\n",
        );
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.c"), a).unwrap();
        let g = C.guard_parts_outer(dir.path(), "on_goaway", &[("a.c".to_string(), 8)]);
        assert_eq!(
            g[0].0.0,
            Some((7, "switch type => case GOAWAY".to_string()))
        );
        assert_eq!(g[0].0.1, vec![(3, "unless rv != 0".to_string())]);
        let b = C.bound_names(dir.path(), "a.c", 2);
        assert_eq!(b, HashSet::from(["type".to_string(), "rv".to_string()]));
    }

    #[test]
    fn fields_locals_and_stores_are_no_calls() {
        let a = concat!(
            "struct cbs { int (*run)(int); };\n",              // 1 field
            "int run(int x) { return x; }\n",                  // 2 target
            "void set(struct cbs *c) { c->run = run; }\n",     // 3 stored
            "int call(struct cbs *c) { return c->run(1); }\n", // 4 field call
            "int shadow(int run) { return run; }\n",           // 5 parameter
            "int local(void) {\n  int run = 2;\n  return run;\n}\n", // 6-9 local
            "int pass(void) { return each(run); }\n",          // 10 a callback: a use
            "static struct cbs table = { .run = run };\n",     // 11 stored
        );
        let got = bind_in(&[("a.c", a)], "a.c:2", "run");
        let v: Vec<(usize, Verdict, bool)> = got.iter().map(|g| (g.1, g.2, g.4)).collect();
        assert_eq!(
            v,
            vec![
                (1, Verdict::Other, false),
                (3, Verdict::This, true),
                (4, Verdict::Other, false),
                (5, Verdict::Other, false),
                (7, Verdict::Other, false),
                (8, Verdict::Other, false),
                (10, Verdict::This, false),
                (11, Verdict::This, true),
            ]
        );
    }
}
