//! The Kotlin spec: L1 from the Kotlin table, L2 (`--at`: the uses of one function or
//! one class's constructors) from Kotlin's own name rules
//! (`.context/MULTI_LANGUAGE_PLAN.md`, step 6b).
//!
//! Every file is parsed from [`crate::parsers::kotlin::grammar_text`] (the same bytes
//! and rows; the grammar misreads a nested class's constructor on the next line).
//!
//! A use is the one kotlinc would resolve:
//! - `x.m(…)`, `x?.m(…)`, `x m y`: `x`'s type is read from what is written (a local's,
//!   parameter's or property's declared type or initializer, a constructor call, a
//!   function's declared or `= expr` return type, `as`, `!!`, `this`, `super`, a smart
//!   cast by `is`, a class name for a companion call, an element of a collection, the
//!   receiver of `apply` / `with` / a function type `T.() -> Unit`, `it`). The member
//!   is looked up in that class, then its supertypes (type arguments carried through:
//!   `Documentable.Builder<FunSpec.Builder>`); among same-name members, by the
//!   arguments (count, names, defaults, `vararg`, trailing lambda), then their types.
//!   No member: the extension functions in scope whose receiver type fits. A call on
//!   a base type that finds the member the target overrides: `possible`, with
//!   `dispatch`. An unknown type: `possible`.
//! - `m(…)`: the innermost implicit receiver (a lambda with receiver, an extension
//!   function's receiver, the classes around, their companions) with a member or an
//!   extension `m`; else a top-level `m` of the package or an import.
//! - `::m`, `T::m`, `this::m`: the same lookup, any arguments.
//! - A constructor (`--at` on the class line or a `constructor`): `T(…)`, `::T`, and
//!   `class D : T(…)` (D's construction runs it; the caller is `D`).
//! - Never: a definition, a property, a parameter, a named argument, a type.

use crate::bind::cut::Cut;
use std::cell::RefCell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::rc::Rc;

use anyhow::{Result, bail};
use tree_sitter::{Node, Parser, Tree};

use super::Spec;
use super::model::*;
use super::table;
use crate::models::Language;

pub(crate) struct KotlinSpec;
pub(crate) static KOTLIN: KotlinSpec = KotlinSpec;

/// The deepest expression or type the resolver follows (a builder chain is one level
/// per call).
const DEPTH: usize = 48;
/// Most ancestors kept per class.
const ANCESTORS: usize = 64;

const CLASS_KINDS: &[&str] = &[
    "class_declaration",
    "object_declaration",
    "companion_object",
    "object_literal",
    "enum_entry",
];

const TYPE_KINDS: &[&str] = &[
    "user_type",
    "nullable_type",
    "function_type",
    "parenthesized_type",
    "non_nullable_type",
];

/// Methods every object has: a call on `Any` may run the target's override.
const ANY_METHODS: &[&str] = &["toString", "equals", "hashCode"];

/// Standard functions that take a lambda whose `it` is an element of the receiver.
const ELEM_LAMBDAS: &[&str] = &[
    "forEach",
    "map",
    "mapNotNull",
    "mapTo",
    "mapNotNullTo",
    "flatMap",
    "filter",
    "filterNot",
    "filterTo",
    "any",
    "all",
    "none",
    "count",
    "first",
    "firstOrNull",
    "last",
    "lastOrNull",
    "find",
    "findLast",
    "single",
    "singleOrNull",
    "sortedBy",
    "sortedByDescending",
    "groupBy",
    "associateBy",
    "associateWith",
    "associate",
    "onEach",
    "partition",
    "sumOf",
    "maxBy",
    "minBy",
    "maxByOrNull",
    "minByOrNull",
    "maxOf",
    "minOf",
    "takeWhile",
    "dropWhile",
    "takeLastWhile",
    "dropLastWhile",
    "distinctBy",
    "joinToString",
    "joinTo",
    "removeAll",
    "retainAll",
    "removeIf",
    "indexOfFirst",
    "indexOfLast",
    "zipWithNext",
    "chunked",
    "windowed",
];

/// (index, element) lambdas.
const INDEXED_LAMBDAS: &[&str] = &["forEachIndexed", "mapIndexed", "filterIndexed"];

/// Standard collection-like types: their first type argument is the element.
const COLLECTIONS: &[&str] = &[
    "List",
    "MutableList",
    "ArrayList",
    "Set",
    "MutableSet",
    "LinkedHashSet",
    "HashSet",
    "SortedSet",
    "TreeSet",
    "Collection",
    "MutableCollection",
    "Iterable",
    "MutableIterable",
    "Sequence",
    "Array",
    "Iterator",
    "MutableIterator",
    "ListIterator",
    "ArrayDeque",
    "Deque",
    "Queue",
    "Stream",
];

const MAPS: &[&str] = &[
    "Map",
    "MutableMap",
    "LinkedHashMap",
    "HashMap",
    "TreeMap",
    "SortedMap",
];

fn text<'s>(n: Node, src: &'s str) -> &'s str {
    src.cut(n.byte_range())
}

fn is_kt(p: &str) -> bool {
    p.ends_with(".kt") || p.ends_with(".kts")
}

fn is_comment(n: &Node) -> bool {
    matches!(n.kind(), "line_comment" | "block_comment")
}

/// The named children of `n`, comments left out.
fn kids(n: Node) -> Vec<Node> {
    let mut c = n.walk();
    n.named_children(&mut c)
        .filter(|x| !is_comment(x))
        .collect()
}

/// Every child of `n`, tokens too.
fn all(n: Node) -> Vec<Node> {
    let mut c = n.walk();
    n.children(&mut c).collect()
}

fn kid<'t>(n: Node<'t>, kinds: &[&str]) -> Option<Node<'t>> {
    kids(n).into_iter().find(|k| kinds.contains(&k.kind()))
}

fn is_type(n: Node) -> bool {
    TYPE_KINDS.contains(&n.kind())
}

fn parent_dir(p: &str) -> &str {
    p.rsplit_once('/').map_or("", |x| x.0)
}

fn join(dir: &str, rest: &str) -> String {
    match (dir.is_empty(), rest.is_empty()) {
        (true, _) => rest.to_string(),
        (_, true) => dir.to_string(),
        _ => format!("{dir}/{rest}"),
    }
}

/// `n` without the prefix operators the grammar binds to it: it reads `!x.m()` as
/// `(!x).m()`, `!f(x)` as `(!f)(x)` and `!a[i]` as `(!a)[i]`.
fn operand(mut n: Node) -> Node {
    while is_prefix(n)
        && let Some(x) = n
            .child_by_field_name("argument")
            .or_else(|| kids(n).last().copied())
    {
        n = x;
    }
    n
}

fn is_prefix(n: Node) -> bool {
    n.kind() == "unary_expression" && all(n).first().is_some_and(|t| !t.is_named())
}

/// The parent of `n` that is not a prefix operator on it.
fn parent_past_prefix(n: Node) -> Option<Node> {
    let mut p = n.parent()?;
    while is_prefix(p) {
        p = p.parent()?;
    }
    Some(p)
}

/// `a.b` → (`a`, `.`, `b`); the operator is `.`, `?.` or `::`.
fn nav<'t>(n: Node<'t>) -> Option<(Node<'t>, &'static str, Node<'t>)> {
    if n.kind() != "navigation_expression" {
        return None;
    }
    let ks = kids(n);
    let (mut left, right) = (*ks.first()?, *ks.last()?);
    if left == right {
        return None;
    }
    left = operand(left);
    let op = all(n)
        .into_iter()
        .find(|t| !t.is_named() && matches!(t.kind(), "." | "?." | "::"))
        .map_or(".", |t| match t.kind() {
            "?." => "?.",
            "::" => "::",
            _ => ".",
        });
    Some((left, op, right))
}

/// The words of a declaration's `modifiers` (`override`, `private`, annotation names).
fn has_modifier(n: Node, src: &str, word: &str) -> bool {
    kid(n, &["modifiers"]).is_some_and(|m| {
        text(m, src)
            .split(|c: char| !c.is_alphanumeric() && c != '_')
            .any(|w| w == word)
    })
}

/// Annotation names on a declaration (`@Before` → `Before`).
fn annotations(n: Node, src: &str) -> Vec<String> {
    let Some(m) = kid(n, &["modifiers"]) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut stack = vec![m];
    while let Some(x) = stack.pop() {
        if x.kind() == "annotation" {
            if let Some(t) = kid(x, &["user_type", "constructor_invocation"]) {
                let t = kid(t, &["user_type"]).unwrap_or(t);
                let s: String = text(t, src)
                    .split('<')
                    .next()
                    .unwrap_or("")
                    .chars()
                    .filter(|c| !c.is_whitespace())
                    .collect();
                out.push(s.rsplit('.').next().unwrap_or(&s).to_string());
            }
            continue;
        }
        stack.extend(kids(x));
    }
    out
}

struct Import {
    fqn: String,
    alias: Option<String>,
    star: bool,
}

struct KFile {
    path: String,
    src: String,
    tree: Tree,
    /// The `package` header ("" for none).
    pkg: String,
    imports: Vec<Import>,
    /// The byte offset each line starts at.
    line_starts: Vec<usize>,
}

impl KFile {
    fn top(&self) -> Vec<Node<'_>> {
        kids(self.tree.root_node())
    }

    /// 1-based `line`'s text (no newline) and its start offset.
    fn line(&self, line: usize) -> Option<(usize, &str)> {
        let start = *self.line_starts.get(line.checked_sub(1)?)?;
        let end = self.line_starts.get(line).map_or(self.src.len(), |e| e - 1);
        Some((start, self.src.cut(start..end.max(start))))
    }
}

fn header(path: &str, src: String, tree: Tree) -> KFile {
    let mut pkg = String::new();
    let mut imports = Vec::new();
    for n in kids(tree.root_node()) {
        match n.kind() {
            "package_header" => {
                if let Some(q) = kid(n, &["qualified_identifier", "identifier"]) {
                    pkg = text(q, &src).split_whitespace().collect();
                }
            }
            "import" => {
                let body = text(n, &src)
                    .trim_start_matches("import")
                    .trim()
                    .trim_end_matches(';')
                    .trim();
                let (body, alias) = match body.split_once(" as ") {
                    Some((b, a)) => (b.trim(), Some(a.trim().to_string())),
                    None => (body, None),
                };
                let body: String = body.chars().filter(|c| !c.is_whitespace()).collect();
                match body.strip_suffix(".*") {
                    Some(p) => imports.push(Import {
                        fqn: p.to_string(),
                        alias: None,
                        star: true,
                    }),
                    None => imports.push(Import {
                        fqn: body,
                        alias,
                        star: false,
                    }),
                }
            }
            _ => {}
        }
    }
    let line_starts = std::iter::once(0)
        .chain(src.match_indices('\n').map(|(i, _)| i + 1))
        .collect();
    KFile {
        path: path.to_string(),
        src,
        tree,
        pkg,
        imports,
        line_starts,
    }
}

/// Parsed files by path, with the (size, mtime) they were read at.
type FileCache<F> = HashMap<PathBuf, (u64, u128, Rc<F>)>;

thread_local! {
    static PARSER: RefCell<Option<Parser>> = const { RefCell::new(None) };
    /// Parsed files, by full path, with the (size, mtime) they were read at.
    static FILES: RefCell<FileCache<KFile>> = RefCell::new(HashMap::new());
}

/// Files kept parsed per thread.
const CACHE_FILES: usize = 6000;

fn stamp(full: &Path) -> Option<(u64, u128)> {
    let m = std::fs::metadata(full).ok()?;
    let t = m
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos());
    Some((m.len(), t))
}

fn load(root: &Path, path: &str) -> Option<Rc<KFile>> {
    let full = root.join(path);
    let st = stamp(&full)?;
    if let Some(f) = FILES.with(|c| {
        c.borrow()
            .get(&full)
            .filter(|(l, t, _)| (*l, *t) == st)
            .map(|x| x.2.clone())
    }) {
        return Some(f);
    }
    let src = String::from_utf8_lossy(&std::fs::read(&full).ok()?).into_owned();
    let tree = PARSER.with(|p| {
        let mut p = p.borrow_mut();
        if p.is_none() {
            let mut np = Parser::new();
            np.set_language(&tree_sitter_kotlin_ng::LANGUAGE.into())
                .ok()?;
            *p = Some(np);
        }
        p.as_mut()?
            .parse(crate::parsers::kotlin::grammar_text(&src).as_ref(), None)
    })?;
    let f = Rc::new(header(path, src, tree));
    FILES.with(|c| {
        let mut c = c.borrow_mut();
        if c.len() >= CACHE_FILES {
            c.clear();
        }
        c.insert(full, (st.0, st.1, f.clone()));
    });
    Some(f)
}

/// A class: a class, interface, object or companion declaration, an object
/// expression, or an enum entry with a body.
#[derive(Clone)]
struct Cls {
    f: Rc<KFile>,
    start: usize,
    end: usize,
}

impl PartialEq for Cls {
    fn eq(&self, o: &Self) -> bool {
        self.f.path == o.f.path && self.start == o.start
    }
}

impl std::fmt::Debug for Cls {
    fn fmt(&self, w: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(w, "{}@{}", self.f.path, self.start)
    }
}

fn is_class(n: Node) -> bool {
    CLASS_KINDS.contains(&n.kind())
        && (n.kind() != "enum_entry" || kid(n, &["class_body"]).is_some())
}

/// The classes around `n`, innermost first (`n` itself when it is one).
fn enclosing_classes(n: Node) -> Vec<Node> {
    let mut out = Vec::new();
    let mut cur = Some(n);
    while let Some(c) = cur {
        if is_class(c) {
            out.push(c);
        }
        cur = c.parent();
    }
    out
}

impl Cls {
    fn of(f: &Rc<KFile>, n: Node) -> Cls {
        Cls {
            f: f.clone(),
            start: n.start_byte(),
            end: n.end_byte(),
        }
    }

    fn key(&self) -> (String, usize) {
        (self.f.path.clone(), self.start)
    }

    fn node(&self) -> Node<'_> {
        let root = self.f.tree.root_node();
        let mut n = root
            .descendant_for_byte_range(self.start, self.end)
            .unwrap_or(root);
        loop {
            if is_class(n) && n.start_byte() == self.start && n.end_byte() == self.end {
                return n;
            }
            match n.parent() {
                Some(p) => n = p,
                None => return root,
            }
        }
    }

    /// The simple name ("Companion" for an unnamed companion, "" for an object
    /// expression or an enum entry).
    fn name(&self) -> String {
        let n = self.node();
        match n.kind() {
            "class_declaration" | "object_declaration" => n
                .child_by_field_name("name")
                .map(|x| text(x, &self.f.src).to_string())
                .unwrap_or_default(),
            "companion_object" => n
                .child_by_field_name("name")
                .map_or("Companion".to_string(), |x| {
                    text(x, &self.f.src).to_string()
                }),
            _ => String::new(),
        }
    }

    fn is_object(&self) -> bool {
        matches!(
            self.node().kind(),
            "object_declaration" | "companion_object" | "object_literal"
        )
    }

    fn is_interface(&self) -> bool {
        let n = self.node();
        n.kind() == "class_declaration" && all(n).iter().any(|t| t.kind() == "interface")
    }

    /// The member declarations (an enum's entries too).
    fn members(&self) -> Vec<Node<'_>> {
        kid(self.node(), &["class_body", "enum_class_body"])
            .map(kids)
            .unwrap_or_default()
    }

    fn companion(&self) -> Option<Cls> {
        self.members()
            .into_iter()
            .find(|m| m.kind() == "companion_object")
            .map(|m| Cls::of(&self.f, m))
    }

    /// The member class, object or companion named `name`.
    fn nested(&self, name: &str) -> Option<Cls> {
        self.members()
            .into_iter()
            .filter(|m| {
                matches!(
                    m.kind(),
                    "class_declaration" | "object_declaration" | "companion_object"
                )
            })
            .map(|m| Cls::of(&self.f, m))
            .find(|c| c.name() == name)
    }

    fn tparams(&self) -> Vec<String> {
        type_params(self.node(), &self.f.src)
    }

    /// `this`'s type inside the class.
    fn this_ty(&self) -> Ty {
        Ty::Class(
            self.clone(),
            self.tparams().into_iter().map(Ty::Var).collect(),
        )
    }

    /// The member functions named `name` (`ext`: the member extensions, else the
    /// plain members).
    fn fns(&self, name: &str, ext: bool) -> Vec<FnRef> {
        self.members()
            .into_iter()
            .filter(|m| {
                m.kind() == "function_declaration"
                    && m.child_by_field_name("name")
                        .is_some_and(|n| text(n, &self.f.src) == name)
                    && fn_parts(*m).recv.is_some() == ext
            })
            .map(|m| FnRef {
                f: self.f.clone(),
                start: m.start_byte(),
                env: Env::new(),
            })
            .collect()
    }
}

fn type_params(n: Node, src: &str) -> Vec<String> {
    let Some(tp) = kid(n, &["type_parameters"]) else {
        return Vec::new();
    };
    kids(tp)
        .into_iter()
        .filter(|p| p.kind() == "type_parameter")
        .filter_map(|p| kid(p, &["identifier"]).map(|i| text(i, src).to_string()))
        .collect()
}

type Env = HashMap<String, Ty>;

#[derive(Clone, Debug, PartialEq)]
enum Ty {
    /// A project class, with its type arguments.
    Class(Cls, Vec<Ty>),
    /// A project class's name used as a value (`ClassName.bestGuess`): its companion
    /// and nested classes.
    Static(Cls),
    /// A type outside the project (`String`, `List<TypeName>`).
    Ext(String, Vec<Ty>),
    /// A function type: receiver, parameters, result.
    Fun(Option<Box<Ty>>, Vec<Ty>, Box<Ty>),
    /// A class's type parameter, before its argument is known.
    Var(String),
    Null,
    Unknown,
}

fn ext(n: &str) -> Ty {
    Ty::Ext(n.to_string(), Vec::new())
}

fn subst(t: &Ty, env: &Env) -> Ty {
    if env.is_empty() {
        return t.clone();
    }
    match t {
        Ty::Var(n) => env.get(n).cloned().unwrap_or_else(|| t.clone()),
        Ty::Class(c, a) => Ty::Class(c.clone(), a.iter().map(|x| subst(x, env)).collect()),
        Ty::Ext(n, a) => Ty::Ext(n.clone(), a.iter().map(|x| subst(x, env)).collect()),
        Ty::Fun(r, p, x) => Ty::Fun(
            r.as_ref().map(|r| Box::new(subst(r, env))),
            p.iter().map(|x| subst(x, env)).collect(),
            Box::new(subst(x, env)),
        ),
        _ => t.clone(),
    }
}

/// A function declaration, with the type arguments of the class it was found on.
#[derive(Clone)]
struct FnRef {
    f: Rc<KFile>,
    start: usize,
    env: Env,
}

impl FnRef {
    fn node(&self) -> Option<Node<'_>> {
        let mut n = self
            .f
            .tree
            .root_node()
            .descendant_for_byte_range(self.start, self.start)?;
        loop {
            if n.kind() == "function_declaration" && n.start_byte() == self.start {
                return Some(n);
            }
            n = n.parent()?;
        }
    }

    fn same(&self, o: &FnRef) -> bool {
        self.f.path == o.f.path && self.start == o.start
    }
}

struct FnParts<'t> {
    recv: Option<Node<'t>>,
    params: Option<Node<'t>>,
    ret: Option<Node<'t>>,
    body: Option<Node<'t>>,
}

fn fn_parts(n: Node) -> FnParts {
    let name_start = n.child_by_field_name("name").map(|x| x.start_byte());
    let mut out = FnParts {
        recv: None,
        params: None,
        ret: None,
        body: None,
    };
    for k in kids(n) {
        match k.kind() {
            "function_value_parameters" => out.params = Some(k),
            "function_body" => out.body = Some(k),
            _ if is_type(k) => {
                if name_start.is_some_and(|s| k.end_byte() <= s) {
                    out.recv = Some(k);
                } else if out.params.is_some() {
                    out.ret = Some(k);
                }
            }
            _ => {}
        }
    }
    out
}

/// A parameter: name, type, `vararg`, has a default.
struct Param<'t> {
    name: String,
    ty: Option<Node<'t>>,
    vararg: bool,
    default: bool,
}

fn params<'t>(ps: Option<Node<'t>>, src: &str) -> Vec<Param<'t>> {
    let Some(ps) = ps else { return Vec::new() };
    let mut out: Vec<Param> = Vec::new();
    let mut vararg = false;
    for k in kids(ps) {
        match k.kind() {
            "parameter_modifiers" => {
                vararg = text(k, src).split_whitespace().any(|w| w == "vararg");
            }
            "parameter" | "class_parameter" => {
                out.push(Param {
                    name: kid(k, &["identifier"])
                        .map(|i| text(i, src).to_string())
                        .unwrap_or_default(),
                    ty: kids(k).into_iter().find(|x| is_type(*x)),
                    vararg: vararg
                        || kid(k, &["modifiers", "parameter_modifiers"])
                            .is_some_and(|m| text(m, src).contains("vararg")),
                    default: k.kind() == "class_parameter"
                        && kids(k).into_iter().any(|x| {
                            !is_type(x) && !matches!(x.kind(), "identifier" | "modifiers")
                        }),
                });
                vararg = false;
            }
            _ => {
                if let Some(p) = out.last_mut() {
                    p.default = true;
                }
            }
        }
    }
    out
}

/// The arguments of a call, as written.
#[derive(Default)]
struct Args<'t> {
    pos: Vec<Node<'t>>,
    named: Vec<(String, Node<'t>)>,
    spread: bool,
    lambda: Option<Node<'t>>,
}

/// The whole call `call` is part of: `f(x) { … }` is a call (the lambda) of a call
/// (the arguments).
fn outer_call(call: Node) -> Node {
    match call.parent() {
        Some(p)
            if p.kind() == "call_expression"
                && kids(p).first() == Some(&call)
                && kid(p, &["annotated_lambda"]).is_some() =>
        {
            p
        }
        _ => call,
    }
}

/// What a call calls: an identifier or a navigation expression.
fn callee(call: Node) -> Option<Node> {
    let mut c = kids(call).into_iter().next()?;
    while c.kind() == "call_expression" && kid(call, &["annotated_lambda"]).is_some() {
        c = kids(c).into_iter().next()?;
    }
    Some(operand(c))
}

fn call_args<'t>(call: Node<'t>, src: &str) -> Args<'t> {
    let mut a = Args::default();
    args_into(outer_call(call), src, &mut a);
    a
}

fn args_into<'t>(call: Node<'t>, src: &str, a: &mut Args<'t>) {
    for (i, k) in kids(call).into_iter().enumerate() {
        match k.kind() {
            "call_expression" if i == 0 && kid(call, &["annotated_lambda"]).is_some() => {
                args_into(k, src, a)
            }
            "value_arguments" => {
                for v in kids(k) {
                    if v.kind() != "value_argument" {
                        continue;
                    }
                    let vs = kids(v);
                    let toks = all(v);
                    if toks.iter().any(|t| !t.is_named() && t.kind() == "*") {
                        a.spread = true;
                    }
                    let eq = toks.iter().any(|t| !t.is_named() && t.kind() == "=");
                    match vs[..] {
                        [n, e] if eq && n.kind() == "identifier" => {
                            a.named.push((text(n, src).to_string(), e))
                        }
                        _ => {
                            if let Some(e) = vs.last() {
                                a.pos.push(*e);
                            }
                        }
                    }
                }
            }
            "annotated_lambda" => a.lambda = kid(k, &["lambda_literal"]),
            _ => {}
        }
    }
}

/// How a use passes arguments: a call's (positional, named, spread, trailing lambda),
/// one (`a m b`), or any (`::m`).
#[derive(Clone)]
enum Shape {
    Call {
        pos: usize,
        named: Vec<String>,
        spread: bool,
        lambda: bool,
    },
    Any,
}

impl Shape {
    fn of(a: &Args, src: &str) -> Shape {
        let _ = src;
        Shape::Call {
            pos: a.pos.len(),
            named: a.named.iter().map(|x| x.0.clone()).collect(),
            spread: a.spread,
            lambda: a.lambda.is_some(),
        }
    }

    fn one() -> Shape {
        Shape::Call {
            pos: 1,
            named: Vec::new(),
            spread: false,
            lambda: false,
        }
    }
}

/// Which parameter each argument goes to (positional first, then named, then the
/// trailing lambda), or None when the call cannot go to these parameters.
fn assign(ps: &[Param], sh: &Shape) -> Option<Vec<Option<usize>>> {
    let Shape::Call {
        pos,
        named,
        spread,
        lambda,
    } = sh
    else {
        return Some(Vec::new());
    };
    let n = ps.len();
    let mut filled = vec![false; n];
    let mut out = Vec::new();
    let mut i = 0;
    for _ in 0..*pos {
        while i < n && filled[i] && !ps[i].vararg {
            i += 1;
        }
        if i >= n {
            return None;
        }
        filled[i] = true;
        out.push(Some(i));
        if !ps[i].vararg {
            i += 1;
        }
    }
    for nm in named {
        let j = ps.iter().position(|p| &p.name == nm)?;
        if filled[j] && !ps[j].vararg {
            return None;
        }
        filled[j] = true;
        out.push(Some(j));
    }
    if *lambda {
        if n == 0 || (filled[n - 1] && !ps[n - 1].vararg) {
            return None;
        }
        filled[n - 1] = true;
        out.push(Some(n - 1));
    }
    if *spread && !ps.iter().any(|p| p.vararg) {
        return None;
    }
    if (0..n).any(|j| !filled[j] && !ps[j].default && !ps[j].vararg) {
        return None;
    }
    Some(out)
}

enum Lookup {
    /// The functions found, and the receiver they were found on.
    Found(Vec<FnRef>, Option<Ty>),
    Unsure,
    None,
}

/// A package's top-level declarations.
#[derive(Default)]
struct Pkg {
    classes: HashMap<String, Vec<Cls>>,
    fns: HashMap<String, Vec<FnRef>>,
    props: HashMap<String, Vec<(Rc<KFile>, usize)>>,
}

/// A node by (file path, start byte).
type NodeKey = (String, usize);
/// A file read and its (size, mtime), `None` when it was missing.
type Stamp = (PathBuf, Option<(u64, u128)>);
/// A lambda's receiver and parameter types.
type LambdaTypes = (Option<Ty>, Vec<Ty>);

/// One `bind` call's view of the tree: files, source roots and lookups memoised.
struct Cx {
    root: PathBuf,
    files: RefCell<HashMap<String, Option<Rc<KFile>>>>,
    /// Source roots (directories a package path starts from), relative to the root.
    roots: RefCell<Vec<String>>,
    /// Package → directories holding its files outside the package-path rule.
    pkg_dirs: RefCell<HashMap<String, Vec<String>>>,
    pkgs: RefCell<HashMap<String, Rc<Pkg>>>,
    fqn: RefCell<HashMap<String, Option<Cls>>>,
    ancestors: RefCell<HashMap<NodeKey, Rc<Vec<Ty>>>>,
    /// Declared or inferred types, by declaration (a function's result, a
    /// property's type).
    decl_types: RefCell<HashMap<(String, usize), Ty>>,
    /// A lambda's receiver and parameter types, by the lambda.
    lambdas: RefCell<HashMap<NodeKey, LambdaTypes>>,
    /// Expression types, by file and node.
    exprs: RefCell<HashMap<(usize, usize), Ty>>,
    /// Every file and directory read, with its (size, mtime) then: the lookups hold
    /// while none changed ([`Cx::shared`]).
    stamps: RefCell<Vec<Stamp>>,
    /// What each occurrence resolves to, by file and node ([`resolve`]).
    resolved: RefCell<HashMap<(usize, usize), Rc<Res>>>,
    /// L1 callers, by (path, line, name).
    callers: RefCell<HashMap<(String, usize, String), LineFn>>,
    /// When the stamps were last found unchanged.
    checked: std::cell::Cell<std::time::Instant>,
}

/// How long a kept `Cx` is used without checking its stamps again.
const RECHECK: std::time::Duration = std::time::Duration::from_secs(1);

thread_local! {
    /// The last `Cx`, kept for the next call on the same root: a tests walk binds about
    /// 200 functions over the same files (kotlinpoet: 26 s → see the plan).
    static SHARED: RefCell<Option<Rc<Cx>>> = const { RefCell::new(None) };
}

impl Cx {
    fn new(root: &Path) -> Self {
        Cx {
            root: root.to_path_buf(),
            files: RefCell::new(HashMap::new()),
            roots: RefCell::new(Vec::new()),
            pkg_dirs: RefCell::new(HashMap::new()),
            pkgs: RefCell::new(HashMap::new()),
            fqn: RefCell::new(HashMap::new()),
            ancestors: RefCell::new(HashMap::new()),
            decl_types: RefCell::new(HashMap::new()),
            lambdas: RefCell::new(HashMap::new()),
            exprs: RefCell::new(HashMap::new()),
            stamps: RefCell::new(Vec::new()),
            resolved: RefCell::new(HashMap::new()),
            callers: RefCell::new(HashMap::new()),
            checked: std::cell::Cell::new(std::time::Instant::now()),
        }
    }

    /// The kept `Cx` for `root` while nothing it read changed, else a new one. The
    /// stamps are checked at most once per [`RECHECK`] (the freshness memo's window).
    fn shared(root: &Path) -> Rc<Cx> {
        if let Some(cx) = SHARED.with(|s| s.borrow().clone())
            && cx.root == root
            && cx.files.borrow().len() < CACHE_FILES
        {
            let now = std::time::Instant::now();
            if now.duration_since(cx.checked.get()) < RECHECK {
                return cx;
            }
            if cx.stamps.borrow().iter().all(|(p, st)| stamp(p) == *st) {
                cx.checked.set(now);
                return cx;
            }
        }
        let cx = Rc::new(Cx::new(root));
        SHARED.with(|s| *s.borrow_mut() = Some(cx.clone()));
        cx
    }

    fn read_dir(&self, dir: &str) -> Vec<String> {
        let full = self.root.join(dir);
        self.stamps.borrow_mut().push((full.clone(), stamp(&full)));
        let mut out: Vec<String> = crate::walk_order::read_dir(&full)
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        out.sort();
        out
    }

    fn file(&self, path: &str) -> Option<Rc<KFile>> {
        if let Some(f) = self.files.borrow().get(path) {
            return f.clone();
        }
        let f = is_kt(path).then(|| load(&self.root, path)).flatten();
        let full = self.root.join(path);
        self.stamps.borrow_mut().push((full.clone(), stamp(&full)));
        self.files.borrow_mut().insert(path.to_string(), f.clone());
        if let Some(f) = &f {
            self.add_root(f);
        }
        f
    }

    /// Records the source root of `f` (its directory less its package path), and the
    /// other source sets next to it (`src/jvmMain/kotlin` → `src/jvmTest/kotlin`).
    fn add_root(&self, f: &KFile) {
        let dir = parent_dir(&f.path);
        let pkg_path = f.pkg.replace('.', "/");
        let root = if pkg_path.is_empty() {
            dir.to_string()
        } else if dir == pkg_path {
            String::new()
        } else if let Some(r) = dir.strip_suffix(&format!("/{pkg_path}")) {
            r.to_string()
        } else {
            let mut d = self.pkg_dirs.borrow_mut();
            let v = d.entry(f.pkg.clone()).or_default();
            if !v.iter().any(|x| x == dir) {
                v.push(dir.to_string());
                self.pkgs.borrow_mut().remove(&f.pkg);
            }
            return;
        };
        if self.roots.borrow().contains(&root) {
            return;
        }
        let mut add = vec![root.clone()];
        let parts: Vec<&str> = root.split('/').collect();
        if parts.len() >= 3 && parts[parts.len() - 3] == "src" {
            let lang = parts[parts.len() - 1];
            let src_dir = parts[..parts.len() - 2].join("/");
            let sets = self.read_dir(&src_dir);
            for set in sets {
                let d = join(&src_dir, &format!("{set}/{lang}"));
                if self.root.join(&d).is_dir() && !add.contains(&d) {
                    add.push(d);
                }
            }
        }
        let mut roots = self.roots.borrow_mut();
        for r in add {
            if !roots.contains(&r) {
                roots.push(r);
            }
        }
        self.pkgs.borrow_mut().clear();
    }

    /// The top-level declarations of package `pkg`, from every source root.
    fn pkg(&self, pkg: &str) -> Rc<Pkg> {
        if let Some(p) = self.pkgs.borrow().get(pkg) {
            return p.clone();
        }
        let pkg_path = pkg.replace('.', "/");
        let mut dirs: Vec<String> = self
            .roots
            .borrow()
            .iter()
            .map(|r| join(r, &pkg_path))
            .collect();
        dirs.extend(self.pkg_dirs.borrow().get(pkg).cloned().unwrap_or_default());
        let mut paths: Vec<String> = Vec::new();
        for d in &dirs {
            let ps: Vec<String> = self
                .read_dir(d)
                .into_iter()
                .filter(|n| is_kt(n))
                .map(|n| join(d, &n))
                .collect();
            for p in ps {
                if !paths.contains(&p) {
                    paths.push(p);
                }
            }
        }
        let mut out = Pkg::default();
        for p in paths {
            let Some(f) = self.file(&p) else { continue };
            if f.pkg != pkg {
                continue;
            }
            for n in f.top() {
                match n.kind() {
                    "class_declaration" | "object_declaration" => {
                        let c = Cls::of(&f, n);
                        out.classes.entry(c.name()).or_default().push(c);
                    }
                    "function_declaration" => {
                        if let Some(nm) = n.child_by_field_name("name") {
                            out.fns
                                .entry(text(nm, &f.src).to_string())
                                .or_default()
                                .push(FnRef {
                                    f: f.clone(),
                                    start: n.start_byte(),
                                    env: Env::new(),
                                });
                        }
                    }
                    "property_declaration" => {
                        if let Some(v) = kid(n, &["variable_declaration"])
                            && let Some(i) = kid(v, &["identifier"])
                        {
                            out.props
                                .entry(text(i, &f.src).to_string())
                                .or_default()
                                .push((f.clone(), n.start_byte()));
                        }
                    }
                    _ => {}
                }
            }
        }
        let out = Rc::new(out);
        // `file` may have added roots (and cleared the map) while this ran.
        self.pkgs.borrow_mut().insert(pkg.to_string(), out.clone());
        out
    }

    /// The project class with full name `fqn` (`a.b.Outer.Inner`).
    fn class_by_fqn(&self, fqn: &str) -> Option<Cls> {
        if let Some(c) = self.fqn.borrow().get(fqn) {
            return c.clone();
        }
        let parts: Vec<&str> = fqn.split('.').collect();
        let mut found = None;
        'out: for i in 0..parts.len() {
            if !parts[i].starts_with(|c: char| c.is_uppercase()) && i + 1 < parts.len() {
                continue;
            }
            let pkg = parts[..i].join(".");
            let Some(tops) = self.pkg(&pkg).classes.get(parts[i]).cloned() else {
                continue;
            };
            for top in tops {
                let mut cls = top;
                let mut ok = true;
                for p in &parts[i + 1..] {
                    match cls.nested(p) {
                        Some(n) => cls = n,
                        None => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    found = Some(cls);
                    break 'out;
                }
            }
        }
        self.fqn.borrow_mut().insert(fqn.to_string(), found.clone());
        found
    }

    /// The type a type node names, in its file.
    fn ty_of(&self, f: &Rc<KFile>, t: Node, depth: usize) -> Ty {
        if depth > DEPTH {
            return Ty::Unknown;
        }
        match t.kind() {
            "nullable_type" | "parenthesized_type" | "non_nullable_type" | "type_projection" => {
                kids(t)
                    .into_iter()
                    .find(|x| is_type(*x))
                    .map_or(Ty::Unknown, |x| self.ty_of(f, x, depth + 1))
            }
            "function_type" => {
                let ks = kids(t);
                let pi = ks
                    .iter()
                    .position(|k| k.kind() == "function_type_parameters");
                let recv = pi
                    .and_then(|i| ks[..i].iter().rev().find(|k| is_type(**k)))
                    .map(|r| Box::new(self.ty_of(f, *r, depth + 1)));
                let ps = pi
                    .map(|i| {
                        kids(ks[i])
                            .into_iter()
                            .map(|p| {
                                let p = if p.kind() == "parameter" {
                                    kids(p).into_iter().find(|x| is_type(*x)).unwrap_or(p)
                                } else {
                                    p
                                };
                                self.ty_of(f, p, depth + 1)
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                let ret = pi
                    .and_then(|i| ks[i + 1..].iter().find(|k| is_type(**k)))
                    .map_or(Ty::Unknown, |r| self.ty_of(f, *r, depth + 1));
                Ty::Fun(recv, ps, Box::new(ret))
            }
            "user_type" => {
                let ks = kids(t);
                let names: Vec<&str> = ks
                    .iter()
                    .filter(|k| k.kind() == "identifier")
                    .map(|k| text(*k, &f.src))
                    .collect();
                let args: Vec<Ty> = ks
                    .iter()
                    .rfind(|k| k.kind() == "type_arguments")
                    .map(|a| {
                        kids(*a)
                            .into_iter()
                            .map(|x| self.ty_of(f, x, depth + 1))
                            .collect()
                    })
                    .unwrap_or_default();
                self.named_type(f, t, &names, args)
            }
            _ => Ty::Unknown,
        }
    }

    /// `A.B.C<args>` at `at`.
    fn named_type(&self, f: &Rc<KFile>, at: Node, names: &[&str], args: Vec<Ty>) -> Ty {
        let Some(first) = names.first() else {
            return Ty::Unknown;
        };
        let head = if first.starts_with(|c: char| c.is_lowercase()) && names.len() > 1 {
            Ty::Null
        } else {
            self.simple_type(f, at, first)
        };
        match head {
            Ty::Class(mut c, a) => {
                if names.len() == 1 {
                    return Ty::Class(c, if args.is_empty() { a } else { args });
                }
                for p in &names[1..] {
                    match c.nested(p) {
                        Some(n) => c = n,
                        None => return Ty::Unknown,
                    }
                }
                Ty::Class(c, args)
            }
            Ty::Var(v) if names.len() == 1 => Ty::Var(v),
            Ty::Unknown => Ty::Unknown,
            _ if names.len() == 1 => Ty::Ext(first.to_string(), args),
            _ => match self.class_by_fqn(&names.join(".")) {
                Some(c) => Ty::Class(c, args),
                None => Ty::Ext(names.last().unwrap_or(first).to_string(), args),
            },
        }
    }

    /// What a simple type name means at `at`: a type parameter, an enclosing or
    /// nested class, a class of the file, an import, a class of the package, a `.*`
    /// import; else a type outside the project.
    fn simple_type(&self, f: &Rc<KFile>, at: Node, name: &str) -> Ty {
        let mut cur = Some(at);
        while let Some(n) = cur {
            if matches!(n.kind(), "function_declaration" | "class_declaration")
                && let Some(tp) = kid(n, &["type_parameters"])
            {
                for p in kids(tp) {
                    if p.kind() == "type_parameter"
                        && kid(p, &["identifier"]).is_some_and(|i| text(i, &f.src) == name)
                    {
                        if n.kind() == "class_declaration" {
                            return Ty::Var(name.to_string());
                        }
                        return match kids(p).into_iter().find(|x| is_type(*x)) {
                            Some(b) if text(b, &f.src) != name => self.ty_of(f, b, DEPTH - 2),
                            _ => Ty::Unknown,
                        };
                    }
                }
            }
            cur = n.parent();
        }
        for c in enclosing_classes(at) {
            let cls = Cls::of(f, c);
            if cls.name() == name && c.kind() != "companion_object" {
                return cls.this_ty();
            }
            if let Some(m) = cls.nested(name) {
                return Ty::Class(m, Vec::new());
            }
            for a in self.ancestors(&cls).iter() {
                if let Ty::Class(sc, _) = a
                    && let Some(m) = sc.nested(name)
                {
                    return Ty::Class(m, Vec::new());
                }
            }
        }
        for t in f.top() {
            if matches!(t.kind(), "class_declaration" | "object_declaration")
                && t.child_by_field_name("name")
                    .is_some_and(|n| text(n, &f.src) == name)
            {
                return Ty::Class(Cls::of(f, t), Vec::new());
            }
        }
        for i in f.imports.iter().filter(|i| !i.star) {
            let last = i
                .alias
                .as_deref()
                .unwrap_or_else(|| i.fqn.rsplit('.').next().unwrap_or(""));
            if last == name {
                return self.class_by_fqn(&i.fqn).map_or_else(
                    || ext(i.fqn.rsplit('.').next().unwrap_or(name)),
                    |c| Ty::Class(c, Vec::new()),
                );
            }
        }
        if let Some(c) = self.pkg(&f.pkg).classes.get(name).and_then(|v| v.first()) {
            return Ty::Class(c.clone(), Vec::new());
        }
        for i in f.imports.iter().filter(|i| i.star) {
            if let Some(c) = self.class_by_fqn(&format!("{}.{name}", i.fqn)) {
                return Ty::Class(c, Vec::new());
            }
        }
        ext(name)
    }

    /// The supertypes of a class, in its own type parameters, and `Any`.
    fn supers(&self, cls: &Cls) -> Vec<Ty> {
        let n = cls.node();
        let f = &cls.f;
        let mut out = Vec::new();
        if let Some(ds) = kid(n, &["delegation_specifiers"]) {
            for d in kids(ds) {
                let Some(x) = kids(d).into_iter().next() else {
                    continue;
                };
                let t = match x.kind() {
                    "constructor_invocation" | "explicit_delegation" => {
                        kids(x).into_iter().find(|k| is_type(*k))
                    }
                    _ if is_type(x) => Some(x),
                    _ => None,
                };
                if let Some(t) = t {
                    out.push(self.ty_of(f, t, 0));
                }
            }
        }
        if n.kind() == "enum_entry"
            && let Some(e) = n.parent().and_then(|b| b.parent())
            && e.kind() == "class_declaration"
        {
            out.push(Ty::Class(Cls::of(f, e), Vec::new()));
        }
        if n.kind() == "class_declaration" && has_modifier(n, &f.src, "enum") {
            out.push(ext("Enum"));
        }
        out.push(ext("Any"));
        out
    }

    /// Every supertype of a class, nearest first, with its type arguments in the
    /// class's own type parameters.
    fn ancestors(&self, cls: &Cls) -> Rc<Vec<Ty>> {
        let key = cls.key();
        if let Some(a) = self.ancestors.borrow().get(&key) {
            return a.clone();
        }
        // A cycle (a broken tree) sees no ancestors.
        self.ancestors
            .borrow_mut()
            .insert(key.clone(), Rc::new(Vec::new()));
        let mut out: Vec<Ty> = Vec::new();
        let mut seen = vec![key.clone()];
        let mut queue: VecDeque<Ty> = self.supers(cls).into();
        while let Some(t) = queue.pop_front() {
            if out.len() >= ANCESTORS {
                break;
            }
            match &t {
                Ty::Class(c, args) => {
                    if seen.contains(&c.key()) {
                        continue;
                    }
                    seen.push(c.key());
                    let env: Env = c.tparams().into_iter().zip(args.iter().cloned()).collect();
                    for s in self.supers(c) {
                        queue.push_back(subst(&s, &env));
                    }
                    out.push(t);
                }
                Ty::Ext(n, _) if !out.iter().any(|x| matches!(x, Ty::Ext(m, _) if m == n)) => {
                    out.push(t);
                }
                _ => {}
            }
        }
        let out = Rc::new(out);
        self.ancestors.borrow_mut().insert(key, out.clone());
        out
    }

    fn is_ancestor(&self, a: &Cls, of: &Cls) -> bool {
        self.ancestors(of)
            .iter()
            .any(|t| matches!(t, Ty::Class(c, _) if c == a))
    }

    /// The classes a member lookup on `t` visits, nearest first, each with its type
    /// arguments.
    fn chain(&self, t: &Ty) -> Vec<(Cls, Env)> {
        let (c, args) = match t {
            Ty::Class(c, a) => (c.clone(), a.clone()),
            Ty::Static(c) => match (c.is_object(), c.companion()) {
                (true, _) => (c.clone(), Vec::new()),
                (_, Some(k)) => (k, Vec::new()),
                _ => return Vec::new(),
            },
            _ => return Vec::new(),
        };
        let env: Env = c.tparams().into_iter().zip(args).collect();
        let mut out = vec![(c.clone(), env.clone())];
        for a in self.ancestors(&c).iter() {
            if let Ty::Class(sc, sa) = subst(a, &env) {
                let e: Env = sc.tparams().into_iter().zip(sa).collect();
                out.push((sc, e));
            }
        }
        out
    }

    /// The member functions a call `name` on `t` finds: the first class from `t` up
    /// with a member of that name the arguments fit. Several: overloads the
    /// arguments cannot tell apart.
    fn members(
        &self,
        f: &Rc<KFile>,
        t: &Ty,
        name: &str,
        call: Option<Node>,
        sh: &Shape,
    ) -> Vec<FnRef> {
        for (c, env) in self.chain(t) {
            let fs: Vec<FnRef> = c
                .fns(name, false)
                .into_iter()
                .map(|mut r| {
                    r.env = env.clone();
                    r
                })
                .collect();
            let fs = self.fit(f, call, sh, fs);
            if !fs.is_empty() {
                return fs;
            }
        }
        Vec::new()
    }

    /// The function parameters of a declaration.
    fn fn_params<'a>(&self, r: &'a FnRef) -> Vec<Param<'a>> {
        r.node()
            .map(|n| params(fn_parts(n).params, &r.f.src))
            .unwrap_or_default()
    }

    /// The candidates among `fs` the arguments go to, then the ones whose parameter
    /// types the arguments' types fit, then Kotlin's most specific one.
    fn fit(&self, f: &Rc<KFile>, call: Option<Node>, sh: &Shape, fs: Vec<FnRef>) -> Vec<FnRef> {
        let fs: Vec<FnRef> = fs
            .into_iter()
            .filter(|r| assign(&self.fn_params(r), sh).is_some())
            .collect();
        let Some(call) = call.filter(|c| c.kind() == "call_expression") else {
            return fs;
        };
        if fs.len() < 2 {
            return fs;
        }
        let a = call_args(call, &f.src);
        let mut arg_nodes: Vec<Node> = a.pos.clone();
        arg_nodes.extend(a.named.iter().map(|x| x.1));
        arg_nodes.extend(a.lambda);
        let arg_tys: Vec<Ty> = arg_nodes.iter().map(|x| self.expr_type(f, *x, 0)).collect();
        let ptys = |r: &FnRef| -> Vec<(Ty, bool)> {
            let ps = self.fn_params(r);
            let Some(slots) = assign(&ps, sh) else {
                return Vec::new();
            };
            slots
                .iter()
                .map(|s| match s {
                    Some(j) => (
                        ps[*j]
                            .ty
                            .map_or(Ty::Unknown, |t| subst(&self.ty_of(&r.f, t, 0), &r.env)),
                        ps[*j].vararg,
                    ),
                    None => (Ty::Unknown, false),
                })
                .collect()
        };
        let kept: Vec<FnRef> = fs
            .iter()
            .filter(|r| {
                let ps = ptys(r);
                arg_tys
                    .iter()
                    .zip(ps.iter())
                    .all(|(a, (p, v))| self.arg_fits(a, p, *v))
            })
            .cloned()
            .collect();
        if kept.is_empty() {
            return fs;
        }
        // Kotlin prefers a candidate that needs no default value.
        let needs_default = |r: &FnRef| {
            let ps = self.fn_params(r);
            let used: Vec<usize> = assign(&ps, sh)
                .unwrap_or_default()
                .into_iter()
                .flatten()
                .collect();
            (0..ps.len()).any(|j| ps[j].default && !used.contains(&j))
        };
        let kept = if kept.len() > 1 && kept.iter().any(|r| !needs_default(r)) {
            kept.into_iter().filter(|r| !needs_default(r)).collect()
        } else {
            kept
        };
        if kept.len() > 1 && arg_tys.iter().all(|a| !matches!(a, Ty::Unknown)) {
            let ps: Vec<Vec<(Ty, bool)>> = kept.iter().map(&ptys).collect();
            let narrower = |a: &[(Ty, bool)], b: &[(Ty, bool)]| {
                a.len() == b.len()
                    && a.iter().zip(b).all(|((x, xv), (y, yv))| {
                        xv == yv && !matches!(x, Ty::Unknown) && self.fits(x, y)
                    })
            };
            let best: Vec<usize> = (0..kept.len())
                .filter(|&i| (0..kept.len()).all(|j| i == j || narrower(&ps[i], &ps[j])))
                .collect();
            if let [i] = best[..] {
                return vec![kept[i].clone()];
            }
        }
        kept
    }

    /// An argument of type `a` can go to a parameter of type `p`; to a `vararg` one,
    /// an array of them can too (`parameters = arrayOf(x)`, `*xs`).
    fn arg_fits(&self, a: &Ty, p: &Ty, vararg: bool) -> bool {
        if vararg
            && let Ty::Ext(n, args) = a
            && n.ends_with("Array")
        {
            return match &args[..] {
                [e] => self.fits(e, p),
                _ => true,
            };
        }
        self.fits(a, p)
    }

    /// An argument of type `a` can go to a parameter of type `p`.
    fn fits(&self, a: &Ty, p: &Ty) -> bool {
        match (a, p) {
            (Ty::Unknown, _) | (_, Ty::Unknown) | (_, Ty::Var(_)) | (Ty::Var(_), _) => true,
            (Ty::Null, _) => true,
            (_, Ty::Ext(n, _)) if n == "Any" => true,
            (Ty::Class(c, _), Ty::Class(d, _)) => c == d || self.is_ancestor(d, c),
            (Ty::Static(_), _) => true,
            (Ty::Class(c, _), Ty::Ext(n, _)) => self
                .ancestors(c)
                .iter()
                .any(|t| matches!(t, Ty::Ext(m, _) if m == n || ext_widens(m, n))),
            (Ty::Ext(a, aa), Ty::Ext(b, ba)) => {
                (a == b || ext_widens(a, b))
                    && (aa.len() != ba.len()
                        || aa.iter().zip(ba).all(|(x, y)| {
                            // Two types outside the project: their supertypes are unknown.
                            matches!((x, y), (Ty::Ext(..), Ty::Ext(..))) || self.fits(x, y)
                        }))
            }
            (Ty::Fun(..), Ty::Fun(..)) => true,
            (Ty::Fun(..), Ty::Ext(n, _)) => n.starts_with("Function"),
            (Ty::Fun(..), Ty::Class(c, _)) => c.is_interface(),
            _ => false,
        }
    }

    /// The type a declaration's result or value has: a function's declared result,
    /// else its `= expr` body's; a property's declared type, else its initializer's.
    fn decl_type(&self, f: &Rc<KFile>, n: Node, depth: usize) -> Ty {
        let key = (f.path.clone(), n.start_byte());
        if let Some(t) = self.decl_types.borrow().get(&key) {
            return t.clone();
        }
        if depth > DEPTH {
            return Ty::Unknown;
        }
        // A cycle sees an unknown type.
        self.decl_types
            .borrow_mut()
            .insert(key.clone(), Ty::Unknown);
        let t = match n.kind() {
            "function_declaration" => {
                let p = fn_parts(n);
                match (p.ret, p.body) {
                    (Some(r), _) => self.ty_of(f, r, depth + 1),
                    (None, Some(b)) => match kids(b).first() {
                        Some(e) if e.kind() != "block" => self.expr_type(f, *e, depth + 1),
                        _ => ext("Unit"),
                    },
                    _ => ext("Unit"),
                }
            }
            "property_declaration" => {
                let v = kid(n, &["variable_declaration"]);
                match v.and_then(|v| kids(v).into_iter().find(|x| is_type(*x))) {
                    Some(t) => self.ty_of(f, t, depth + 1),
                    None => match kids(n).into_iter().find(|x| {
                        !matches!(
                            x.kind(),
                            "variable_declaration"
                                | "modifiers"
                                | "getter"
                                | "setter"
                                | "type_constraints"
                                | "type_parameters"
                                | "multi_variable_declaration"
                        ) && !is_type(*x)
                    }) {
                        Some(e) if e.kind() == "property_delegate" => kids(e)
                            .first()
                            .map_or(Ty::Unknown, |x| self.lazy_type(f, *x, depth + 1)),
                        Some(e) => self.expr_type(f, e, depth + 1),
                        None => kid(n, &["getter"])
                            .and_then(|g| kid(g, &["function_body"]))
                            .and_then(|b| kids(b).first().copied())
                            .filter(|e| e.kind() != "block")
                            .map_or(Ty::Unknown, |e| self.expr_type(f, e, depth + 1)),
                    },
                }
            }
            "class_parameter" | "parameter" => kids(n)
                .into_iter()
                .find(|x| is_type(*x))
                .map_or(Ty::Unknown, |t| self.ty_of(f, t, depth + 1)),
            _ => Ty::Unknown,
        };
        self.decl_types.borrow_mut().insert(key, t.clone());
        t
    }

    /// `by lazy { X }` → X's type.
    fn lazy_type(&self, f: &Rc<KFile>, e: Node, depth: usize) -> Ty {
        if e.kind() == "call_expression"
            && callee(e).is_some_and(|c| text(c, &f.src) == "lazy")
            && let Some(l) = call_args(e, &f.src).lambda
        {
            return self.lambda_result(f, l, depth + 1);
        }
        Ty::Unknown
    }

    fn return_type(&self, r: &FnRef, depth: usize) -> Ty {
        match r.node() {
            Some(n) => subst(&self.decl_type(&r.f, n, depth), &r.env),
            None => Ty::Unknown,
        }
    }

    /// The property `name` of a value of type `t`: Some(its type), or None when `t`
    /// has no such property.
    fn prop_type(&self, t: &Ty, name: &str, depth: usize) -> Option<Ty> {
        if depth > DEPTH {
            return Some(Ty::Unknown);
        }
        match t {
            Ty::Class(..) => {
                for (c, env) in self.chain(t) {
                    if let Some(x) = self.own_prop(&c, name, depth) {
                        return Some(subst(&x, &env));
                    }
                }
                None
            }
            Ty::Static(c) => {
                if let Some(n) = c.nested(name) {
                    return Some(if n.is_object() {
                        Ty::Class(n, Vec::new())
                    } else {
                        Ty::Static(n)
                    });
                }
                if c.members().iter().any(|m| {
                    m.kind() == "enum_entry"
                        && kid(*m, &["identifier"]).is_some_and(|i| text(i, &c.f.src) == name)
                }) {
                    return Some(Ty::Class(c.clone(), Vec::new()));
                }
                for (k, env) in self.chain(t) {
                    if let Some(x) = self.own_prop(&k, name, depth) {
                        return Some(subst(&x, &env));
                    }
                }
                None
            }
            Ty::Ext(n, args) => ext_prop(n, args, name),
            _ => Some(Ty::Unknown),
        }
    }

    /// A property declared in `c` itself (a member or a `val` constructor parameter).
    fn own_prop(&self, c: &Cls, name: &str, depth: usize) -> Option<Ty> {
        let src = &c.f.src;
        for m in c.members() {
            if m.kind() == "property_declaration"
                && let Some(v) = kid(m, &["variable_declaration"])
                && kid(v, &["identifier"]).is_some_and(|i| text(i, src) == name)
                && kids(m)
                    .iter()
                    .all(|x| !is_type(*x) || x.end_byte() > v.start_byte())
            {
                return Some(self.decl_type(&c.f, m, depth + 1));
            }
            if matches!(m.kind(), "object_declaration" | "companion_object") {
                let k = Cls::of(&c.f, m);
                if k.name() == name {
                    return Some(Ty::Class(k, Vec::new()));
                }
            }
        }
        let n = c.node();
        if let Some(pc) = kid(n, &["primary_constructor"])
            && let Some(cps) = kid(pc, &["class_parameters"])
        {
            for p in kids(cps) {
                if p.kind() == "class_parameter"
                    && kid(p, &["identifier"]).is_some_and(|i| text(i, src) == name)
                {
                    return Some(self.decl_type(&c.f, p, depth + 1));
                }
            }
        }
        None
    }

    /// The type of expression `e`.
    fn expr_type(&self, f: &Rc<KFile>, e: Node, depth: usize) -> Ty {
        if depth > DEPTH {
            return Ty::Unknown;
        }
        let key = (Rc::as_ptr(f) as usize, e.id());
        if let Some(t) = self.exprs.borrow().get(&key) {
            return t.clone();
        }
        let t = self.expr_type_of(f, e, depth);
        // A type cut short by the depth limit is not kept.
        if depth < DEPTH / 2 || !matches!(t, Ty::Unknown) {
            self.exprs.borrow_mut().insert(key, t.clone());
        }
        t
    }

    fn expr_type_of(&self, f: &Rc<KFile>, e: Node, depth: usize) -> Ty {
        let d = depth + 1;
        match e.kind() {
            "identifier" => {
                let name = text(e, &f.src);
                match name {
                    "null" => Ty::Null,
                    "true" | "false" => ext("Boolean"),
                    _ => self.ident_type(f, e, name, d).unwrap_or(Ty::Unknown),
                }
            }
            "string_literal" | "multiline_string_literal" => ext("String"),
            "number_literal" | "integer_literal" | "long_literal" | "hex_literal" => ext("Int"),
            "real_literal" | "float_literal" => ext("Double"),
            "boolean_literal" => ext("Boolean"),
            "character_literal" => ext("Char"),
            "this_expression" => self.this_type(f, e),
            "super_expression" => self
                .supers_at(f, e)
                .into_iter()
                .next()
                .unwrap_or(Ty::Unknown),
            "parenthesized_expression" => kids(e)
                .first()
                .map_or(Ty::Unknown, |x| self.expr_type(f, *x, d)),
            "as_expression" => kids(e)
                .into_iter()
                .rev()
                .find(|x| is_type(*x))
                .map_or(Ty::Unknown, |t| self.ty_of(f, t, d)),
            "unary_expression" | "postfix_expression" => {
                let t = text(e, &f.src).trim_end();
                match kids(e).first() {
                    Some(x) if t.ends_with("!!") || t.ends_with("++") || t.ends_with("--") => {
                        self.expr_type(f, *x, d)
                    }
                    Some(x) if t.starts_with('-') || t.starts_with('+') => self.expr_type(f, *x, d),
                    Some(_) if t.starts_with('!') => ext("Boolean"),
                    _ => Ty::Unknown,
                }
            }
            "binary_expression" | "elvis_expression" => {
                let op = all(e)
                    .into_iter()
                    .find(|t| !t.is_named())
                    .map(|t| t.kind().to_string())
                    .unwrap_or_default();
                let ks = kids(e);
                let l = ks.first().map_or(Ty::Unknown, |x| self.expr_type(f, *x, d));
                match op.as_str() {
                    "?:" => match l {
                        Ty::Unknown | Ty::Null => {
                            ks.get(1).map_or(Ty::Unknown, |x| self.expr_type(f, *x, d))
                        }
                        t => t,
                    },
                    "==" | "!=" | "<" | ">" | "<=" | ">=" | "&&" | "||" | "===" | "!==" => {
                        ext("Boolean")
                    }
                    "+" if matches!(&l, Ty::Ext(n, _) if n == "String") => l,
                    "+" | "-" if matches!(&l, Ty::Ext(n, _) if COLLECTIONS.contains(&n.as_str()) || MAPS.contains(&n.as_str())) => {
                        l
                    }
                    _ => Ty::Unknown,
                }
            }
            "index_expression" => {
                let l = kids(e)
                    .first()
                    .map_or(Ty::Unknown, |x| self.expr_type(f, operand(*x), d));
                self.index_of(&l)
            }
            "navigation_expression" => {
                let Some((left, op, right)) = nav(e) else {
                    return Ty::Unknown;
                };
                let name = text(right, &f.src);
                if op == "::" {
                    return if name == "class" {
                        Ty::Ext("KClass".to_string(), vec![self.type_or_expr(f, left, d)])
                    } else {
                        Ty::Fun(None, Vec::new(), Box::new(Ty::Unknown))
                    };
                }
                let lt = self.expr_type(f, left, d);
                if matches!(lt, Ty::Unknown) {
                    return Ty::Unknown;
                }
                self.prop_type(&lt, name, d).unwrap_or(Ty::Unknown)
            }
            "call_expression" => self.call_type(f, e, d),
            "lambda_literal" | "anonymous_function" | "callable_reference" => {
                Ty::Fun(None, Vec::new(), Box::new(Ty::Unknown))
            }
            "object_literal" => Ty::Class(Cls::of(f, e), Vec::new()),
            "if_expression" | "when_expression" | "try_expression" => {
                // The first branch whose type is known.
                let branches: Vec<Node> = match e.kind() {
                    "when_expression" => kids(e)
                        .into_iter()
                        .filter(|x| x.kind() == "when_entry")
                        .filter_map(|w| kids(w).last().copied())
                        .collect(),
                    _ => kids(e)
                        .into_iter()
                        .skip(usize::from(e.kind() == "if_expression"))
                        .collect(),
                };
                for b in branches {
                    let b = if b.kind() == "block" || b.kind() == "control_structure_body" {
                        match kids(b).last() {
                            Some(x) => *x,
                            None => continue,
                        }
                    } else {
                        b
                    };
                    match self.expr_type(f, b, d) {
                        Ty::Unknown | Ty::Null => continue,
                        t => return t,
                    }
                }
                Ty::Unknown
            }
            "infix_expression" => {
                let ks = kids(e);
                if ks.len() == 3 && text(ks[1], &f.src) == "to" {
                    return Ty::Ext(
                        "Pair".to_string(),
                        vec![self.expr_type(f, ks[0], d), self.expr_type(f, ks[2], d)],
                    );
                }
                if ks.len() == 3 {
                    let lt = self.expr_type(f, ks[0], d);
                    let name = text(ks[1], &f.src);
                    let fs = self.members(f, &lt, name, None, &Shape::one());
                    let fs = if fs.is_empty() {
                        self.extensions(f, e, &lt, name, None, &Shape::one())
                    } else {
                        fs
                    };
                    if let Some(r) = fs.first() {
                        return self.return_type(r, d);
                    }
                }
                Ty::Unknown
            }
            _ => Ty::Unknown,
        }
    }

    /// `x[i]`'s type.
    fn index_of(&self, t: &Ty) -> Ty {
        match t {
            Ty::Ext(n, a) if MAPS.contains(&n.as_str()) => a.get(1).cloned().unwrap_or(Ty::Unknown),
            Ty::Ext(n, _) if n == "String" => ext("Char"),
            _ => self.elem(t),
        }
    }

    /// A type written as a value (`Foo::class`): the class, else the expression's type.
    fn type_or_expr(&self, f: &Rc<KFile>, n: Node, depth: usize) -> Ty {
        match self.expr_type(f, n, depth) {
            Ty::Static(c) => Ty::Class(c, Vec::new()),
            t => t,
        }
    }

    /// The element type of a collection, an array or a map (its entries).
    fn elem(&self, t: &Ty) -> Ty {
        match t {
            Ty::Ext(n, a) if COLLECTIONS.contains(&n.as_str()) => {
                a.first().cloned().unwrap_or(Ty::Unknown)
            }
            Ty::Ext(n, a) if MAPS.contains(&n.as_str()) => Ty::Ext("Entry".to_string(), a.clone()),
            Ty::Ext(n, _) if n == "String" || n == "CharSequence" => ext("Char"),
            Ty::Ext(n, _) if n.ends_with("Array") && n != "Array" => {
                ext(n.trim_end_matches("Array"))
            }
            Ty::Class(..) => {
                for (c, env) in self.chain(t) {
                    for s in self.supers(&c) {
                        if let Ty::Ext(n, _) = &s
                            && (COLLECTIONS.contains(&n.as_str()) || MAPS.contains(&n.as_str()))
                        {
                            return self.elem(&subst(&s, &env));
                        }
                    }
                }
                Ty::Unknown
            }
            _ => Ty::Unknown,
        }
    }

    /// The type of `this` at `e` (`this@Label` names a class or a function).
    fn this_type(&self, f: &Rc<KFile>, e: Node) -> Ty {
        let label = kid(e, &["identifier", "type_identifier"]).map(|l| text(l, &f.src).to_string());
        let Some(label) = label else {
            return self
                .receivers(f, e)
                .into_iter()
                .next()
                .unwrap_or(Ty::Unknown);
        };
        let mut cur = e.parent();
        while let Some(n) = cur {
            if is_class(n) && Cls::of(f, n).name() == label {
                return Cls::of(f, n).this_ty();
            }
            if n.kind() == "function_declaration"
                && n.child_by_field_name("name")
                    .is_some_and(|x| text(x, &f.src) == label)
                && let Some(r) = fn_parts(n).recv
            {
                return self.ty_of(f, r, 0);
            }
            if n.kind() == "lambda_literal"
                && let Some(c) = lambda_call(n)
                && call_name(c, &f.src).as_deref() == Some(label.as_str())
                && let (Some(r), _) = self.lambda_info(f, n, 0)
            {
                return r;
            }
            cur = n.parent();
        }
        Ty::Unknown
    }

    /// The supertypes of the class around `e` (`super<T>`: T only).
    fn supers_at(&self, f: &Rc<KFile>, e: Node) -> Vec<Ty> {
        if let Some(t) = kids(e).into_iter().find(|x| is_type(*x)) {
            return vec![self.ty_of(f, t, 0)];
        }
        let Some(c) = enclosing_classes(e).into_iter().next() else {
            return Vec::new();
        };
        let cls = Cls::of(f, c);
        let env: Env = Env::new();
        self.supers(&cls)
            .into_iter()
            .map(|s| subst(&s, &env))
            .collect()
    }

    /// The implicit receivers at `at`, innermost first: lambdas with a receiver, an
    /// extension function's receiver, the classes around and their companions.
    fn receivers(&self, f: &Rc<KFile>, at: Node) -> Vec<Ty> {
        let mut out = Vec::new();
        let mut cur = at.parent();
        let mut child = at;
        while let Some(n) = cur {
            match n.kind() {
                "lambda_literal" => {
                    if let (Some(r), _) = self.lambda_info(f, n, 0) {
                        out.push(r);
                    }
                }
                "function_declaration" => {
                    if let Some(r) = fn_parts(n).recv
                        && child.start_byte() >= r.end_byte()
                    {
                        out.push(self.ty_of(f, r, 0));
                    }
                }
                _ if is_class(n) => {
                    let c = Cls::of(f, n);
                    out.push(c.this_ty());
                    if !c.is_object()
                        && let Some(k) = c.companion()
                    {
                        out.push(Ty::Class(k, Vec::new()));
                    }
                }
                _ => {}
            }
            child = n;
            cur = n.parent();
        }
        out
    }

    /// The type of identifier `id` (`name`) used as a value at its place.
    fn ident_type(&self, f: &Rc<KFile>, id: Node, name: &str, depth: usize) -> Option<Ty> {
        if depth > DEPTH {
            return None;
        }
        let src = &f.src;
        let mut child = id;
        let mut cur = id.parent();
        while let Some(n) = cur {
            match n.kind() {
                "lambda_literal" => {
                    let ps = kid(n, &["lambda_parameters"]);
                    match ps {
                        Some(lp) => {
                            for (i, v) in kids(lp).into_iter().enumerate() {
                                if v.kind() == "variable_declaration"
                                    && kid(v, &["identifier"]).is_some_and(|x| text(x, src) == name)
                                {
                                    return Some(match kids(v).into_iter().find(|x| is_type(*x)) {
                                        Some(t) => self.ty_of(f, t, depth),
                                        None => self
                                            .lambda_info(f, n, depth)
                                            .1
                                            .get(i)
                                            .cloned()
                                            .unwrap_or(Ty::Unknown),
                                    });
                                }
                                // `(a, b) ->`: the components of a pair or a map entry.
                                if v.kind() == "multi_variable_declaration"
                                    && let Some(j) = kids(v).into_iter().position(|x| {
                                        kid(x, &["identifier"])
                                            .is_some_and(|x| text(x, src) == name)
                                    })
                                {
                                    let whole = self
                                        .lambda_info(f, n, depth)
                                        .1
                                        .get(i)
                                        .cloned()
                                        .unwrap_or(Ty::Unknown);
                                    return Some(component(&whole, j));
                                }
                            }
                        }
                        None if name == "it" => {
                            return Some(
                                self.lambda_info(f, n, depth)
                                    .1
                                    .first()
                                    .cloned()
                                    .unwrap_or(Ty::Unknown),
                            );
                        }
                        None => {}
                    }
                    if let Some(t) = self.local_before(f, n, child, name, depth) {
                        return Some(t);
                    }
                }
                "block" | "statements" | "control_structure_body" | "source_file" => {
                    if let Some(t) = self.local_before(f, n, child, name, depth) {
                        return Some(t);
                    }
                }
                "for_statement" => {
                    let ks = kids(n);
                    if let Some(v) = ks.iter().find(|k| k.kind() == "variable_declaration")
                        && kid(*v, &["identifier"]).is_some_and(|x| text(x, src) == name)
                        && let Some(it) = ks
                            .iter()
                            .find(|k| k.start_byte() > v.end_byte() && k.kind() != "block")
                        && child.start_byte() > it.end_byte()
                    {
                        return Some(match kids(*v).into_iter().find(|x| is_type(*x)) {
                            Some(t) => self.ty_of(f, t, depth),
                            None => self.elem(&self.expr_type(f, *it, depth)),
                        });
                    }
                }
                "catch_block" => {
                    if kid(n, &["identifier"]).is_some_and(|x| text(x, src) == name) {
                        return Some(
                            kids(n)
                                .into_iter()
                                .find(|x| is_type(*x))
                                .map_or(Ty::Unknown, |t| self.ty_of(f, t, depth)),
                        );
                    }
                }
                "if_expression" => {
                    if let Some(c) = n.child_by_field_name("condition")
                        && child != c
                        && kids(n)
                            .into_iter()
                            .find(|k| k.start_byte() >= c.end_byte())
                            .is_some_and(|then| then == child)
                        && let Some(t) = smart_cast(c, name, src)
                    {
                        return Some(self.ty_of(f, t, depth));
                    }
                }
                "when_entry" => {
                    if let Some(c) = n.child_by_field_name("condition")
                        && child != c
                    {
                        let subject = n
                            .parent()
                            .and_then(|w| kid(w, &["when_subject"]))
                            .and_then(|s| kids(s).last().copied());
                        let t = match subject {
                            Some(s) if text(s, src) == name && c.kind() == "type_test" => {
                                (!text(c, src).trim_start().starts_with('!'))
                                    .then(|| kids(c).into_iter().find(|x| is_type(*x)))
                                    .flatten()
                            }
                            None => smart_cast(c, name, src),
                            _ => None,
                        };
                        if let Some(t) = t {
                            return Some(self.ty_of(f, t, depth));
                        }
                    }
                }
                "function_declaration" | "secondary_constructor" | "anonymous_function" => {
                    let ps = kid(n, &["function_value_parameters"]);
                    if let Some(p) = params(ps, src).into_iter().find(|p| p.name == name) {
                        let t = p.ty.map_or(Ty::Unknown, |t| self.ty_of(f, t, depth));
                        return Some(if p.vararg {
                            Ty::Ext("Array".to_string(), vec![t])
                        } else {
                            t
                        });
                    }
                }
                "class_declaration" => {
                    // Constructor parameters: seen by property initializers, `init` blocks
                    // and the supertype list, not by member functions.
                    let member = (child.kind() == "class_body")
                        .then(|| {
                            let mut m = id;
                            while m.parent() != Some(child) {
                                m = m.parent()?;
                            }
                            Some(m)
                        })
                        .flatten();
                    let sees = member.is_none_or(|m| {
                        matches!(m.kind(), "property_declaration" | "anonymous_initializer")
                    });
                    if sees
                        && let Some(pc) = kid(n, &["primary_constructor"])
                        && let Some(cps) = kid(pc, &["class_parameters"])
                        && child.kind() != "primary_constructor"
                    {
                        for p in kids(cps) {
                            if p.kind() == "class_parameter"
                                && kid(p, &["identifier"]).is_some_and(|x| text(x, src) == name)
                            {
                                return Some(self.decl_type(f, p, depth));
                            }
                        }
                    }
                }
                _ => {}
            }
            child = n;
            cur = n.parent();
        }
        // A capitalized project class name is the class (properties are not so named).
        if name.starts_with(|c: char| c.is_uppercase())
            && let Ty::Class(c, _) = self.simple_type(f, id, name)
        {
            return Some(if c.is_object() {
                Ty::Class(c, Vec::new())
            } else {
                Ty::Static(c)
            });
        }
        for r in self.receivers(f, id) {
            if let Some(t) = self.prop_type(&r, name, depth) {
                return Some(t);
            }
        }
        if let Some(t) = self.top_prop(f, name, depth) {
            return Some(t);
        }
        if name.starts_with(|c: char| c.is_uppercase()) {
            return Some(match self.simple_type(f, id, name) {
                Ty::Class(c, _) if c.is_object() => Ty::Class(c, Vec::new()),
                Ty::Class(c, _) => Ty::Static(c),
                _ => Ty::Ext(name.to_string(), Vec::new()),
            });
        }
        None
    }

    /// A local `val` / `var` named `name` declared in `scope` before `child`.
    fn local_before(
        &self,
        f: &Rc<KFile>,
        scope: Node,
        child: Node,
        name: &str,
        depth: usize,
    ) -> Option<Ty> {
        let mut found = None;
        for k in kids(scope) {
            if k.start_byte() >= child.start_byte() {
                break;
            }
            if k.kind() == "property_declaration"
                && let Some(v) = kid(k, &["variable_declaration"])
                && kid(v, &["identifier"]).is_some_and(|x| text(x, &f.src) == name)
            {
                found = Some(k);
            }
        }
        found.map(|k| self.decl_type(f, k, depth))
    }

    /// A top-level property `name` of the file's package or an import.
    fn top_prop(&self, f: &Rc<KFile>, name: &str, depth: usize) -> Option<Ty> {
        let pkg = self.pkg(&f.pkg);
        let at = |(file, start): &(Rc<KFile>, usize)| -> Ty {
            let n = file
                .tree
                .root_node()
                .descendant_for_byte_range(*start, *start)
                .and_then(|mut n| {
                    loop {
                        if n.kind() == "property_declaration" && n.start_byte() == *start {
                            break Some(n);
                        }
                        n = n.parent()?;
                    }
                });
            n.map_or(Ty::Unknown, |n| self.decl_type(file, n, depth))
        };
        if let Some(p) = pkg.props.get(name).and_then(|v| v.first()) {
            return Some(at(p));
        }
        for i in &f.imports {
            let (pkg_name, last) = if i.star {
                (i.fqn.as_str(), name)
            } else {
                match i.fqn.rsplit_once('.') {
                    Some((p, l)) if i.alias.as_deref().unwrap_or(l) == name => (p, l),
                    _ => continue,
                }
            };
            if let Some(p) = self.pkg(pkg_name).props.get(last).and_then(|v| v.first()) {
                return Some(at(p));
            }
            if let Some(c) = self.class_by_fqn(pkg_name)
                && let Some(t) = self.prop_type(&Ty::Static(c), last, depth)
            {
                return Some(t);
            }
        }
        None
    }

    /// A lambda's receiver and parameter types, from the call it is passed to.
    fn lambda_info(&self, f: &Rc<KFile>, l: Node, depth: usize) -> (Option<Ty>, Vec<Ty>) {
        let key = (f.path.clone(), l.start_byte());
        if let Some(x) = self.lambdas.borrow().get(&key) {
            return x.clone();
        }
        self.lambdas
            .borrow_mut()
            .insert(key.clone(), (None, Vec::new()));
        let out = self.lambda_info_of(f, l, depth);
        self.lambdas.borrow_mut().insert(key, out.clone());
        out
    }

    fn lambda_info_of(&self, f: &Rc<KFile>, l: Node, depth: usize) -> (Option<Ty>, Vec<Ty>) {
        let none = (None, Vec::new());
        if depth > DEPTH {
            return none;
        }
        let Some(call) = lambda_call(l) else {
            return none;
        };
        let src = &f.src;
        let Some(callee) = callee(call) else {
            return none;
        };
        let (recv, name): (Option<Ty>, &str) = match nav(callee) {
            Some((left, op, right)) if op != "::" => {
                (Some(self.expr_type(f, left, depth + 1)), text(right, src))
            }
            _ if callee.kind() == "identifier" => (None, text(callee, src)),
            _ => return none,
        };
        let this = || {
            recv.clone().unwrap_or_else(|| {
                self.receivers(f, call)
                    .into_iter()
                    .next()
                    .unwrap_or(Ty::Unknown)
            })
        };
        let args = call_args(call, src);
        match name {
            "apply" | "run" if recv.is_some() || name == "apply" => {
                return (Some(this()), Vec::new());
            }
            "also" | "let" | "takeIf" | "takeUnless" | "use" => return (None, vec![this()]),
            "with" => {
                return (
                    args.pos.first().map(|a| self.expr_type(f, *a, depth + 1)),
                    Vec::new(),
                );
            }
            "buildString" => return (Some(ext("StringBuilder")), Vec::new()),
            "buildList" => {
                return (
                    Some(Ty::Ext("MutableList".to_string(), vec![Ty::Unknown])),
                    Vec::new(),
                );
            }
            "buildSet" => {
                return (
                    Some(Ty::Ext("MutableSet".to_string(), vec![Ty::Unknown])),
                    Vec::new(),
                );
            }
            "repeat" => return (None, vec![ext("Int")]),
            _ => {}
        }
        if let Some(r) = &recv
            && !matches!(r, Ty::Class(..) | Ty::Static(_))
        {
            if ELEM_LAMBDAS.contains(&name) {
                return (None, vec![self.elem(r)]);
            }
            if INDEXED_LAMBDAS.contains(&name) {
                return (None, vec![ext("Int"), self.elem(r)]);
            }
            if name == "getOrPut" || name == "getOrElse" || name == "lazy" {
                return none;
            }
        }
        // A project function: the function type of the parameter the lambda goes to.
        let sh = Shape::of(&args, src);
        let fs = match &recv {
            Some(r) => {
                let fs = self.members(f, r, name, Some(call), &sh);
                if fs.is_empty() {
                    self.extensions(f, call, r, name, Some(call), &sh)
                } else {
                    fs
                }
            }
            None => match self.unqualified(f, call, name, &sh) {
                Lookup::Found(fs, _) => fs,
                _ => Vec::new(),
            },
        };
        let Some(r) = fs.first() else {
            if let Some(rt) = &recv
                && ELEM_LAMBDAS.contains(&name)
            {
                return (None, vec![self.elem(rt)]);
            }
            return none;
        };
        let ps = self.fn_params(r);
        let Some(slots) = assign(&ps, &sh) else {
            return none;
        };
        let mut nodes: Vec<Node> = args.pos.clone();
        nodes.extend(args.named.iter().map(|x| x.1));
        nodes.extend(args.lambda);
        let Some(i) = nodes.iter().position(|n| {
            *n == l || (n.kind() == "annotated_lambda" && kid(*n, &["lambda_literal"]) == Some(l))
        }) else {
            return none;
        };
        let Some(Some(j)) = slots.get(i) else {
            return none;
        };
        let Some(t) = ps[*j].ty else { return none };
        match subst(&self.ty_of(&r.f, t, depth + 1), &r.env) {
            Ty::Fun(rv, ps, _) => (rv.map(|b| *b), ps),
            _ => none,
        }
    }

    /// The type of a lambda's last expression.
    fn lambda_result(&self, f: &Rc<KFile>, l: Node, depth: usize) -> Ty {
        kids(l)
            .into_iter()
            .rfind(|k| k.kind() != "lambda_parameters")
            .map_or(Ty::Unknown, |x| self.expr_type(f, x, depth + 1))
    }

    /// The type of a call expression.
    fn call_type(&self, f: &Rc<KFile>, call: Node, depth: usize) -> Ty {
        let src = &f.src;
        let Some(callee) = callee(call) else {
            return Ty::Unknown;
        };
        let args = call_args(call, src);
        let sh = Shape::of(&args, src);
        let targs: Vec<Ty> = kid(call, &["type_arguments"])
            .map(|a| {
                kids(a)
                    .into_iter()
                    .map(|x| self.ty_of(f, x, depth))
                    .collect()
            })
            .unwrap_or_default();
        let first_arg = || {
            args.pos
                .first()
                .map_or(Ty::Unknown, |a| self.expr_type(f, *a, depth))
        };
        if callee.kind() == "identifier" {
            let name = text(callee, src);
            if name.starts_with(|c: char| c.is_uppercase())
                && let Ty::Class(c, _) = self.simple_type(f, callee, name)
                && !c.is_object()
            {
                return Ty::Class(c, targs);
            }
            match self.unqualified(f, call, name, &sh) {
                Lookup::Found(fs, _) => return self.return_type(&fs[0], depth),
                Lookup::Unsure => {}
                Lookup::None => {}
            }
            let coll = |n: &str| {
                let a = if targs.is_empty() {
                    vec![first_arg()]
                } else {
                    targs.clone()
                };
                Ty::Ext(n.to_string(), a)
            };
            return match name {
                "listOf" | "listOfNotNull" | "emptyList" => coll("List"),
                "mutableListOf" | "arrayListOf" => coll("MutableList"),
                "setOf" | "emptySet" | "linkedSetOf" => coll("Set"),
                "mutableSetOf" | "hashSetOf" | "linkedSetOf_" => coll("MutableSet"),
                "arrayOf" | "emptyArray" => coll("Array"),
                "typeOf" => ext("KType"),
                "sequenceOf" => coll("Sequence"),
                "mapOf" | "emptyMap" => Ty::Ext("Map".to_string(), targs),
                "mutableMapOf" | "linkedMapOf" | "hashMapOf" => {
                    Ty::Ext("MutableMap".to_string(), targs)
                }
                "requireNotNull" | "checkNotNull" => first_arg(),
                "apply" | "also" => self
                    .receivers(f, call)
                    .into_iter()
                    .next()
                    .unwrap_or(Ty::Unknown),
                "run" | "with" => args
                    .lambda
                    .map_or(Ty::Unknown, |l| self.lambda_result(f, l, depth)),
                "buildString" => ext("String"),
                "buildList" => Ty::Ext("List".to_string(), vec![Ty::Unknown]),
                "String" => ext("String"),
                _ => Ty::Unknown,
            };
        }
        let Some((left, op, right)) = nav(callee) else {
            return Ty::Unknown;
        };
        if op == "::" {
            return Ty::Unknown;
        }
        let name = text(right, src);
        let lt = if left.kind() == "super_expression" {
            let sups = self.supers_at(f, left);
            for s in &sups {
                let fs = self.members(f, s, name, Some(call), &sh);
                if let Some(r) = fs.first() {
                    return self.return_type(r, depth);
                }
            }
            return Ty::Unknown;
        } else {
            self.expr_type(f, left, depth)
        };
        if let Ty::Static(c) | Ty::Class(c, _) = &lt
            && let Some(n) = c.nested(name)
            && !n.is_object()
        {
            return Ty::Class(n, targs);
        }
        let fs = self.members(f, &lt, name, Some(call), &sh);
        let fs = if fs.is_empty() {
            self.extensions(f, call, &lt, name, Some(call), &sh)
        } else {
            fs
        };
        if let Some(r) = fs.first() {
            return self.return_type(r, depth);
        }
        match name {
            "apply" | "also" | "takeIf" | "takeUnless" => lt,
            "let" | "run" => args
                .lambda
                .map_or(Ty::Unknown, |l| self.lambda_result(f, l, depth)),
            _ => ext_call(
                &lt,
                name,
                || {
                    args.lambda
                        .map_or(Ty::Unknown, |l| self.lambda_result(f, l, depth))
                },
                self.elem(&lt),
            ),
        }
    }

    /// The extension functions named `name` visible at `at` whose receiver type
    /// `recv` fits, fitted to the arguments.
    fn extensions(
        &self,
        f: &Rc<KFile>,
        at: Node,
        recv: &Ty,
        name: &str,
        call: Option<Node>,
        sh: &Shape,
    ) -> Vec<FnRef> {
        let mut cands: Vec<FnRef> = Vec::new();
        let push = |cs: Vec<FnRef>, out: &mut Vec<FnRef>| {
            for c in cs {
                if !out.iter().any(|o| o.same(&c)) {
                    out.push(c);
                }
            }
        };
        // Member extensions of the classes around (a companion's `ClassName.plusParameter`).
        for r in self.receivers(f, at) {
            for (c, env) in self.chain(&r) {
                push(
                    c.fns(name, true)
                        .into_iter()
                        .map(|mut x| {
                            x.env = env.clone();
                            x
                        })
                        .collect(),
                    &mut cands,
                );
            }
        }
        push(self.top_fns(f, name), &mut cands);
        let cands: Vec<FnRef> = cands
            .into_iter()
            .filter(|r| {
                r.node().and_then(|n| fn_parts(n).recv).is_some_and(|rt| {
                    let p = subst(&self.ty_of(&r.f, rt, 0), &r.env);
                    match (&p, recv) {
                        (_, Ty::Unknown) => true,
                        _ => self.fits(recv, &p),
                    }
                })
            })
            .collect();
        let fs = self.fit(f, call, sh, cands);
        // Kotlin picks the extension with the most specific receiver.
        if fs.len() > 1 && !matches!(recv, Ty::Unknown) {
            let rts: Vec<Ty> = fs
                .iter()
                .map(|r| {
                    r.node()
                        .and_then(|n| fn_parts(n).recv)
                        .map_or(Ty::Unknown, |rt| self.ty_of(&r.f, rt, 0))
                })
                .collect();
            let best: Vec<usize> = (0..fs.len())
                .filter(|&i| {
                    !matches!(rts[i], Ty::Unknown | Ty::Var(_))
                        && (0..fs.len()).all(|j| i == j || self.fits(&rts[i], &rts[j]))
                })
                .collect();
            if let [i] = best[..] {
                return vec![fs[i].clone()];
            }
        }
        fs
    }

    /// The top-level functions named `name` visible in `f`: its package, explicit
    /// imports (a companion's member too), `.*` imports.
    fn top_fns(&self, f: &Rc<KFile>, name: &str) -> Vec<FnRef> {
        let mut out: Vec<FnRef> = self.pkg(&f.pkg).fns.get(name).cloned().unwrap_or_default();
        for i in &f.imports {
            if i.star {
                out.extend(self.pkg(&i.fqn).fns.get(name).cloned().unwrap_or_default());
                if let Some(c) = self.class_by_fqn(&i.fqn) {
                    out.extend(c.fns(name, false));
                    out.extend(c.fns(name, true));
                }
                continue;
            }
            let Some((p, last)) = i.fqn.rsplit_once('.') else {
                continue;
            };
            if i.alias.as_deref().unwrap_or(last) != name {
                continue;
            }
            out.extend(self.pkg(p).fns.get(last).cloned().unwrap_or_default());
            if let Some(c) = self.class_by_fqn(p) {
                out.extend(c.fns(last, false));
                out.extend(c.fns(last, true));
            }
        }
        let mut seen: Vec<FnRef> = Vec::new();
        for r in out {
            if !seen.iter().any(|s| s.same(&r)) {
                seen.push(r);
            }
        }
        seen
    }

    /// What an unqualified call `name(…)` at `at` finds: a local function, a member
    /// or extension of the innermost implicit receiver that has one, a top-level
    /// function of the package or an import.
    fn unqualified(&self, f: &Rc<KFile>, at: Node, name: &str, sh: &Shape) -> Lookup {
        let call = (at.kind() == "call_expression").then_some(at);
        // Local functions in the blocks around.
        let mut cur = at.parent();
        while let Some(n) = cur {
            if matches!(n.kind(), "block" | "statements" | "lambda_literal") {
                let fs: Vec<FnRef> = kids(n)
                    .into_iter()
                    .filter(|k| {
                        k.kind() == "function_declaration"
                            && k.child_by_field_name("name")
                                .is_some_and(|x| text(x, &f.src) == name)
                    })
                    .map(|k| FnRef {
                        f: f.clone(),
                        start: k.start_byte(),
                        env: Env::new(),
                    })
                    .collect();
                let fs = self.fit(f, call, sh, fs);
                if !fs.is_empty() {
                    return Lookup::Found(fs, None);
                }
            }
            if is_class(n) {
                break;
            }
            cur = n.parent();
        }
        let mut unsure = false;
        for r in self.receivers(f, at) {
            if matches!(r, Ty::Unknown) {
                unsure = true;
                continue;
            }
            let fs = self.members(f, &r, name, call, sh);
            if !fs.is_empty() {
                return Lookup::Found(fs, Some(r));
            }
        }
        for r in self.receivers(f, at) {
            if matches!(r, Ty::Unknown) {
                continue;
            }
            let fs = self.extensions(f, at, &r, name, call, sh);
            if !fs.is_empty() {
                return Lookup::Found(fs, Some(r));
            }
        }
        let tops: Vec<FnRef> = self
            .top_fns(f, name)
            .into_iter()
            .filter(|r| r.node().is_some_and(|n| fn_parts(n).recv.is_none()))
            .collect();
        let fs = self.fit(f, call, sh, tops);
        if !fs.is_empty() {
            return Lookup::Found(fs, None);
        }
        if unsure { Lookup::Unsure } else { Lookup::None }
    }
}

/// Component `j` of a destructured value (`(a, b)`: a pair, a map entry).
fn component(t: &Ty, j: usize) -> Ty {
    match t {
        Ty::Ext(n, a) if matches!(n.as_str(), "Pair" | "Entry" | "Triple" | "MutableEntry") => {
            a.get(j).cloned().unwrap_or(Ty::Unknown)
        }
        Ty::Ext(n, _) if n == "KTypeProjection" => match j {
            0 => ext("KVariance"),
            1 => ext("KType"),
            _ => Ty::Unknown,
        },
        _ => Ty::Unknown,
    }
}

/// Standard properties of types outside the project.
fn ext_prop(n: &str, a: &[Ty], name: &str) -> Option<Ty> {
    let arg = |i: usize| a.get(i).cloned().unwrap_or(Ty::Unknown);
    Some(match name {
        "size" | "length" | "lastIndex" | "ordinal" => ext("Int"),
        "indices" => ext("IntRange"),
        "keys" if MAPS.contains(&n) => Ty::Ext("Set".to_string(), vec![arg(0)]),
        "values" if MAPS.contains(&n) => Ty::Ext("Collection".to_string(), vec![arg(1)]),
        "entries" if MAPS.contains(&n) => Ty::Ext(
            "Set".to_string(),
            vec![Ty::Ext("Entry".to_string(), a.to_vec())],
        ),
        "key" | "first" if n == "Entry" || n == "Pair" => arg(0),
        "value" | "second" if n == "Entry" || n == "Pair" => arg(1),
        "java" if n == "KClass" => Ty::Ext("Class".to_string(), a.to_vec()),
        // kotlin.reflect: the types of parameters, callables and type arguments.
        "type" if n == "KParameter" || n == "KTypeProjection" => ext("KType"),
        "returnType"
            if n.starts_with("KProperty") || n.starts_with("KFunction") || n == "KCallable" =>
        {
            ext("KType")
        }
        "arguments" if n == "KType" => Ty::Ext("List".to_string(), vec![ext("KTypeProjection")]),
        "upperBounds" if n == "KTypeParameter" => Ty::Ext("List".to_string(), vec![ext("KType")]),
        "classifier" if n == "KType" => ext("KClassifier"),
        "simpleName" | "qualifiedName" | "name" | "message" => ext("String"),
        _ => return None,
    })
}

/// Standard methods of types outside the project. `lambda` gives the trailing lambda's
/// result type, `el` the receiver's element type.
fn ext_call(t: &Ty, name: &str, lambda: impl Fn() -> Ty, el: Ty) -> Ty {
    let Ty::Ext(n, a) = t else {
        return match name {
            "map" | "mapNotNull" | "mapIndexed" if matches!(t, Ty::Unknown) => {
                Ty::Ext("List".to_string(), vec![lambda()])
            }
            "toString" => ext("String"),
            "hashCode" => ext("Int"),
            "equals" => ext("Boolean"),
            _ => Ty::Unknown,
        };
    };
    let n = n.as_str();
    let coll = COLLECTIONS.contains(&n);
    let map = MAPS.contains(&n);
    let list = |x: Ty| Ty::Ext("List".to_string(), vec![x]);
    match name {
        "toString"
        | "joinToString"
        | "trimIndent"
        | "trimMargin"
        | "trim"
        | "lowercase"
        | "uppercase"
        | "capitalize"
        | "decapitalize"
        | "replace"
        | "substring"
        | "substringBefore"
        | "substringAfter"
        | "substringBeforeLast"
        | "substringAfterLast"
        | "removePrefix"
        | "removeSuffix"
        | "removeSurrounding"
        | "padStart"
        | "padEnd"
        | "repeat"
        | "format"
        | "replaceFirstChar"
            if n == "String" || name == "toString" || name == "joinToString" =>
        {
            ext("String")
        }
        "split" | "lines" if n == "String" => list(ext("String")),
        "hashCode" | "indexOf" | "lastIndexOf" | "compareTo" | "toInt" => ext("Int"),
        "equals" | "isEmpty" | "isNotEmpty" | "isBlank" | "isNotBlank" | "contains"
        | "containsKey" | "startsWith" | "endsWith" | "add" | "remove"
            if !(map && name == "remove") =>
        {
            ext("Boolean")
        }
        "first" | "last" | "single" | "firstOrNull" | "lastOrNull" | "singleOrNull" | "find"
        | "findLast" | "elementAt" | "elementAtOrNull" | "getOrNull" | "random" | "removeAt"
        | "removeFirst" | "removeLast" | "maxBy" | "minBy" | "maxByOrNull" | "minByOrNull"
        | "maxOrNull" | "minOrNull" | "next" | "previous" | "peek" | "poll" | "pop" | "single_"
            if coll =>
        {
            el
        }
        "get" | "getOrElse" if coll => el,
        "get" | "getValue" | "getOrDefault" | "getOrPut" | "getOrElse" | "remove" if map => {
            a.get(1).cloned().unwrap_or(Ty::Unknown)
        }
        "filter" | "filterNot" | "filterNotNull" | "sorted" | "sortedBy" | "sortedWith"
        | "sortedDescending" | "sortedByDescending" | "reversed" | "asReversed" | "distinct"
        | "distinctBy" | "take" | "drop" | "takeLast" | "dropLast" | "takeWhile" | "dropWhile"
        | "toList" | "toMutableList" | "shuffled" | "subList" | "plus" | "minus" | "onEach"
        | "orEmpty" | "asIterable" | "asSequence" | "toTypedArray" | "requireNoNulls"
            if coll =>
        {
            list(el)
        }
        "toSet" | "toMutableSet" | "toSortedSet" | "toHashSet" if coll => {
            Ty::Ext("Set".to_string(), vec![el])
        }
        "toMap" | "toMutableMap" | "plus" | "minus" | "filter" | "filterKeys" | "filterValues"
        | "orEmpty" | "toSortedMap"
            if map =>
        {
            t.clone()
        }
        "map" | "mapNotNull" | "flatMap" | "mapIndexed" => {
            let r = lambda();
            list(if name == "flatMap" { Ty::Unknown } else { r })
        }
        "iterator" if coll => Ty::Ext("Iterator".to_string(), vec![el]),
        "count" | "sumOf" => ext("Int"),
        _ => Ty::Unknown,
    }
}

/// `a` is a subtype of `b` among standard types.
fn ext_widens(a: &str, b: &str) -> bool {
    match b {
        "CharSequence" | "Comparable" => {
            matches!(a, "String" | "StringBuilder") || b == "Comparable"
        }
        "Number" => matches!(a, "Int" | "Long" | "Double" | "Float" | "Short" | "Byte"),
        "Iterable" | "Collection" => COLLECTIONS.contains(&a) && a != "Iterator" && a != "Sequence",
        "MutableCollection" | "MutableIterable" => {
            a.starts_with("Mutable") || a.contains("Array") || a.ends_with("Set")
        }
        "List" => matches!(a, "MutableList" | "ArrayList"),
        "MutableList" => a == "ArrayList",
        "Set" => matches!(
            a,
            "MutableSet" | "LinkedHashSet" | "HashSet" | "SortedSet" | "TreeSet"
        ),
        "MutableSet" => matches!(a, "LinkedHashSet" | "HashSet" | "TreeSet"),
        "Map" => MAPS.contains(&a),
        "MutableMap" => matches!(a, "LinkedHashMap" | "HashMap" | "TreeMap"),
        "Type" => matches!(a, "Class"),
        "Throwable" | "Exception" => a.ends_with("Exception") || a.ends_with("Error"),
        "Appendable" => matches!(a, "StringBuilder"),
        _ => false,
    }
}

/// `x is T` in a condition (`&&` chains too), not negated: T.
fn smart_cast<'t>(c: Node<'t>, name: &str, src: &str) -> Option<Node<'t>> {
    let mut stack = vec![c];
    while let Some(n) = stack.pop() {
        match n.kind() {
            "is_expression" => {
                let negated = all(n).iter().any(|t| !t.is_named() && t.kind() == "!is");
                if !negated
                    && n.child_by_field_name("left")
                        .is_some_and(|l| text(l, src) == name)
                {
                    return n.child_by_field_name("right");
                }
            }
            "binary_expression" => {
                if all(n).iter().any(|t| !t.is_named() && t.kind() == "&&") {
                    stack.extend(kids(n));
                }
            }
            "parenthesized_expression" => stack.extend(kids(n)),
            _ => {}
        }
    }
    None
}

/// The call a lambda is an argument of.
fn lambda_call(l: Node) -> Option<Node> {
    let p = l.parent()?;
    match p.kind() {
        "annotated_lambda" => p.parent().filter(|c| c.kind() == "call_expression"),
        "value_argument" => p
            .parent()
            .and_then(|a| a.parent())
            .filter(|c| c.kind() == "call_expression"),
        _ => None,
    }
}

/// The name a call calls (`a.b(…)` → `b`).
fn call_name(c: Node, src: &str) -> Option<String> {
    let callee = callee(c)?;
    match nav(callee) {
        Some((_, _, r)) => Some(text(r, src).to_string()),
        None if callee.kind() == "identifier" => Some(text(callee, src).to_string()),
        None => None,
    }
}

/// The definition `--at` names.
struct Target {
    def: Def,
    /// The function (None: the class's constructors).
    start: Option<usize>,
    /// The class or object the function is a member of; the class whose constructors.
    cls: Option<Cls>,
    is_override: bool,
    /// The package and the classes around (for an import line).
    fqn: String,
}

impl Target {
    fn is(&self, r: &FnRef) -> bool {
        Some(r.start) == self.start && r.f.path == self.def.path
    }
}

fn find_target(f: &Rc<KFile>, name: &str, at_line: usize) -> Option<Target> {
    let src = &f.src;
    let mut hits: Vec<(Target, bool)> = Vec::new();
    let mut stack = vec![f.tree.root_node()];
    while let Some(n) = stack.pop() {
        stack.extend(kids(n));
        let kind = n.kind();
        let (nm, line) = match kind {
            "function_declaration" | "class_declaration" => {
                let Some(nm) = n.child_by_field_name("name") else {
                    continue;
                };
                (text(nm, src), nm.start_position().row + 1)
            }
            "secondary_constructor" => {
                let Some(c) = enclosing_classes(n).into_iter().next() else {
                    continue;
                };
                let Some(cn) = c.child_by_field_name("name") else {
                    continue;
                };
                (text(cn, src), n.start_position().row + 1)
            }
            _ => continue,
        };
        if nm != name {
            continue;
        }
        let own = if kind == "function_declaration" {
            n.parent().and_then(|b| {
                enclosing_classes(b)
                    .into_iter()
                    .next()
                    .filter(|c| kid(*c, &["class_body", "enum_class_body"]) == Some(b))
            })
        } else {
            enclosing_classes(n)
                .into_iter()
                .find(|c| c.kind() == "class_declaration")
        };
        let cls = own.map(|c| Cls::of(f, c));
        let recv = (kind == "function_declaration")
            .then(|| fn_parts(n).recv)
            .flatten()
            .map(|r| {
                let t = text(r, src).trim_end_matches('?');
                let t = t.split('<').next().unwrap_or(t);
                t.rsplit('.').next().unwrap_or(t).trim().to_string()
            });
        let impl_type = match (kind, &cls) {
            ("function_declaration", Some(c)) => Some(c.name()).filter(|s| !s.is_empty()),
            ("function_declaration", None) => recv.clone(),
            _ => cls.as_ref().map(|c| c.name()),
        };
        let mut chain: Vec<String> = Vec::new();
        for c in enclosing_classes(n.parent().unwrap_or(n)) {
            let k = Cls::of(f, c);
            chain.push(k.name());
        }
        chain.reverse();
        let mut fqn = f.pkg.clone();
        for c in &chain {
            fqn = join_dot(&fqn, c);
        }
        let module: Vec<String> = f.pkg.split('.').map(str::to_string).collect();
        let def = Def {
            path: f.path.clone(),
            line,
            impl_type,
            in_trait: cls.as_ref().is_some_and(|c| c.is_interface()),
            trait_impl: None,
            has_self: kind == "function_declaration" && (cls.is_some() || recv.is_some()),
            free: kind == "function_declaration" && cls.is_none(),
            krate: String::new(),
            module,
            first_row: n.start_position().row,
            last_row: n.end_position().row,
        };
        let target = Target {
            def,
            start: (kind == "function_declaration").then(|| n.start_byte()),
            cls: if kind == "function_declaration" {
                cls
            } else {
                enclosing_classes(n)
                    .into_iter()
                    .find(|c| c.kind() == "class_declaration")
                    .map(|c| Cls::of(f, c))
            },
            is_override: kind == "function_declaration" && has_modifier(n, src, "override"),
            fqn,
        };
        hits.push((target, line == at_line));
    }
    if let Some(i) = hits.iter().position(|(_, exact)| *exact) {
        return Some(hits.swap_remove(i).0);
    }
    // The innermost declaration around the line.
    hits.into_iter()
        .filter(|(t, _)| t.def.first_row < at_line && at_line <= t.def.last_row + 1)
        .min_by_key(|(t, _)| t.def.last_row - t.def.first_row)
        .map(|x| x.0)
}

fn join_dot(a: &str, b: &str) -> String {
    if a.is_empty() {
        b.to_string()
    } else {
        format!("{a}.{b}")
    }
}

type Occ = (Verdict, bool, Option<(String, usize)>);

/// The verdict on one occurrence `id` of the target's name, whether it is a call on a
/// base type (`dispatch`), and the caller to give the line instead of its function
/// (`class D : T(…)`: D).
fn occurrence(cx: &Cx, f: &Rc<KFile>, id: Node, t: &Target, name: &str) -> Occ {
    let other = (Verdict::Other, false, None);
    if t.start.is_none() {
        return ctor_occurrence(cx, f, id, t, name).unwrap_or(other);
    }
    let key = (Rc::as_ptr(f) as usize, id.id());
    let kept = cx.resolved.borrow().get(&key).cloned();
    let res = match kept {
        Some(r) => r,
        None => {
            let r = Rc::new(resolve(cx, f, id, name));
            cx.resolved.borrow_mut().insert(key, r.clone());
            r
        }
    };
    match &*res {
        Res::Found(fs, recv) => found_on(cx, recv.as_ref(), fs, t),
        Res::Unsure => (Verdict::Possible, false, None),
        Res::Ext(n)
            if t.is_override
                && t.cls.as_ref().is_some_and(|c| {
                    cx.ancestors(c)
                        .iter()
                        .any(|a| matches!(a, Ty::Ext(m, _) if m == n))
                })
                && (n != "Any" || ANY_METHODS.contains(&name)) =>
        {
            (Verdict::Possible, true, None)
        }
        Res::Ext(_) | Res::Other => other,
    }
}

/// What one occurrence of a name resolves to, whatever the target: the functions a
/// call finds (and the receiver they were found on), an unknown receiver, a receiver
/// type outside the project with no extension of that name, or not a call.
enum Res {
    Found(Vec<FnRef>, Option<Ty>),
    Unsure,
    Ext(String),
    Other,
}

fn resolve(cx: &Cx, f: &Rc<KFile>, id: Node, name: &str) -> Res {
    let Some(p) = parent_past_prefix(id) else {
        return Res::Other;
    };
    let src = &f.src;
    let lookup = |l: Lookup| match l {
        Lookup::Found(fs, recv) => Res::Found(fs, recv),
        Lookup::Unsure => Res::Unsure,
        Lookup::None => Res::Other,
    };
    match p.kind() {
        "call_expression" if callee(p) == Some(id) => {
            let sh = Shape::of(&call_args(p, src), src);
            lookup(cx.unqualified(f, p, name, &sh))
        }
        "callable_reference" => lookup(cx.unqualified(f, p, name, &Shape::Any)),
        "infix_expression" if kids(p).get(1) == Some(&id) => {
            let lt = cx.expr_type(f, kids(p)[0], 0);
            on_receiver(cx, f, p, &lt, None, name, &Shape::one())
        }
        "navigation_expression" => {
            let Some((left, op, right)) = nav(p) else {
                return Res::Other;
            };
            if right != id {
                return Res::Other;
            }
            if op == "::" {
                let lt = cx.type_or_expr(f, left, 0);
                return on_receiver(cx, f, p, &lt, None, name, &Shape::Any);
            }
            let Some(call) = p
                .parent()
                .filter(|c| c.kind() == "call_expression" && kids(*c).first() == Some(&p))
            else {
                return Res::Other;
            };
            let sh = Shape::of(&call_args(call, src), src);
            if left.kind() == "super_expression" {
                for s in cx.supers_at(f, left) {
                    let fs = cx.members(f, &s, name, Some(call), &sh);
                    if !fs.is_empty() {
                        return Res::Found(fs, Some(s));
                    }
                }
                return Res::Other;
            }
            let lt = cx.expr_type(f, left, 0);
            on_receiver(cx, f, call, &lt, Some(call), name, &sh)
        }
        _ => Res::Other,
    }
}

/// A call `name` on a receiver of type `lt`.
fn on_receiver(
    cx: &Cx,
    f: &Rc<KFile>,
    at: Node,
    lt: &Ty,
    call: Option<Node>,
    name: &str,
    sh: &Shape,
) -> Res {
    if matches!(lt, Ty::Unknown | Ty::Var(_)) {
        // Any member or extension named so: the target among them is possible.
        return Res::Unsure;
    }
    let fs = cx.members(f, lt, name, call, sh);
    if !fs.is_empty() {
        return Res::Found(fs, Some(lt.clone()));
    }
    let ex = cx.extensions(f, at, lt, name, call, sh);
    if !ex.is_empty() {
        return Res::Found(ex, Some(lt.clone()));
    }
    match lt {
        Ty::Ext(n, _) => Res::Ext(n.clone()),
        _ => Res::Other,
    }
}

/// A call on a receiver of type `recv` whose lookup found `fs`.
fn found_on(cx: &Cx, recv: Option<&Ty>, fs: &[FnRef], t: &Target) -> Occ {
    if fs.iter().any(|r| t.is(r)) {
        let v = if fs.len() == 1 {
            Verdict::This
        } else {
            Verdict::Possible
        };
        return (v, false, None);
    }
    // A call on a base type: the target overrides what it finds.
    if !fs.is_empty()
        && t.is_override
        && let Some(Ty::Class(k, _)) = recv
        && let Some(tc) = &t.cls
        && cx.is_ancestor(k, tc)
    {
        return (Verdict::Possible, true, None);
    }
    (Verdict::Other, false, None)
}

fn ctor_occurrence(cx: &Cx, f: &Rc<KFile>, id: Node, t: &Target, name: &str) -> Option<Occ> {
    let cls = t.cls.as_ref()?;
    let is_it = |ty: Ty| matches!(ty, Ty::Class(c, _) | Ty::Static(c) if &c == cls);
    let p = parent_past_prefix(id)?;
    match p.kind() {
        "call_expression" if callee(p) == Some(id) => {
            is_it(cx.simple_type(f, id, name)).then_some((Verdict::This, false, None))
        }
        "callable_reference" => {
            is_it(cx.simple_type(f, id, name)).then_some((Verdict::This, false, None))
        }
        "navigation_expression" => {
            let (left, op, right) = nav(p)?;
            if right != id || op == "::" {
                return None;
            }
            p.parent()
                .filter(|c| c.kind() == "call_expression" && kids(*c).first() == Some(&p))?;
            let lt = cx.expr_type(f, left, 0);
            match lt {
                Ty::Static(c) | Ty::Class(c, _) => {
                    (c.nested(name).as_ref() == Some(cls)).then_some((Verdict::This, false, None))
                }
                _ => None,
            }
        }
        "user_type" => {
            let ci = p
                .parent()
                .filter(|x| x.kind() == "constructor_invocation")?;
            if !is_it(cx.ty_of(f, p, 0)) {
                return None;
            }
            let d = ci.parent()?.parent()?.parent()?;
            if d.kind() == "annotation" {
                return None;
            }
            let c = enclosing_classes(d).into_iter().next()?;
            let k = Cls::of(f, c);
            let line = c
                .child_by_field_name("name")
                .map_or(c.start_position().row + 1, |n| n.start_position().row + 1);
            let nm = k.name();
            Some((Verdict::This, false, (!nm.is_empty()).then_some((nm, line))))
        }
        _ => None,
    }
}

/// The identifier nodes on 1-based `line` whose text is `name`.
fn ids_on_line<'t>(f: &'t KFile, line: usize, name: &str) -> Vec<Node<'t>> {
    if line == 0 || name.is_empty() {
        return Vec::new();
    }
    let Some((start, text_line)) = f.line(line) else {
        return Vec::new();
    };
    let bytes = text_line.as_bytes();
    let is_word = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut out = Vec::new();
    let mut i = 0;
    while let Some(k) = text_line.cut(i..).find(name) {
        let s = i + k;
        let e = s + name.len();
        i = e;
        if (s > 0 && is_word(bytes[s - 1])) || (e < bytes.len() && is_word(bytes[e])) {
            continue;
        }
        // `` `name` ``: the backticks are part of the identifier.
        let (s2, e2) = if s > 0 && bytes[s - 1] == b'`' && e < bytes.len() && bytes[e] == b'`' {
            (s - 1, e + 1)
        } else {
            (s, e)
        };
        if let Some(n) = f
            .tree
            .root_node()
            .descendant_for_byte_range(start + s, start + e)
            && n.kind() == "identifier"
            && [(start + s, start + e), (start + s2, start + e2)]
                .contains(&(n.start_byte(), n.end_byte()))
        {
            out.push(n);
        }
    }
    out
}

/// The named class or object whose body holds 1-based `line` (an object expression
/// is not one): (its name, its line). A use in a property initializer or an `init`
/// block runs when the class is built.
fn class_at(f: &KFile, line: usize) -> Option<(String, usize)> {
    let (start, row) = f.line(line)?;
    let col = row.len() - row.trim_start().len();
    let n = f
        .tree
        .root_node()
        .descendant_for_byte_range(start + col, start + col)?;
    let c = enclosing_classes(n).into_iter().find(|c| {
        matches!(c.kind(), "class_declaration" | "object_declaration")
            || (c.kind() == "companion_object" && c.child_by_field_name("name").is_some())
    })?;
    let nm = c.child_by_field_name("name")?;
    Some((text(nm, &f.src).to_string(), nm.start_position().row + 1))
}

/// The import line on 1-based `line`, if it is one: its path.
fn import_at(f: &KFile, line: usize) -> Option<String> {
    for n in f.top() {
        if n.kind() == "import" && n.start_position().row + 1 == line {
            let body = text(n, &f.src).trim_start_matches("import").trim();
            let body = body.split(" as ").next().unwrap_or(body);
            return Some(body.chars().filter(|c| !c.is_whitespace()).collect());
        }
    }
    None
}

impl Spec for KotlinSpec {
    fn language(&self) -> Language {
        Language::Kotlin
    }

    fn enclosing_fns(&self, root: &Path, name: &str, lines: &[(String, usize)]) -> Vec<LineFn> {
        enclosing(&Cx::shared(root), name, lines)
    }

    /// `Cx::shared`, kept per thread across calls.
    fn keeps_files_per_thread(&self) -> bool {
        true
    }

    fn in_test_code(&self, root: &Path, lines: &[(String, usize)]) -> Vec<bool> {
        table::KOTLIN.in_test_code(root, lines)
    }

    fn bodies_name(&self, root: &Path, lines: &[(String, usize)], words: &[String]) -> Vec<bool> {
        table::KOTLIN.bodies_name(root, lines, words)
    }

    fn walk_depth(&self) -> usize {
        WALK_DEPTH
    }

    fn hub_by_callers(&self) -> bool {
        true
    }

    fn walk_functions(&self) -> usize {
        WALK_FUNCTIONS
    }

    fn guard_parts_outer(
        &self,
        root: &Path,
        name: &str,
        lines: &[(String, usize)],
    ) -> Vec<(GuardParts, Vec<Guard>)> {
        let cx = Cx::shared(root);
        lines
            .iter()
            .map(|(p, line)| {
                cx.file(p)
                    .and_then(|f| {
                        ids_on_line(&f, *line, name)
                            .first()
                            .map(|n| guard_of(*n, &f.src))
                    })
                    .unwrap_or_default()
            })
            .collect()
    }

    fn bound_names(&self, root: &Path, path: &str, line: usize) -> HashSet<String> {
        Cx::shared(root)
            .file(path)
            .map(|f| bound_names(&f, line))
            .unwrap_or_default()
    }

    /// A top-level class of the project only: `Builder` and `Companion` name the
    /// nested class of every spec (`FunSpec.builder` is in every test), and a type
    /// outside the project (`String.escapeAsAlias`) is named by every test file.
    fn type_words(&self, root: &Path, def_path: &str, impl_type: &str) -> Vec<String> {
        let cx = Cx::shared(root);
        let Some(f) = cx.file(def_path) else {
            return Vec::new();
        };
        match cx.simple_type(&f, f.tree.root_node(), impl_type) {
            Ty::Class(c, _) | Ty::Static(c)
                if c.node().parent().is_some_and(|p| p.kind() == "source_file") =>
            {
                vec![impl_type.to_string()]
            }
            _ => Vec::new(),
        }
    }

    /// The class of a member function whose guard holds for a property's default
    /// (`if (operator == null)` in `MemberName.emit`: 25 of `lookupName`'s 33 tests are
    /// in `MemberNameTest`), when [`Spec::type_words`] keeps it. A guard that needs a
    /// value set (`if (contextParameters.isNotEmpty())`) keeps only the property's
    /// word: with the class, `emitContextParameters` marked 41 tests for 5.
    fn guard_owner_words(
        &self,
        root: &Path,
        path: &str,
        line: usize,
        guards: &str,
        words: &[String],
    ) -> Vec<String> {
        let cx = Cx::shared(root);
        let Some(f) = cx.file(path) else {
            return Vec::new();
        };
        let Some(c) = decl_at(&f, line)
            .filter(|n| n.kind() == "function_declaration")
            .and_then(|n| n.parent())
            .and_then(|p| {
                enclosing_classes(p)
                    .into_iter()
                    .find(|c| c.kind() == "class_declaration")
            })
            .map(|c| Cls::of(&f, c))
        else {
            return Vec::new();
        };
        // Each guard is `LINE: if C` or `LINE: unless C`, joined by "; ".
        let holds_at_default = |w: &str| {
            guards.split("; ").any(|part| {
                let part = part.split_once(": ").map_or(part, |x| x.1);
                let (neg, c) = match part.strip_prefix("unless ") {
                    Some(c) => (true, c),
                    None => (false, part.strip_prefix("if ").unwrap_or("")),
                };
                let unset = if neg {
                    [" != null", ".isNotEmpty()"]
                } else {
                    [" == null", ".isEmpty()"]
                };
                unset.iter().any(|u| {
                    c.match_indices(&format!("{w}{u}")).any(|(i, _)| {
                        i == 0
                            || !c.cut(..i).ends_with(|x: char| {
                                x.is_alphanumeric() || x == '_' || x == '.' || x == '!'
                            })
                    })
                })
            })
        };
        if words
            .iter()
            .any(|w| holds_at_default(w) && cx.own_prop(&c, w, 0).is_some())
        {
            return self.type_words(root, path, &c.name());
        }
        Vec::new()
    }

    fn guard_stop_words(&self) -> &'static [&'static str] {
        &[
            "when",
            "null",
            "this",
            "else",
            "val",
            "var",
            "return",
            "throw",
            "true",
            "false",
            "contains",
            "containsKey",
            "isEmpty",
            "isNotEmpty",
            "isNullOrEmpty",
            "isBlank",
            "isNotBlank",
            "isNullOrBlank",
            "size",
            "keys",
            "values",
            "first",
            "last",
            "also",
            "apply",
            "run",
            "with",
            "takeIf",
            "toString",
            "equals",
            "hashCode",
            "startsWith",
            "endsWith",
            "String",
            "Int",
            "Long",
            "Boolean",
            "Any",
            "Unit",
            "require",
            "check",
        ]
    }

    fn hook_tests(&self, root: &Path, path: &str, line: usize) -> Option<Vec<(String, usize)>> {
        let f = Cx::shared(root).file(path)?;
        let m = decl_at(&f, line)?;
        let ann = annotations(m, &f.src);
        if ann.iter().any(|a| ALL_HOOKS.contains(&a.as_str())) {
            return Some(Vec::new());
        }
        if !ann.iter().any(|a| EACH_HOOKS.contains(&a.as_str())) {
            return None;
        }
        let cls = enclosing_classes(m.parent()?).into_iter().next()?;
        let cls = Cls::of(&f, cls);
        let mut out = Vec::new();
        for x in cls.members() {
            if x.kind() != "function_declaration" {
                continue;
            }
            let a = annotations(x, &f.src);
            if a.iter().any(|a| is_test_annotation(a))
                && let Some(nm) = x.child_by_field_name("name")
            {
                let t = text(nm, &f.src).trim_matches('`').to_string();
                out.push((t, nm.start_position().row + 1));
            }
        }
        Some(out)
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
        let cx = Cx::shared(root);
        let Some(tf) = cx.file(&at_path) else {
            bail!("at: cannot read {at_path}")
        };
        let Some(target) = find_target(&tf, name, at_line) else {
            bail!("at: no function or class `{name}` is defined at {at}");
        };
        let kt: Vec<(String, usize)> = lines.iter().filter(|(p, _)| is_kt(p)).cloned().collect();
        let fns = enclosing(&cx, name, &kt);
        let fn_of: HashMap<&(String, usize), &LineFn> = kt.iter().zip(fns.iter()).collect();
        let mut out = Vec::new();
        for l in lines {
            let (p, line) = l;
            if *p == target.def.path && *line == target.def.line {
                continue;
            }
            let f = is_kt(p).then(|| cx.file(p)).flatten();
            let mut verdict = Verdict::Other;
            let mut dispatch = false;
            let mut import = false;
            let mut caller_as: Option<(String, usize)> = None;
            if let Some(f) = &f {
                if let Some(path) = import_at(f, *line) {
                    import = true;
                    let (owner, last) = path.rsplit_once('.').unwrap_or(("", &path));
                    if last == name && owner == target.fqn {
                        verdict = Verdict::This;
                    }
                } else {
                    for id in ids_on_line(f, *line, name) {
                        let (v, d, c) = occurrence(&cx, f, id, &target, name);
                        if v > verdict {
                            verdict = v;
                            dispatch = d;
                        } else if v == verdict {
                            dispatch &= d;
                        }
                        if v == Verdict::This && c.is_some() {
                            caller_as = c;
                        }
                    }
                }
            }
            let mut lf = fn_of.get(l).copied().cloned().unwrap_or_default();
            if let Some((c, cl)) = caller_as {
                lf.caller = Some(c);
                lf.caller_line = Some(cl);
                lf.caller_test = false;
            } else if lf.caller.is_none()
                && !import
                && let Some((c, cl)) = f.as_ref().and_then(|f| class_at(f, *line))
                && !(c == name && *p == target.def.path)
            {
                lf.caller = Some(c);
                lf.caller_line = Some(cl);
            }
            out.push(BoundLine {
                path: p.clone(),
                line: *line,
                verdict,
                caller: lf.caller,
                caller_line: lf.caller_line,
                caller_test: lf.caller_test,
                import,
                dispatch: dispatch && verdict == Verdict::Possible,
                stored: false,
            });
        }
        Ok(Binding {
            target: target.def,
            lines: out,
        })
    }
}

/// The function named `name` declared on 1-based `line` when the line also uses the
/// name in its body (`fun of(t: Type) = of(t.asTypeName())`): it is the caller.
fn same_name_fn(f: &KFile, name: &str, line: usize) -> Option<(String, usize)> {
    let mut stack = vec![f.tree.root_node()];
    while let Some(n) = stack.pop() {
        if n.start_position().row + 1 > line || n.end_position().row + 1 < line {
            continue;
        }
        if n.kind() == "function_declaration"
            && let Some(nm) = n.child_by_field_name("name")
            && text(nm, &f.src) == name
            && nm.start_position().row + 1 == line
            && let Some(b) = fn_parts(n).body
            && b.start_position().row < line
        {
            let from = b.start_byte();
            let row_end = f
                .src
                .cut(from..)
                .find('\n')
                .map_or(f.src.len(), |i| from + i);
            if crate::bind::rust::names_word(f.src.cut(from..row_end), name) {
                return Some((name.to_string(), line));
            }
        }
        stack.extend(kids(n));
    }
    None
}

/// Per-test hooks: JUnit and kotlin.test run them around each test of their class.
const EACH_HOOKS: &[&str] = &[
    "BeforeEach",
    "AfterEach",
    "Before",
    "After",
    "BeforeTest",
    "AfterTest",
];
/// Hooks around all the tests of a class: they run for no one test.
const ALL_HOOKS: &[&str] = &["BeforeAll", "AfterAll", "BeforeClass", "AfterClass"];

fn is_test_annotation(a: &str) -> bool {
    (a.ends_with("Test") && !EACH_HOOKS.contains(&a))
        || matches!(a, "TestFactory" | "TestTemplate" | "ParameterizedTest")
}

/// The tests walk's depth for Kotlin (`Spec::walk_depth`).
const WALK_DEPTH: usize = 12;
/// The tests walk's function cap for Kotlin (`Spec::walk_functions`).
const WALK_FUNCTIONS: usize = 900;
/// Conditions around the innermost one that [`guard_of`] keeps.
const OUTER_GUARDS: usize = 3;
/// Early exits kept per line.
const EXIT_GUARDS: usize = 3;

/// The function, secondary constructor or class whose name is on 1-based `line`.
fn decl_at(f: &KFile, line: usize) -> Option<Node<'_>> {
    let mut stack = vec![f.tree.root_node()];
    let mut best = None;
    while let Some(n) = stack.pop() {
        if n.start_position().row + 1 > line || n.end_position().row + 1 < line {
            continue;
        }
        let row = match n.kind() {
            "function_declaration" | "class_declaration" | "object_declaration" => n
                .child_by_field_name("name")
                .map(|x| x.start_position().row + 1),
            "secondary_constructor" => Some(n.start_position().row + 1),
            _ => None,
        };
        if row == Some(line) {
            best = Some(n);
        }
        stack.extend(kids(n));
    }
    best
}

/// One line of `x`'s text, cut at 100 chars.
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

fn unparen(n: Node) -> Node {
    if n.kind() == "parenthesized_expression"
        && let Some(x) = kids(n).first()
    {
        return *x;
    }
    n
}

/// The unnamed operator token of a binary expression.
fn op_of(n: Node) -> Option<&'static str> {
    all(n)
        .into_iter()
        .find(|t| !t.is_named())
        .map(|t| match t.kind() {
            "&&" => "&&",
            "||" => "||",
            "?:" => "?:",
            _ => "",
        })
}

/// `if`'s condition and its branches.
fn if_parts(n: Node) -> Option<(Node, Vec<Node>)> {
    let c = n.child_by_field_name("condition")?;
    let rest = kids(n).into_iter().filter(|k| *k != c).collect();
    Some((c, rest))
}

/// `if C` (`!C` → `unless C`, by `neg`).
fn cond_text(c: Node, src: &str, neg: bool) -> String {
    let c = unparen(c);
    let t = flat(c, src);
    let negated = t.starts_with('!') && !t.starts_with("!=") && c.kind() != "binary_expression";
    match (neg, negated) {
        (false, _) => format!("if {t}"),
        (true, true) => format!("if {}", t.cut(1..).trim_start()),
        (true, false) => format!("unless {t}"),
    }
}

/// The guard of a use (the Go rules in Kotlin's syntax): the innermost `if` / `when` /
/// `while` / `for` condition, the `&&` / `||` / `?:` left side around it, the early
/// exits before it in each enclosing block (`if (C) return` → `unless C`,
/// `require(C)` → `if C`), and up to [`OUTER_GUARDS`] conditions around the innermost.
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
    // A callable reference runs only when the value is called.
    if let Some(r) = parent_past_prefix(n).filter(|p| {
        p.kind() == "callable_reference"
            || (p.kind() == "navigation_expression" && nav(*p).is_some_and(|x| x.1 == "::"))
    }) {
        let mut up = r.parent();
        while let Some(u) = up {
            match u.kind() {
                "value_arguments" => {
                    let call = u.parent().unwrap_or(u);
                    cond = Some((
                        u.start_position().row + 1,
                        format!("passed as a value: {}", flat(call, src)),
                    ));
                    break;
                }
                "property_declaration" | "assignment" | "return_expression" => {
                    cond = Some((
                        u.start_position().row + 1,
                        format!("as a value: {}", flat(u, src)),
                    ));
                    break;
                }
                "block" | "function_declaration" => break,
                _ => up = u.parent(),
            }
        }
    }
    let mut prev = n;
    let mut cur = n.parent();
    while let Some(c) = cur {
        let full = cond.is_some() && outer.len() >= OUTER_GUARDS;
        match c.kind() {
            "function_declaration"
            | "secondary_constructor"
            | "anonymous_initializer"
            | "getter"
            | "setter" => break,
            _ if is_class(c) => break,
            "if_expression" if !full => {
                if let Some((cn, branches)) = if_parts(c)
                    && cn != prev
                {
                    let els = if branches.get(1) == Some(&prev) {
                        "else of "
                    } else {
                        ""
                    };
                    push(
                        (
                            cn.start_position().row + 1,
                            format!("{els}{}", cond_text(cn, src, false)),
                        ),
                        &mut cond,
                        &mut outer,
                    );
                }
            }
            "while_statement" | "do_while_statement" if !full => {
                if let Some(cn) = c.child_by_field_name("condition").or_else(|| {
                    kids(c)
                        .into_iter()
                        .find(|k| !matches!(k.kind(), "control_structure_body" | "block"))
                }) && cn != prev
                {
                    push(
                        (
                            cn.start_position().row + 1,
                            format!("while {}", flat(unparen(cn), src)),
                        ),
                        &mut cond,
                        &mut outer,
                    );
                }
            }
            "for_statement" if !full => {
                let ks = kids(c);
                if ks.last() == Some(&prev)
                    && let Some(it) = ks.iter().rev().nth(1)
                {
                    push(
                        (
                            it.start_position().row + 1,
                            format!("for {}", flat(*it, src)),
                        ),
                        &mut cond,
                        &mut outer,
                    );
                }
            }
            "when_entry" if cond.is_none() => {
                let conds: Vec<Node> = kids(c)
                    .into_iter()
                    .filter(|k| matches!(k.kind(), "when_condition" | "type_test" | "range_test"))
                    .collect();
                if !conds.contains(&prev) {
                    let subject = c
                        .parent()
                        .and_then(|w| kid(w, &["when_subject"]))
                        .map(|s| flat(s, src))
                        .unwrap_or_default();
                    let pat = if conds.is_empty() {
                        if all(c).iter().any(|t| t.kind() == "else") {
                            "else".to_string()
                        } else {
                            String::new()
                        }
                    } else {
                        conds
                            .iter()
                            .map(|x| flat(*x, src))
                            .collect::<Vec<_>>()
                            .join(", ")
                    };
                    cond = Some((
                        c.start_position().row + 1,
                        format!("when {subject} => {pat}").replace("  ", " "),
                    ));
                }
            }
            "binary_expression" | "elvis_expression" if cond.is_none() => {
                let ks = kids(c);
                if let (Some(op), Some(left), Some(right)) = (op_of(c), ks.first(), ks.last())
                    && *right == prev
                    && left != right
                {
                    match op {
                        "&&" | "||" => {
                            cond = Some((
                                left.start_position().row + 1,
                                format!("{} {op}", flat(*left, src)),
                            ))
                        }
                        "?:" => {
                            cond = Some((
                                left.start_position().row + 1,
                                format!("if {} == null", flat(*left, src)),
                            ))
                        }
                        _ => {}
                    }
                }
            }
            "block"
            | "statements"
            | "control_structure_body"
            | "lambda_literal"
            | "source_file" => {
                let mut s = prev.prev_named_sibling();
                while let Some(x) = s
                    && exits.len() < EXIT_GUARDS
                {
                    if !is_comment(&x)
                        && let Some(g) = exit_guard(x, src)
                    {
                        exits.push(g);
                    }
                    s = x.prev_named_sibling();
                }
            }
            _ => {}
        }
        prev = c;
        cur = c.parent();
    }
    ((cond, exits), outer)
}

/// The expression jumps out: `return`, `throw`, `break`, `continue`, JUnit's
/// `fail(…)`, `error(…)`, `TODO()`.
fn exits(x: Node, src: &str) -> bool {
    let x = if matches!(x.kind(), "block" | "control_structure_body") {
        match kids(x).last() {
            Some(l) if matches!(l.kind(), "block" | "statements") => match kids(*l).last() {
                Some(m) => *m,
                None => return false,
            },
            Some(l) => *l,
            None => return false,
        }
    } else {
        x
    };
    match x.kind() {
        "return_expression"
        | "throw_expression"
        | "jump_expression"
        | "break_expression"
        | "continue_expression" => true,
        "call_expression" => callee(x)
            .is_some_and(|c| matches!(text(c, src), "fail" | "error" | "TODO" | "Assert.fail")),
        _ => {
            let t = text(x, src).trim_start();
            ["return", "throw ", "break", "continue"]
                .iter()
                .any(|k| t.starts_with(k))
        }
    }
}

/// The guard an early exit before a line sets: `if (C) return` → `unless C`
/// (`if (!C)` → `if C`); `require(C)` / `check(C)` / `assume…(C)` → `if C`;
/// `val y = x ?: return` → `if x != null`.
fn exit_guard(x: Node, src: &str) -> Option<Guard> {
    match x.kind() {
        "if_expression" => {
            let (c, branches) = if_parts(x)?;
            if branches.len() != 1 || !exits(branches[0], src) {
                return None;
            }
            Some((c.start_position().row + 1, cond_text(c, src, true)))
        }
        "call_expression" => {
            let name = text(callee(x)?, src);
            if !matches!(
                name,
                "require" | "check" | "requireNotNull" | "checkNotNull"
            ) && !name.starts_with("assume")
            {
                return None;
            }
            let a = call_args(x, src);
            let c = *a.pos.first()?;
            let g = if name.ends_with("NotNull") {
                format!("if {} != null", flat(c, src))
            } else {
                cond_text(c, src, false)
            };
            Some((c.start_position().row + 1, g))
        }
        "property_declaration" => {
            let e = kids(x)
                .into_iter()
                .find(|k| matches!(k.kind(), "binary_expression" | "elvis_expression"))?;
            let ks = kids(e);
            if op_of(e) != Some("?:") || !exits(*ks.last()?, src) {
                return None;
            }
            let l = ks.first()?;
            Some((
                l.start_position().row + 1,
                format!("if {} != null", flat(*l, src)),
            ))
        }
        _ => None,
    }
}

/// The names the function at 1-based `line` binds: parameters, locals, `for`
/// variables, `catch` parameters, lambda parameters and `it`. A guard word that is
/// one is not a setting a test makes.
fn bound_names(f: &KFile, line: usize) -> HashSet<String> {
    let mut out = HashSet::new();
    let Some(m) = decl_at(f, line) else {
        return out;
    };
    let src = &f.src;
    let mut stack = vec![m];
    while let Some(n) = stack.pop() {
        match n.kind() {
            "parameter" | "class_parameter" | "variable_declaration" | "catch_block" => {
                if let Some(nm) = kid(n, &["identifier"]) {
                    out.insert(text(nm, src).to_string());
                }
            }
            "lambda_literal" => {
                out.insert("it".to_string());
            }
            _ => {}
        }
        if !(is_class(n) && n != m) {
            stack.extend(kids(n));
        }
    }
    out
}

/// [`Spec::enclosing_fns`] on the parsed files of `cx`.
fn enclosing(cx: &Cx, name: &str, lines: &[(String, usize)]) -> Vec<LineFn> {
    lines
        .iter()
        .map(|(p, line)| {
            let key = (p.clone(), *line, name.to_string());
            if let Some(lf) = cx.callers.borrow().get(&key) {
                return lf.clone();
            }
            let lf = enclosing_one(cx, name, p, *line);
            cx.callers.borrow_mut().insert(key, lf.clone());
            lf
        })
        .collect()
}

fn enclosing_one(cx: &Cx, name: &str, p: &str, line: usize) -> LineFn {
    let line = &line;
    match cx.file(p) {
        Some(f) => {
            let mut lf = table::KOTLIN.enclosing_fn(p, &f.src, &f.tree, name, *line);
            if lf.caller.is_none()
                && let Some((c, cl)) = same_name_fn(&f, name, *line)
            {
                lf.caller = Some(c);
                lf.caller_line = Some(cl);
            }
            // `` fun `a test`() ``: the function is named `a test`.
            if let Some(c) = &mut lf.caller
                && c.len() > 1
                && c.starts_with('`')
                && c.ends_with('`')
            {
                *c = c.cut(1..c.len() - 1).to_string();
            }
            lf
        }
        None => LineFn::default(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bind_in(
        files: &[(&str, &str)],
        at: &str,
        name: &str,
    ) -> Vec<(String, usize, Verdict, bool)> {
        let dir = tempfile::tempdir().unwrap();
        let mut lines = Vec::new();
        for (p, src) in files {
            let full = dir.path().join(p);
            std::fs::create_dir_all(full.parent().unwrap()).unwrap();
            std::fs::write(&full, src).unwrap();
            for (i, l) in src.lines().enumerate() {
                if crate::bind::rust::names_word(l, name) {
                    lines.push((p.to_string(), i + 1));
                }
            }
        }
        let b = KOTLIN
            .bind(dir.path(), at, name, &lines, &|_| Vec::new())
            .unwrap();
        b.lines
            .into_iter()
            .map(|l| (l.path, l.line, l.verdict, l.dispatch))
            .collect()
    }

    fn of(v: &[(String, usize, Verdict, bool)], verdict: Verdict) -> Vec<usize> {
        v.iter().filter(|x| x.2 == verdict).map(|x| x.1).collect()
    }

    const SPEC: &str = r#"package a

class FunSpec private constructor(val name: String) {
  fun toBuilder(): Builder = Builder(name)

  class Builder
  internal constructor(val name: String) {
    fun addKdoc(format: String, vararg args: Any): Builder = apply { }
    fun addKdoc(block: CodeBlock): Builder = apply { }
    fun build(): FunSpec = FunSpec(name)
  }

  companion object {
    @JvmStatic fun builder(name: String): Builder = Builder(name)
  }
}

class CodeBlock

fun FunSpec.Builder.jvmStatic(): FunSpec.Builder = apply { }
fun TypeSpec.Builder.jvmStatic(): TypeSpec.Builder = apply { }

class TypeSpec {
  class Builder {
    fun addKdoc(format: String): Builder = this
  }
}
"#;

    const USE: &str = r#"package a

fun use(b: CodeBlock, t: TypeSpec.Builder) {
  FunSpec.builder("x").addKdoc("y").build()
  FunSpec.builder("x").addKdoc(b)
  t.addKdoc("z")
  FunSpec.builder("x").apply { addKdoc("w") }
  FunSpec.builder("x").jvmStatic()
  t.jvmStatic()
  val s = FunSpec.builder("q")
  s.addKdoc("v", 1)
}
"#;

    #[test]
    fn a_member_is_used_through_typed_receivers_and_overloads() {
        let v = bind_in(
            &[("src/a/FunSpec.kt", SPEC), ("src/a/Use.kt", USE)],
            "src/a/FunSpec.kt:8",
            "addKdoc",
        );
        let this: Vec<usize> = v
            .iter()
            .filter(|x| x.0 == "src/a/Use.kt" && x.2 == Verdict::This)
            .map(|x| x.1)
            .collect();
        assert_eq!(this, vec![4, 7, 11], "{v:?}");
        assert!(of(&v, Verdict::Possible).is_empty(), "{v:?}");
    }

    #[test]
    fn an_extension_is_chosen_by_its_receiver() {
        let v = bind_in(
            &[("src/a/FunSpec.kt", SPEC), ("src/a/Use.kt", USE)],
            "src/a/FunSpec.kt:20",
            "jvmStatic",
        );
        let this: Vec<(String, usize)> = v
            .iter()
            .filter(|x| x.2 == Verdict::This)
            .map(|x| (x.0.clone(), x.1))
            .collect();
        assert_eq!(this, vec![("src/a/Use.kt".to_string(), 8)], "{v:?}");
    }

    #[test]
    fn a_constructor_is_used_by_calls() {
        let v = bind_in(
            &[("src/a/FunSpec.kt", SPEC)],
            "src/a/FunSpec.kt:6",
            "Builder",
        );
        let this = of(&v, Verdict::This);
        assert_eq!(this, vec![4, 14], "{v:?}");
    }

    #[test]
    fn a_named_vararg_array_picks_its_overload() {
        let lam = r#"package a

class TypeName
class ParameterSpec

class LambdaTypeName {
  companion object {
    fun get(receiver: TypeName? = null, parameters: List<ParameterSpec>, returnType: TypeName): LambdaTypeName = LambdaTypeName()
    fun get(receiver: TypeName? = null, vararg parameters: TypeName = emptyArray(), returnType: TypeName): LambdaTypeName = LambdaTypeName()
    fun get(receiver: TypeName? = null, vararg parameters: ParameterSpec = emptyArray(), returnType: TypeName): LambdaTypeName = LambdaTypeName()
  }
}

fun use(t: TypeName) {
  LambdaTypeName.get(parameters = arrayOf(t), returnType = t)
}
"#;
        let v = bind_in(&[("src/a/Lambda.kt", lam)], "src/a/Lambda.kt:9", "get");
        assert_eq!(of(&v, Verdict::This), vec![15], "{v:?}");
        assert!(of(&v, Verdict::Possible).is_empty(), "{v:?}");
    }

    #[test]
    fn a_before_each_hook_runs_for_each_test_of_its_class() {
        let dir = tempfile::tempdir().unwrap();
        let t = r#"package a

class ATest {
  @BeforeEach
  fun setUp() { build() }

  @Test
  fun one() {}

  @Test fun two() {}

  companion object {
    @BeforeAll @JvmStatic fun all() {}
  }
}
"#;
        let p = "src/test/kotlin/a/ATest.kt";
        std::fs::create_dir_all(dir.path().join("src/test/kotlin/a")).unwrap();
        std::fs::write(dir.path().join(p), t).unwrap();
        assert_eq!(
            KOTLIN.hook_tests(dir.path(), p, 5),
            Some(vec![("one".to_string(), 8), ("two".to_string(), 10)])
        );
        assert_eq!(KOTLIN.hook_tests(dir.path(), p, 13), Some(vec![]));
        assert_eq!(KOTLIN.hook_tests(dir.path(), p, 8), None);
    }

    #[test]
    fn likely_words_name_top_level_project_classes() {
        let dir = tempfile::tempdir().unwrap();
        let m = r#"package a

class MemberName(val operator: String?, val tags: List<String>) {
  fun emit() {
    if (operator == null) println("a")
    if (tags.isNotEmpty()) println("b")
  }

  class Builder {
    fun build() {}
  }
}

fun String.escape(): String = this
"#;
        std::fs::create_dir_all(dir.path().join("src/a")).unwrap();
        std::fs::write(dir.path().join("src/a/M.kt"), m).unwrap();
        let (root, p) = (dir.path(), "src/a/M.kt");
        assert_eq!(
            KOTLIN.type_words(root, p, "MemberName"),
            vec!["MemberName".to_string()]
        );
        assert!(KOTLIN.type_words(root, p, "Builder").is_empty());
        assert!(KOTLIN.type_words(root, p, "String").is_empty());
        let w = |g: &str, words: &[&str]| {
            let words: Vec<String> = words.iter().map(|x| x.to_string()).collect();
            KOTLIN.guard_owner_words(root, p, 4, g, &words)
        };
        // True for a default `MemberName`: naming the class sets it up.
        assert_eq!(
            w("5: if operator == null", &["operator"]),
            vec!["MemberName".to_string()]
        );
        // Needs a value set: the property's own word is the setup.
        assert!(w("6: if tags.isNotEmpty()", &["tags"]).is_empty());
        assert_eq!(
            w("6: unless tags.isNotEmpty()", &["tags"]),
            vec!["MemberName".to_string()]
        );
    }

    #[test]
    fn an_edit_is_seen_by_the_next_bind() {
        let dir = tempfile::tempdir().unwrap();
        let a = "package a\n\nfun f(x: Int) {}\nfun f(x: String) {}\n";
        let u = "package a\n\nfun g() {\n  f(1)\n}\n";
        std::fs::create_dir_all(dir.path().join("src/a")).unwrap();
        std::fs::write(dir.path().join("src/a/A.kt"), a).unwrap();
        std::fs::write(dir.path().join("src/a/U.kt"), u).unwrap();
        let lines = vec![("src/a/U.kt".to_string(), 4)];
        let verdict = || {
            KOTLIN
                .bind(dir.path(), "src/a/A.kt:3", "f", &lines, &|_| Vec::new())
                .unwrap()
                .lines
                .iter()
                .find(|l| l.path == "src/a/U.kt")
                .map(|l| l.verdict)
        };
        assert_eq!(verdict(), Some(Verdict::This));
        std::fs::write(dir.path().join("src/a/U.kt"), u.replace("f(1)", "f(\"s\")")).unwrap();
        // Past the recheck window, as the next call of a long-running server would be.
        Cx::shared(dir.path())
            .checked
            .set(std::time::Instant::now() - 2 * RECHECK);
        assert_eq!(verdict(), Some(Verdict::Other));
    }
}
