//! The PHP spec: L1 from the PHP table, L2 (`--at`: the uses of one method or
//! function) from PHP's own name rules, L3 (the tests walk) with PHP guards, calls on
//! an interface or base type the target overrides, and PHPUnit `setUp` hooks
//! (`.context/MULTI_LANGUAGE_PLAN.md`, step 6d).
//!
//! A use is the call PHPStan resolves (the key, `benches/efficacy/ml/php/RfxCallsRule.php`):
//! - `$x->m(…)`, `$x?->m(…)`, `$x->m(...)`: `$x`'s type is read from what is written (a
//!   parameter's, property's or promoted constructor parameter's type, PHPDoc `@param`,
//!   `@var`, `@return`, `@property`, generics such as `array<string, Foo>` and
//!   `iterable<Foo>`, `new Foo`, an assignment, a method's return type, `instanceof`
//!   narrowing, a `foreach` element, `$this`). The method is looked up in that class,
//!   its traits, its parents, then its interfaces. A use when the target is what the
//!   lookup finds. A call on a base type or an interface finds the method the target
//!   overrides: `possible`, with `dispatch` (the tests walk follows it). An unknown
//!   type: `possible`.
//! - `self::m()`, `parent::m()`, `Foo::m()`: the same lookup, never a dispatch;
//!   `static::m()` is a call on `$this`.
//! - `f(…)`: `use function`, else the current namespace's `f`, else the global one.
//! - Names of methods, functions and classes are case-insensitive.
//! - Never: a definition, a property, a string callable (`[$this, 'm']`; the tests
//!   walk follows those), a name in a type.

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::rc::Rc;

use anyhow::{Result, bail};
use tree_sitter::{Node, Parser, Tree};

use super::Spec;
use super::model::*;
use super::table;
use crate::models::Language;

pub(crate) struct PhpSpec;
pub(crate) static PHP: PhpSpec = PhpSpec;

/// The deepest chain of expression types followed for one receiver.
const DEPTH: usize = 48;
/// The most ancestors read for one class.
const ANCESTORS: usize = 64;
/// The most files a kept `Cx` (and the parse cache) holds.
const CACHE_FILES: usize = 6000;
/// How long a kept `Cx` is used without checking its stamps again.
const RECHECK: std::time::Duration = std::time::Duration::from_secs(1);

const CLASS_KINDS: &[&str] = &[
    "class_declaration",
    "interface_declaration",
    "trait_declaration",
    "enum_declaration",
];

const FN_KINDS: &[&str] = &["method_declaration", "function_definition"];

/// Nodes whose variables are their own (a use inside does not see the outer ones).
const SCOPE_KINDS: &[&str] = &[
    "method_declaration",
    "function_definition",
    "anonymous_function",
    "arrow_function",
    "class_declaration",
    "interface_declaration",
    "trait_declaration",
    "enum_declaration",
    "anonymous_class",
];

fn text<'s>(n: Node, src: &'s str) -> &'s str {
    &src[n.byte_range()]
}

fn is_php(p: &str) -> bool {
    p.ends_with(".php")
}

fn kids(n: Node) -> Vec<Node> {
    let mut c = n.walk();
    n.named_children(&mut c).collect()
}

fn lc(s: &str) -> String {
    s.to_ascii_lowercase()
}

fn join_ns(ns: &str, n: &str) -> String {
    if ns.is_empty() {
        n.to_string()
    } else {
        format!("{ns}\\{n}")
    }
}

fn last_segment(n: &str) -> &str {
    n.rsplit('\\').next().unwrap_or(n)
}

/// The names a namespace block sees: its namespace and its `use` imports.
struct NsScope {
    start: usize,
    end: usize,
    ns: String,
    /// Lower-case alias → full class name.
    classes: HashMap<String, String>,
    /// Lower-case alias → full function name (`use function`).
    functions: HashMap<String, String>,
}

struct PFile {
    path: String,
    src: String,
    tree: Tree,
    line_starts: Vec<usize>,
    scopes: Vec<NsScope>,
    /// Class-likes: (lower-case full name, start, end).
    decls: Vec<(String, usize, usize)>,
    /// Functions: (lower-case full name, start, end).
    fns: Vec<(String, usize, usize)>,
}

impl PFile {
    /// (start byte, text) of 1-based `line`, without its line ending.
    fn line_text(&self, line: usize) -> Option<(usize, &str)> {
        let start = *self.line_starts.get(line.checked_sub(1)?)?;
        let end = self
            .line_starts
            .get(line)
            .map_or(self.src.len(), |e| e - 1)
            .max(start);
        Some((start, self.src[start..end].trim_end_matches('\r')))
    }

    fn scope_at(&self, b: usize) -> &NsScope {
        scope_in(&self.scopes, b)
    }

    /// The full name `raw` (a class name as written at byte `b`) means.
    fn resolve_class(&self, b: usize, raw: &str) -> String {
        resolve_class_in(self.scope_at(b), raw)
    }

    /// The full names `raw` (a function name as written at byte `b`) may mean, in
    /// lookup order: the namespace's, then the global one.
    fn resolve_fn(&self, b: usize, raw: &str) -> Vec<String> {
        let raw = raw.trim();
        if let Some(r) = raw.strip_prefix('\\') {
            return vec![r.to_string()];
        }
        if raw.contains('\\') {
            return vec![self.resolve_class(b, raw)];
        }
        let s = self.scope_at(b);
        if let Some(f) = s.functions.get(&lc(raw)) {
            return vec![f.clone()];
        }
        if s.ns.is_empty() {
            vec![raw.to_string()]
        } else {
            vec![join_ns(&s.ns, raw), raw.to_string()]
        }
    }
}

fn scope_in(scopes: &[NsScope], b: usize) -> &NsScope {
    scopes
        .iter()
        .filter(|s| s.start <= b && b <= s.end)
        .min_by_key(|s| s.end - s.start)
        .unwrap_or(&scopes[0])
}

fn resolve_class_in(s: &NsScope, raw: &str) -> String {
    let raw = raw.trim();
    if let Some(r) = raw.strip_prefix('\\') {
        return r.to_string();
    }
    if lc(raw).starts_with("namespace\\") {
        return join_ns(&s.ns, &raw[10..]);
    }
    let (first, rest) = match raw.split_once('\\') {
        Some((a, b)) => (a, Some(b)),
        None => (raw, None),
    };
    if let Some(full) = s.classes.get(&lc(first)) {
        return match rest {
            Some(r) => format!("{full}\\{r}"),
            None => full.clone(),
        };
    }
    join_ns(&s.ns, raw)
}

fn add_use(s: &mut NsScope, u: Node, src: &str) {
    let utype = u
        .child_by_field_name("type")
        .map(|t| text(t, src).to_string());
    let mut prefix: Option<String> = None;
    let mut clauses = Vec::new();
    for k in kids(u) {
        match k.kind() {
            "namespace_name" => prefix = Some(text(k, src).trim_start_matches('\\').to_string()),
            "namespace_use_clause" => clauses.push(k),
            "namespace_use_group" => clauses.extend(
                kids(k)
                    .into_iter()
                    .filter(|c| c.kind() == "namespace_use_clause"),
            ),
            _ => {}
        }
    }
    for c in clauses {
        let alias = c.child_by_field_name("alias");
        let Some(nm) = kids(c)
            .into_iter()
            .find(|x| matches!(x.kind(), "name" | "qualified_name") && Some(*x) != alias)
        else {
            continue;
        };
        let ctype = c
            .child_by_field_name("type")
            .map(|t| text(t, src).to_string())
            .or_else(|| utype.clone())
            .or_else(|| {
                let t = text(c, src).trim_start();
                ["function", "const"]
                    .into_iter()
                    .find(|k| {
                        t.strip_prefix(k)
                            .is_some_and(|r| r.starts_with(char::is_whitespace))
                    })
                    .map(str::to_string)
            });
        let name = text(nm, src).trim_start_matches('\\');
        let full = match &prefix {
            Some(p) => format!("{p}\\{name}"),
            None => name.to_string(),
        };
        let a = alias.map_or(last_segment(&full).to_string(), |a| {
            text(a, src).to_string()
        });
        match ctype.as_deref() {
            Some("function") => {
                s.functions.insert(lc(&a), full);
            }
            Some("const") => {}
            _ => {
                s.classes.insert(lc(&a), full);
            }
        }
    }
}

fn build_file(path: &str, src: String, tree: Tree) -> PFile {
    let line_starts = std::iter::once(0)
        .chain(src.match_indices('\n').map(|(i, _)| i + 1))
        .collect();
    let mut scopes = vec![NsScope {
        start: 0,
        end: src.len(),
        ns: String::new(),
        classes: HashMap::new(),
        functions: HashMap::new(),
    }];
    let mut decls = Vec::new();
    let mut fns = Vec::new();
    {
        let root = tree.root_node();
        let mut cur = 0;
        for n in kids(root) {
            match n.kind() {
                "namespace_definition" => {
                    let ns = n
                        .child_by_field_name("name")
                        .map(|x| text(x, &src).trim().to_string())
                        .unwrap_or_default();
                    if let Some(body) = n.child_by_field_name("body") {
                        let mut s = NsScope {
                            start: n.start_byte(),
                            end: n.end_byte(),
                            ns,
                            classes: HashMap::new(),
                            functions: HashMap::new(),
                        };
                        for u in kids(body) {
                            if u.kind() == "namespace_use_declaration" {
                                add_use(&mut s, u, &src);
                            }
                        }
                        scopes.push(s);
                        cur = 0;
                    } else {
                        if cur != 0 {
                            scopes[cur].end = n.start_byte();
                        }
                        scopes.push(NsScope {
                            start: n.start_byte(),
                            end: src.len(),
                            ns,
                            classes: HashMap::new(),
                            functions: HashMap::new(),
                        });
                        cur = scopes.len() - 1;
                    }
                }
                "namespace_use_declaration" => add_use(&mut scopes[cur], n, &src),
                _ => {}
            }
        }
        let mut stack = vec![root];
        while let Some(n) = stack.pop() {
            let k = n.kind();
            if (CLASS_KINDS.contains(&k) || k == "function_definition")
                && let Some(nm) = n.child_by_field_name("name")
            {
                let ns = &scope_in(&scopes, n.start_byte()).ns;
                let full = lc(&join_ns(ns, text(nm, &src)));
                if k == "function_definition" {
                    fns.push((full, n.start_byte(), n.end_byte()));
                } else {
                    decls.push((full, n.start_byte(), n.end_byte()));
                }
            }
            stack.extend(kids(n));
        }
    }
    PFile {
        path: path.to_string(),
        src,
        tree,
        line_starts,
        scopes,
        decls,
        fns,
    }
}

/// A parsed file with the (size, mtime) it was read at.
type Kept = (u64, u128, Rc<PFile>);
/// A file or directory and its (size, mtime) when it was read.
type Stamp = (PathBuf, Option<(u64, u128)>);
/// Tests as (name, line).
type Tests = Vec<(String, usize)>;

thread_local! {
    static PARSER: RefCell<Option<Parser>> = const { RefCell::new(None) };
    /// Parsed files, by full path, with the (size, mtime) they were read at.
    static FILES: RefCell<HashMap<PathBuf, Kept>> = RefCell::new(HashMap::new());
    /// The last `Cx`, kept for the next call on the same root: a tests walk binds
    /// hundreds of functions over the same files.
    static SHARED: RefCell<Option<Rc<Cx>>> = const { RefCell::new(None) };
}

fn stamp(full: &Path) -> Option<(u64, u128)> {
    let m = std::fs::metadata(full).ok()?;
    let t = m
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos());
    Some((m.len(), t))
}

fn parse(src: &str) -> Option<Tree> {
    PARSER.with(|p| {
        let mut p = p.borrow_mut();
        if p.is_none() {
            let mut np = Parser::new();
            np.set_language(&tree_sitter_php::LANGUAGE_PHP.into())
                .ok()?;
            *p = Some(np);
        }
        p.as_mut()?.parse(src, None)
    })
}

fn load(root: &Path, path: &str) -> Option<Rc<PFile>> {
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
    let tree = parse(&src)?;
    let f = Rc::new(build_file(path, src, tree));
    FILES.with(|c| {
        let mut c = c.borrow_mut();
        if c.len() >= CACHE_FILES {
            c.clear();
        }
        c.insert(full, (st.0, st.1, f.clone()));
    });
    Some(f)
}

/// The node of one of `kinds` that spans exactly `start..end`.
fn node_of<'t>(f: &'t PFile, start: usize, end: usize, kinds: &[&str]) -> Option<Node<'t>> {
    let mut n = f.tree.root_node().descendant_for_byte_range(start, end)?;
    loop {
        if n.start_byte() == start && n.end_byte() == end && kinds.contains(&n.kind()) {
            return Some(n);
        }
        n = n.parent()?;
    }
}

/// The PHPDoc of a declaration: the `/** … */` comment right before it.
fn doc_node(n: Node, src: &str) -> Option<String> {
    let p = n.prev_named_sibling()?;
    (p.kind() == "comment" && text(p, src).starts_with("/**")).then(|| text(p, src).to_string())
}

/// What a PHPDoc says, each tag with its rank (`@phpstan-` 2, `@psalm-` 1, plain 0).
#[derive(Default, Debug)]
struct Doc {
    params: HashMap<String, (u8, String)>,
    ret: Option<(u8, String)>,
    vars: Vec<(u8, Option<String>, String)>,
    props: HashMap<String, (u8, String)>,
    templates: Vec<String>,
    supers: Vec<(u8, String)>,
    test: bool,
    before: bool,
    after: bool,
    before_class: bool,
}

impl Doc {
    fn var(&self, name: Option<&str>) -> Option<&str> {
        self.vars
            .iter()
            .filter(|(_, n, _)| match name {
                Some(w) => n.as_deref() == Some(w),
                None => true,
            })
            .max_by_key(|(r, ..)| *r)
            .map(|(.., t)| t.as_str())
    }
}

/// A type at the start of `s` (up to whitespace outside brackets) and the rest.
fn take_type(s: &str) -> (&str, &str) {
    let b = s.as_bytes();
    let mut depth = 0i32;
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        match c {
            b'<' | b'(' | b'{' | b'[' => depth += 1,
            b'>' | b')' | b'}' | b']' => depth -= 1,
            b'-' if b.get(i + 1) == Some(&b'>') => i += 1,
            c if c.is_ascii_whitespace() && depth <= 0 => {
                let rest = s[i..].trim_start();
                let prev = s[..i].trim_end();
                if rest.starts_with('|') || prev.ends_with('|') || prev.ends_with(':') {
                    i += 1;
                    continue;
                }
                return (&s[..i], &s[i..]);
            }
            _ => {}
        }
        i += 1;
    }
    (s, "")
}

fn parse_doc(c: &str) -> Doc {
    let mut d = Doc::default();
    for line in c.lines() {
        let l = line
            .trim()
            .trim_start_matches("/**")
            .trim_start_matches('*')
            .trim_end_matches("*/")
            .trim();
        let Some(tag_line) = l.strip_prefix('@') else {
            continue;
        };
        let (tag, rest) = tag_line
            .split_once(|c: char| c.is_whitespace())
            .unwrap_or((tag_line, ""));
        let rest = rest.trim();
        let (rank, base) = if let Some(t) = tag.strip_prefix("phpstan-") {
            (2u8, t)
        } else if let Some(t) = tag.strip_prefix("psalm-") {
            (1u8, t)
        } else {
            (0u8, tag)
        };
        let ty_name = |rest: &str| -> (String, Option<String>) {
            let (t, r) = take_type(rest);
            let n = r
                .split_whitespace()
                .next()
                .map(|w| w.trim_start_matches('&').trim_start_matches("..."))
                .filter(|w| w.starts_with('$'))
                .map(|w| w[1..].to_string());
            (t.to_string(), n)
        };
        match base {
            "param" => {
                if rest.starts_with('$') {
                    continue;
                }
                let (t, n) = ty_name(rest);
                if let Some(n) = n
                    && d.params.get(&n).is_none_or(|(r, _)| *r < rank)
                {
                    d.params.insert(n, (rank, t));
                }
            }
            "return" => {
                let (t, _) = take_type(rest);
                if d.ret.as_ref().is_none_or(|(r, _)| *r < rank) && !t.is_empty() {
                    d.ret = Some((rank, t.to_string()));
                }
            }
            "var" => {
                let (t, n) = ty_name(rest);
                if !t.is_empty() && !t.starts_with('$') {
                    d.vars.push((rank, n, t));
                }
            }
            "property" | "property-read" | "property-write" => {
                let (t, n) = ty_name(rest);
                if let Some(n) = n
                    && d.props.get(&n).is_none_or(|(r, _)| *r < rank)
                {
                    d.props.insert(n, (rank, t));
                }
            }
            "template" | "template-covariant" | "template-contravariant" => {
                if let Some(n) = rest.split_whitespace().next()
                    && !d.templates.iter().any(|x| x == n)
                {
                    d.templates.push(n.to_string());
                }
            }
            "extends" | "implements" | "template-extends" | "template-implements" | "use" => {
                let (t, _) = take_type(rest);
                if !t.is_empty() {
                    d.supers.push((rank, t.to_string()));
                }
            }
            "test" if rank == 0 => d.test = true,
            "before" if rank == 0 => d.before = true,
            "after" if rank == 0 => d.after = true,
            "beforeClass" | "afterClass" if rank == 0 => d.before_class = true,
            _ => {}
        }
    }
    d
}

/// The type of an expression, as far as the written code says.
#[derive(Clone, Debug, PartialEq)]
enum Ty {
    /// A project class, with its template arguments.
    Cls(Cls, Rc<Vec<Ty>>),
    /// A class outside the project (lower-case full name).
    Ext(String),
    /// An array or a traversable of this element type.
    Iter(Box<Ty>),
    Union(Vec<Ty>),
    /// `$this` / `static` in a declared type: the receiver's type.
    This,
    /// A template parameter.
    Tmpl(String),
    /// A scalar, a callable, an array shape: no methods.
    Prim,
    Null,
    Unknown,
}

fn union(ts: Vec<Ty>) -> Ty {
    let mut out: Vec<Ty> = Vec::new();
    for t in ts {
        match t {
            Ty::Union(xs) => {
                for x in xs {
                    if !out.contains(&x) {
                        out.push(x);
                    }
                }
            }
            t => {
                if !out.contains(&t) {
                    out.push(t);
                }
            }
        }
    }
    match out.len() {
        0 => Ty::Unknown,
        1 => out.pop().unwrap_or(Ty::Unknown),
        _ => Ty::Union(out),
    }
}

fn non_null(t: Ty) -> Ty {
    match t {
        Ty::Union(xs) => union(xs.into_iter().filter(|x| *x != Ty::Null).collect()),
        t => t,
    }
}

/// The type says something about the class (a doc type that does wins over the
/// native one).
fn informative(t: &Ty) -> bool {
    match t {
        Ty::Cls(..) | Ty::Ext(_) | Ty::Iter(_) | Ty::This | Ty::Tmpl(_) => true,
        Ty::Union(xs) => xs.iter().any(informative),
        _ => false,
    }
}

fn subst(t: &Ty, env: &HashMap<String, Ty>, this: Option<&Ty>) -> Ty {
    match t {
        Ty::This => this.cloned().unwrap_or(Ty::Unknown),
        Ty::Tmpl(n) => env.get(n).cloned().unwrap_or(Ty::Unknown),
        Ty::Iter(v) => Ty::Iter(Box::new(subst(v, env, this))),
        Ty::Union(xs) => union(xs.iter().map(|x| subst(x, env, this)).collect()),
        Ty::Cls(c, args) if !args.is_empty() => Ty::Cls(
            c.clone(),
            Rc::new(args.iter().map(|x| subst(x, env, this)).collect()),
        ),
        t => t.clone(),
    }
}

/// Splits `s` at `sep` outside brackets.
fn split_top(s: &str, sep: u8) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut last = 0;
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'<' | b'(' | b'{' | b'[' => depth += 1,
            b'>' | b')' | b'}' | b']' => depth -= 1,
            b'-' if b.get(i + 1) == Some(&b'>') => i += 1,
            c if c == sep && depth == 0 => {
                out.push(&s[last..i]);
                last = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    out.push(&s[last..]);
    out
}

const PRIMS: &[&str] = &[
    "int",
    "integer",
    "float",
    "double",
    "string",
    "bool",
    "boolean",
    "true",
    "false",
    "void",
    "never",
    "callable",
    "resource",
    "scalar",
    "numeric",
    "array-key",
    "noreturn",
    "never-return",
    "class-string",
    "key-of",
    "value-of",
];

const ITERS: &[&str] = &[
    "array",
    "list",
    "non-empty-array",
    "non-empty-list",
    "iterable",
    "traversable",
    "iterator",
    "iteratoraggregate",
    "generator",
    "arrayiterator",
    "arrayobject",
];

/// Where a type is written: its file and byte, the class around it, and the
/// template names in scope.
struct TCtx<'a> {
    f: &'a PFile,
    at: usize,
    cls: Option<&'a Cls>,
    tmpls: &'a [String],
}

#[derive(Clone, PartialEq, Debug)]
enum Sup {
    C(Cls),
    /// A class or interface outside the project (lower-case full name).
    E(String),
}

#[derive(Default)]
struct Supers {
    parent: Option<Sup>,
    ifaces: Vec<Sup>,
    traits: Vec<Sup>,
}

/// A method: lower-case name → (start, end) of its declaration.
type Methods = HashMap<String, (usize, usize)>;

struct ClsData {
    fqn: String,
    name: String,
    kind: &'static str,
    f: Rc<PFile>,
    start: usize,
    end: usize,
    is_abstract: bool,
    supers: RefCell<Option<Rc<Supers>>>,
    ancestors: RefCell<Option<Rc<Vec<Sup>>>>,
    methods: RefCell<Option<Rc<Methods>>>,
    doc: Rc<Doc>,
}

#[derive(Clone)]
struct Cls(Rc<ClsData>);

impl PartialEq for Cls {
    fn eq(&self, o: &Self) -> bool {
        self.0.start == o.0.start && self.0.f.path == o.0.f.path
    }
}

impl std::fmt::Debug for Cls {
    fn fmt(&self, w: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(w, "{}", self.0.fqn)
    }
}

impl Cls {
    fn node(&self) -> Option<Node<'_>> {
        node_of(&self.0.f, self.0.start, self.0.end, CLASS_KINDS)
    }

    fn key(&self) -> (String, usize) {
        (self.0.f.path.clone(), self.0.start)
    }

    fn is_interface(&self) -> bool {
        self.0.kind == "interface_declaration"
    }

    fn methods(&self) -> Rc<Methods> {
        if let Some(m) = self.0.methods.borrow().clone() {
            return m;
        }
        let mut out = Methods::new();
        if let Some(body) = self.node().and_then(|n| n.child_by_field_name("body")) {
            for m in kids(body) {
                if m.kind() == "method_declaration"
                    && let Some(nm) = m.child_by_field_name("name")
                {
                    out.entry(lc(text(nm, &self.0.f.src)))
                        .or_insert((m.start_byte(), m.end_byte()));
                }
            }
        }
        let out = Rc::new(out);
        *self.0.methods.borrow_mut() = Some(out.clone());
        out
    }

    fn method_node(&self, s: (usize, usize)) -> Option<Node<'_>> {
        node_of(&self.0.f, s.0, s.1, &["method_declaration"])
    }

    fn templates(&self) -> Vec<String> {
        self.0.doc.templates.clone()
    }

    /// `$this`'s type inside the class: its own template names as arguments.
    fn own(&self) -> Ty {
        Ty::Cls(
            self.clone(),
            Rc::new(self.templates().into_iter().map(Ty::Tmpl).collect()),
        )
    }
}

fn has_modifier(m: Node, kind: &str) -> bool {
    kids(m).iter().any(|k| k.kind() == kind)
}

fn is_static(m: Node) -> bool {
    has_modifier(m, "static_modifier")
}

fn attributes(m: Node, src: &str) -> Vec<String> {
    let mut out = Vec::new();
    for a in kids(m).into_iter().filter(|k| k.kind() == "attribute_list") {
        let mut stack = vec![a];
        while let Some(n) = stack.pop() {
            if n.kind() == "attribute"
                && let Some(nm) = kids(n)
                    .into_iter()
                    .find(|x| matches!(x.kind(), "name" | "qualified_name"))
            {
                out.push(last_segment(text(nm, src)).to_string());
            }
            stack.extend(kids(n));
        }
    }
    out
}

fn method_name<'s>(m: Node, src: &'s str) -> &'s str {
    m.child_by_field_name("name").map_or("", |n| text(n, src))
}

fn is_public(m: Node, src: &str) -> bool {
    kids(m)
        .iter()
        .find(|k| k.kind() == "visibility_modifier")
        .is_none_or(|v| text(*v, src) == "public")
}

/// A PHPUnit test method: public, `test*`, `#[Test]` or `@test`.
fn is_test_method(m: Node, src: &str) -> bool {
    if m.kind() != "method_declaration" || !is_public(m, src) || is_static(m) {
        return false;
    }
    method_name(m, src).starts_with("test")
        || attributes(m, src).iter().any(|a| a == "Test")
        || doc_node(m, src).is_some_and(|d| parse_doc(&d).test)
}

#[derive(PartialEq)]
enum Hook {
    /// Runs for each test of its class (`setUp`, `#[Before]`).
    Each,
    /// Runs once for the class, outside any test (`setUpBeforeClass`).
    All,
}

fn hook_of(m: Node, src: &str) -> Option<Hook> {
    if m.kind() != "method_declaration" {
        return None;
    }
    let n = lc(method_name(m, src));
    let attrs = attributes(m, src);
    let doc = doc_node(m, src).map(|d| parse_doc(&d)).unwrap_or_default();
    if n == "setupbeforeclass"
        || n == "teardownafterclass"
        || attrs
            .iter()
            .any(|a| a == "BeforeClass" || a == "AfterClass")
        || doc.before_class
    {
        return Some(Hook::All);
    }
    if n == "setup"
        || n == "teardown"
        || attrs.iter().any(|a| a == "Before" || a == "After")
        || doc.before
        || doc.after
    {
        return Some(Hook::Each);
    }
    None
}

struct Scan {
    files: Vec<String>,
    /// Lower-case short name → the files that may declare a class-like of that name.
    decls: HashMap<String, Vec<usize>>,
    /// Lower-case short name → the files that may declare a function of that name.
    funcs: HashMap<String, Vec<usize>>,
}

/// The names after `class`, `interface`, `trait`, `enum` and `function` in a file's
/// text (more than it declares: the parse decides).
fn declared_names(src: &str) -> (Vec<String>, Vec<String>) {
    let b = src.as_bytes();
    let is_word = |c: u8| c.is_ascii_alphanumeric() || c == b'_' || c >= 0x80;
    let mut classes = Vec::new();
    let mut funcs = Vec::new();
    let mut i = 0;
    let mut prev: Option<(usize, usize)> = None;
    while i < b.len() {
        if is_word(b[i]) && (i == 0 || (!is_word(b[i - 1]) && b[i - 1] != b'$')) {
            let s = i;
            while i < b.len() && is_word(b[i]) {
                i += 1;
            }
            if let Some((ps, pe)) = prev
                && src[pe..s]
                    .bytes()
                    .all(|c| c.is_ascii_whitespace() || c == b'&')
                && !src[pe..s].is_empty()
            {
                let kw = lc(&src[ps..pe]);
                let w = lc(&src[s..i]);
                match kw.as_str() {
                    "class" | "interface" | "trait" | "enum" => classes.push(w),
                    "function" => funcs.push(w),
                    _ => {}
                }
            }
            prev = Some((s, i));
            continue;
        }
        i += 1;
    }
    (classes, funcs)
}

/// A file of test code: under a `tests` / `test` directory, or a `*Test.php` file.
fn test_path(p: &str) -> bool {
    let parts: Vec<&str> = p.split('/').collect();
    parts[..parts.len().saturating_sub(1)].iter().any(|d| {
        let l = d.to_ascii_lowercase();
        l == "test" || l == "tests"
    }) || p.ends_with("Test.php")
        || p.ends_with("TestCase.php")
}

/// The function `id` is in: (name, line of its name, a test), the named function
/// around (a closure is part of it).
fn fn_around(n: Node) -> Option<Node> {
    let mut cur = n.parent();
    while let Some(c) = cur {
        if FN_KINDS.contains(&c.kind()) {
            return Some(c);
        }
        if CLASS_KINDS.contains(&c.kind()) {
            return None;
        }
        cur = c.parent();
    }
    None
}

struct Cx {
    root: PathBuf,
    files: RefCell<HashMap<String, Option<Rc<PFile>>>>,
    scan: RefCell<Option<Rc<Scan>>>,
    /// Lower-case full name → the class of that name.
    classes: RefCell<HashMap<String, Option<Cls>>>,
    /// (path, start) → the class declared there.
    cls_at: RefCell<HashMap<(String, usize), Cls>>,
    /// Expression types, by file, node range and kind.
    exprs: RefCell<HashMap<(usize, usize, usize, u16), Ty>>,
    docs: RefCell<HashMap<(usize, usize), Rc<Doc>>>,
    /// Declared return types, by (path, start) of the function.
    rets: RefCell<HashMap<(String, usize), Ty>>,
    all: RefCell<Option<Rc<Vec<Cls>>>>,
    /// (word and the class it leaves out, a type) → where code outside tests names it
    /// ([`Cx::named_in`]).
    named_in: RefCell<NamedIn>,
    /// Test class → the words its non-test code names ([`Spec::setup_groups`]).
    setup_words: RefCell<HashMap<(String, usize), Rc<Words>>>,
    stamps: RefCell<Vec<Stamp>>,
    checked: Cell<std::time::Instant>,
}

impl Cx {
    fn new(root: &Path) -> Self {
        Cx {
            root: root.to_path_buf(),
            files: RefCell::new(HashMap::new()),
            scan: RefCell::new(None),
            classes: RefCell::new(HashMap::new()),
            cls_at: RefCell::new(HashMap::new()),
            exprs: RefCell::new(HashMap::new()),
            docs: RefCell::new(HashMap::new()),
            rets: RefCell::new(HashMap::new()),
            all: RefCell::new(None),
            named_in: RefCell::new(HashMap::new()),
            setup_words: RefCell::new(HashMap::new()),
            stamps: RefCell::new(Vec::new()),
            checked: Cell::new(std::time::Instant::now()),
        }
    }

    /// The kept `Cx` for `root` while nothing it read changed, else a new one. The
    /// stamps are checked at most once per [`RECHECK`].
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

    fn file(&self, path: &str) -> Option<Rc<PFile>> {
        if let Some(f) = self.files.borrow().get(path) {
            return f.clone();
        }
        let f = is_php(path).then(|| load(&self.root, path)).flatten();
        let full = self.root.join(path);
        self.stamps.borrow_mut().push((full.clone(), stamp(&full)));
        self.files.borrow_mut().insert(path.to_string(), f.clone());
        f
    }

    fn scan(&self) -> Rc<Scan> {
        if let Some(s) = self.scan.borrow().clone() {
            return s;
        }
        let mut files = Vec::new();
        for e in ignore::WalkBuilder::new(&self.root)
            .hidden(true)
            .build()
            .flatten()
        {
            let p = e.path();
            if e.file_type().is_some_and(|t| t.is_dir()) {
                self.stamps.borrow_mut().push((p.to_path_buf(), stamp(p)));
                continue;
            }
            if p.extension().is_some_and(|x| x == "php")
                && let Ok(r) = p.strip_prefix(&self.root)
            {
                files.push(r.to_string_lossy().replace('\\', "/"));
            }
        }
        files.sort();
        let mut decls: HashMap<String, Vec<usize>> = HashMap::new();
        let mut funcs: HashMap<String, Vec<usize>> = HashMap::new();
        for (i, p) in files.iter().enumerate() {
            let full = self.root.join(p);
            self.stamps.borrow_mut().push((full.clone(), stamp(&full)));
            let Ok(b) = std::fs::read(&full) else {
                continue;
            };
            let src = String::from_utf8_lossy(&b);
            let (mut cs, mut fs) = declared_names(&src);
            cs.sort();
            cs.dedup();
            fs.sort();
            fs.dedup();
            for n in cs {
                decls.entry(n).or_default().push(i);
            }
            for n in fs {
                funcs.entry(n).or_default().push(i);
            }
        }
        let s = Rc::new(Scan {
            files,
            decls,
            funcs,
        });
        *self.scan.borrow_mut() = Some(s.clone());
        s
    }

    fn doc_of(&self, f: &PFile, n: Node) -> Rc<Doc> {
        let key = (f as *const PFile as usize, n.start_byte());
        if let Some(d) = self.docs.borrow().get(&key) {
            return d.clone();
        }
        let d = Rc::new(
            doc_node(n, &f.src)
                .map(|d| parse_doc(&d))
                .unwrap_or_default(),
        );
        self.docs.borrow_mut().insert(key, d.clone());
        d
    }

    /// The class declared at `start` of `f`.
    fn cls_at(&self, f: &Rc<PFile>, start: usize, end: usize) -> Option<Cls> {
        let key = (f.path.clone(), start);
        if let Some(c) = self.cls_at.borrow().get(&key) {
            return Some(c.clone());
        }
        let n = node_of(f, start, end, CLASS_KINDS)?;
        let name = text(n.child_by_field_name("name")?, &f.src).to_string();
        let fqn = join_ns(&f.scope_at(start).ns, &name);
        let kind = CLASS_KINDS.iter().copied().find(|k| *k == n.kind())?;
        let is_abstract = kind != "class_declaration" && kind != "enum_declaration"
            || has_modifier(n, "abstract_modifier");
        let doc = self.doc_of(f, n);
        let c = Cls(Rc::new(ClsData {
            fqn,
            name,
            kind,
            f: f.clone(),
            start,
            end,
            is_abstract,
            supers: RefCell::new(None),
            ancestors: RefCell::new(None),
            methods: RefCell::new(None),
            doc,
        }));
        self.cls_at.borrow_mut().insert(key, c.clone());
        Some(c)
    }

    /// The project class named `fqn` (any case).
    fn class(&self, fqn: &str) -> Option<Cls> {
        let l = lc(fqn.trim_start_matches('\\'));
        if let Some(c) = self.classes.borrow().get(&l) {
            return c.clone();
        }
        let scan = self.scan();
        let short = last_segment(&l).to_string();
        let mut found = None;
        for &i in scan.decls.get(&short).map_or(&[][..], |v| &v[..]) {
            let Some(f) = self.file(&scan.files[i]) else {
                continue;
            };
            if let Some((_, s, e)) = f.decls.iter().find(|(n, ..)| *n == l) {
                found = self.cls_at(&f, *s, *e);
                if found.is_some() {
                    break;
                }
            }
        }
        self.classes.borrow_mut().insert(l, found.clone());
        found
    }

    /// The project function named `fqn`: its file and node range.
    fn function(&self, fqn: &str) -> Option<(Rc<PFile>, usize, usize)> {
        let l = lc(fqn.trim_start_matches('\\'));
        let scan = self.scan();
        let short = last_segment(&l).to_string();
        for &i in scan.funcs.get(&short).map_or(&[][..], |v| &v[..]) {
            let Some(f) = self.file(&scan.files[i]) else {
                continue;
            };
            if let Some((_, s, e)) = f.fns.iter().find(|(n, ..)| *n == l) {
                return Some((f.clone(), *s, *e));
            }
        }
        None
    }

    fn all_classes(&self) -> Rc<Vec<Cls>> {
        if let Some(a) = self.all.borrow().clone() {
            return a;
        }
        let scan = self.scan();
        let mut out = Vec::new();
        for p in &scan.files {
            let Some(f) = self.file(p) else { continue };
            for (_, s, e) in &f.decls {
                if let Some(c) = self.cls_at(&f, *s, *e) {
                    out.push(c);
                }
            }
        }
        let out = Rc::new(out);
        *self.all.borrow_mut() = Some(out.clone());
        out
    }

    fn sup(&self, f: &PFile, at: usize, raw: &str) -> Sup {
        let full = f.resolve_class(at, raw);
        match self.class(&full) {
            Some(c) => Sup::C(c),
            None => Sup::E(lc(&full)),
        }
    }

    fn supers(&self, c: &Cls) -> Rc<Supers> {
        if let Some(s) = c.0.supers.borrow().clone() {
            return s;
        }
        let mut s = Supers::default();
        let f = &c.0.f;
        if let Some(n) = c.node() {
            for k in kids(n) {
                match k.kind() {
                    "base_clause" => {
                        for x in kids(k) {
                            if matches!(x.kind(), "name" | "qualified_name") {
                                let sp = self.sup(f, x.start_byte(), text(x, &f.src));
                                if c.is_interface() {
                                    s.ifaces.push(sp);
                                } else if s.parent.is_none() {
                                    s.parent = Some(sp);
                                }
                            }
                        }
                    }
                    "class_interface_clause" => {
                        for x in kids(k) {
                            if matches!(x.kind(), "name" | "qualified_name") {
                                s.ifaces.push(self.sup(f, x.start_byte(), text(x, &f.src)));
                            }
                        }
                    }
                    _ => {}
                }
            }
            if let Some(body) = n.child_by_field_name("body") {
                for u in kids(body)
                    .into_iter()
                    .filter(|u| u.kind() == "use_declaration")
                {
                    for x in kids(u) {
                        if matches!(x.kind(), "name" | "qualified_name") {
                            s.traits.push(self.sup(f, x.start_byte(), text(x, &f.src)));
                        }
                    }
                }
            }
        }
        // A self-reference (a broken tree) is no ancestor.
        let me = Sup::C(c.clone());
        if s.parent.as_ref() == Some(&me) {
            s.parent = None;
        }
        s.ifaces.retain(|x| *x != me);
        s.traits.retain(|x| *x != me);
        let s = Rc::new(s);
        *c.0.supers.borrow_mut() = Some(s.clone());
        s
    }

    /// Every proper ancestor: parents, interfaces, traits, nearest first.
    fn ancestors(&self, c: &Cls) -> Rc<Vec<Sup>> {
        if let Some(a) = c.0.ancestors.borrow().clone() {
            return a;
        }
        let mut out: Vec<Sup> = Vec::new();
        let mut q: VecDeque<Cls> = VecDeque::from([c.clone()]);
        while let Some(k) = q.pop_front() {
            let s = self.supers(&k);
            for x in s.parent.iter().chain(&s.ifaces).chain(&s.traits) {
                if out.contains(x) || *x == Sup::C(c.clone()) {
                    continue;
                }
                out.push(x.clone());
                if let Sup::C(xc) = x {
                    q.push_back(xc.clone());
                }
                if out.len() >= ANCESTORS {
                    break;
                }
            }
            if out.len() >= ANCESTORS {
                break;
            }
        }
        let out = Rc::new(out);
        *c.0.ancestors.borrow_mut() = Some(out.clone());
        out
    }

    /// `a` is a proper ancestor of `of`.
    fn is_ancestor(&self, a: &Cls, of: &Cls) -> bool {
        self.ancestors(of).iter().any(|x| *x == Sup::C(a.clone()))
    }

    /// The method `lname` that a call on `k` runs: `k`'s own, its traits', its
    /// parents', then its interfaces'.
    fn resolve_method(&self, k: &Cls, lname: &str) -> Option<(Cls, (usize, usize))> {
        let mut seen = HashSet::new();
        if let Some(m) = self.find_impl(k, lname, &mut seen) {
            return Some(m);
        }
        for a in self.ancestors(k).iter() {
            if let Sup::C(a) = a
                && let Some(s) = a.methods().get(lname)
            {
                return Some((a.clone(), *s));
            }
        }
        None
    }

    fn find_impl(
        &self,
        k: &Cls,
        lname: &str,
        seen: &mut HashSet<(String, usize)>,
    ) -> Option<(Cls, (usize, usize))> {
        if !seen.insert(k.key()) || seen.len() > ANCESTORS {
            return None;
        }
        if let Some(s) = k.methods().get(lname) {
            return Some((k.clone(), *s));
        }
        let s = self.supers(k);
        for t in &s.traits {
            if let Sup::C(t) = t
                && let Some(m) = self.find_impl(t, lname, seen)
            {
                return Some(m);
            }
        }
        if let Some(Sup::C(p)) = &s.parent {
            return self.find_impl(p, lname, seen);
        }
        None
    }

    fn parent_of(&self, c: &Cls) -> Option<Ty> {
        match &self.supers(c).parent {
            Some(Sup::C(p)) => Some(p.own_plain()),
            Some(Sup::E(n)) => Some(Ty::Ext(n.clone())),
            None => None,
        }
    }

    /// The class around a node (None outside one, or in an anonymous class).
    fn class_around(&self, f: &Rc<PFile>, n: Node) -> Option<Cls> {
        let mut cur = n.parent();
        while let Some(c) = cur {
            if CLASS_KINDS.contains(&c.kind()) {
                return self.cls_at(f, c.start_byte(), c.end_byte());
            }
            if c.kind() == "anonymous_class" {
                return None;
            }
            cur = c.parent();
        }
        None
    }

    fn this_ty(&self, f: &Rc<PFile>, n: Node) -> Ty {
        self.class_around(f, n).map_or(Ty::Unknown, |c| c.own())
    }

    /// The type that the class name `raw` (written at `at`) means.
    fn named_type(&self, f: &Rc<PFile>, at: Node, raw: &str) -> Ty {
        match lc(raw).as_str() {
            "self" | "static" => self.this_ty(f, at),
            "parent" => self
                .class_around(f, at)
                .and_then(|c| self.parent_of(&c))
                .unwrap_or(Ty::Unknown),
            _ => {
                let full = f.resolve_class(at.start_byte(), raw);
                match self.class(&full) {
                    Some(c) => Ty::Cls(c, Rc::new(Vec::new())),
                    None => Ty::Ext(lc(&full)),
                }
            }
        }
    }

    /// A type as written (native or PHPDoc).
    fn parse_type(&self, cx: &TCtx, s: &str) -> Ty {
        let s = s.trim();
        if s.is_empty() {
            return Ty::Unknown;
        }
        let parts = split_top(s, b'|');
        if parts.len() > 1 {
            return union(parts.iter().map(|p| self.parse_type(cx, p)).collect());
        }
        let parts = split_top(s, b'&');
        if parts.len() > 1 {
            return parts
                .iter()
                .map(|p| self.parse_type(cx, p))
                .find(informative)
                .unwrap_or(Ty::Unknown);
        }
        if let Some(r) = s.strip_prefix('?') {
            return union(vec![self.parse_type(cx, r), Ty::Null]);
        }
        if s.starts_with('(') && s.ends_with(')') {
            return self.parse_type(cx, &s[1..s.len() - 1]);
        }
        if let Some(b) = s.strip_suffix("[]") {
            return Ty::Iter(Box::new(self.parse_type(cx, b)));
        }
        let first = s.as_bytes()[0];
        if first.is_ascii_digit() || first == b'\'' || first == b'"' || first == b'-' {
            return Ty::Prim;
        }
        let (base, args): (&str, Vec<&str>) = match s.find(['<', '{', '(']) {
            Some(i) if s.as_bytes()[i] == b'<' && s.ends_with('>') => {
                (&s[..i], split_top(&s[i + 1..s.len() - 1], b','))
            }
            Some(i) if s.as_bytes()[i] == b'{' => return Ty::Prim,
            Some(i) => {
                let b = lc(s[..i].trim_start_matches('\\'));
                return if b == "closure" {
                    Ty::Ext("closure".into())
                } else {
                    Ty::Prim
                };
            }
            None => (s, Vec::new()),
        };
        let lb = lc(base.trim_start_matches('\\'));
        let arg = |i: usize| -> Ty { args.get(i).map_or(Ty::Unknown, |a| self.parse_type(cx, a)) };
        let elem = || -> Ty {
            match args.len() {
                0 => Ty::Unknown,
                1 => arg(0),
                _ => arg(1),
            }
        };
        match lb.as_str() {
            "null" => return Ty::Null,
            "mixed" | "object" => return Ty::Unknown,
            "$this" | "static" => return Ty::This,
            "self" => return cx.cls.map_or(Ty::Unknown, |c| c.own()),
            "parent" => {
                return cx
                    .cls
                    .and_then(|c| self.parent_of(c))
                    .unwrap_or(Ty::Unknown);
            }
            _ => {}
        }
        let is_iter = ITERS.contains(&lb.as_str());
        if is_iter && (!args.is_empty() || matches!(lb.as_str(), "array" | "iterable" | "list")) {
            return Ty::Iter(Box::new(elem()));
        }
        if PRIMS.contains(&lb.as_str()) || lb.contains('-') {
            return Ty::Prim;
        }
        if cx.tmpls.iter().any(|t| *t == base) {
            return Ty::Tmpl(base.to_string());
        }
        let full = cx.f.resolve_class(cx.at, base);
        match self.class(&full) {
            Some(c) => Ty::Cls(
                c,
                Rc::new(args.iter().map(|a| self.parse_type(cx, a)).collect()),
            ),
            None => Ty::Ext(lc(&full)),
        }
    }

    /// The template names in scope of a method of `cls` (its class's and its own).
    fn tmpls_of(&self, cls: Option<&Cls>, doc: &Doc) -> Vec<String> {
        let mut t = cls.map(|c| c.templates()).unwrap_or_default();
        t.extend(doc.templates.iter().cloned());
        t
    }

    /// The doc type if it says something, else the native one.
    fn choose(&self, cx: &TCtx, doc: Option<&str>, native: Option<Node>) -> Option<Ty> {
        let d = doc.map(|t| self.parse_type(cx, t));
        let n = native.map(|t| self.parse_type(cx, text(t, &cx.f.src)));
        match (d, n) {
            (Some(d), _) if informative(&d) => Some(d),
            (_, Some(n)) => Some(n),
            (d, None) => d,
        }
    }

    /// The template arguments of `decl` (an ancestor of `k`, or `k`) seen from a `k`
    /// with arguments `args`.
    fn env_for(&self, k: &Cls, args: &[Ty], decl: &Cls, depth: usize) -> HashMap<String, Ty> {
        let own: HashMap<String, Ty> = k
            .templates()
            .into_iter()
            .enumerate()
            .map(|(i, t)| (t, args.get(i).cloned().unwrap_or(Ty::Unknown)))
            .collect();
        if k == decl || depth > 8 {
            return own;
        }
        for t in self.doc_supers(k).iter() {
            if let Ty::Cls(sc, sa) = t
                && (sc == decl || self.is_ancestor(decl, sc))
            {
                let sa: Vec<Ty> = sa.iter().map(|x| subst(x, &own, None)).collect();
                return self.env_for(sc, &sa, decl, depth + 1);
            }
        }
        if let Some(Sup::C(p)) = &self.supers(k).parent
            && (p == decl || self.is_ancestor(decl, p))
        {
            return self.env_for(p, &[], decl, depth + 1);
        }
        HashMap::new()
    }

    /// The `@extends` / `@implements` types of a class's doc.
    fn doc_supers(&self, k: &Cls) -> Rc<Vec<Ty>> {
        let d = &k.0.doc;
        if d.supers.is_empty() {
            return Rc::new(Vec::new());
        }
        let tm = k.templates();
        let cx = TCtx {
            f: &k.0.f,
            at: k.0.start,
            cls: Some(k),
            tmpls: &tm,
        };
        Rc::new(
            d.supers
                .iter()
                .map(|(_, t)| self.parse_type(&cx, t))
                .collect(),
        )
    }

    /// The element type of a traversable class.
    fn elem_of_cls(&self, k: &Cls, args: &[Ty], depth: usize) -> Ty {
        if depth > 8 {
            return Ty::Unknown;
        }
        let own: HashMap<String, Ty> = k
            .templates()
            .into_iter()
            .enumerate()
            .map(|(i, t)| (t, args.get(i).cloned().unwrap_or(Ty::Unknown)))
            .collect();
        for t in self.doc_supers(k).iter() {
            match t {
                Ty::Iter(v) => return subst(v, &own, None),
                Ty::Cls(sc, sa) => {
                    let sa: Vec<Ty> = sa.iter().map(|x| subst(x, &own, None)).collect();
                    let r = self.elem_of_cls(sc, &sa, depth + 1);
                    if r != Ty::Unknown {
                        return r;
                    }
                }
                _ => {}
            }
        }
        let recv = Ty::Cls(k.clone(), Rc::new(args.to_vec()));
        for m in ["getiterator", "current"] {
            match self.method_ret(&recv, m, depth + 1) {
                Ty::Iter(v) => return *v,
                Ty::Cls(c, a) if m == "getiterator" => {
                    let r = self.elem_of_cls(&c, &a, depth + 1);
                    if r != Ty::Unknown {
                        return r;
                    }
                }
                t if m == "current" && informative(&t) => return t,
                _ => {}
            }
        }
        if let Some(Sup::C(p)) = &self.supers(k).parent {
            return self.elem_of_cls(p, &[], depth + 1);
        }
        Ty::Unknown
    }

    fn elem(&self, t: &Ty, depth: usize) -> Ty {
        match t {
            Ty::Iter(v) => (**v).clone(),
            Ty::Union(xs) => union(
                xs.iter()
                    .filter(|x| **x != Ty::Null)
                    .map(|x| self.elem(x, depth))
                    .collect(),
            ),
            Ty::Cls(k, a) => self.elem_of_cls(k, a, depth),
            _ => Ty::Unknown,
        }
    }

    /// The declared return type of a method or function (in its own terms: `This`,
    /// template names).
    fn declared_ret(&self, f: &Rc<PFile>, m: Node, cls: Option<&Cls>, depth: usize) -> Ty {
        let key = (f.path.clone(), m.start_byte());
        if let Some(t) = self.rets.borrow().get(&key) {
            return t.clone();
        }
        self.rets.borrow_mut().insert(key.clone(), Ty::Unknown);
        let doc = self.doc_of(f, m);
        let tm = self.tmpls_of(cls, &doc);
        let cx = TCtx {
            f,
            at: m.start_byte(),
            cls,
            tmpls: &tm,
        };
        let mut t = self.choose(
            &cx,
            doc.ret.as_ref().map(|(_, t)| t.as_str()),
            m.child_by_field_name("return_type"),
        );
        // No doc: the doc of the same method in an ancestor (PHPStan inherits it).
        if doc.ret.is_none()
            && t.as_ref().is_none_or(|t| !informative(t))
            && let Some(c) = cls
            && depth < 8
        {
            let n = lc(method_name(m, &f.src));
            for a in self.ancestors(c).iter() {
                if let Sup::C(a) = a
                    && let Some(s) = a.methods().get(&n)
                    && let Some(am) = a.method_node(*s)
                    && self.doc_of(&a.0.f, am).ret.is_some()
                {
                    let r = self.declared_ret(&a.0.f, am, Some(a), depth + 1);
                    if informative(&r) {
                        t = Some(r);
                    }
                    break;
                }
            }
        }
        let t = t.unwrap_or(Ty::Unknown);
        self.rets.borrow_mut().insert(key, t.clone());
        t
    }

    /// The type a call of method `lname` on `recv` returns.
    fn method_ret(&self, recv: &Ty, lname: &str, depth: usize) -> Ty {
        if depth > DEPTH {
            return Ty::Unknown;
        }
        match recv {
            Ty::Union(xs) => union(
                xs.iter()
                    .filter(|x| **x != Ty::Null)
                    .map(|x| self.method_ret(x, lname, depth + 1))
                    .collect(),
            ),
            Ty::Cls(k, args) => {
                let Some((dc, s)) = self.resolve_method(k, lname) else {
                    return Ty::Unknown;
                };
                let Some(m) = dc.method_node(s) else {
                    return Ty::Unknown;
                };
                let rt = self.declared_ret(&dc.0.f, m, Some(&dc), depth + 1);
                let env = self.env_for(k, args, &dc, 0);
                subst(&rt, &env, Some(recv))
            }
            _ => Ty::Unknown,
        }
    }

    /// The declared type of property `pname` in `k`'s chain, with the class that
    /// declares it.
    fn prop_decl(
        &self,
        k: &Cls,
        pname: &str,
        seen: &mut HashSet<(String, usize)>,
    ) -> Option<(Cls, Ty)> {
        if !seen.insert(k.key()) || seen.len() > ANCESTORS {
            return None;
        }
        let f = &k.0.f;
        let dollar = format!("${pname}");
        let tm = k.templates();
        if let Some(body) = k.node().and_then(|n| n.child_by_field_name("body")) {
            for m in kids(body) {
                match m.kind() {
                    "property_declaration" => {
                        let hit = kids(m).into_iter().any(|e| {
                            e.kind() == "property_element"
                                && e.child_by_field_name("name")
                                    .is_some_and(|n| text(n, &f.src) == dollar)
                        });
                        if hit {
                            let doc = self.doc_of(f, m);
                            let cx = TCtx {
                                f,
                                at: m.start_byte(),
                                cls: Some(k),
                                tmpls: &tm,
                            };
                            let t = self
                                .choose(&cx, doc.var(None), m.child_by_field_name("type"))
                                .unwrap_or(Ty::Unknown);
                            return Some((k.clone(), t));
                        }
                    }
                    "method_declaration" if lc(method_name(m, &f.src)) == "__construct" => {
                        let Some(ps) = m.child_by_field_name("parameters") else {
                            continue;
                        };
                        for p in kids(ps) {
                            if p.kind() == "property_promotion_parameter"
                                && p.child_by_field_name("name")
                                    .is_some_and(|n| text(n, &f.src) == dollar)
                            {
                                let doc = self.doc_of(f, m);
                                let cx = TCtx {
                                    f,
                                    at: m.start_byte(),
                                    cls: Some(k),
                                    tmpls: &tm,
                                };
                                let t = self
                                    .choose(
                                        &cx,
                                        doc.params.get(pname).map(|(_, t)| t.as_str()),
                                        p.child_by_field_name("type"),
                                    )
                                    .unwrap_or(Ty::Unknown);
                                return Some((k.clone(), t));
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if let Some((_, t)) = k.0.doc.props.get(pname) {
            let cx = TCtx {
                f,
                at: k.0.start,
                cls: Some(k),
                tmpls: &tm,
            };
            return Some((k.clone(), self.parse_type(&cx, t)));
        }
        let s = self.supers(k);
        for t in s.traits.iter().chain(s.parent.iter()) {
            if let Sup::C(t) = t
                && let Some(r) = self.prop_decl(t, pname, seen)
            {
                return Some(r);
            }
        }
        None
    }

    fn prop_type(&self, recv: &Ty, pname: &str, depth: usize) -> Ty {
        if depth > DEPTH {
            return Ty::Unknown;
        }
        match recv {
            Ty::Union(xs) => union(
                xs.iter()
                    .filter(|x| **x != Ty::Null)
                    .map(|x| self.prop_type(x, pname, depth + 1))
                    .collect(),
            ),
            Ty::Cls(k, args) => match self.prop_decl(k, pname, &mut HashSet::new()) {
                Some((dc, t)) => {
                    let env = self.env_for(k, args, &dc, 0);
                    subst(&t, &env, Some(recv))
                }
                None => Ty::Unknown,
            },
            _ => Ty::Unknown,
        }
    }

    /// The class a `scope` of `X::m()` / `X::$p` names.
    fn scope_type(&self, f: &Rc<PFile>, scope: Node, depth: usize) -> Ty {
        match scope.kind() {
            "relative_scope" | "name" | "qualified_name" => {
                self.named_type(f, scope, text(scope, &f.src))
            }
            _ => self.expr_type(f, scope, depth + 1),
        }
    }

    fn first_arg<'t>(&self, call: Node<'t>) -> Option<Node<'t>> {
        let args = call.child_by_field_name("arguments")?;
        let a = kids(args).into_iter().find(|a| a.kind() == "argument")?;
        kids(a).into_iter().rfind(|x| x.kind() != "name")
    }

    fn call_fn_type(&self, f: &Rc<PFile>, e: Node, depth: usize) -> Ty {
        let Some(func) = e.child_by_field_name("function") else {
            return Ty::Unknown;
        };
        if !matches!(func.kind(), "name" | "qualified_name") {
            return Ty::Unknown;
        }
        let raw = text(func, &f.src);
        let builtin = lc(raw.trim_start_matches('\\'));
        let arg = || {
            self.first_arg(e)
                .map_or(Ty::Unknown, |a| self.expr_type(f, a, depth + 1))
        };
        match builtin.as_str() {
            "array_values" | "array_filter" | "array_reverse" | "array_merge" | "array_slice"
            | "array_unique" | "array_splice" => return arg(),
            "end" | "reset" | "current" | "array_pop" | "array_shift" | "next" | "prev" => {
                return self.elem(&arg(), depth + 1);
            }
            "iterator_to_array" => return Ty::Iter(Box::new(self.elem(&arg(), depth + 1))),
            _ => {}
        }
        for c in self.fn_candidates(f, func.start_byte(), raw) {
            if let Some((ff, s, en)) = self.function(&c) {
                if let Some(m) = node_of(&ff, s, en, &["function_definition"]) {
                    return self.declared_ret(&ff, m, None, depth + 1);
                }
                return Ty::Unknown;
            }
        }
        Ty::Unknown
    }

    /// The function a call of `raw` at `at` runs: PHP's fallback takes the
    /// namespace's function when it exists, else the global one.
    fn fn_candidates(&self, f: &PFile, at: usize, raw: &str) -> Vec<String> {
        let c = f.resolve_fn(at, raw);
        if c.len() == 2 {
            if self.function(&c[0]).is_some() {
                return vec![c[0].clone()];
            }
            return vec![c[1].clone()];
        }
        c
    }

    fn new_type(&self, f: &Rc<PFile>, e: Node) -> Ty {
        let Some(c) = kids(e).into_iter().next() else {
            return Ty::Unknown;
        };
        match c.kind() {
            "name" | "qualified_name" => self.named_type(f, c, text(c, &f.src)),
            // `new class extends Foo {}` is a Foo when it declares no method of its own
            // (one it declares may override the call's target).
            "anonymous_class" => {
                let own = kids(c)
                    .into_iter()
                    .filter(|k| k.kind() == "declaration_list")
                    .flat_map(kids)
                    .any(|k| k.kind() == "method_declaration");
                kids(c)
                    .into_iter()
                    .find(|k| k.kind() == "base_clause")
                    .and_then(|b| {
                        kids(b)
                            .into_iter()
                            .find(|k| matches!(k.kind(), "name" | "qualified_name"))
                    })
                    .filter(|_| !own)
                    .map_or(Ty::Unknown, |n| self.named_type(f, n, text(n, &f.src)))
            }
            _ => Ty::Unknown,
        }
    }

    fn expr_type(&self, f: &Rc<PFile>, e: Node, depth: usize) -> Ty {
        if depth > DEPTH {
            return Ty::Unknown;
        }
        let key = (
            Rc::as_ptr(f) as usize,
            e.start_byte(),
            e.end_byte(),
            e.kind_id(),
        );
        if let Some(t) = self.exprs.borrow().get(&key) {
            return t.clone();
        }
        self.exprs.borrow_mut().insert(key, Ty::Unknown);
        let t = self.expr_type_uncached(f, e, depth);
        self.exprs.borrow_mut().insert(key, t.clone());
        t
    }

    fn expr_type_uncached(&self, f: &Rc<PFile>, e: Node, depth: usize) -> Ty {
        let src = &f.src;
        let d = depth + 1;
        if matches!(
            e.kind(),
            "member_call_expression"
                | "nullsafe_member_call_expression"
                | "member_access_expression"
                | "nullsafe_member_access_expression"
                | "scoped_property_access_expression"
                | "scoped_call_expression"
        ) && let Some(t) = self.narrowed(f, e)
        {
            return t;
        }
        match e.kind() {
            "parenthesized_expression" | "clone_expression" => e
                .named_child(0)
                .map_or(Ty::Unknown, |x| self.expr_type(f, x, d)),
            "variable_name" => {
                let t = text(e, src);
                if t == "$this" {
                    self.this_ty(f, e)
                } else {
                    self.var_type(f, e, &t[1..], d)
                }
            }
            "member_access_expression" | "nullsafe_member_access_expression" => {
                let (Some(o), Some(n)) = (
                    e.child_by_field_name("object"),
                    e.child_by_field_name("name").filter(|n| n.kind() == "name"),
                ) else {
                    return Ty::Unknown;
                };
                let r = self.expr_type(f, o, d);
                self.prop_type(&r, text(n, src), d)
            }
            "scoped_property_access_expression" => {
                let (Some(s), Some(n)) = (
                    e.child_by_field_name("scope"),
                    e.child_by_field_name("name"),
                ) else {
                    return Ty::Unknown;
                };
                let r = self.scope_type(f, s, d);
                self.prop_type(&r, text(n, src).trim_start_matches('$'), d)
            }
            "member_call_expression" | "nullsafe_member_call_expression" => {
                let (Some(o), Some(n)) = (
                    e.child_by_field_name("object"),
                    e.child_by_field_name("name").filter(|n| n.kind() == "name"),
                ) else {
                    return Ty::Unknown;
                };
                let r = self.expr_type(f, o, d);
                self.method_ret(&r, &lc(text(n, src)), d)
            }
            "scoped_call_expression" => {
                let (Some(s), Some(n)) = (
                    e.child_by_field_name("scope"),
                    e.child_by_field_name("name").filter(|n| n.kind() == "name"),
                ) else {
                    return Ty::Unknown;
                };
                let r = self.scope_type(f, s, d);
                // `parent::m()` returning `static` is `$this`'s type.
                let this = if s.kind() == "relative_scope" {
                    self.this_ty(f, e)
                } else {
                    r.clone()
                };
                match &r {
                    Ty::Cls(k, args) => {
                        let Some((dc, ms)) = self.resolve_method(k, &lc(text(n, src))) else {
                            return Ty::Unknown;
                        };
                        let Some(m) = dc.method_node(ms) else {
                            return Ty::Unknown;
                        };
                        let rt = self.declared_ret(&dc.0.f, m, Some(&dc), d);
                        let env = self.env_for(k, args, &dc, 0);
                        subst(&rt, &env, Some(&this))
                    }
                    _ => Ty::Unknown,
                }
            }
            "function_call_expression" => self.call_fn_type(f, e, d),
            "object_creation_expression" => self.new_type(f, e),
            "assignment_expression" | "reference_assignment_expression" => e
                .child_by_field_name("right")
                .map_or(Ty::Unknown, |x| self.expr_type(f, x, d)),
            "conditional_expression" => {
                let a = e
                    .child_by_field_name("body")
                    .or_else(|| e.child_by_field_name("condition"))
                    .map_or(Ty::Unknown, |x| non_null(self.expr_type(f, x, d)));
                let b = e
                    .child_by_field_name("alternative")
                    .map_or(Ty::Unknown, |x| self.expr_type(f, x, d));
                union(vec![a, b])
            }
            "binary_expression" => {
                let op = e
                    .child_by_field_name("operator")
                    .map_or("", |o| text(o, src));
                if op == "??" {
                    let a = e
                        .child_by_field_name("left")
                        .map_or(Ty::Unknown, |x| non_null(self.expr_type(f, x, d)));
                    let b = e
                        .child_by_field_name("right")
                        .map_or(Ty::Unknown, |x| self.expr_type(f, x, d));
                    union(vec![a, b])
                } else {
                    Ty::Prim
                }
            }
            "match_expression" => {
                let Some(b) = e.child_by_field_name("body") else {
                    return Ty::Unknown;
                };
                union(
                    kids(b)
                        .into_iter()
                        .filter_map(|arm| arm.child_by_field_name("return_expression"))
                        .map(|x| self.expr_type(f, x, d))
                        .collect(),
                )
            }
            "subscript_expression" => e.named_child(0).map_or(Ty::Unknown, |x| {
                let t = self.expr_type(f, x, d);
                self.elem(&t, d)
            }),
            "array_creation_expression" => {
                let vals: Vec<Ty> = kids(e)
                    .into_iter()
                    .filter(|x| x.kind() == "array_element_initializer")
                    .take(8)
                    .filter_map(|x| kids(x).into_iter().last())
                    .map(|x| self.expr_type(f, x, d))
                    .collect();
                Ty::Iter(Box::new(if vals.is_empty() {
                    Ty::Unknown
                } else {
                    union(vals)
                }))
            }
            "class_constant_access_expression" => {
                let ks = kids(e);
                if ks.len() == 2 && lc(text(ks[1], src)) == "class" {
                    return Ty::Prim;
                }
                match ks.first() {
                    Some(s) if matches!(s.kind(), "name" | "qualified_name" | "relative_scope") => {
                        match self.scope_type(f, *s, d) {
                            Ty::Cls(c, a) if c.0.kind == "enum_declaration" => Ty::Cls(c, a),
                            _ => Ty::Unknown,
                        }
                    }
                    _ => Ty::Unknown,
                }
            }
            "anonymous_function" | "arrow_function" => Ty::Ext("closure".into()),
            "string"
            | "encapsed_string"
            | "integer"
            | "float"
            | "boolean"
            | "heredoc"
            | "nowdoc"
            | "unary_op_expression"
            | "cast_expression"
            | "update_expression"
            | "augmented_assignment_expression"
            | "name"
            | "qualified_name" => Ty::Prim,
            "null" => Ty::Null,
            _ => Ty::Unknown,
        }
    }

    /// What an `instanceof` around expression `e` says about it (PHPStan keeps the
    /// type of `$p->previous() instanceof X` for the next `$p->previous()`): the
    /// conditions around it and the asserts and early exits before it, up to the
    /// function around.
    fn narrowed(&self, f: &Rc<PFile>, e: Node) -> Option<Ty> {
        let src = &f.src;
        let key = text(e, src);
        let fnode = fn_around(e);
        let scope = fnode.map_or(&src[..], |m| text(m, src));
        if !scope.contains("instanceof") {
            return None;
        }
        let mut cur = e;
        while let Some(p) = cur.parent() {
            match p.kind() {
                "compound_statement" | "case_statement" | "default_statement" => {
                    let mut s = cur.prev_named_sibling();
                    while let Some(x) = s {
                        if text(x, src).contains(key) {
                            if x.kind() == "expression_statement"
                                && let Some(call) = x
                                    .named_child(0)
                                    .filter(|c| c.kind() == "function_call_expression")
                                && let Some(func) = call.child_by_field_name("function")
                                && lc(text(func, src).trim_start_matches('\\')) == "assert"
                                && let Some(a) = self.first_arg(call)
                                && let Some(t) = self.facts(f, a, key, true)
                            {
                                return Some(t);
                            }
                            if x.kind() == "if_statement"
                                && !kids(x)
                                    .iter()
                                    .any(|k| matches!(k.kind(), "else_clause" | "else_if_clause"))
                                && x.child_by_field_name("body").is_some_and(exits)
                                && let Some(c) = x.child_by_field_name("condition")
                                && let Some(t) = self.facts(f, c, key, false)
                            {
                                return Some(t);
                            }
                        }
                        s = x.prev_named_sibling();
                    }
                }
                "if_statement" | "else_if_clause" | "while_statement" => {
                    let cond = p.child_by_field_name("condition")?;
                    let t = if p.child_by_field_name("body") == Some(cur) {
                        self.facts(f, cond, key, true)
                    } else if p.kind() == "if_statement"
                        && matches!(cur.kind(), "else_clause" | "else_if_clause")
                    {
                        self.facts(f, cond, key, false)
                    } else {
                        None
                    };
                    if t.is_some() {
                        return t;
                    }
                }
                "binary_expression" => {
                    if p.child_by_field_name("right") == Some(cur)
                        && let Some(l) = p.child_by_field_name("left")
                    {
                        let op = p
                            .child_by_field_name("operator")
                            .map_or("", |o| text(o, src));
                        let t = match op {
                            "&&" | "and" => self.facts(f, l, key, true),
                            "||" | "or" => self.facts(f, l, key, false),
                            _ => None,
                        };
                        if t.is_some() {
                            return t;
                        }
                    }
                }
                "conditional_expression" => {
                    if let Some(c) = p.child_by_field_name("condition")
                        && c != cur
                    {
                        let pos = p.child_by_field_name("alternative") != Some(cur);
                        if let Some(t) = self.facts(f, c, key, pos) {
                            return Some(t);
                        }
                    }
                }
                k if SCOPE_KINDS.contains(&k) => return None,
                _ => {}
            }
            cur = p;
        }
        None
    }

    /// The type a parameter `dollar` of the function-like `fnode` declares.
    fn param_type(&self, f: &Rc<PFile>, fnode: Node, dollar: &str) -> Option<Ty> {
        let ps = fnode.child_by_field_name("parameters")?;
        let p = kids(ps).into_iter().find(|p| {
            p.child_by_field_name("name")
                .is_some_and(|n| text(n, &f.src) == dollar)
        })?;
        let cls = self.class_around(f, fnode);
        let doc = if FN_KINDS.contains(&fnode.kind()) {
            self.doc_of(f, fnode)
        } else {
            Rc::new(Doc::default())
        };
        let tm = self.tmpls_of(cls.as_ref(), &doc);
        let cx = TCtx {
            f,
            at: p.start_byte(),
            cls: cls.as_ref(),
            tmpls: &tm,
        };
        let mut t = self
            .choose(
                &cx,
                doc.params.get(&dollar[1..]).map(|(_, t)| t.as_str()),
                p.child_by_field_name("type"),
            )
            .unwrap_or(Ty::Unknown);
        // No `@param`: the one of the same method in an ancestor (PHPStan inherits it,
        // `{@inheritDoc}` or not).
        if !doc.params.contains_key(&dollar[1..])
            && fnode.kind() == "method_declaration"
            && let Some(c) = &cls
        {
            let n = lc(method_name(fnode, &f.src));
            for a in self.ancestors(c).iter() {
                if let Sup::C(a) = a
                    && let Some(s) = a.methods().get(&n)
                    && let Some(am) = a.method_node(*s)
                {
                    let ad = self.doc_of(&a.0.f, am);
                    if let Some((_, dt)) = ad.params.get(&dollar[1..]) {
                        let atm = self.tmpls_of(Some(a), &ad);
                        let acx = TCtx {
                            f: &a.0.f,
                            at: am.start_byte(),
                            cls: Some(a),
                            tmpls: &atm,
                        };
                        let at = self.parse_type(&acx, dt);
                        if informative(&at) {
                            t = at;
                        }
                        break;
                    }
                }
            }
        }
        let t = subst_this(t, cls.as_ref());
        Some(if p.kind() == "variadic_parameter" {
            Ty::Iter(Box::new(t))
        } else {
            t
        })
    }

    /// What an `instanceof` condition says about variable `dollar` when it is
    /// `pos` (true) or false.
    fn facts(&self, f: &Rc<PFile>, c: Node, dollar: &str, pos: bool) -> Option<Ty> {
        let c = unparen(c);
        let src = &f.src;
        match c.kind() {
            "binary_expression" => {
                let op = c.child_by_field_name("operator").map(|o| text(o, src))?;
                let l = c.child_by_field_name("left")?;
                let r = c.child_by_field_name("right")?;
                match op {
                    "instanceof" if pos => {
                        if text(unparen(l), src) != dollar
                            || !matches!(r.kind(), "name" | "qualified_name" | "relative_scope")
                        {
                            return None;
                        }
                        Some(self.named_type(f, r, text(r, src)))
                    }
                    "&&" | "and" if pos => self
                        .facts(f, l, dollar, true)
                        .or_else(|| self.facts(f, r, dollar, true)),
                    "||" | "or" if !pos => self
                        .facts(f, l, dollar, false)
                        .or_else(|| self.facts(f, r, dollar, false)),
                    _ => None,
                }
            }
            "unary_op_expression" => {
                let op = c.child_by_field_name("operator").map(|o| text(o, src));
                if op != Some("!") && !text(c, src).starts_with('!') {
                    return None;
                }
                let a = c
                    .child_by_field_name("argument")
                    .or_else(|| c.named_child(0))?;
                self.facts(f, a, dollar, !pos)
            }
            _ => None,
        }
    }

    /// The types assigned to `dollar` in `x` (outside nested functions).
    fn assigned_in(&self, f: &Rc<PFile>, x: Node, dollar: &str, depth: usize) -> Option<Ty> {
        let src = &f.src;
        if !text(x, src).contains(dollar) {
            return None;
        }
        let mut found: Vec<Ty> = Vec::new();
        let mut stack = vec![x];
        while let Some(n) = stack.pop() {
            match n.kind() {
                k if SCOPE_KINDS.contains(&k) && n != x => continue,
                "assignment_expression" | "reference_assignment_expression" => {
                    if let Some(l) = n.child_by_field_name("left") {
                        if text(l, src) == dollar {
                            if let Some(r) = n.child_by_field_name("right") {
                                found.push(self.expr_type(f, r, depth + 1));
                            }
                        } else if l.kind() == "subscript_expression"
                            && l.named_child(0).is_some_and(|o| text(o, src) == dollar)
                        {
                            if let Some(r) = n.child_by_field_name("right") {
                                found.push(Ty::Iter(Box::new(self.expr_type(f, r, depth + 1))));
                            }
                        } else if matches!(l.kind(), "list_literal" | "array_creation_expression")
                            && text(l, src).contains(dollar)
                        {
                            found.push(Ty::Unknown);
                        }
                    }
                }
                "foreach_statement" => {
                    let ks = kids(n);
                    let val = match ks.get(1) {
                        Some(p) if p.kind() == "pair" => p.named_child(1),
                        v => v.copied(),
                    };
                    let val = val.map(|v| {
                        if v.kind() == "by_ref" {
                            v.named_child(0).unwrap_or(v)
                        } else {
                            v
                        }
                    });
                    if val.is_some_and(|v| text(v, src) == dollar)
                        && let Some(it) = ks.first()
                    {
                        let t = self.expr_type(f, *it, depth + 1);
                        found.push(self.elem(&t, depth + 1));
                    }
                }
                _ => {}
            }
            stack.extend(kids(n));
        }
        (!found.is_empty()).then(|| union(found))
    }

    /// What the statement `x` before a use says about variable `dollar`.
    fn stmt_fact(&self, f: &Rc<PFile>, x: Node, dollar: &str, depth: usize) -> Option<Ty> {
        let src = &f.src;
        match x.kind() {
            "comment" => {
                let t = text(x, src);
                if t.starts_with("/**") && t.contains(dollar) {
                    let d = parse_doc(t);
                    if let Some(ty) = d.var(Some(&dollar[1..])) {
                        return Some(self.doc_type_at(f, x, ty));
                    }
                }
                return None;
            }
            "expression_statement" => {
                if let Some(call) = x
                    .named_child(0)
                    .filter(|e| e.kind() == "function_call_expression")
                    && let Some(func) = call.child_by_field_name("function")
                    && lc(text(func, src).trim_start_matches('\\')) == "assert"
                    && let Some(a) = self.first_arg(call)
                    && let Some(t) = self.facts(f, a, dollar, true)
                {
                    return Some(t);
                }
            }
            "if_statement" => {
                if !kids(x)
                    .iter()
                    .any(|k| matches!(k.kind(), "else_clause" | "else_if_clause"))
                    && x.child_by_field_name("body").is_some_and(exits)
                    && let Some(c) = x.child_by_field_name("condition")
                    && let Some(t) = self.facts(f, c, dollar, false)
                {
                    return Some(t);
                }
            }
            _ => {}
        }
        let t = self.assigned_in(f, x, dollar, depth)?;
        if let Some(c) = x.prev_named_sibling().filter(|c| c.kind() == "comment") {
            let ct = text(c, src);
            if ct.starts_with("/**") {
                let d = parse_doc(ct);
                if let Some(ty) = d.var(Some(&dollar[1..])).or_else(|| {
                    d.vars
                        .iter()
                        .find(|(_, n, _)| n.is_none())
                        .map(|(.., t)| t.as_str())
                }) {
                    return Some(self.doc_type_at(f, c, ty));
                }
            }
        }
        Some(t)
    }

    fn doc_type_at(&self, f: &Rc<PFile>, at: Node, ty: &str) -> Ty {
        let cls = self.class_around(f, at);
        let tm = cls.as_ref().map(|c| c.templates()).unwrap_or_default();
        let cx = TCtx {
            f,
            at: at.start_byte(),
            cls: cls.as_ref(),
            tmpls: &tm,
        };
        subst_this(self.parse_type(&cx, ty), cls.as_ref())
    }

    /// The type of variable `$name` at the use `at`.
    fn var_type(&self, f: &Rc<PFile>, at: Node, name: &str, depth: usize) -> Ty {
        if depth > DEPTH {
            return Ty::Unknown;
        }
        let src = &f.src;
        let dollar = format!("${name}");
        let mut cur = at;
        while let Some(p) = cur.parent() {
            match p.kind() {
                "compound_statement" | "program" | "case_statement" | "default_statement"
                | "colon_block" => {
                    let mut s = cur.prev_named_sibling();
                    while let Some(x) = s {
                        if let Some(t) = self.stmt_fact(f, x, &dollar, depth) {
                            return t;
                        }
                        s = x.prev_named_sibling();
                    }
                }
                "if_statement" | "else_if_clause" | "while_statement" => {
                    let cond = p.child_by_field_name("condition");
                    if p.child_by_field_name("body") == Some(cur) {
                        if let Some(c) = cond {
                            if let Some(t) = self.facts(f, c, &dollar, true) {
                                return t;
                            }
                            if let Some(t) = self.assigned_in(f, c, &dollar, depth) {
                                return t;
                            }
                        }
                    } else if p.kind() == "if_statement"
                        && matches!(cur.kind(), "else_clause" | "else_if_clause")
                        && let Some(c) = cond
                    {
                        if let Some(t) = self.facts(f, c, &dollar, false) {
                            return t;
                        }
                        if let Some(t) = self.assigned_in(f, c, &dollar, depth) {
                            return t;
                        }
                    }
                }
                "binary_expression" => {
                    if p.child_by_field_name("right") == Some(cur)
                        && let Some(l) = p.child_by_field_name("left")
                    {
                        let op = p
                            .child_by_field_name("operator")
                            .map_or("", |o| text(o, src));
                        let t = match op {
                            "&&" | "and" => self.facts(f, l, &dollar, true),
                            "||" | "or" => self.facts(f, l, &dollar, false),
                            _ => None,
                        };
                        if let Some(t) = t {
                            return t;
                        }
                        if let Some(t) = self.assigned_in(f, l, &dollar, depth) {
                            return t;
                        }
                    }
                }
                "conditional_expression" => {
                    if let Some(c) = p.child_by_field_name("condition")
                        && c != cur
                    {
                        let pos = p.child_by_field_name("alternative") != Some(cur);
                        if let Some(t) = self.facts(f, c, &dollar, pos) {
                            return t;
                        }
                        if let Some(t) = self.assigned_in(f, c, &dollar, depth) {
                            return t;
                        }
                    }
                }
                "match_conditional_expression" => {
                    if p.child_by_field_name("return_expression") == Some(cur)
                        && let Some(cl) = p.child_by_field_name("conditional_expressions")
                    {
                        for c in kids(cl) {
                            if let Some(t) = self.facts(f, c, &dollar, true) {
                                return t;
                            }
                        }
                    }
                }
                "foreach_statement" => {
                    let ks = kids(p);
                    if ks.first() != Some(&cur) {
                        let (key, val) = match ks.get(1) {
                            Some(x) if x.kind() == "pair" => (x.named_child(0), x.named_child(1)),
                            Some(x) => (None, Some(*x)),
                            None => (None, None),
                        };
                        let is = |v: Option<Node>| {
                            v.map(|v| {
                                if v.kind() == "by_ref" {
                                    v.named_child(0).unwrap_or(v)
                                } else {
                                    v
                                }
                            })
                            .is_some_and(|v| text(v, src) == dollar)
                        };
                        if is(val) {
                            if let Some(c) =
                                p.prev_named_sibling().filter(|c| c.kind() == "comment")
                                && text(c, src).starts_with("/**")
                                && let Some(ty) = parse_doc(text(c, src)).var(Some(name))
                            {
                                return self.doc_type_at(f, c, ty);
                            }
                            let Some(it) = ks.first() else {
                                return Ty::Unknown;
                            };
                            let t = self.expr_type(f, *it, depth + 1);
                            return self.elem(&t, depth + 1);
                        }
                        if is(key) {
                            return Ty::Prim;
                        }
                    }
                }
                "catch_clause" => {
                    if p.child_by_field_name("name")
                        .is_some_and(|n| text(n, src) == dollar)
                        && let Some(tl) = p.child_by_field_name("type")
                    {
                        return union(
                            kids(tl)
                                .into_iter()
                                .map(|t| self.named_type(f, t, text(t, src)))
                                .collect(),
                        );
                    }
                }
                "anonymous_function" => {
                    if let Some(t) = self.param_type(f, p, &dollar) {
                        return t;
                    }
                    let uses = kids(p)
                        .into_iter()
                        .filter(|k| k.kind() == "anonymous_function_use_clause")
                        .flat_map(kids)
                        .any(|v| {
                            let v = if v.kind() == "by_ref" {
                                v.named_child(0).unwrap_or(v)
                            } else {
                                v
                            };
                            text(v, src) == dollar
                        });
                    if uses {
                        return self.var_type(f, p, name, depth + 1);
                    }
                    return Ty::Unknown;
                }
                "arrow_function" => {
                    if let Some(t) = self.param_type(f, p, &dollar) {
                        return t;
                    }
                }
                "method_declaration" | "function_definition" => {
                    return self.param_type(f, p, &dollar).unwrap_or(Ty::Unknown);
                }
                k if CLASS_KINDS.contains(&k) || k == "anonymous_class" => return Ty::Unknown,
                _ => {}
            }
            cur = p;
        }
        Ty::Unknown
    }
}

impl Cls {
    fn own_plain(&self) -> Ty {
        Ty::Cls(self.clone(), Rc::new(Vec::new()))
    }
}

/// `$this` / `static` in a parameter or local doc type: the class around.
fn subst_this(t: Ty, cls: Option<&Cls>) -> Ty {
    match cls {
        Some(c) => subst_keep(&t, &c.own()),
        None => t,
    }
}

fn subst_keep(t: &Ty, this: &Ty) -> Ty {
    match t {
        Ty::This => this.clone(),
        Ty::Iter(v) => Ty::Iter(Box::new(subst_keep(v, this))),
        Ty::Union(xs) => union(xs.iter().map(|x| subst_keep(x, this)).collect()),
        t => t.clone(),
    }
}

fn unparen(n: Node) -> Node {
    if n.kind() == "parenthesized_expression"
        && let Some(x) = n.named_child(0)
    {
        return unparen(x);
    }
    n
}

/// A block (or statement) that always leaves: its last statement returns, throws,
/// continues or breaks.
fn exits(body: Node) -> bool {
    let last = if body.kind() == "compound_statement" {
        match kids(body).into_iter().rfind(|c| c.kind() != "comment") {
            Some(l) => l,
            None => return false,
        }
    } else {
        body
    };
    match last.kind() {
        "return_statement" | "continue_statement" | "break_statement" => true,
        "expression_statement" => last
            .named_child(0)
            .is_some_and(|e| e.kind() == "throw_expression"),
        _ => false,
    }
}

/// What `--at` points at.
struct Target {
    cls: Option<Cls>,
    /// (start, end) of the method or function.
    span: (usize, usize),
    lname: String,
    /// The lower-case full name of a function.
    func: Option<String>,
    def: Def,
}

impl Target {
    fn is(&self, c: &Cls, s: (usize, usize)) -> bool {
        self.cls.as_ref() == Some(c) && s == self.span
    }
}

fn find_target(cx: &Cx, f: &Rc<PFile>, name: &str, at_line: usize) -> Option<Target> {
    let ln = lc(name);
    let mut stack = vec![f.tree.root_node()];
    let mut all = Vec::new();
    while let Some(n) = stack.pop() {
        if FN_KINDS.contains(&n.kind())
            && let Some(nm) = n.child_by_field_name("name")
            && lc(text(nm, &f.src)) == ln
        {
            all.push(n);
        }
        stack.extend(kids(n));
    }
    let row = |n: Node| {
        n.child_by_field_name("name")
            .map_or(0, |x| x.start_position().row + 1)
    };
    let n = all
        .iter()
        .copied()
        .find(|n| row(*n) == at_line)
        .or_else(|| {
            all.iter()
                .copied()
                .filter(|n| n.start_position().row < at_line && at_line <= n.end_position().row + 1)
                .min_by_key(|n| n.end_byte() - n.start_byte())
        })?;
    let cls = if n.kind() == "method_declaration" {
        Some(cx.class_around(f, n)?)
    } else {
        None
    };
    let ns = f.scope_at(n.start_byte()).ns.clone();
    let func = (n.kind() == "function_definition")
        .then(|| n.child_by_field_name("name"))
        .flatten()
        .map(|nm| lc(&join_ns(&ns, text(nm, &f.src))));
    let def = Def {
        path: f.path.clone(),
        line: row(n),
        impl_type: cls.as_ref().map(|c| c.0.name.clone()),
        in_trait: cls
            .as_ref()
            .is_some_and(|c| c.is_interface() || c.0.kind == "trait_declaration"),
        trait_impl: None,
        has_self: n.kind() == "method_declaration" && !is_static(n),
        free: n.kind() == "function_definition",
        krate: String::new(),
        module: ns
            .split('\\')
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect(),
        first_row: n.start_position().row,
        last_row: n.end_position().row,
    };
    Some(Target {
        cls,
        span: (n.start_byte(), n.end_byte()),
        lname: ln,
        func,
        def,
    })
}

/// The `name` nodes (and string contents) on 1-based `line` that spell `name` (any
/// case).
fn ids_on_line<'t>(f: &'t PFile, line: usize, name: &str) -> Vec<Node<'t>> {
    let Some((start, row)) = f.line_text(line) else {
        return Vec::new();
    };
    let lrow = row.to_ascii_lowercase();
    let ln = lc(name);
    let b = lrow.as_bytes();
    let is_word = |c: u8| c.is_ascii_alphanumeric() || c == b'_' || c >= 0x80;
    let mut out = Vec::new();
    for (i, _) in lrow.match_indices(&ln) {
        if i > 0 && is_word(b[i - 1]) || b.get(i + ln.len()).is_some_and(|&c| is_word(c)) {
            continue;
        }
        let s = start + i;
        let e = s + ln.len();
        if let Some(n) = f.tree.root_node().descendant_for_byte_range(s, e)
            && n.start_byte() == s
            && n.end_byte() == e
            && matches!(n.kind(), "name" | "string_content")
        {
            out.push(n);
        }
    }
    out
}

/// The verdict of a call of the target's method on a receiver of type `recv`, and
/// whether it is a dispatch (a call through a base type or an interface).
fn verdict_on(cx: &Cx, recv: &Ty, t: &Target) -> (Verdict, bool) {
    let Some(tc) = &t.cls else {
        return (Verdict::Other, false);
    };
    match recv {
        Ty::Union(xs) => {
            let mut any = false;
            let mut d = true;
            for x in xs {
                if *x == Ty::Null {
                    continue;
                }
                match verdict_on(cx, x, t) {
                    (Verdict::This, _) => return (Verdict::This, false),
                    (Verdict::Possible, dd) => {
                        any = true;
                        d &= dd;
                    }
                    _ => {}
                }
            }
            if any {
                (Verdict::Possible, d)
            } else {
                (Verdict::Other, false)
            }
        }
        Ty::Cls(k, _) => match cx.resolve_method(k, &t.lname) {
            Some((dc, s)) if t.is(&dc, s) => (Verdict::This, false),
            Some(_) => {
                if cx.is_ancestor(k, tc) {
                    (Verdict::Possible, true)
                } else {
                    (Verdict::Other, false)
                }
            }
            None => {
                if cx.is_ancestor(k, tc) {
                    (Verdict::Possible, true)
                } else if cx.resolve_method(k, "__call").is_some()
                    || cx.ancestors(k).iter().any(|a| matches!(a, Sup::E(_)))
                {
                    (Verdict::Possible, false)
                } else {
                    (Verdict::Other, false)
                }
            }
        },
        Ty::Ext(n) => {
            if cx.ancestors(tc).iter().any(|a| *a == Sup::E(n.clone())) {
                (Verdict::Possible, true)
            } else {
                (Verdict::Other, false)
            }
        }
        Ty::Unknown | Ty::This | Ty::Tmpl(_) => (Verdict::Possible, false),
        Ty::Prim | Ty::Null | Ty::Iter(_) => (Verdict::Other, false),
    }
}

/// A non-virtual call (`self::`, `parent::`, `Foo::`) on class type `k`.
fn static_verdict(cx: &Cx, k: &Ty, t: &Target) -> (Verdict, bool) {
    match k {
        Ty::Cls(k, _) => match cx.resolve_method(k, &t.lname) {
            Some((dc, s)) if t.is(&dc, s) => (Verdict::This, false),
            _ => (Verdict::Other, false),
        },
        Ty::Unknown => (Verdict::Possible, false),
        _ => (Verdict::Other, false),
    }
}

fn occurrence(cx: &Cx, f: &Rc<PFile>, id: Node, t: &Target) -> (Verdict, bool) {
    let src = &f.src;
    let Some(p) = id.parent() else {
        return (Verdict::Other, false);
    };
    if id.kind() == "string_content" {
        return callable_occurrence(cx, f, id, t);
    }
    let named = |n: Node| n.child_by_field_name("name") == Some(id);
    match p.kind() {
        "member_call_expression" | "nullsafe_member_call_expression" if named(p) => {
            if t.cls.is_none() {
                return (Verdict::Other, false);
            }
            let Some(o) = p.child_by_field_name("object") else {
                return (Verdict::Other, false);
            };
            let r = cx.expr_type(f, o, 0);
            verdict_on(cx, &r, t)
        }
        "scoped_call_expression" if named(p) => {
            if t.cls.is_none() {
                return (Verdict::Other, false);
            }
            let Some(s) = p.child_by_field_name("scope") else {
                return (Verdict::Other, false);
            };
            match s.kind() {
                "relative_scope" if lc(text(s, src)) == "static" => {
                    verdict_on(cx, &cx.this_ty(f, s), t)
                }
                "relative_scope" | "name" | "qualified_name" => {
                    let k = cx.named_type(f, s, text(s, src));
                    static_verdict(cx, &k, t)
                }
                _ => {
                    let r = cx.expr_type(f, s, 0);
                    verdict_on(cx, &r, t)
                }
            }
        }
        "function_call_expression" if p.child_by_field_name("function") == Some(id) => {
            fn_verdict(cx, f, id, text(id, src), t)
        }
        "qualified_name"
            if p.parent().is_some_and(|c| {
                c.kind() == "function_call_expression"
                    && c.child_by_field_name("function") == Some(p)
            }) =>
        {
            fn_verdict(cx, f, p, text(p, src), t)
        }
        _ => (Verdict::Other, false),
    }
}

fn fn_verdict(cx: &Cx, f: &Rc<PFile>, at: Node, raw: &str, t: &Target) -> (Verdict, bool) {
    let Some(tf) = &t.func else {
        return (Verdict::Other, false);
    };
    if cx
        .fn_candidates(f, at.start_byte(), raw)
        .iter()
        .any(|c| lc(c) == *tf)
    {
        (Verdict::This, false)
    } else {
        (Verdict::Other, false)
    }
}

/// `[$x, 'm']`, `[Foo::class, 'm']`, `['Foo', 'm']`: a callable the tests walk follows.
fn callable_occurrence(cx: &Cx, f: &Rc<PFile>, id: Node, t: &Target) -> (Verdict, bool) {
    let src = &f.src;
    let other = (Verdict::Other, false);
    if t.cls.is_none() {
        return other;
    }
    if let Some(v) = reflected(cx, f, id, t) {
        return v;
    }
    let Some(init) = id
        .parent()
        .filter(|s| s.kind() == "string")
        .and_then(|s| s.parent())
        .filter(|i| i.kind() == "array_element_initializer")
    else {
        return other;
    };
    let Some(arr) = init
        .parent()
        .filter(|a| a.kind() == "array_creation_expression")
    else {
        return other;
    };
    let elems: Vec<Node> = kids(arr)
        .into_iter()
        .filter(|x| x.kind() == "array_element_initializer")
        .collect();
    if elems.len() != 2 || elems[1] != init {
        return other;
    }
    let Some(e) = elems[0].named_child(0) else {
        return other;
    };
    match e.kind() {
        "class_constant_access_expression" => {
            let ks = kids(e);
            if ks.len() == 2 && lc(text(ks[1], src)) == "class" {
                let k = cx.named_type(f, ks[0], text(ks[0], src));
                return static_verdict(cx, &k, t);
            }
            other
        }
        "string" => {
            let raw = text(e, src).trim_matches(|c| c == '\'' || c == '"');
            match cx.class(&raw.replace("\\\\", "\\")) {
                Some(c) => static_verdict(cx, &c.own_plain(), t),
                None => other,
            }
        }
        _ => {
            let r = cx.expr_type(f, e, 0);
            verdict_on(cx, &r, t)
        }
    }
}

/// The class a reflection of `x` reflects: `X::class`, `'X'`, or an object's type.
fn reflected_type(cx: &Cx, f: &Rc<PFile>, x: Node) -> Ty {
    let src = &f.src;
    match x.kind() {
        "class_constant_access_expression" => {
            let ks = kids(x);
            if ks.len() == 2 && lc(text(ks[1], src)) == "class" {
                cx.named_type(f, ks[0], text(ks[0], src))
            } else {
                Ty::Unknown
            }
        }
        "string" => {
            let raw = text(x, src).trim_matches(|c| c == '\'' || c == '"');
            cx.class(&raw.replace("\\\\", "\\"))
                .map_or(Ty::Unknown, |c| c.own_plain())
        }
        _ => cx.expr_type(f, x, 0),
    }
}

/// A method named by reflection, which a test then invokes: `'m'` in
/// `$reflection->getMethod('m')` (the class of a `new ReflectionClass(…)` in the same
/// function) or in `new ReflectionMethod($x, 'm')`. None: no reflection.
fn reflected(cx: &Cx, f: &Rc<PFile>, id: Node, t: &Target) -> Option<(Verdict, bool)> {
    let src = &f.src;
    let arg = id.parent().filter(|s| s.kind() == "string")?.parent()?;
    let args = arg.parent().filter(|a| a.kind() == "arguments")?;
    let call = args.parent()?;
    let reflection = |n: Node| {
        n.kind() == "object_creation_expression"
            && kids(n).first().is_some_and(|c| {
                matches!(
                    lc(last_segment(text(*c, src))).as_str(),
                    "reflectionclass" | "reflectionobject" | "reflectionmethod"
                )
            })
    };
    fn first(n: Node) -> Option<Node> {
        n.child_by_field_name("arguments")
            .or_else(|| kids(n).into_iter().find(|k| k.kind() == "arguments"))
            .and_then(|a| kids(a).into_iter().find(|x| x.kind() == "argument"))
            .and_then(|a| kids(a).into_iter().last())
    }
    let best = |tys: Vec<Ty>| {
        let mut b = (Verdict::Other, false);
        for ty in tys {
            let v = static_verdict(cx, &ty, t);
            if v.0 > b.0 {
                b = v;
            }
        }
        b
    };
    if reflection(call) {
        let x = first(call)?;
        return Some(best(vec![reflected_type(cx, f, x)]));
    }
    if call.kind() != "member_call_expression"
        || call
            .child_by_field_name("name")
            .is_none_or(|n| lc(text(n, src)) != "getmethod")
    {
        return None;
    }
    let scope = fn_around(call)?;
    let mut tys = Vec::new();
    let mut stack = vec![scope];
    while let Some(n) = stack.pop() {
        if reflection(n)
            && let Some(x) = first(n)
        {
            tys.push(reflected_type(cx, f, x));
        }
        stack.extend(kids(n));
    }
    Some(best(tys))
}

/// `new X(…)` on a line, for a constructor target: the class whose `__construct` it
/// runs.
fn new_occurrences(cx: &Cx, f: &Rc<PFile>, line: usize, t: &Target) -> (Verdict, bool) {
    let mut best = (Verdict::Other, false);
    let Some((start, row)) = f.line_text(line) else {
        return best;
    };
    let lrow = row.to_ascii_lowercase();
    for (i, _) in lrow.match_indices("new") {
        let s = start + i;
        let Some(mut n) = f.tree.root_node().descendant_for_byte_range(s, s + 3) else {
            continue;
        };
        while n.kind() != "object_creation_expression" {
            match n.parent() {
                Some(p) if p.start_byte() == s => n = p,
                _ => break,
            }
        }
        if n.kind() != "object_creation_expression" || n.start_byte() != s {
            continue;
        }
        let Some(c) = kids(n).into_iter().next() else {
            continue;
        };
        let v = match c.kind() {
            "name" | "qualified_name" => {
                let k = cx.named_type(f, c, text(c, &f.src));
                if lc(text(c, &f.src)) == "static" {
                    verdict_on(cx, &k, t)
                } else {
                    static_verdict(cx, &k, t)
                }
            }
            "anonymous_class" => (Verdict::Other, false),
            _ => (Verdict::Possible, false),
        };
        if v.0 > best.0 {
            best = v;
        }
    }
    best
}

/// The nodes that start on 1-based `line`.
fn nodes_on_line(f: &PFile, line: usize) -> Vec<Node<'_>> {
    let Some((start, row)) = f.line_text(line) else {
        return Vec::new();
    };
    let end = start + row.len();
    let mut out = Vec::new();
    let mut stack = vec![f.tree.root_node()];
    while let Some(n) = stack.pop() {
        if n.end_byte() <= start || n.start_byte() >= end.max(start + 1) {
            continue;
        }
        if n.start_byte() >= start {
            out.push(n);
        }
        stack.extend(kids(n));
    }
    out
}

/// `$v = new X(…)` where the function around later calls `$v(…)` (on a line with no
/// `new`, so the walk does not read that line itself).
fn called_later(f: &PFile, n: Node) -> bool {
    let src = &f.src;
    let Some(a) = n
        .parent()
        .filter(|p| p.kind() == "assignment_expression")
        .filter(|p| p.child_by_field_name("right") == Some(n))
    else {
        return false;
    };
    let Some(v) = a
        .child_by_field_name("left")
        .filter(|l| l.kind() == "variable_name")
    else {
        return false;
    };
    let var = text(v, src);
    let Some(scope) = fn_around(n) else {
        return false;
    };
    let mut stack = vec![scope];
    while let Some(x) = stack.pop() {
        if x.kind() == "function_call_expression"
            && x.start_byte() > a.end_byte()
            && x.child_by_field_name("function")
                .is_some_and(|c| c.kind() == "variable_name" && text(c, src) == var)
        {
            return true;
        }
        stack.extend(kids(x));
    }
    false
}

/// For an `__invoke` target: `$x(…)` and `(new X)(…)` on a line, where the callee's type
/// runs it, and `new X` handed straight to a call (an event listener the library
/// invokes later).
fn invoke_occurrences(cx: &Cx, f: &Rc<PFile>, line: usize, t: &Target) -> (Verdict, bool) {
    let mut best = (Verdict::Other, false);
    for n in nodes_on_line(f, line) {
        let v = match n.kind() {
            "function_call_expression" => match n.child_by_field_name("function") {
                Some(c) if !matches!(c.kind(), "name" | "qualified_name") => {
                    verdict_on(cx, &cx.expr_type(f, c, 0), t)
                }
                _ => continue,
            },
            "object_creation_expression"
                if n.parent().is_some_and(|p| p.kind() == "argument") || called_later(f, n) =>
            {
                match kids(n).into_iter().next() {
                    Some(c) if matches!(c.kind(), "name" | "qualified_name") => {
                        static_verdict(cx, &cx.named_type(f, c, text(c, &f.src)), t)
                    }
                    _ => continue,
                }
            }
            _ => continue,
        };
        if v.0 > best.0 {
            best = v;
        }
    }
    best
}

/// `foreach ($x as …)` on a line, for a `getIterator` target: the iteration runs
/// `$x`'s `getIterator`.
fn foreach_occurrences(cx: &Cx, f: &Rc<PFile>, line: usize, t: &Target) -> (Verdict, bool) {
    let mut best = (Verdict::Other, false);
    let Some((start, row)) = f.line_text(line) else {
        return best;
    };
    for (i, _) in row.to_ascii_lowercase().match_indices("foreach") {
        let s = start + i;
        let Some(mut n) = f.tree.root_node().descendant_for_byte_range(s, s + 7) else {
            continue;
        };
        while n.kind() != "foreach_statement" {
            match n.parent() {
                Some(p) if p.start_byte() == s => n = p,
                _ => break,
            }
        }
        if n.kind() != "foreach_statement" {
            continue;
        }
        let Some(it) = n.named_child(0) else { continue };
        let v = verdict_on(cx, &cx.expr_type(f, it, 0), t);
        if v.0 > best.0 {
            best = v;
        }
    }
    best
}

fn enclosing(cx: &Cx, name: &str, lines: &[(String, usize)]) -> Vec<LineFn> {
    lines
        .iter()
        .map(|(p, line)| match cx.file(p) {
            Some(f) => table::PHP.enclosing_fn(p, &f.src, &f.tree, name, *line),
            None => LineFn::default(),
        })
        .collect()
}

/// The method or function whose name is on 1-based `line`.
fn decl_at(f: &PFile, line: usize) -> Option<Node<'_>> {
    let mut stack = vec![f.tree.root_node()];
    let mut best = None;
    while let Some(n) = stack.pop() {
        if n.start_position().row + 1 > line || n.end_position().row + 1 < line {
            continue;
        }
        if FN_KINDS.contains(&n.kind())
            && n.child_by_field_name("name")
                .is_some_and(|nm| nm.start_position().row + 1 == line)
        {
            best = Some(n);
        }
        stack.extend(kids(n));
    }
    best
}

/// The test methods of a class node: (name, line of the name).
fn class_tests(c: Node, src: &str) -> Tests {
    let Some(body) = c.child_by_field_name("body") else {
        return Vec::new();
    };
    kids(body)
        .into_iter()
        .filter(|m| is_test_method(*m, src))
        .filter_map(|m| {
            let nm = m.child_by_field_name("name")?;
            Some((text(nm, src).to_string(), nm.start_position().row + 1))
        })
        .collect()
}

impl Cx {
    /// The words the code of test class `cls` that is not a test names (hooks,
    /// helpers, property defaults), with the same of every concrete class that runs
    /// its tests (its subclasses) and their project parents: what runs around each of
    /// its tests. An abstract `testWithLocalData` runs `createConverter`, which each
    /// subclass defines.
    fn setup_words_of(&self, cls: &Cls) -> Rc<HashSet<String>> {
        if let Some(w) = self.setup_words.borrow().get(&cls.key()) {
            return w.clone();
        }
        let mut runners: Vec<Cls> = Vec::new();
        if !cls.0.is_abstract {
            runners.push(cls.clone());
        }
        if cls.0.is_abstract || cls.0.kind == "class_declaration" {
            for d in self.all_classes().iter() {
                if !d.0.is_abstract && self.is_ancestor(cls, d) && !runners.contains(d) {
                    runners.push(d.clone());
                }
            }
        }
        let mut chain: Vec<Cls> = Vec::new();
        for r in &runners {
            let mut k = Some(r.clone());
            while let Some(c) = k {
                if chain.contains(&c) {
                    break;
                }
                chain.push(c.clone());
                k = match &self.supers(&c).parent {
                    Some(Sup::C(p)) => Some(p.clone()),
                    _ => None,
                };
            }
        }
        let mut words = HashSet::new();
        for c in &chain {
            let src = &c.0.f.src;
            let Some(body) = c.node().and_then(|n| n.child_by_field_name("body")) else {
                continue;
            };
            for m in kids(body) {
                if m.kind() == "method_declaration" && is_test_method(m, src) {
                    continue;
                }
                let mut stack = vec![m];
                while let Some(n) = stack.pop() {
                    if n.kind() == "name" {
                        words.insert(text(n, src).to_string());
                    }
                    stack.extend(kids(n));
                }
            }
        }
        let w = Rc::new(words);
        self.setup_words.borrow_mut().insert(cls.key(), w.clone());
        w
    }

    /// Where code outside tests names `word`: a creation of the class `word` (`new W`,
    /// `W::m()`, `W::class`) when `is_type`, else a call of `word`. Each site is the
    /// function around it: an instance method or a constructor of class C runs only on
    /// a C ([`Site::Type`]); a static method or a function by its name
    /// ([`Site::Call`]). None: a property default or top-level code does.
    fn named_in(&self, word: &str, is_type: bool, own: Option<&Cls>) -> Option<Rc<Vec<Site>>> {
        let key = (
            format!("{word}|{}", own.map_or("", |o| o.0.fqn.as_str())),
            is_type,
        );
        if let Some(r) = self.named_in.borrow().get(&key) {
            return r.clone();
        }
        let r = self.named_in_uncached(word, is_type, own);
        self.named_in.borrow_mut().insert(key, r.clone());
        r
    }

    fn named_in_uncached(
        &self,
        word: &str,
        is_type: bool,
        own: Option<&Cls>,
    ) -> Option<Rc<Vec<Site>>> {
        let scan = self.scan();
        let lw = lc(word);
        let mut out: Vec<Site> = Vec::new();
        for p in &scan.files {
            if test_path(p) {
                continue;
            }
            let Some(f) = self.file(p) else { continue };
            let lsrc = f.src.to_ascii_lowercase();
            if !lsrc.contains(&lw) {
                continue;
            }
            let b = lsrc.as_bytes();
            let is_word = |c: u8| c.is_ascii_alphanumeric() || c == b'_' || c >= 0x80;
            for (i, _) in lsrc.match_indices(&lw) {
                if i > 0 && is_word(b[i - 1]) || b.get(i + lw.len()).is_some_and(|&c| is_word(c)) {
                    continue;
                }
                let Some(n) = f
                    .tree
                    .root_node()
                    .descendant_for_byte_range(i, i + lw.len())
                else {
                    continue;
                };
                if n.kind() != "name" || n.start_byte() != i {
                    continue;
                }
                let mut u = n;
                if let Some(q) = u.parent().filter(|q| q.kind() == "qualified_name") {
                    u = q;
                }
                let Some(par) = u.parent() else { continue };
                let hit = if is_type {
                    match par.kind() {
                        "object_creation_expression" => true,
                        "scoped_call_expression" => par.child_by_field_name("scope") == Some(u),
                        "class_constant_access_expression" => par.named_child(0) == Some(u),
                        _ => false,
                    }
                } else {
                    match par.kind() {
                        "member_call_expression"
                        | "nullsafe_member_call_expression"
                        | "scoped_call_expression" => par.child_by_field_name("name") == Some(n),
                        "function_call_expression" => {
                            par.child_by_field_name("function") == Some(u)
                        }
                        _ => false,
                    }
                };
                if !hit {
                    continue;
                }
                if let Some(o) = own
                    && o.0.f.path == f.path
                    && o.0.start <= i
                    && i < o.0.end
                {
                    continue;
                }
                let m = fn_around(n)?;
                let site = if m.kind() == "method_declaration" && !is_static(m) {
                    match self.class_around(&f, m) {
                        Some(c) => Site::Type(c),
                        None => Site::Call(method_name(m, &f.src).to_string()),
                    }
                } else {
                    Site::Call(method_name(m, &f.src).to_string())
                };
                if !out.contains(&site) {
                    out.push(site);
                }
            }
        }
        Some(Rc::new(out))
    }
}

/// (word and the class it leaves out, a type) → the sites that name it ([`Cx::named_in`]).
type NamedIn = HashMap<(String, bool), Option<Rc<Vec<Site>>>>;

/// The words a body names.
type Words = HashSet<String>;

/// A function that creates a runtime type, as [`creators`] follows it up.
#[derive(Clone, PartialEq)]
enum Site {
    /// An instance method or a constructor of this class: it runs only on an object
    /// of the class, so whatever creates one creates the type.
    Type(Cls),
    /// A static method or a function: whatever calls it by name.
    Call(String),
}

/// Most runtime types [`dispatch_needs`] names; past it, any test may run the call.
const DISPATCH_TYPES: usize = 32;

/// [`Spec::dispatch_needs`]: a call through an interface or base type runs method `m`
/// of class X only on an object whose runtime class inherits it: X itself (not
/// abstract), or a concrete project class below X where no class between declares `m`
/// again. A test names such a class, or a function that creates one ([`creators`]).
/// None: one of them is a default the library creates itself.
fn dispatch_needs(cx: &Cx, callee_at: &str) -> Option<Vec<String>> {
    let (path, line) = parse_at(callee_at).ok()?;
    let f = cx.file(&path)?;
    let m = decl_at(&f, line)?;
    if m.kind() != "method_declaration" || is_static(m) {
        return None;
    }
    let name = lc(method_name(m, &f.src));
    if name == "__construct" {
        return None;
    }
    let x = cx.class_around(&f, m)?;
    let mut runtime: Vec<Cls> = Vec::new();
    if !x.0.is_abstract {
        runtime.push(x.clone());
    }
    for d in cx.all_classes().iter() {
        if *d == x || d.0.is_abstract || !cx.is_ancestor(&x, d) {
            continue;
        }
        // The method `d` runs: a class between `d` and X that declares it again
        // takes the call.
        if cx.resolve_method(d, &name).is_some_and(|(dc, _)| dc != x) {
            continue;
        }
        runtime.push(d.clone());
        if runtime.len() > DISPATCH_TYPES {
            return None;
        }
    }
    if runtime.is_empty() {
        return None;
    }
    let mut words = Vec::new();
    for r in &runtime {
        words.push(r.0.name.clone());
        words.extend(creators(cx, r)?);
    }
    words.sort();
    words.dedup();
    Some(words)
}

/// Most names [`creators`] follows up from a runtime class; past it, any test may run
/// the call.
const CREATOR_WORDS: usize = 24;

/// The words a test names when it creates `r`: a function that creates it
/// (`new R`, `R::m()`, `R::class`, outside `r` itself) by its name when it is static or
/// free; for an instance method or a constructor of class C, the names of C and its
/// concrete subclasses, then what creates C, the same way. Past [`CREATOR_WORDS`]
/// words, None. None too when a property default or top-level code is on that chain
/// (the library makes `r` by default).
fn creators(cx: &Cx, r: &Cls) -> Option<Vec<String>> {
    let mut words: Vec<String> = Vec::new();
    let mut types: Vec<Cls> = vec![r.clone()];
    let mut calls: Vec<String> = Vec::new();
    let mut queue: VecDeque<Site> = VecDeque::from([Site::Type(r.clone())]);
    let add = |w: &str, words: &mut Vec<String>| -> bool {
        if !words.iter().any(|x| x == w) {
            words.push(w.to_string());
        }
        words.len() <= CREATOR_WORDS
    };
    while let Some(site) = queue.pop_front() {
        let found = match &site {
            Site::Type(c) => cx.named_in(&c.0.name, true, Some(c))?,
            Site::Call(n) => cx.named_in(n, false, None)?,
        };
        for s in found.iter() {
            match s {
                Site::Type(c) => {
                    if types.contains(c) {
                        continue;
                    }
                    types.push(c.clone());
                    let mut runners = vec![c.clone()];
                    runners.extend(
                        cx.all_classes()
                            .iter()
                            .filter(|d| !d.0.is_abstract && cx.is_ancestor(c, d))
                            .cloned(),
                    );
                    for k in runners {
                        if !add(&k.0.name, &mut words) {
                            return None;
                        }
                        if k != *c && !types.contains(&k) {
                            types.push(k.clone());
                            queue.push_back(Site::Type(k));
                        }
                    }
                    queue.push_back(Site::Type(c.clone()));
                }
                Site::Call(n) => {
                    if calls.iter().any(|x| x.eq_ignore_ascii_case(n)) {
                        continue;
                    }
                    calls.push(n.clone());
                    if !add(n, &mut words) {
                        return None;
                    }
                    queue.push_back(Site::Call(n.clone()));
                }
            }
        }
    }
    Some(words)
}

/// The tests walk's deepest caller level for PHP (`Spec::walk_depth`).
const WALK_DEPTH: usize = 12;
/// The tests walk's function cap for PHP (`Spec::walk_functions`).
const WALK_FUNCTIONS: usize = 900;
/// Conditions around the innermost one that [`guard_of`] keeps.
const OUTER_GUARDS: usize = 3;
/// Early exits kept per line.
const EXIT_GUARDS: usize = 3;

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

/// The guard of a use: the innermost `if` / `elseif` / `while` / `for` / `foreach`
/// condition, `switch` case, `match` arm, `? :`, `&&` / `||` / `??` left side or `$x?->`
/// around it, the early exits before it in each enclosing block (`if (C) return;` →
/// `unless C`), and up to [`OUTER_GUARDS`] conditions around the innermost one.
fn guard_of(n: Node, src: &str) -> (GuardParts, Vec<Guard>) {
    let mut cond: Option<Guard> = None;
    let mut exits_: Vec<Guard> = Vec::new();
    let mut outer: Vec<Guard> = Vec::new();
    let push = |g: Guard, cond: &mut Option<Guard>, outer: &mut Vec<Guard>| {
        if cond.is_none() {
            *cond = Some(g);
        } else if outer.len() < OUTER_GUARDS {
            outer.push(g);
        }
    };
    let row = |x: Node| x.start_position().row + 1;
    let mut prev = n;
    let mut cur = n.parent();
    while let Some(c) = cur {
        let full = cond.is_some() && outer.len() >= OUTER_GUARDS;
        match c.kind() {
            k if FN_KINDS.contains(&k) || CLASS_KINDS.contains(&k) => break,
            "if_statement" | "else_if_clause" | "conditional_expression" if !full => {
                if let Some(cn) = c.child_by_field_name("condition")
                    && cn != prev
                {
                    let els = if matches!(prev.kind(), "else_clause" | "else_if_clause")
                        || (c.kind() == "conditional_expression"
                            && c.child_by_field_name("alternative") == Some(prev))
                    {
                        "else of "
                    } else {
                        ""
                    };
                    push(
                        (row(cn), format!("{els}if {}", flat(unparen(cn), src))),
                        &mut cond,
                        &mut outer,
                    );
                }
            }
            "while_statement" | "for_statement" | "do_statement" if !full => {
                if c.child_by_field_name("body") == Some(prev)
                    && let Some(cn) = c.child_by_field_name("condition")
                {
                    let kw = if c.kind() == "for_statement" {
                        "for"
                    } else {
                        "while"
                    };
                    push(
                        (row(cn), format!("{kw} {}", flat(unparen(cn), src))),
                        &mut cond,
                        &mut outer,
                    );
                }
            }
            "foreach_statement" if !full => {
                if c.child_by_field_name("body") == Some(prev)
                    && let Some(v) = c.named_child(0)
                {
                    push(
                        (row(v), format!("foreach {}", flat(v, src))),
                        &mut cond,
                        &mut outer,
                    );
                }
            }
            "case_statement" | "default_statement" if cond.is_none() => {
                let value = c.child_by_field_name("value");
                if value != Some(prev) {
                    let sw = c
                        .parent()
                        .and_then(|b| b.parent())
                        .and_then(|s| s.child_by_field_name("condition"))
                        .map(|v| flat(unparen(v), src))
                        .unwrap_or_default();
                    let pat = value.map_or("default".to_string(), |v| flat(v, src));
                    cond = Some((row(c), format!("switch {sw} => case {pat}")));
                }
            }
            "match_conditional_expression" | "match_default_expression" if cond.is_none() => {
                if c.child_by_field_name("return_expression") == Some(prev) {
                    let m = c
                        .parent()
                        .and_then(|b| b.parent())
                        .and_then(|s| s.child_by_field_name("condition"))
                        .map(|v| flat(unparen(v), src))
                        .unwrap_or_default();
                    let pat = c
                        .child_by_field_name("conditional_expressions")
                        .map_or("default".to_string(), |v| flat(v, src));
                    cond = Some((row(c), format!("match {m} => case {pat}")));
                }
            }
            "binary_expression" if cond.is_none() => {
                let op = c.child_by_field_name("operator").map(|o| text(o, src));
                if let Some(op @ ("&&" | "||" | "??" | "and" | "or")) = op
                    && c.child_by_field_name("right") == Some(prev)
                    && let Some(left) = c.child_by_field_name("left")
                {
                    cond = Some((row(left), format!("{} {op}", flat(left, src))));
                }
            }
            "nullsafe_member_call_expression" | "nullsafe_member_access_expression"
                if cond.is_none() =>
            {
                if let Some(o) = c.child_by_field_name("object")
                    && o != prev
                {
                    cond = Some((row(o), format!("if {} != null", flat(o, src))));
                }
            }
            "compound_statement" | "case_statement" | "default_statement" | "program" => {
                let mut s = prev.prev_named_sibling();
                while let Some(x) = s
                    && exits_.len() < EXIT_GUARDS
                {
                    if let Some(g) = exit_guard(x, src) {
                        exits_.push(g);
                    }
                    s = x.prev_named_sibling();
                }
            }
            _ => {}
        }
        prev = c;
        cur = c.parent();
    }
    ((cond, exits_), outer)
}

/// The guard an early exit before a line sets: `if (C) return;` → `unless C`
/// (`if (!C)` → `if C`).
fn exit_guard(x: Node, src: &str) -> Option<Guard> {
    if x.kind() != "if_statement"
        || kids(x)
            .iter()
            .any(|k| matches!(k.kind(), "else_clause" | "else_if_clause"))
    {
        return None;
    }
    if !exits(x.child_by_field_name("body")?) {
        return None;
    }
    let c = unparen(x.child_by_field_name("condition")?);
    let g = if c.kind() == "unary_op_expression" && text(c, src).starts_with('!') {
        format!("if {}", flat(unparen(c.named_child(0)?), src))
    } else {
        format!("unless {}", flat(c, src))
    };
    Some((c.start_position().row + 1, g))
}

/// The names the function at 1-based `line` binds: parameters, assigned variables,
/// `foreach`, `catch` and closure variables (without `$`). A guard word that is one is
/// not a setting a test makes.
fn bound_names(f: &PFile, line: usize) -> HashSet<String> {
    let mut out = HashSet::new();
    let Some(m) = decl_at(f, line) else {
        return out;
    };
    let src = &f.src;
    let var = |n: Node, out: &mut HashSet<String>| {
        let n = if n.kind() == "by_ref" {
            n.named_child(0).unwrap_or(n)
        } else {
            n
        };
        if n.kind() == "variable_name" {
            out.insert(text(n, src).trim_start_matches('$').to_string());
        }
    };
    let mut stack = vec![m];
    while let Some(n) = stack.pop() {
        match n.kind() {
            "simple_parameter"
            | "variadic_parameter"
            | "property_promotion_parameter"
            | "catch_clause" => {
                if let Some(nm) = n.child_by_field_name("name") {
                    var(nm, &mut out);
                }
            }
            "assignment_expression" | "reference_assignment_expression" => {
                if let Some(l) = n.child_by_field_name("left") {
                    var(l, &mut out);
                }
            }
            "foreach_statement" => {
                for k in kids(n).into_iter().skip(1) {
                    if k.kind() == "pair" {
                        for v in kids(k) {
                            var(v, &mut out);
                        }
                    } else {
                        var(k, &mut out);
                    }
                }
            }
            "anonymous_function_use_clause" => {
                for v in kids(n) {
                    var(v, &mut out);
                }
            }
            _ => {}
        }
        stack.extend(kids(n));
    }
    out
}

impl Spec for PhpSpec {
    fn language(&self) -> Language {
        Language::PHP
    }

    fn enclosing_fns(&self, root: &Path, name: &str, lines: &[(String, usize)]) -> Vec<LineFn> {
        enclosing(&Cx::shared(root), name, lines)
    }

    /// `Cx::shared`, kept per thread across calls.
    fn keeps_files_per_thread(&self) -> bool {
        true
    }

    fn in_test_code(&self, _root: &Path, lines: &[(String, usize)]) -> Vec<bool> {
        lines.iter().map(|(p, _)| test_path(p)).collect()
    }

    fn bodies_name(&self, root: &Path, lines: &[(String, usize)], words: &[String]) -> Vec<bool> {
        table::PHP.bodies_name(root, lines, words)
    }

    fn bodies_name_groups(
        &self,
        root: &Path,
        lines: &[(String, usize)],
        groups: &[Vec<String>],
    ) -> Vec<u64> {
        table::PHP.bodies_name_groups(root, lines, groups)
    }

    fn setup_groups(
        &self,
        root: &Path,
        tests: &[(String, usize)],
        groups: &[Vec<String>],
    ) -> Vec<u64> {
        let cx = Cx::shared(root);
        tests
            .iter()
            .map(|(p, line)| {
                let Some(f) = cx.file(p) else { return 0 };
                let Some(cls) = decl_at(&f, *line).and_then(|m| cx.class_around(&f, m)) else {
                    return 0;
                };
                let words = cx.setup_words_of(&cls);
                let mut mask = 0u64;
                for (g, ws) in groups.iter().enumerate() {
                    if ws.iter().any(|w| words.contains(w.as_str())) {
                        mask |= 1 << g;
                    }
                }
                mask
            })
            .collect()
    }

    fn binds(&self) -> bool {
        true
    }

    fn walks(&self) -> bool {
        true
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

    fn string_uses(&self) -> bool {
        true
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

    fn type_words(&self, _root: &Path, _def_path: &str, impl_type: &str) -> Vec<String> {
        vec![impl_type.to_string()]
    }

    fn guard_stop_words(&self) -> &'static [&'static str] {
        &[
            "if",
            "null",
            "this",
            "self",
            "static",
            "parent",
            "else",
            "elseif",
            "new",
            "return",
            "throw",
            "true",
            "false",
            "instanceof",
            "isset",
            "empty",
            "count",
            "is_array",
            "is_string",
            "is_int",
            "is_null",
            "is_object",
            "is_numeric",
            "is_callable",
            "array_key_exists",
            "in_array",
            "strlen",
            "mb_strlen",
            "str_contains",
            "str_starts_with",
            "str_ends_with",
            "strpos",
            "match",
            "default",
            "case",
            "foreach",
            "while",
            "for",
            "as",
            "and",
            "or",
            "not",
            "fn",
            "function",
            "array",
            "string",
            "int",
            "bool",
            "float",
            "mixed",
            "object",
            "preg_match",
            "trim",
            "implode",
            "explode",
            "sprintf",
            "get_class",
            "method_exists",
            "property_exists",
            "assert",
            "PHP_EOL",
        ]
    }

    fn implicit_words(&self, name: &str) -> &'static [&'static str] {
        if ["__construct", "__destruct", "__invoke"]
            .iter()
            .any(|w| name.eq_ignore_ascii_case(w))
        {
            &["new"]
        } else if name.eq_ignore_ascii_case("getIterator") {
            &["foreach"]
        } else {
            &[]
        }
    }

    fn dispatch_needs(&self, root: &Path, callee_at: &str) -> Option<Vec<String>> {
        dispatch_needs(&Cx::shared(root), callee_at)
    }

    fn hook_tests(&self, root: &Path, path: &str, line: usize) -> Option<Vec<(String, usize)>> {
        let cx = Cx::shared(root);
        let f = cx.file(path)?;
        let m = decl_at(&f, line)?;
        let hook = hook_of(m, &f.src)?;
        if hook == Hook::All {
            return Some(Vec::new());
        }
        let cls = cx.class_around(&f, m)?;
        let tests = class_tests(cls.node()?, &f.src);
        (!tests.is_empty()).then_some(tests)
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
        let Some(target) = find_target(&cx, &tf, name, at_line) else {
            bail!("at: no method or function `{name}` is defined at {at}");
        };
        let ctor = target.cls.is_some() && target.lname == "__construct";
        let php: Vec<(String, usize)> = lines.iter().filter(|(p, _)| is_php(p)).cloned().collect();
        let fns = enclosing(&cx, name, &php);
        let fn_of: HashMap<&(String, usize), &LineFn> = php.iter().zip(fns.iter()).collect();
        let mut out = Vec::new();
        for l in lines {
            let (p, line) = l;
            if *p == target.def.path && *line == target.def.line {
                continue;
            }
            let f = is_php(p).then(|| cx.file(p)).flatten();
            let mut verdict = Verdict::Other;
            let mut dispatch = false;
            if let Some(f) = &f {
                let mut seen = Vec::new();
                for id in ids_on_line(f, *line, name) {
                    seen.push(occurrence(&cx, f, id, &target));
                }
                // `$x(…)` runs `__invoke`; `foreach` runs `getIterator`.
                // `new X` runs X's constructor, and its destructor when the object goes.
                if ctor || target.cls.is_some() && target.lname == "__destruct" {
                    seen.push(new_occurrences(&cx, f, *line, &target));
                }
                if target.cls.is_some() && target.lname == "__invoke" {
                    seen.push(invoke_occurrences(&cx, f, *line, &target));
                }
                if target.cls.is_some() && target.lname == "getiterator" {
                    seen.push(foreach_occurrences(&cx, f, *line, &target));
                }
                for (v, d) in seen {
                    if v > verdict {
                        verdict = v;
                        dispatch = d;
                    } else if v == verdict {
                        dispatch &= d;
                    }
                }
            }
            let lf = fn_of.get(l).copied().cloned().unwrap_or_default();
            out.push(BoundLine {
                path: p.clone(),
                line: *line,
                verdict,
                caller: lf.caller,
                caller_line: lf.caller_line,
                caller_test: lf.caller_test,
                import: false,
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

#[cfg(test)]
mod tests {
    use super::*;

    fn write(dir: &Path, files: &[(&str, &str)]) {
        for (p, src) in files {
            let full = dir.join(p);
            std::fs::create_dir_all(full.parent().unwrap()).unwrap();
            std::fs::write(&full, src).unwrap();
        }
    }

    fn bind_at(
        dir: &Path,
        files: &[(&str, &str)],
        at: &str,
        name: &str,
    ) -> Vec<(String, usize, Verdict, bool)> {
        let mut lines = Vec::new();
        for (p, src) in files {
            for (i, l) in src.lines().enumerate() {
                if crate::bind::rust::names_word(&l.to_ascii_lowercase(), &lc(name)) {
                    lines.push((p.to_string(), i + 1));
                }
            }
        }
        let b = PHP.bind(dir, at, name, &lines, &|_| Vec::new()).unwrap();
        b.lines
            .into_iter()
            .map(|l| (l.path, l.line, l.verdict, l.dispatch))
            .collect()
    }

    fn bind_in(
        files: &[(&str, &str)],
        at: &str,
        name: &str,
    ) -> Vec<(String, usize, Verdict, bool)> {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), files);
        bind_at(dir.path(), files, at, name)
    }

    fn of(v: &[(String, usize, Verdict, bool)], verdict: Verdict) -> Vec<(String, usize)> {
        v.iter()
            .filter(|x| x.2 == verdict)
            .map(|x| (x.0.clone(), x.1))
            .collect()
    }

    fn at(p: &str, l: usize) -> (String, usize) {
        (p.to_string(), l)
    }

    const NODES: &str = "<?php\n\
namespace App\\Node;\n\
interface Sized { public function size(): int; }\n\
abstract class Node implements Sized {\n\
    public function size(): int { return 0; }\n\
}\n\
final class Leaf extends Node {\n\
    public function size(): int { return 1; }\n\
    public function name(): string { return 'x'; }\n\
}\n\
class Box extends Node {\n\
    /** @var Leaf[] */\n\
    private array $leaves = [];\n\
    public function __construct(private ?Leaf $first = null, public Leaf|int $other = 0) {}\n\
    public function first(): ?Leaf { return $this->first; }\n\
}\n";

    #[test]
    fn an_anonymous_class_is_its_parent_unless_it_declares_methods() {
        let user = "<?php\n\
namespace App;\n\
use App\\Node\\Node;\n\
function run(): void {\n\
    $a = new class extends Node {};\n\
    $a->size();\n\
    $b = new class extends Node { public function size(): int { return 2; } };\n\
    $b->size();\n\
}\n";
        let files = [("src/Node.php", NODES), ("src/User.php", user)];
        let v = bind_in(&files, "src/Node.php:5", "size");
        let this = of(&v, Verdict::This);
        assert!(this.contains(&at("src/User.php", 6)), "{v:?}");
        assert!(!this.contains(&at("src/User.php", 8)), "{v:?}");
    }

    #[test]
    fn a_method_is_used_through_typed_receivers() {
        let user = "<?php\n\
namespace App;\n\
use App\\Node\\{Leaf, Box as Crate};\n\
use App\\Node\\Node;\n\
class User {\n\
    private Leaf $leaf;\n\
    public function __construct(private Crate $box) {}\n\
    /** @param Node $n */\n\
    public function run(Node $n, Leaf $l, Crate $c, $u): void {\n\
        $l->size();\n\
        $this->leaf->Size();\n\
        $this->box->first()?->size();\n\
        $n->size();\n\
        $c->size();\n\
        $u->size();\n\
        foreach ($this->leaves() as $x) { $x->size(); }\n\
        $y = new Leaf();\n\
        $y->size();\n\
        /** @var Leaf $z */\n\
        $z = $u->make();\n\
        $z->size();\n\
        $fn = fn (Leaf $w) => $w->size();\n\
    }\n\
    /** @return list<Leaf> */\n\
    public function leaves(): array { return []; }\n\
}\n";
        let files = [("src/Node.php", NODES), ("src/User.php", user)];
        let v = bind_in(&files, "src/Node.php:8", "size");
        let this = of(&v, Verdict::This);
        for l in [10, 11, 12, 16, 18, 21, 22] {
            assert!(this.contains(&at("src/User.php", l)), "line {l}: {v:?}");
        }
        // `$n` is a Node (a base type: dispatch); `$c` is a Box, which inherits
        // Node's own `size`; `$u` is unknown.
        let poss = of(&v, Verdict::Possible);
        assert!(poss.contains(&at("src/User.php", 13)), "{v:?}");
        assert!(poss.contains(&at("src/User.php", 15)), "{v:?}");
        assert!(v.iter().any(|x| x.1 == 13 && x.3), "{v:?}");
        assert!(
            of(&v, Verdict::Other).contains(&at("src/User.php", 14)),
            "{v:?}"
        );
        // Node's own `size` is what `$c->size()` runs.
        let v = bind_in(&files, "src/Node.php:5", "size");
        assert!(
            of(&v, Verdict::This).contains(&at("src/User.php", 14)),
            "{v:?}"
        );
        assert!(
            of(&v, Verdict::This).contains(&at("src/User.php", 13)),
            "{v:?}"
        );
    }

    #[test]
    fn static_self_and_parent_calls_resolve_without_dispatch() {
        let src = "<?php\n\
class A {\n\
    public static function make(): static { return new static(); }\n\
    public function go(): void {}\n\
}\n\
class B extends A {\n\
    public function go(): void { parent::go(); self::make(); static::make(); }\n\
    public function other(): void { A::make(); B::make(); $this->go(); }\n\
}\n\
function go(): void {}\n\
function caller(): void { go(); \\go(); }\n";
        let files = [("a.php", src)];
        let v = bind_in(&files, "a.php:4", "go");
        assert_eq!(of(&v, Verdict::This), vec![at("a.php", 7)], "{v:?}");
        let v = bind_in(&files, "a.php:3", "make");
        assert_eq!(
            of(&v, Verdict::This),
            vec![at("a.php", 7), at("a.php", 8)],
            "{v:?}"
        );
        let v = bind_in(&files, "a.php:10", "go");
        assert_eq!(of(&v, Verdict::This), vec![at("a.php", 11)], "{v:?}");
    }

    #[test]
    fn names_are_case_insensitive() {
        let src = "<?php\n\
class Counter { public function addOne(): void {} }\n\
function f(COUNTER $c): void { $c->ADDONE(); $c->addone(); }\n";
        let v = bind_in(&[("c.php", src)], "c.php:2", "addOne");
        assert_eq!(of(&v, Verdict::This), vec![at("c.php", 3)], "{v:?}");
    }

    #[test]
    fn narrowing_and_promoted_params_give_the_type() {
        let src = "<?php\n\
class Heading { public function level(): int { return 1; } }\n\
class Para { public function level(): int { return 0; } }\n\
class R {\n\
    public function __construct(private Heading $h) {}\n\
    public function run(object $n): void {\n\
        $this->h->level();\n\
        if ($n instanceof Heading) { $n->level(); }\n\
        if (!$n instanceof Para) { return; }\n\
        $n->level();\n\
        assert($n instanceof Heading);\n\
        $n->level();\n\
    }\n\
}\n";
        let v = bind_in(&[("r.php", src)], "r.php:2", "level");
        assert_eq!(
            of(&v, Verdict::This),
            vec![at("r.php", 7), at("r.php", 8), at("r.php", 12)],
            "{v:?}"
        );
        assert!(of(&v, Verdict::Other).contains(&at("r.php", 10)), "{v:?}");
    }

    #[test]
    fn set_up_runs_for_each_test_of_its_class() {
        let src = "<?php\n\
use PHPUnit\\Framework\\TestCase;\n\
final class ATest extends TestCase {\n\
    protected function setUp(): void { $this->helper(); }\n\
    public function testOne(): void {}\n\
    #[Test]\n\
    public function two(): void {}\n\
    public static function setUpBeforeClass(): void {}\n\
}\n";
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), &[("tests/ATest.php", src)]);
        let t = PHP.hook_tests(dir.path(), "tests/ATest.php", 4).unwrap();
        assert_eq!(t, vec![("testOne".to_string(), 5), ("two".to_string(), 7)]);
        assert_eq!(
            PHP.hook_tests(dir.path(), "tests/ATest.php", 8),
            Some(vec![])
        );
        assert_eq!(PHP.hook_tests(dir.path(), "tests/ATest.php", 5), None);
    }

    #[test]
    fn an_abstract_test_is_set_up_by_its_subclasses() {
        let base = "<?php\n\
abstract class AbstractCase extends \\PHPUnit\\Framework\\TestCase {\n\
    abstract protected function make(): Conv;\n\
    public function testIt(): void { $this->make()->convert(); }\n\
}\n";
        let sub = "<?php\n\
final class GfmTest extends AbstractCase {\n\
    protected function make(): Conv { return new GfmConv(); }\n\
}\n";
        let conv = "<?php\n\
interface Conv { public function convert(): void; }\n\
class GfmConv implements Conv { public function convert(): void {} }\n\
class PlainConv implements Conv { public function convert(): void {} }\n";
        let files = [
            ("tests/AbstractCase.php", base),
            ("tests/GfmTest.php", sub),
            ("src/Conv.php", conv),
        ];
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), &files);
        // The call in the abstract test goes through the interface.
        let v = bind_at(dir.path(), &files, "src/Conv.php:3", "convert");
        assert!(
            v.iter()
                .any(|x| x.0 == "tests/AbstractCase.php" && x.2 == Verdict::Possible && x.3),
            "{v:?}"
        );
        // `make` is abstract in the base: a dispatch to the subclass's.
        let v = bind_at(dir.path(), &files, "tests/GfmTest.php:3", "make");
        assert!(
            v.iter()
                .any(|x| x.1 == 4 && x.2 == Verdict::Possible && x.3),
            "{v:?}"
        );
        let needs = PHP.dispatch_needs(dir.path(), "src/Conv.php:3").unwrap();
        assert_eq!(needs, vec!["GfmConv".to_string()]);
        let groups = vec![needs, vec!["PlainConv".to_string()]];
        let m = PHP.setup_groups(dir.path(), &[at("tests/AbstractCase.php", 4)], &groups);
        assert_eq!(m, vec![1]);
    }

    #[test]
    fn an_edit_is_seen_by_the_next_bind() {
        let dir = tempfile::tempdir().unwrap();
        let a = "<?php\nclass A { public function m(): void {} }\nclass B { public function m(): void {} }\n";
        let u1 = "<?php\nfunction u(A $x): void { $x->m(); }\n";
        let u2 = "<?php\nfunction u(B $x): void { $x->m(); }\n";
        write(dir.path(), &[("a.php", a), ("u.php", u1)]);
        let v = bind_at(dir.path(), &[("a.php", a), ("u.php", u1)], "a.php:2", "m");
        assert_eq!(of(&v, Verdict::This), vec![at("u.php", 2)]);
        std::thread::sleep(std::time::Duration::from_millis(1100));
        write(dir.path(), &[("u.php", u2)]);
        let v = bind_at(dir.path(), &[("a.php", a), ("u.php", u2)], "a.php:2", "m");
        assert!(of(&v, Verdict::This).is_empty(), "{v:?}");
    }

    #[test]
    fn a_constructor_is_run_by_new_and_parent_calls() {
        let src = "<?php\n\
class A { public function __construct() {} }\n\
class B extends A {}\n\
class C extends A { public function __construct() { parent::__construct(); } }\n\
function f(): void { new A(); new B(); new C(); }\n";
        let files = [("a.php", src)];
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), &files);
        let lines = vec![at("a.php", 4), at("a.php", 5)];
        let b = PHP
            .bind(dir.path(), "a.php:2", "__construct", &lines, &|_| {
                Vec::new()
            })
            .unwrap();
        let this: Vec<usize> = b
            .lines
            .iter()
            .filter(|l| l.verdict == Verdict::This)
            .map(|l| l.line)
            .collect();
        assert_eq!(this, vec![4, 5]);
    }

    #[test]
    fn a_string_callable_is_a_use_for_the_walk() {
        let src = "<?php\n\
class L { public function onEvent(): void {} }\n\
class Ext { public function register(L $l, $env): void { $env->listen([$l, 'onEvent']); $env->listen('onEvent'); } }\n";
        let v = bind_in(&[("l.php", src)], "l.php:2", "onEvent");
        assert_eq!(of(&v, Verdict::This), vec![at("l.php", 3)], "{v:?}");
    }
}
