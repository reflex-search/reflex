//! The C# spec: L1 (the member a line is in, xUnit tests), L2 (`--at`: the uses of one
//! method, constructor or property) from C#'s own name rules, L3 (the tests walk) with
//! C# guards, calls on a base type or an interface the target implements, and test
//! class constructors (xUnit), `[SetUp]` / `[TearDown]` (NUnit) and `[TestInitialize]` /
//! `[TestCleanup]` (MSTest) as per-test hooks (`.context/MULTI_LANGUAGE_PLAN.md`, step 6c).
//!
//! A use is the one the C# compiler would bind:
//! - `x.M(…)`, `x?.M(…)`: `x`'s type is read from what is written (a local's,
//!   parameter's, field's or property's declared type, `var x = …`, `new T(…)`,
//!   target-typed `new(…)`, a cast, `as`, an `is T t` pattern, a method's return type,
//!   `this`, `base`, a type name for a static call, a `foreach` element, a lambda
//!   parameter). The method is looked up in that type, then its base types; among
//!   same-name methods, by the arguments (their count, optional parameters, `params`,
//!   named arguments, simple types). An instance method that fits wins; else the
//!   extension methods in scope whose `this` parameter takes `x`, the most specific
//!   first. A call on a base type or an interface finds the method the target overrides
//!   or implements: `possible`, with `dispatch`. An unknown type: `possible`.
//! - `M(…)`: a local function, else the innermost enclosing type that has a method `M`
//!   (with its base types), else a `using static` type.
//! - A method group (`Action a = M;`, `xs.Select(M)`) is a use; `nameof(M)` is not.
//! - A constructor (`--at` on it, or on its type's line: every constructor): `new T(…)`,
//!   and `class D : T` (D's constructors run it; the caller is `D`).
//! - A property: `x.P`, `x?.P`, `P` inside its type, `new T { P = … }`.
//! - Types are found by name across the tree (the parts of a `partial` type are one
//!   type): the enclosing types, the namespaces around the use, `using` aliases, then
//!   `using` namespaces.

use crate::bind::cut::Cut;
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::rc::Rc;

use super::up::{Climb, Indexed, ParseIndexed};
use anyhow::{Result, bail};
use tree_sitter::{Node, Parser};

use super::Spec;
use super::model::*;
use super::table;
use super::up;
use super::word;
use crate::models::Language;

pub(crate) struct CSharpSpec;
pub(crate) static CSHARP: CSharpSpec = CSharpSpec;

/// The deepest expression or type the resolver follows (a builder chain is one level
/// per call).
const DEPTH: usize = 48;
/// Most ancestors kept per type.
const ANCESTORS: usize = 64;
/// Files kept parsed per thread.
const CACHE_FILES: usize = 6000;
/// How long a kept `Cx` is used without checking its stamps again.
const RECHECK: std::time::Duration = std::time::Duration::from_secs(1);

const TYPE_KINDS: &[&str] = &[
    "class_declaration",
    "struct_declaration",
    "interface_declaration",
    "record_declaration",
    "enum_declaration",
    "delegate_declaration",
];

/// The members a line can be in (the caller rule of the keys: the named member around
/// the use, else its type).
const FN_KINDS: &[&str] = &[
    "method_declaration",
    "constructor_declaration",
    "destructor_declaration",
    "local_function_statement",
    "operator_declaration",
    "conversion_operator_declaration",
    "property_declaration",
    "indexer_declaration",
    "event_declaration",
];

const MEMBER_KINDS: &[&str] = &[
    "method_declaration",
    "constructor_declaration",
    "destructor_declaration",
    "operator_declaration",
    "conversion_operator_declaration",
    "property_declaration",
    "indexer_declaration",
    "event_declaration",
    "field_declaration",
    "event_field_declaration",
    "enum_member_declaration",
];

/// Methods every object has: a call on `object` may run the target's override.
const OBJECT_METHODS: &[&str] = &["ToString", "Equals", "GetHashCode"];

/// xUnit, NUnit and MSTest test attributes.
const TEST_ATTRS: &[&str] = &[
    "Fact",
    "Theory",
    "Test",
    "TestMethod",
    "TestCase",
    "TestCaseSource",
    "DataTestMethod",
];

/// Per-test hooks: NUnit and MSTest run them around each test of their class and its
/// subclasses (xUnit's is the constructor).
const EACH_HOOKS: &[&str] = &["SetUp", "TearDown", "TestInitialize", "TestCleanup"];
/// Hooks around all the tests of a class or an assembly: they run for no one test, as
/// Java's `@BeforeAll`.
const ALL_HOOKS: &[&str] = &[
    "OneTimeSetUp",
    "OneTimeTearDown",
    "ClassInitialize",
    "ClassCleanup",
    "AssemblyInitialize",
    "AssemblyCleanup",
];

fn text<'s>(n: Node, src: &'s str) -> &'s str {
    src.cut(n.byte_range())
}

fn is_cs(p: &str) -> bool {
    p.ends_with(".cs")
}

fn kids(n: Node) -> Vec<Node> {
    let mut c = n.walk();
    n.named_children(&mut c).collect()
}

fn is_type(n: Node) -> bool {
    TYPE_KINDS.contains(&n.kind())
}

fn name_node(n: Node) -> Option<Node> {
    n.child_by_field_name("name")
}

/// `Foo<T>` → `Foo`; an identifier as it is.
fn simple_name<'s>(n: Node, src: &'s str) -> &'s str {
    if n.kind() == "generic_name" {
        kids(n)
            .into_iter()
            .find(|x| x.kind() == "identifier")
            .map_or("", |x| text(x, src))
    } else {
        text(n, src)
    }
}

fn squash(s: &str) -> String {
    s.chars().filter(|c| !c.is_whitespace()).collect()
}

struct CFile {
    path: String,
    src: String,
    tree: Indexed,
    line_starts: Vec<usize>,
}

impl CFile {
    /// (start byte, text) of 1-based `line`, without its line ending.
    fn line_text(&self, line: usize) -> Option<(usize, &str)> {
        let start = *self.line_starts.get(line.checked_sub(1)?)?;
        let end = self
            .line_starts
            .get(line)
            .map_or(self.src.len(), |e| e - 1)
            .max(start);
        Some((start, self.src.cut(start..end).trim_end_matches('\r')))
    }
}

/// A parsed file with the (size, mtime) it was read at.
type Kept = (u64, u128, Rc<CFile>);
/// A member name → (part, start byte) of each member of that name.
type Members = HashMap<String, Vec<(usize, usize)>>;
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

fn parse(src: &str) -> Option<Indexed> {
    PARSER.with(|p| {
        let mut p = p.borrow_mut();
        if p.is_none() {
            let mut np = Parser::new();
            np.set_language(&tree_sitter_c_sharp::LANGUAGE.into())
                .ok()?;
            *p = Some(np);
        }
        p.as_mut()?.parse_indexed(src)
    })
}

fn load(root: &Path, path: &str) -> Option<Rc<CFile>> {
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
    let line_starts = std::iter::once(0)
        .chain(src.match_indices('\n').map(|(i, _)| i + 1))
        .collect();
    let f = Rc::new(CFile {
        path: path.to_string(),
        src,
        tree,
        line_starts,
    });
    FILES.with(|c| {
        let mut c = c.borrow_mut();
        if c.len() >= CACHE_FILES {
            c.clear();
        }
        c.insert(full, (st.0, st.1, f.clone()));
    });
    Some(f)
}

/// The outermost node that starts at byte `b` below the root: a member, a type, a
/// local function.
fn node_at(f: &CFile, b: usize) -> Option<Node<'_>> {
    let mut n = f.tree.root_node().descendant_for_byte_range(b, b)?;
    while let Some(p) = n.up() {
        if p.start_byte() != b || p.kind() == "compilation_unit" {
            break;
        }
        n = p;
    }
    (n.start_byte() == b).then_some(n)
}

/// The members of a type body, with those inside `#if` blocks.
fn body_members(body: Node) -> Vec<Node> {
    let mut out = Vec::new();
    for m in kids(body) {
        if matches!(m.kind(), "preproc_if" | "preproc_elif" | "preproc_else") {
            out.extend(body_members(m));
        } else if MEMBER_KINDS.contains(&m.kind()) || is_type(m) {
            out.push(m);
        }
    }
    out
}

/// The names a member declares (`.ctor` for a constructor, `this` for an indexer).
fn member_names(m: Node, src: &str) -> Vec<String> {
    match m.kind() {
        "constructor_declaration" => vec![".ctor".to_string()],
        "destructor_declaration" => vec!["~".to_string()],
        "indexer_declaration" => vec!["this".to_string()],
        "operator_declaration" | "conversion_operator_declaration" => {
            vec!["operator".to_string()]
        }
        "field_declaration" | "event_field_declaration" => kids(m)
            .into_iter()
            .filter(|x| x.kind() == "variable_declaration")
            .flat_map(|d| {
                kids(d)
                    .into_iter()
                    .filter(|x| x.kind() == "variable_declarator")
                    .filter_map(|x| name_node(x).map(|n| text(n, src).to_string()))
                    .collect::<Vec<_>>()
            })
            .collect(),
        _ => name_node(m)
            .map(|n| vec![text(n, src).to_string()])
            .unwrap_or_default(),
    }
}

fn type_param_list(n: Node) -> Option<Node> {
    n.child_by_field_name("type_parameters").or_else(|| {
        kids(n)
            .into_iter()
            .find(|x| x.kind() == "type_parameter_list")
    })
}

fn type_params(n: Node, src: &str) -> Vec<String> {
    type_param_list(n)
        .map(|tp| {
            kids(tp)
                .into_iter()
                .filter(|x| x.kind() == "type_parameter")
                .filter_map(|x| name_node(x).map(|n| text(n, src).to_string()))
                .collect()
        })
        .unwrap_or_default()
}

/// The namespace a node is in (`A.B` for `namespace A { namespace B { … } }` or a
/// file-scoped `namespace A.B;`).
fn namespace_of(f: &CFile, n: Node) -> String {
    let mut parts: Vec<String> = Vec::new();
    let mut cur = n.up();
    while let Some(a) = cur {
        if a.kind() == "namespace_declaration"
            && let Some(nm) = name_node(a)
        {
            parts.insert(0, squash(text(nm, &f.src)));
        }
        cur = a.up();
    }
    let root = f.tree.root_node();
    if let Some(fs) = kids(root).into_iter().find(|x| {
        x.kind() == "file_scoped_namespace_declaration" && x.start_byte() <= n.start_byte()
    }) && let Some(nm) = name_node(fs)
    {
        parts.insert(0, squash(text(nm, &f.src)));
    }
    parts.join(".")
}

/// The type declarations around `n`, innermost first (`n` itself when it is one).
fn enclosing_types(n: Node) -> Vec<Node> {
    let mut out = Vec::new();
    let mut cur = Some(n);
    while let Some(c) = cur {
        if is_type(c) {
            out.push(c);
        }
        cur = c.up();
    }
    out
}

/// The `using` directives seen at a node.
#[derive(Default)]
struct Scope {
    ns: String,
    usings: Vec<String>,
    aliases: Vec<(String, String)>,
    statics: Vec<String>,
}

impl Scope {
    /// The namespace and the ones around it, innermost first, ending with the global one.
    fn ns_chain(&self) -> Vec<String> {
        let mut out = Vec::new();
        let mut ns = self.ns.as_str();
        loop {
            out.push(ns.to_string());
            match ns.rsplit_once('.') {
                Some((a, _)) => ns = a,
                None if !ns.is_empty() => ns = "",
                None => break,
            }
        }
        out
    }

    fn visible(&self, ns: &str) -> bool {
        self.ns_chain().iter().any(|x| x == ns) || self.usings.iter().any(|u| u == ns)
    }
}

/// The `using` directives directly in a namespace body or a file, with those in `#if`
/// blocks.
fn usings_in(holder: Node) -> Vec<Node> {
    let mut out = Vec::new();
    for u in kids(holder) {
        match u.kind() {
            "using_directive" => out.push(u),
            "preproc_if" | "preproc_elif" | "preproc_else" => out.extend(usings_in(u)),
            _ => {}
        }
    }
    out
}

fn scope_of(f: &CFile, at: Node) -> Scope {
    let mut s = Scope {
        ns: namespace_of(f, at),
        ..Default::default()
    };
    let mut add = |holder: Node| {
        for u in usings_in(holder) {
            let t = text(u, &f.src).trim().trim_end_matches(';');
            let t = t.strip_prefix("global").map_or(t, str::trim_start);
            let t = t.trim_start_matches("using").trim();
            if let Some((alias, target)) = t.split_once('=') {
                s.aliases.push((squash(alias), squash(target)));
            } else if let Some(r) = t.strip_prefix("static")
                && r.starts_with(char::is_whitespace)
            {
                s.statics.push(squash(r));
            } else {
                s.usings
                    .push(squash(t).trim_start_matches("global::").to_string());
            }
        }
    };
    let mut cur = at.up();
    while let Some(a) = cur {
        if a.kind() == "namespace_declaration"
            && let Some(b) = a.child_by_field_name("body")
        {
            add(b);
        }
        if a.kind() == "compilation_unit" {
            add(a);
        }
        cur = a.up();
    }
    s
}

/// A type: every `partial` declaration of it.
struct ClsData {
    /// `Ns.Name`1`, or `Outer key+Name`0` for a nested type.
    key: String,
    name: String,
    ns: String,
    outer: Option<String>,
    arity: usize,
    kind: &'static str,
    is_static: bool,
    /// Each declaration: its file and start byte.
    parts: Vec<(Rc<CFile>, usize)>,
    /// Member name → (part, start byte), built on first use.
    members: RefCell<Option<Rc<Members>>>,
}

#[derive(Clone)]
struct Cls(Rc<ClsData>);

impl PartialEq for Cls {
    fn eq(&self, o: &Self) -> bool {
        self.0.key == o.0.key
    }
}

impl std::fmt::Debug for Cls {
    fn fmt(&self, w: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(w, "{}", self.0.key)
    }
}

impl Cls {
    fn name(&self) -> &str {
        &self.0.name
    }

    fn is_interface(&self) -> bool {
        self.0.kind == "interface_declaration"
    }

    fn members(&self) -> Rc<Members> {
        if let Some(m) = self.0.members.borrow().clone() {
            return m;
        }
        let mut m: Members = HashMap::new();
        for (i, (f, s)) in self.0.parts.iter().enumerate() {
            let Some(n) = node_at(f, *s) else { continue };
            if let Some(b) = n.child_by_field_name("body") {
                for x in body_members(b) {
                    for nm in member_names(x, &f.src) {
                        m.entry(nm).or_default().push((i, x.start_byte()));
                    }
                }
            }
            // A record's positional properties, a primary constructor's parameters.
            if let Some(ps) = kids(n).into_iter().find(|x| x.kind() == "parameter_list") {
                for p in kids(ps).into_iter().filter(|x| x.kind() == "parameter") {
                    if let Some(nm) = name_node(p) {
                        m.entry(text(nm, &f.src).to_string())
                            .or_default()
                            .push((i, p.start_byte()));
                    }
                }
            }
        }
        let m = Rc::new(m);
        *self.0.members.borrow_mut() = Some(m.clone());
        m
    }

    fn named(&self, name: &str) -> Vec<Mem> {
        self.members()
            .get(name)
            .map(|v| {
                v.iter()
                    .map(|&(part, start)| Mem {
                        cls: self.clone(),
                        part,
                        start,
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    fn type_params(&self) -> Vec<String> {
        let Some((f, s)) = self.0.parts.first() else {
            return Vec::new();
        };
        node_at(f, *s)
            .map(|n| type_params(n, &f.src))
            .unwrap_or_default()
    }
}

/// A member of a type, or a local function (in its enclosing type).
#[derive(Clone, Debug)]
struct Mem {
    cls: Cls,
    part: usize,
    start: usize,
}

impl Mem {
    fn file(&self) -> &Rc<CFile> {
        &self.cls.0.parts[self.part].0
    }

    fn node(&self) -> Option<Node<'_>> {
        let n = node_at(self.file(), self.start)?;
        // A record's positional parameter starts where its first token does.
        Some(n)
    }

    fn kind(&self) -> &'static str {
        self.node().map_or("", |n| n.kind())
    }

    fn is(&self, path: &str, start: usize) -> bool {
        self.start == start && self.file().path == path
    }
}

#[derive(Clone, Debug, PartialEq)]
enum Ty {
    /// A project type, with its type arguments.
    Class(Cls, Vec<Ty>),
    /// A type outside the project (`String`, `List<Element>`): its name and arguments.
    Ext(String, Vec<Ty>),
    Array(Box<Ty>),
    /// A predefined value type (`int`, `bool`, `char`).
    Prim(String),
    /// A type parameter, with its first type constraint.
    Param(String, Option<Box<Ty>>),
    Null,
    /// A lambda or anonymous method, with its parameter count.
    Lambda(usize),
    Unknown,
}

impl Ty {
    fn ext(n: &str) -> Ty {
        Ty::Ext(n.to_string(), Vec::new())
    }

    fn prim(n: &str) -> Ty {
        Ty::Prim(n.to_string())
    }

    /// What a member lookup on a value of this type sees: a type parameter's
    /// constraint.
    fn recv(&self) -> Ty {
        match self {
            Ty::Param(_, Some(c)) => (**c).clone(),
            Ty::Param(_, None) => Ty::ext("Object"),
            t => t.clone(),
        }
    }
}

fn predefined(t: &str) -> Ty {
    match t {
        "string" => Ty::ext("String"),
        "object" => Ty::ext("Object"),
        "dynamic" => Ty::Unknown,
        p => Ty::prim(p),
    }
}

/// `Int32` and the other names of the predefined types.
fn norm_ext(n: &str) -> Option<Ty> {
    Some(Ty::prim(match n {
        "Int32" => "int",
        "Int64" => "long",
        "Int16" => "short",
        "UInt32" => "uint",
        "UInt64" => "ulong",
        "UInt16" => "ushort",
        "Byte" => "byte",
        "SByte" => "sbyte",
        "Boolean" => "bool",
        "Char" => "char",
        "Double" => "double",
        "Single" => "float",
        "Decimal" => "decimal",
        _ => return None,
    }))
}

const NUMERIC: &[&str] = &[
    "sbyte", "byte", "short", "ushort", "int", "uint", "long", "ulong", "float", "double",
    "decimal", "char", "nint", "nuint",
];

/// (required, optional, `params`) parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Ar {
    req: usize,
    opt: usize,
    params: bool,
}

impl Ar {
    fn ok(self, argc: Option<usize>) -> bool {
        match argc {
            None => true,
            Some(a) => a >= self.req && (self.params || a <= self.req + self.opt),
        }
    }
}

fn params_node(m: Node) -> Option<Node> {
    m.child_by_field_name("parameters").or_else(|| {
        kids(m)
            .into_iter()
            .find(|x| matches!(x.kind(), "parameter_list" | "bracketed_parameter_list"))
    })
}

fn has_default(p: Node) -> bool {
    let ty = p.child_by_field_name("type");
    let nm = name_node(p);
    kids(p).into_iter().any(|x| {
        Some(x) != ty
            && Some(x) != nm
            && !matches!(
                x.kind(),
                "attribute_list" | "modifier" | "preproc_if_in_attribute_list"
            )
    })
}

fn has_params(ps: Node) -> bool {
    let mut c = ps.walk();
    ps.children(&mut c).any(|x| x.kind() == "params")
}

fn arity(m: Node) -> Ar {
    let Some(ps) = params_node(m) else {
        return Ar {
            req: 0,
            opt: 0,
            params: false,
        };
    };
    let mut a = Ar {
        req: 0,
        opt: 0,
        params: has_params(ps),
    };
    for p in kids(ps).into_iter().filter(|x| x.kind() == "parameter") {
        if has_default(p) {
            a.opt += 1;
        } else {
            a.req += 1;
        }
    }
    a
}

fn has_modifier(m: Node, src: &str, w: &str) -> bool {
    kids(m)
        .into_iter()
        .any(|x| x.kind() == "modifier" && text(x, src) == w)
}

/// An extension method: its first parameter has `this`.
fn is_ext(m: Node, src: &str) -> bool {
    m.kind() == "method_declaration"
        && params_node(m)
            .and_then(|ps| kids(ps).into_iter().find(|x| x.kind() == "parameter"))
            .is_some_and(|p| has_modifier(p, src, "this"))
}

/// The attribute names on a declaration (`[Fact]` → `Fact`, `[Xunit.Fact]` → `Fact`,
/// `[FooAttribute]` → `Foo`).
fn attributes(m: Node, src: &str) -> Vec<String> {
    let mut out = Vec::new();
    for l in kids(m).into_iter().filter(|x| x.kind() == "attribute_list") {
        for a in kids(l).into_iter().filter(|x| x.kind() == "attribute") {
            if let Some(n) = name_node(a) {
                let t = text(n, src);
                let t = t.rsplit('.').next().unwrap_or(t);
                let t = t.split('<').next().unwrap_or(t);
                out.push(t.strip_suffix("Attribute").unwrap_or(t).to_string());
            }
        }
    }
    out
}

fn is_test_method(m: Node, src: &str) -> bool {
    m.kind() == "method_declaration"
        && attributes(m, src).iter().any(|a| {
            TEST_ATTRS.contains(&a.as_str()) || a.ends_with("Fact") || a.ends_with("Theory")
        })
}

/// A call's arguments: (the name of a named argument, the expression).
fn call_args<'t>(call: Node<'t>, src: &str) -> Option<Vec<(Option<String>, Node<'t>)>> {
    let al = call
        .child_by_field_name("arguments")
        .or_else(|| kids(call).into_iter().find(|x| x.kind() == "argument_list"))?;
    Some(
        kids(al)
            .into_iter()
            .filter(|x| x.kind() == "argument")
            .map(|a| {
                let nm = name_node(a);
                let e = kids(a).into_iter().rfind(|x| Some(*x) != nm).unwrap_or(a);
                (nm.map(|n| text(n, src).to_string()), e)
            })
            .collect(),
    )
}

/// What a token scan of the tree found: every C# file, and the files whose text
/// declares a type of each name.
struct Scan {
    files: Vec<String>,
    decls: HashMap<String, Vec<usize>>,
    /// Files with a `static class` (where extension methods live).
    statics: Vec<usize>,
}

/// The type names a C# source declares (`class X`, `record struct Y`), from its tokens.
fn declared_names(src: &str) -> Vec<String> {
    let b = src.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    let mut prev_kw = false;
    // Names by char at byte `i` (`class 中X` declares `中X`, not `X`). `i` stays on char
    // edges: it steps by char, and the string and comment loops stop at ASCII bytes. A
    // start is a word char, so the name loop always takes it.
    let ch = |i: usize| src.get(i..).and_then(|r| r.chars().next());
    let is_start = |i: usize| ch(i).is_some_and(|c| word::word_char(c) && !c.is_numeric());
    let is_word = |i: usize| ch(i).is_some_and(word::word_char);
    let step = |i: usize| i + ch(i).map_or(1, char::len_utf8);
    while i < b.len() {
        let c = b[i];
        if c == b'/' && b.get(i + 1) == Some(&b'/') {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if c == b'/' && b.get(i + 1) == Some(&b'*') {
            i += 2;
            while i + 1 < b.len() && !(b[i] == b'*' && b[i + 1] == b'/') {
                i += 1;
            }
            i += 2;
            continue;
        }
        if c == b'"' {
            let verbatim = i > 0 && b[i - 1] == b'@';
            i += 1;
            while i < b.len() {
                if b[i] == b'\\' && !verbatim {
                    i += 2;
                    continue;
                }
                if b[i] == b'"' {
                    if verbatim && b.get(i + 1) == Some(&b'"') {
                        i += 2;
                        continue;
                    }
                    break;
                }
                i += 1;
            }
            i += 1;
            continue;
        }
        if is_start(i) && !word::word_before(src, i, &[]) {
            let s = i;
            while is_word(i) {
                i = step(i);
            }
            let w = src.cut(s..i);
            if w == "delegate" {
                // `delegate R Name<T>(…)`: the name is the word before `<` or `(`.
                let mut j = i;
                let mut last: Option<&str> = None;
                while j < b.len() {
                    let c = b[j];
                    if is_start(j) {
                        let s2 = j;
                        while is_word(j) {
                            j = step(j);
                        }
                        last = Some(src.cut(s2..j));
                        continue;
                    }
                    if c == b'<' || c == b'(' {
                        break;
                    }
                    if !(c.is_ascii_whitespace() || matches!(c, b'.' | b'?' | b'[' | b']')) {
                        last = None;
                        break;
                    }
                    j += 1;
                }
                if let Some(n) = last {
                    out.push(n.to_string());
                }
                prev_kw = false;
                continue;
            }
            if prev_kw && !matches!(w, "class" | "struct") {
                out.push(w.to_string());
                prev_kw = false;
            } else {
                prev_kw = matches!(w, "class" | "struct" | "interface" | "enum" | "record");
            }
            continue;
        }
        if !c.is_ascii_whitespace() {
            prev_kw = false;
        }
        i = step(i);
    }
    out
}

type NamedIn = HashMap<(String, String), Option<Rc<Vec<String>>>>;

/// One `bind` call's view of the tree, kept across calls ([`Cx::shared`]).
struct Cx {
    root: PathBuf,
    files: RefCell<HashMap<String, Option<Rc<CFile>>>>,
    scan: RefCell<Option<Rc<Scan>>>,
    /// Simple name → the types of that name.
    types: RefCell<HashMap<String, Rc<Vec<Cls>>>>,
    ancestors: RefCell<HashMap<String, Rc<Vec<Ty>>>>,
    supers: RefCell<HashMap<String, Rc<Vec<Ty>>>>,
    /// Name → the extension methods of that name.
    exts: RefCell<HashMap<String, Rc<Vec<Mem>>>>,
    /// Expression types, by file and node.
    exprs: RefCell<HashMap<(usize, usize), Ty>>,
    /// Type key → the test methods that run its constructor (its own and its
    /// subclasses'), as (name, line, path).
    hooked: RefCell<HashMap<String, Rc<Tests>>>,
    /// Every project type, in name order ([`dispatch_needs`]).
    all_types: RefCell<Option<Rc<Vec<Cls>>>>,
    /// (project dir, name) → the members of that project that name it in code, or None
    /// when a constructor or an instance field does ([`creators`]).
    named_in: RefCell<NamedIn>,
    /// Every file and directory read, with its (size, mtime) then.
    stamps: RefCell<Vec<Stamp>>,
    checked: Cell<std::time::Instant>,
}

enum Lookup {
    /// What the lookup found, and the type it was found from (None: a local function
    /// or an extension method).
    Found(Vec<Mem>, Option<Cls>),
    /// Not found, and a type outside the project may have it.
    Unsure,
    /// The receiver is a type outside the project with no extension of that name.
    Ext(String),
    /// Not found in the enclosing types; their bases outside the project (named) may
    /// declare it.
    Inherited(Vec<String>),
    None,
}

impl Cx {
    fn new(root: &Path) -> Self {
        Cx {
            root: root.to_path_buf(),
            files: RefCell::new(HashMap::new()),
            scan: RefCell::new(None),
            types: RefCell::new(HashMap::new()),
            ancestors: RefCell::new(HashMap::new()),
            supers: RefCell::new(HashMap::new()),
            exts: RefCell::new(HashMap::new()),
            exprs: RefCell::new(HashMap::new()),
            hooked: RefCell::new(HashMap::new()),
            all_types: RefCell::new(None),
            named_in: RefCell::new(HashMap::new()),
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

    fn file(&self, path: &str) -> Option<Rc<CFile>> {
        if let Some(f) = self.files.borrow().get(path) {
            return f.clone();
        }
        let f = is_cs(path).then(|| load(&self.root, path)).flatten();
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
        for e in crate::walk_order::walk_builder(&self.root)
            .hidden(true)
            .build()
            .flatten()
        {
            let p = e.path();
            if e.file_type().is_some_and(|t| t.is_dir()) {
                self.stamps.borrow_mut().push((p.to_path_buf(), stamp(p)));
                continue;
            }
            if p.extension().is_some_and(|x| x == "cs")
                && let Some(r) = crate::index_path::IndexPath::under(&self.root, p)
            {
                files.push(r.into_string());
            }
        }
        files.sort();
        let mut decls: HashMap<String, Vec<usize>> = HashMap::new();
        let mut statics = Vec::new();
        for (i, p) in files.iter().enumerate() {
            let full = self.root.join(p);
            self.stamps.borrow_mut().push((full.clone(), stamp(&full)));
            let Ok(b) = std::fs::read(&full) else {
                continue;
            };
            let src = String::from_utf8_lossy(&b);
            let mut names = declared_names(&src);
            names.sort();
            names.dedup();
            for n in names {
                decls.entry(n).or_default().push(i);
            }
            if src.contains("static class") || src.contains("static partial class") {
                statics.push(i);
            }
        }
        let s = Rc::new(Scan {
            files,
            decls,
            statics,
        });
        *self.scan.borrow_mut() = Some(s.clone());
        s
    }

    /// The key, namespace, outer type key, name and arity of a type declaration.
    fn decl_key(&self, f: &CFile, n: Node) -> (String, String, Option<String>, String, usize) {
        let name = name_node(n).map_or("", |x| text(x, &f.src)).to_string();
        let arity = type_params(n, &f.src).len();
        let ns = namespace_of(f, n);
        let outer = n
            .up()
            .and_then(|p| enclosing_types(p).into_iter().next())
            .map(|o| self.decl_key(f, o).0);
        let key = match &outer {
            Some(o) => format!("{o}+{name}`{arity}"),
            None => format!("{ns}.{name}`{arity}"),
        };
        (key, ns, outer, name, arity)
    }

    /// Every project type named `name`.
    fn types_named(&self, name: &str) -> Rc<Vec<Cls>> {
        if let Some(t) = self.types.borrow().get(name) {
            return t.clone();
        }
        let scan = self.scan();
        let mut by_key: Vec<(String, ClsData)> = Vec::new();
        for &i in scan.decls.get(name).map(Vec::as_slice).unwrap_or_default() {
            let Some(f) = self.file(&scan.files[i]) else {
                continue;
            };
            let mut stack = vec![f.tree.root_node()];
            while let Some(n) = stack.pop() {
                if is_type(n) && name_node(n).is_some_and(|x| text(x, &f.src) == name) {
                    let (key, ns, outer, nm, arity) = self.decl_key(&f, n);
                    let kind = TYPE_KINDS
                        .iter()
                        .copied()
                        .find(|k| *k == n.kind())
                        .unwrap_or("class_declaration");
                    let st = has_modifier(n, &f.src, "static");
                    match by_key.iter_mut().find(|(k, _)| *k == key) {
                        Some((_, d)) => {
                            d.parts.push((f.clone(), n.start_byte()));
                            d.is_static |= st;
                        }
                        None => by_key.push((
                            key.clone(),
                            ClsData {
                                key,
                                name: nm,
                                ns,
                                outer,
                                arity,
                                kind,
                                is_static: st,
                                parts: vec![(f.clone(), n.start_byte())],
                                members: RefCell::new(None),
                            },
                        )),
                    }
                }
                if matches!(
                    n.kind(),
                    "compilation_unit"
                        | "namespace_declaration"
                        | "file_scoped_namespace_declaration"
                        | "declaration_list"
                        | "preproc_if"
                        | "preproc_elif"
                        | "preproc_else"
                ) || is_type(n)
                {
                    stack.extend(kids(n));
                }
            }
        }
        let v: Rc<Vec<Cls>> = Rc::new(by_key.into_iter().map(|(_, d)| Cls(Rc::new(d))).collect());
        self.types.borrow_mut().insert(name.to_string(), v.clone());
        v
    }

    /// Every project type, in name order.
    fn all_types(&self) -> Rc<Vec<Cls>> {
        if let Some(t) = self.all_types.borrow().clone() {
            return t;
        }
        let scan = self.scan();
        let mut names: Vec<&String> = scan.decls.keys().collect();
        names.sort();
        let t: Rc<Vec<Cls>> = Rc::new(
            names
                .into_iter()
                .flat_map(|n| self.types_named(n).to_vec())
                .collect(),
        );
        *self.all_types.borrow_mut() = Some(t.clone());
        t
    }

    /// The members of project `project` (outside tests) that name `name` in code, not
    /// counting the body of `own`: a method, a property or a static field. None: a
    /// constructor, an instance field or a type-level use names it.
    fn named_in(&self, project: &str, name: &str, own: Option<&Cls>) -> Option<Rc<Vec<String>>> {
        let key = (
            project.to_string(),
            format!("{name} {}", own.map_or("", |r| r.0.key.as_str())),
        );
        if let Some(v) = self.named_in.borrow().get(&key) {
            return v.clone();
        }
        let v = self.named_in_uncached(project, name, own).map(Rc::new);
        self.named_in.borrow_mut().insert(key, v.clone());
        v
    }

    fn named_in_uncached(
        &self,
        project: &str,
        name: &str,
        own: Option<&Cls>,
    ) -> Option<Vec<String>> {
        let mut out: Vec<String> = Vec::new();
        let scan = self.scan();
        for p in &scan.files {
            if test_path(p) || !(project.is_empty() || p.starts_with(&format!("{project}/"))) {
                continue;
            }
            let Some(f) = self.file(p) else { continue };
            if !f.src.contains(name) {
                continue;
            }
            let skip: Vec<std::ops::Range<usize>> = own
                .map(|r| {
                    r.0.parts
                        .iter()
                        .filter(|(g, _)| g.path == f.path)
                        .filter_map(|(g, s)| node_at(g, *s).map(|n| n.byte_range()))
                        .collect()
                })
                .unwrap_or_default();
            for (i, _) in f.src.match_indices(name) {
                let j = i + name.len();
                if !word::whole(&f.src, i, j, &[]) || skip.iter().any(|o| o.contains(&i)) {
                    continue;
                }
                let Some(n) = f.tree.root_node().descendant_for_byte_range(i, j) else {
                    continue;
                };
                if n.kind() != "identifier" {
                    continue;
                }
                let mut cur = n.up();
                let mut member = None;
                while let Some(c) = cur {
                    if matches!(
                        c.kind(),
                        "using_directive" | "base_list" | "type_parameter_constraints_clause"
                    ) {
                        break;
                    }
                    if MEMBER_KINDS.contains(&c.kind()) || is_type(c) {
                        member = Some(c);
                        break;
                    }
                    cur = c.up();
                }
                let Some(member) = member else { continue };
                // The declaration's own name.
                if name_node(member) == Some(n) {
                    continue;
                }
                let found = match member.kind() {
                    "method_declaration"
                    | "property_declaration"
                    | "operator_declaration"
                    | "conversion_operator_declaration"
                    | "indexer_declaration" => member_names(member, &f.src),
                    "field_declaration" if has_modifier(member, &f.src, "static") => {
                        member_names(member, &f.src)
                    }
                    _ => return None,
                };
                for w in found {
                    if w != "this" && w != "operator" && !out.contains(&w) {
                        out.push(w);
                    }
                }
            }
        }
        Some(out)
    }

    /// The type a declaration node is part of.
    fn cls_for(&self, f: &CFile, n: Node) -> Option<Cls> {
        let name = text(name_node(n)?, &f.src);
        let key = self.decl_key(f, n).0;
        self.types_named(name)
            .iter()
            .find(|c| c.0.key == key)
            .cloned()
    }

    /// A top-level type of namespace `ns`.
    fn find_type(&self, ns: &str, name: &str, arity: Option<usize>) -> Option<Cls> {
        let ts = self.types_named(name);
        let mut it = ts.iter().filter(|c| c.0.outer.is_none() && c.0.ns == ns);
        match arity {
            Some(a) => {
                let all: Vec<&Cls> = it.collect();
                all.iter()
                    .find(|c| c.0.arity == a)
                    .or_else(|| all.first())
                    .map(|c| (*c).clone())
            }
            None => it.next().cloned(),
        }
    }

    /// A type nested in `outer` (or in one of its base types).
    fn nested_type(&self, outer: &Cls, name: &str, arity: Option<usize>) -> Option<Cls> {
        let ts = self.types_named(name);
        let own = |o: &Cls| -> Option<Cls> {
            let all: Vec<&Cls> = ts
                .iter()
                .filter(|c| c.0.outer.as_deref() == Some(o.0.key.as_str()))
                .collect();
            arity
                .and_then(|a| all.iter().find(|c| c.0.arity == a))
                .or_else(|| all.first())
                .map(|c| (*c).clone())
        };
        if let Some(c) = own(outer) {
            return Some(c);
        }
        if ts.is_empty() {
            return None;
        }
        for a in self.ancestors(outer).iter() {
            if let Ty::Class(sc, _) = a
                && let Some(c) = own(sc)
            {
                return Some(c);
            }
        }
        None
    }

    /// A dotted name (`A.B.Outer.Inner`): a namespace and its types. Its first part is
    /// looked up in each enclosing namespace, innermost first (`Helpers.X` inside
    /// `namespace YamlDotNet.RepresentationModel` is `YamlDotNet.Helpers.X`).
    fn dotted_type(&self, s: &Scope, parts: &[String]) -> Option<Cls> {
        if let Some(first) = parts.first()
            && let Some((_, target)) = s.aliases.iter().find(|(a, _)| a == first)
        {
            let mut p: Vec<String> = target.split('.').map(str::to_string).collect();
            p.extend(parts.iter().skip(1).cloned());
            return self.dotted_in(0, &p);
        }
        s.ns_chain().iter().find_map(|base| {
            let mut full: Vec<String> = base
                .split('.')
                .filter(|x| !x.is_empty())
                .map(str::to_string)
                .collect();
            let from = full.len();
            full.extend(parts.iter().cloned());
            self.dotted_in(from, &full)
        })
    }

    /// `parts` as a namespace and a type in it, the type found at index `from` or later.
    fn dotted_in(&self, from: usize, parts: &[String]) -> Option<Cls> {
        for i in from..parts.len() {
            let ns = parts[..i].join(".");
            let Some(mut c) = self.find_type(&ns, &parts[i], None) else {
                continue;
            };
            let mut ok = true;
            for p in &parts[i + 1..] {
                match self.nested_type(&c, p, None) {
                    Some(n) => c = n,
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                return Some(c);
            }
        }
        None
    }

    /// The `Class` type of a declaration, with its own type parameters as arguments.
    fn own_type(&self, c: &Cls) -> Ty {
        let args = c
            .type_params()
            .into_iter()
            .map(|p| Ty::Param(p, None))
            .collect();
        Ty::Class(c.clone(), args)
    }

    /// What a simple type name means at `at`: a type parameter, an enclosing or nested
    /// type, a type of the namespaces around, an alias, a `using` namespace's type;
    /// else a type outside the project.
    fn simple_type(
        &self,
        f: &CFile,
        at: Node,
        name: &str,
        arity: Option<usize>,
        depth: usize,
    ) -> Ty {
        let mut cur = Some(at);
        while let Some(n) = cur {
            if type_params(n, &f.src).iter().any(|p| p == name) {
                let bound = kids(n)
                    .into_iter()
                    .filter(|x| x.kind() == "type_parameter_constraints_clause")
                    .find(|x| {
                        kids(*x)
                            .first()
                            .is_some_and(|i| i.kind() == "identifier" && text(*i, &f.src) == name)
                    })
                    .and_then(|cl| {
                        kids(cl)
                            .into_iter()
                            .filter_map(|c| c.child_by_field_name("type"))
                            .next()
                    });
                let b = match bound {
                    Some(b) if depth < DEPTH => match self.ty_of(f, b, depth + 1) {
                        t @ (Ty::Class(..) | Ty::Ext(..)) => Some(Box::new(t)),
                        _ => None,
                    },
                    _ => None,
                };
                return Ty::Param(name.to_string(), b);
            }
            cur = n.up();
        }
        for t in enclosing_types(at) {
            let Some(cls) = self.cls_for(f, t) else {
                continue;
            };
            if cls.name() == name && arity.is_none_or(|a| a == cls.0.arity) {
                return Ty::Class(cls, Vec::new());
            }
            if let Some(n) = self.nested_type(&cls, name, arity) {
                return Ty::Class(n, Vec::new());
            }
        }
        let s = scope_of(f, at);
        for ns in s.ns_chain() {
            if let Some(c) = self.find_type(&ns, name, arity) {
                return Ty::Class(c, Vec::new());
            }
        }
        if let Some((_, target)) = s.aliases.iter().find(|(a, _)| a == name) {
            let parts: Vec<String> = target.split('.').map(str::to_string).collect();
            return match self.dotted_type(&Scope::default(), &parts) {
                Some(c) => Ty::Class(c, Vec::new()),
                None => Ty::ext(parts.last().map_or(name, |x| x.as_str())),
            };
        }
        for u in &s.usings {
            if let Some(c) = self.find_type(u, name, arity) {
                return Ty::Class(c, Vec::new());
            }
        }
        norm_ext(name).unwrap_or_else(|| Ty::ext(name))
    }

    /// The type a type node names, in its file.
    fn ty_of(&self, f: &CFile, t: Node, depth: usize) -> Ty {
        if depth > DEPTH {
            return Ty::Unknown;
        }
        match t.kind() {
            "predefined_type" => predefined(text(t, &f.src)),
            "identifier" => self.simple_type(f, t, text(t, &f.src), Some(0), depth),
            "generic_name" => {
                let name = simple_name(t, &f.src);
                let args: Vec<Ty> = kids(t)
                    .into_iter()
                    .find(|x| x.kind() == "type_argument_list")
                    .map(|a| {
                        kids(a)
                            .into_iter()
                            .map(|x| self.ty_of(f, x, depth + 1))
                            .collect()
                    })
                    .unwrap_or_default();
                match self.simple_type(f, t, name, Some(args.len()), depth) {
                    Ty::Class(c, _) => Ty::Class(c, args),
                    Ty::Ext(n, _) => Ty::Ext(n, args),
                    x => x,
                }
            }
            "qualified_name" => {
                let (Some(q), Some(n)) = (
                    t.child_by_field_name("qualifier"),
                    t.child_by_field_name("name"),
                ) else {
                    return Ty::Unknown;
                };
                let name = simple_name(n, &f.src);
                let args = match self.ty_of(f, n, depth + 1) {
                    Ty::Class(_, a) | Ty::Ext(_, a) => a,
                    _ => Vec::new(),
                };
                if q.kind() != "alias_qualified_name"
                    && let Ty::Class(qc, _) = self.ty_of(f, q, depth + 1)
                {
                    return match self.nested_type(&qc, name, None) {
                        Some(c) => Ty::Class(c, args),
                        None => Ty::Ext(name.to_string(), args),
                    };
                }
                let full = squash(text(t, &f.src));
                let full = full.trim_start_matches("global::");
                let parts = dotted_parts(full);
                match self.dotted_type(&scope_of(f, t), &parts) {
                    Some(c) => Ty::Class(c, args),
                    None => norm_ext(name).unwrap_or(Ty::Ext(name.to_string(), args)),
                }
            }
            "alias_qualified_name" => t
                .child_by_field_name("name")
                .map_or(Ty::Unknown, |n| self.ty_of(f, n, depth + 1)),
            "nullable_type" | "ref_type" | "scoped_type" => t
                .child_by_field_name("type")
                .or_else(|| t.named_child(0))
                .map_or(Ty::Unknown, |n| self.ty_of(f, n, depth + 1)),
            "array_type" => t.child_by_field_name("type").map_or(Ty::Unknown, |e| {
                Ty::Array(Box::new(self.ty_of(f, e, depth + 1)))
            }),
            "tuple_type" => Ty::ext("ValueTuple"),
            _ => Ty::Unknown,
        }
    }

    /// The base types a type declares (each part's base list), and the implicit ones.
    fn supers(&self, cls: &Cls) -> Rc<Vec<Ty>> {
        if let Some(s) = self.supers.borrow().get(&cls.0.key) {
            return s.clone();
        }
        let s = Rc::new(self.supers_uncached(cls));
        self.supers
            .borrow_mut()
            .insert(cls.0.key.clone(), s.clone());
        s
    }

    fn supers_uncached(&self, cls: &Cls) -> Vec<Ty> {
        let mut out = Vec::new();
        for (f, s) in &cls.0.parts {
            let Some(n) = node_at(f, *s) else { continue };
            let Some(bl) = kids(n).into_iter().find(|x| x.kind() == "base_list") else {
                continue;
            };
            for b in kids(bl) {
                let t = match b.kind() {
                    "argument_list" => continue,
                    "primary_constructor_base_type" => match b.child_by_field_name("type") {
                        Some(t) => t,
                        None => continue,
                    },
                    _ => b,
                };
                let ty = self.ty_of(f, t, 0);
                if !out.contains(&ty) {
                    out.push(ty);
                }
            }
        }
        match cls.0.kind {
            "struct_declaration" => out.push(Ty::ext("ValueType")),
            "enum_declaration" => out.push(Ty::ext("Enum")),
            "delegate_declaration" => out.push(Ty::ext("Delegate")),
            _ => {}
        }
        out.push(Ty::ext("Object"));
        out
    }

    /// Every base type of a type, nearest first.
    fn ancestors(&self, cls: &Cls) -> Rc<Vec<Ty>> {
        let key = cls.0.key.clone();
        if let Some(a) = self.ancestors.borrow().get(&key) {
            return a.clone();
        }
        // A cycle (a broken tree) sees no ancestors.
        self.ancestors
            .borrow_mut()
            .insert(key.clone(), Rc::new(Vec::new()));
        let mut out: Vec<Ty> = Vec::new();
        let mut seen = vec![key.clone()];
        let mut queue: VecDeque<Ty> = self.supers(cls).iter().cloned().collect();
        while let Some(t) = queue.pop_front() {
            if out.len() >= ANCESTORS {
                break;
            }
            match &t {
                Ty::Class(c, _) => {
                    if seen.contains(&c.0.key) {
                        continue;
                    }
                    seen.push(c.0.key.clone());
                    queue.extend(self.supers(c).iter().cloned());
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

    /// `k` and its project base types, nearest first.
    fn chain(&self, k: &Cls) -> Vec<Cls> {
        let mut chain = vec![k.clone()];
        chain.extend(self.ancestors(k).iter().filter_map(|t| match t {
            Ty::Class(c, _) => Some(c.clone()),
            _ => None,
        }));
        chain
    }

    /// The methods a call `name(argc args)` on `k` finds: the first type from `k` up
    /// with a method of that name and arity (`any`: of any arity).
    fn resolve_method(&self, k: &Cls, name: &str, argc: Option<usize>) -> Vec<Mem> {
        for c in self.chain(k) {
            let ms: Vec<Mem> = c
                .named(name)
                .into_iter()
                .filter(|m| {
                    m.node()
                        .is_some_and(|n| n.kind() == "method_declaration" && arity(n).ok(argc))
                })
                .collect();
            if !ms.is_empty() {
                return ms;
            }
        }
        Vec::new()
    }

    /// The methods a call `name(args)` on `k` binds: from `k` up, the first type with a
    /// method of that name that applies (a derived method that does not apply leaves
    /// the base ones in), else the first type with one of that name and arity.
    fn resolve_call(
        &self,
        f: &CFile,
        k: &Cls,
        name: &str,
        targs: usize,
        args: Option<&[(Option<String>, Node)]>,
    ) -> Vec<Mem> {
        let argc = args.map(<[_]>::len);
        let at = args.map(|a| self.arg_types(f, a));
        let mut first: Option<Vec<Mem>> = None;
        for c in self.chain(k) {
            let ms: Vec<Mem> = c
                .named(name)
                .into_iter()
                .filter(|m| {
                    m.node().is_some_and(|n| {
                        n.kind() == "method_declaration"
                            && arity(n).ok(argc)
                            && targs_ok(n, &m.file().src, targs)
                    })
                })
                .collect();
            if ms.is_empty() {
                continue;
            }
            let Some(at) = &at else { return ms };
            let ok: Vec<Mem> = ms
                .iter()
                .filter(|m| self.applies(at, &self.param_types(m)))
                .cloned()
                .collect();
            if !ok.is_empty() {
                return self.fit(f, args, ok, 0);
            }
            first.get_or_insert(ms);
        }
        first.map(|ms| self.fit(f, args, ms, 0)).unwrap_or_default()
    }

    fn arg_types<'a>(
        &self,
        f: &CFile,
        args: &'a [(Option<String>, Node)],
    ) -> Vec<(Option<&'a str>, Ty)> {
        args.iter()
            .map(|(n, e)| (n.as_deref(), self.expr_type(f, *e, 0)))
            .collect()
    }

    /// Arguments of types `at` can be passed to parameters `ps`.
    fn applies(&self, at: &[(Option<&str>, Ty)], ps: &[(String, Ty, bool)]) -> bool {
        at.iter().enumerate().all(|(i, (n, a))| {
            let p = match n {
                Some(n) => match ps.iter().find(|p| p.0 == *n) {
                    Some(p) => p,
                    None => return false,
                },
                None => match ps.get(i).or(ps.last()) {
                    Some(p) => p,
                    None => return true,
                },
            };
            if p.2 {
                let e = match &p.1 {
                    Ty::Array(e) => (**e).clone(),
                    _ => Ty::Unknown,
                };
                self.fits(a, &e) || self.fits(a, &p.1)
            } else {
                self.fits(a, &p.1)
            }
        })
    }

    /// A method's parameters: (name, type, is `params`).
    fn param_types(&self, m: &Mem) -> Vec<(String, Ty, bool)> {
        let f = m.file().clone();
        let Some(n) = node_at(&f, m.start) else {
            return Vec::new();
        };
        let Some(ps) = params_node(n) else {
            return Vec::new();
        };
        let mut out: Vec<(String, Ty, bool)> = kids(ps)
            .into_iter()
            .filter(|x| x.kind() == "parameter")
            .map(|p| {
                (
                    name_node(p).map_or(String::new(), |x| text(x, &f.src).to_string()),
                    p.child_by_field_name("type")
                        .map_or(Ty::Unknown, |t| self.ty_of(&f, t, 0)),
                    false,
                )
            })
            .collect();
        if has_params(ps) {
            out.push((
                ps.child_by_field_name("name")
                    .map_or(String::new(), |x| text(x, &f.src).to_string()),
                ps.child_by_field_name("type")
                    .map_or(Ty::Unknown, |t| self.ty_of(&f, t, 0)),
                true,
            ));
        }
        out
    }

    /// The overloads among `ms` whose parameters the arguments fit, the most specific
    /// when every argument's type is known. `skip`: parameters before the first
    /// argument (1 for an extension method called on its receiver).
    fn fit(
        &self,
        f: &CFile,
        args: Option<&[(Option<String>, Node)]>,
        ms: Vec<Mem>,
        skip: usize,
    ) -> Vec<Mem> {
        let Some(args) = args else { return ms };
        if ms.len() < 2 {
            return ms;
        }
        let at = self.arg_types(f, args);
        let pts: Vec<Vec<(String, Ty, bool)>> = ms
            .iter()
            .map(|m| self.param_types(m).into_iter().skip(skip).collect())
            .collect();
        let kept: Vec<usize> = (0..ms.len())
            .filter(|&i| self.applies(&at, &pts[i]))
            .collect();
        if kept.is_empty() {
            return ms;
        }
        if kept.len() > 1 && at.iter().all(|(_, a)| !matches!(a, Ty::Unknown)) {
            let narrower = |a: &[(String, Ty, bool)], b: &[(String, Ty, bool)]| {
                a.len() == b.len()
                    && a.iter().zip(b).all(|(x, y)| {
                        x.2 == y.2 && !matches!(x.1, Ty::Unknown) && self.fits(&x.1, &y.1)
                    })
            };
            let best: Vec<usize> = kept
                .iter()
                .copied()
                .filter(|&i| kept.iter().all(|&j| i == j || narrower(&pts[i], &pts[j])))
                .collect();
            if let [i] = best[..] {
                return vec![ms[i].clone()];
            }
        }
        kept.into_iter().map(|i| ms[i].clone()).collect()
    }

    /// An argument of type `a` can be passed as `p`. Unknown on either side fits.
    fn fits(&self, a: &Ty, p: &Ty) -> bool {
        const GENERAL: &[&str] = &[
            "IEnumerable",
            "ICollection",
            "IReadOnlyCollection",
            "IComparable",
            "IEquatable",
            "IDisposable",
            "IFormattable",
            "IConvertible",
            "Exception",
            "Delegate",
            "MulticastDelegate",
        ];
        const OF_STRING: &[&str] = &[
            "String",
            "IEnumerable",
            "IComparable",
            "IEquatable",
            "ICloneable",
            "IConvertible",
            "ReadOnlySpan",
            "ReadOnlyMemory",
        ];
        match (a, p) {
            (Ty::Unknown, _) | (_, Ty::Unknown) | (Ty::Param(..), _) | (_, Ty::Param(..)) => true,
            (Ty::Lambda(n), _) => self.lambda_fits(*n, p),
            (_, Ty::Lambda(_)) => false,
            (Ty::Null, Ty::Prim(_)) => false,
            (Ty::Null, _) => true,
            (_, Ty::Ext(n, _)) if n == "Object" => true,
            // No implicit conversion goes from `object` down.
            (Ty::Ext(n, _), _) if n == "Object" => false,
            (_, Ty::Null) => false,
            (Ty::Prim(x), Ty::Prim(y)) => {
                x == y
                    || (NUMERIC.contains(&x.as_str())
                        && NUMERIC.contains(&y.as_str())
                        && y != "char")
            }
            (Ty::Prim(x), Ty::Ext(n, args)) => {
                n == "Nullable"
                    && args
                        .first()
                        .is_none_or(|t| self.fits(&Ty::Prim(x.clone()), t))
                    || matches!(n.as_str(), "ValueType" | "IComparable" | "IConvertible")
            }
            (Ty::Ext(n, args), Ty::Prim(y)) => {
                n == "Nullable"
                    && args
                        .first()
                        .is_none_or(|t| self.fits(t, &Ty::Prim(y.clone())))
            }
            (Ty::Ext(a, _), Ty::Ext(b, _)) if a == "String" => OF_STRING.contains(&b.as_str()),
            (Ty::Ext(a, _), Ty::Ext(b, _)) => {
                a == b
                    || ext_bases(a).contains(&b.as_str())
                    || GENERAL.contains(&b.as_str())
                    || a.ends_with(b.as_str())
                    || b.strip_prefix('I').is_some_and(|i| a.ends_with(i))
                    || (b.starts_with("IReadOnly") && a.ends_with(b.cut(9..)))
            }
            (Ty::Ext(..), Ty::Class(..))
            | (Ty::Prim(_), Ty::Class(..))
            | (Ty::Class(..), Ty::Prim(_)) => false,
            (Ty::Class(c, _), Ty::Class(d, _)) => c == d || self.is_ancestor(d, c),
            (Ty::Class(c, _), Ty::Ext(n, _)) => self.ancestors(c).iter().any(|t| {
                matches!(t, Ty::Ext(..)) && *t != Ty::ext("Object") && self.fits(t, p)
                    || matches!(t, Ty::Ext(m, _) if m == n)
            }),
            (Ty::Array(x), Ty::Array(y)) => self.fits(x, y),
            (Ty::Array(_), Ty::Ext(n, _)) => matches!(
                n.as_str(),
                "IEnumerable"
                    | "ICollection"
                    | "IList"
                    | "IReadOnlyList"
                    | "IReadOnlyCollection"
                    | "Array"
                    | "Span"
                    | "ReadOnlySpan"
                    | "Memory"
                    | "ReadOnlyMemory"
            ),
            (Ty::Array(_), _) | (_, Ty::Array(_)) => false,
        }
    }

    /// A lambda with `n` parameters can be passed as `p`.
    fn lambda_fits(&self, n: usize, p: &Ty) -> bool {
        match p {
            Ty::Ext(d, a) => match d.as_str() {
                "Func" => a.len() == n + 1,
                "Action" => a.len() == n,
                "Predicate" | "Converter" => n == 1,
                "Comparison" => n == 2,
                "Expression" => a.first().is_none_or(|x| self.lambda_fits(n, x)),
                "String" | "Type" | "ValueType" => false,
                _ => true,
            },
            Ty::Class(c, _) if c.0.kind == "delegate_declaration" => {
                let Some((f, s)) = c.0.parts.first() else {
                    return true;
                };
                node_at(f, *s).and_then(params_node).is_none_or(|ps| {
                    kids(ps).iter().filter(|x| x.kind() == "parameter").count() == n
                })
            }
            Ty::Unknown | Ty::Param(..) => true,
            _ => false,
        }
    }

    /// A member's own declared type: a method's result, a property's, field's, event's
    /// or parameter's type; a nested type or an enum member names its type.
    fn member_type(&self, m: &Mem, depth: usize) -> Ty {
        let f = m.file().clone();
        let Some(n) = node_at(&f, m.start) else {
            return Ty::Unknown;
        };
        let field = |n: Node| {
            n.child_by_field_name("type")
                .map(|t| self.ty_of(&f, t, depth + 1))
        };
        match n.kind() {
            "method_declaration" => n
                .child_by_field_name("returns")
                .map_or(Ty::Unknown, |t| self.ty_of(&f, t, depth + 1)),
            "local_function_statement"
            | "property_declaration"
            | "indexer_declaration"
            | "event_declaration"
            | "parameter"
            | "delegate_declaration" => field(n).unwrap_or(Ty::Unknown),
            "field_declaration" | "event_field_declaration" => kids(n)
                .into_iter()
                .find(|x| x.kind() == "variable_declaration")
                .and_then(field)
                .unwrap_or(Ty::Unknown),
            "enum_member_declaration" => Ty::Class(m.cls.clone(), Vec::new()),
            "constructor_declaration" => self.own_type(&m.cls),
            k if TYPE_KINDS.contains(&k) => self
                .cls_for(&f, n)
                .map_or(Ty::Unknown, |c| Ty::Class(c, Vec::new())),
            _ => Ty::Unknown,
        }
    }

    /// A member type seen through a receiver of type `recv` (its class's type
    /// arguments put in for its type parameters).
    fn member_type_on(&self, m: &Mem, recv: &Ty, depth: usize) -> Ty {
        let t = self.member_type(m, depth);
        match self.view_as(recv, &m.cls, 0) {
            Some(args) if !args.is_empty() => {
                let env: HashMap<String, Ty> = m.cls.type_params().into_iter().zip(args).collect();
                subst(&t, &env)
            }
            _ => t,
        }
    }

    /// The type arguments `recv` gives `target`, when `target` is its type or a base
    /// type of it (`DeserializerBuilder` gives `BuilderSkeleton<TBuilder>` itself).
    fn view_as(&self, recv: &Ty, target: &Cls, depth: usize) -> Option<Vec<Ty>> {
        let Ty::Class(c, args) = recv else {
            return None;
        };
        if c == target {
            return Some(args.clone());
        }
        if depth > 16 {
            return None;
        }
        let env: HashMap<String, Ty> = c
            .type_params()
            .into_iter()
            .zip(args.iter().cloned())
            .collect();
        self.supers(c)
            .iter()
            .find_map(|s| self.view_as(&subst(s, &env), target, depth + 1))
    }

    /// The first value member (field, property, event, constant, parameter, enum
    /// member) or nested type named `name` from `k` up.
    fn value_member(&self, k: &Cls, name: &str) -> Option<Mem> {
        for c in self.chain(k) {
            if let Some(m) = c.named(name).into_iter().find(|m| {
                !matches!(
                    m.kind(),
                    "method_declaration"
                        | "constructor_declaration"
                        | ""
                        | "destructor_declaration"
                )
            }) {
                return Some(m);
            }
        }
        None
    }

    /// The element type of a collection, array, sequence or string.
    fn elem(&self, t: &Ty) -> Ty {
        match t {
            Ty::Array(x) => (**x).clone(),
            Ty::Ext(n, _) if n == "String" => Ty::prim("char"),
            Ty::Ext(n, args) if n.contains("Dictionary") && args.len() == 2 => {
                Ty::Ext("KeyValuePair".to_string(), args.clone())
            }
            Ty::Ext(_, args) => args.first().cloned().unwrap_or(Ty::Unknown),
            Ty::Class(..) => {
                // The base types, nearest first, each in the use's type arguments:
                // `OrderedDictionary<YamlNode, YamlNode>` → `IDictionary<YamlNode, YamlNode>`.
                let mut queue: VecDeque<Ty> = VecDeque::from([t.clone()]);
                let mut seen: Vec<String> = Vec::new();
                while let Some(Ty::Class(k, args)) = queue.pop_front() {
                    if seen.contains(&k.0.key) || seen.len() >= ANCESTORS {
                        continue;
                    }
                    seen.push(k.0.key.clone());
                    let env: HashMap<String, Ty> = k
                        .type_params()
                        .into_iter()
                        .zip(args.iter().cloned())
                        .collect();
                    for sup in self.supers(&k).iter() {
                        let sup = subst(sup, &env);
                        match &sup {
                            Ty::Ext(n, a)
                                if !a.is_empty()
                                    && ["Enumerable", "List", "Collection", "Dictionary"]
                                        .iter()
                                        .any(|w| n.contains(w)) =>
                            {
                                return self.elem(&sup);
                            }
                            Ty::Class(..) => queue.push_back(sup),
                            _ => {}
                        }
                    }
                }
                Ty::Unknown
            }
            _ => Ty::Unknown,
        }
    }

    /// The type of `recv.name` for a receiver outside the project.
    fn ext_member(&self, recv: &Ty, name: &str) -> Ty {
        let (n, args) = match recv {
            Ty::Ext(n, a) => (n.as_str(), a.as_slice()),
            Ty::Array(_) if name == "Length" => return Ty::prim("int"),
            _ => return Ty::Unknown,
        };
        match name {
            "Length" | "Count" => Ty::prim("int"),
            "Value" if n == "Nullable" => args.first().cloned().unwrap_or(Ty::Unknown),
            "Value" if n == "KeyValuePair" => args.get(1).cloned().unwrap_or(Ty::Unknown),
            "Key" => args.first().cloned().unwrap_or(Ty::Unknown),
            "Keys" => Ty::Ext(
                "IEnumerable".to_string(),
                args.first().cloned().into_iter().collect(),
            ),
            "Values" => Ty::Ext(
                "IEnumerable".to_string(),
                args.get(1).cloned().into_iter().collect(),
            ),
            "Current" => args.first().cloned().unwrap_or(Ty::Unknown),
            "Result" if n.contains("Task") => args.first().cloned().unwrap_or(Ty::Unknown),
            "Message" | "Name" | "FullName" => Ty::ext("String"),
            "HasValue" | "IsEmpty" => Ty::prim("bool"),
            _ => Ty::Unknown,
        }
    }

    /// The type of `recv.name(…)` for a receiver outside the project (or a project type
    /// that extends one).
    fn ext_call(&self, recv: &Ty, name: &str, targs: &[Ty]) -> Ty {
        let e = || self.elem(recv);
        let seq = |t: Ty| Ty::Ext("IEnumerable".to_string(), vec![t]);
        match name {
            "ToString" | "Substring" | "Trim" | "TrimStart" | "TrimEnd" | "Replace" | "ToLower"
            | "ToUpper" | "ToLowerInvariant" | "ToUpperInvariant" | "PadLeft" | "PadRight"
            | "Format" | "Join" | "Normalize" => Ty::ext("String"),
            "GetType" => Ty::ext("Type"),
            "Equals" | "Contains" | "ContainsKey" | "StartsWith" | "EndsWith" | "Any" | "All"
            | "TryGetValue" | "IsAssignableFrom" | "MoveNext" | "SequenceEqual" => Ty::prim("bool"),
            "Count" | "IndexOf" | "LastIndexOf" | "CompareTo" | "GetHashCode" | "Sum" => {
                Ty::prim("int")
            }
            "First" | "FirstOrDefault" | "Last" | "LastOrDefault" | "Single"
            | "SingleOrDefault" | "ElementAt" | "ElementAtOrDefault" | "Dequeue" | "Pop"
            | "Peek" | "Min" | "Max" | "Find" => e(),
            "Where" | "OrderBy" | "OrderByDescending" | "ThenBy" | "ThenByDescending" | "Skip"
            | "Take" | "Reverse" | "Distinct" | "Concat" | "Union" | "Except" | "Intersect"
            | "AsEnumerable" | "SkipWhile" | "TakeWhile" | "DefaultIfEmpty" => seq(e()),
            "Cast" | "OfType" => seq(targs.first().cloned().unwrap_or(Ty::Unknown)),
            "ToList" | "FindAll" => Ty::Ext("List".to_string(), vec![e()]),
            "ToArray" => Ty::Array(Box::new(e())),
            "ToHashSet" => Ty::Ext("HashSet".to_string(), vec![e()]),
            "GetEnumerator" => Ty::Ext("IEnumerator".to_string(), vec![e()]),
            "GetValueOrDefault" => match recv {
                Ty::Ext(_, a) if a.len() == 2 => a[1].clone(),
                _ => Ty::Unknown,
            },
            "ToCharArray" => Ty::Array(Box::new(Ty::prim("char"))),
            _ => Ty::Unknown,
        }
    }

    /// The enclosing type's own `Class` type at `at`.
    fn this_type(&self, f: &CFile, at: Node) -> Ty {
        enclosing_types(at)
            .into_iter()
            .next()
            .and_then(|t| self.cls_for(f, t))
            .map_or(Ty::Unknown, |c| self.own_type(&c))
    }

    /// The base class of the type around `at`.
    fn base_type(&self, f: &CFile, at: Node) -> Ty {
        let Some(c) = enclosing_types(at)
            .into_iter()
            .next()
            .and_then(|t| self.cls_for(f, t))
        else {
            return Ty::Unknown;
        };
        self.supers(&c)
            .iter()
            .find(|t| match t {
                Ty::Class(k, _) => !k.is_interface(),
                Ty::Ext(n, _) => !is_interface_name(n),
                _ => false,
            })
            .cloned()
            .unwrap_or(Ty::ext("Object"))
    }

    /// The type of a receiver node (`this`, `base` or an expression).
    fn recv_type(&self, f: &CFile, n: Node, depth: usize) -> Ty {
        match n.kind() {
            "this" => self.this_type(f, n),
            "base" => self.base_type(f, n),
            _ => self.expr_type(f, n, depth),
        }
    }

    /// The type of an expression, from what is written.
    fn expr_type(&self, f: &CFile, e: Node, depth: usize) -> Ty {
        if depth > DEPTH {
            return Ty::Unknown;
        }
        let key = (f as *const CFile as usize, e.id());
        if let Some(t) = self.exprs.borrow().get(&key) {
            return t.clone();
        }
        let t = self.expr_type_uncached(f, e, depth);
        self.exprs.borrow_mut().insert(key, t.clone());
        t
    }

    fn expr_type_uncached(&self, f: &CFile, e: Node, depth: usize) -> Ty {
        let src = &f.src;
        let sub = |x: Option<Node>| x.map_or(Ty::Unknown, |x| self.expr_type(f, x, depth + 1));
        match e.kind() {
            "identifier" => {
                let name = text(e, src);
                if let Some(t) = self.ident_type(f, e, name, depth) {
                    return t;
                }
                match self.simple_type(f, e, name, None, depth) {
                    Ty::Ext(n, _) if !n.starts_with(|c: char| c.is_uppercase()) => Ty::Unknown,
                    t => t,
                }
            }
            "generic_name" => self.ty_of(f, e, depth + 1),
            "this" => self.this_type(f, e),
            "base" => self.base_type(f, e),
            "parenthesized_expression"
            | "postfix_unary_expression"
            | "checked_expression"
            | "ref_expression" => sub(e.named_child(0)),
            "prefix_unary_expression" => {
                if text(e, src).starts_with('!') {
                    Ty::prim("bool")
                } else {
                    sub(e.named_child(0))
                }
            }
            "lambda_expression" | "anonymous_method_expression" => {
                Ty::Lambda(e.child_by_field_name("parameters").map_or(0, |ps| {
                    if ps.kind() == "implicit_parameter" {
                        1
                    } else {
                        kids(ps).iter().filter(|x| x.kind() == "parameter").count()
                    }
                }))
            }
            "cast_expression" => e
                .child_by_field_name("type")
                .map_or(Ty::Unknown, |t| self.ty_of(f, t, depth + 1)),
            "as_expression" => e
                .child_by_field_name("right")
                .map_or(Ty::Unknown, |t| self.ty_of(f, t, depth + 1)),
            "is_expression" | "is_pattern_expression" => Ty::prim("bool"),
            "object_creation_expression"
            | "array_creation_expression"
            | "default_expression"
            | "stackalloc_expression" => e
                .child_by_field_name("type")
                .map_or(Ty::Unknown, |t| self.ty_of(f, t, depth + 1)),
            "implicit_object_creation_expression" => self.target_type(f, e, depth),
            "implicit_array_creation_expression" => {
                let first = kids(e)
                    .into_iter()
                    .find(|x| x.kind() == "initializer_expression")
                    .and_then(|i| i.named_child(0));
                Ty::Array(Box::new(sub(first)))
            }
            "conditional_expression" => {
                let t = sub(e.child_by_field_name("consequence"));
                if matches!(t, Ty::Unknown | Ty::Null) {
                    sub(e.child_by_field_name("alternative"))
                } else {
                    t
                }
            }
            "binary_expression" => {
                let op = e
                    .child_by_field_name("operator")
                    .map_or("", |o| text(o, src));
                match op {
                    "??" => {
                        let t = sub(e.child_by_field_name("left"));
                        if matches!(t, Ty::Unknown | Ty::Null) {
                            sub(e.child_by_field_name("right"))
                        } else {
                            t
                        }
                    }
                    "==" | "!=" | "<" | ">" | "<=" | ">=" | "&&" | "||" => Ty::prim("bool"),
                    _ => {
                        let l = sub(e.child_by_field_name("left"));
                        if l == Ty::ext("String") {
                            l
                        } else {
                            let r = sub(e.child_by_field_name("right"));
                            if r == Ty::ext("String") { r } else { l }
                        }
                    }
                }
            }
            "assignment_expression" => sub(e.child_by_field_name("left")),
            "string_literal"
            | "verbatim_string_literal"
            | "raw_string_literal"
            | "interpolated_string_expression" => Ty::ext("String"),
            "integer_literal" => Ty::prim("int"),
            "real_literal" => Ty::prim("double"),
            "character_literal" => Ty::prim("char"),
            "boolean_literal" => Ty::prim("bool"),
            "null_literal" => Ty::Null,
            "typeof_expression" => Ty::ext("Type"),
            "sizeof_expression" => Ty::prim("int"),
            "await_expression" => match sub(e.named_child(0)) {
                Ty::Ext(n, a) if n.contains("Task") => a.first().cloned().unwrap_or(Ty::Unknown),
                _ => Ty::Unknown,
            },
            "switch_expression" => kids(e)
                .into_iter()
                .filter(|x| x.kind() == "switch_expression_arm")
                .map(|a| sub(kids(a).last().copied()))
                .find(|t| !matches!(t, Ty::Unknown | Ty::Null))
                .unwrap_or(Ty::Unknown),
            "with_expression" => sub(e.named_child(0)),
            "element_access_expression" => {
                let t = sub(e.child_by_field_name("expression")).recv();
                match &t {
                    Ty::Array(x) => (**x).clone(),
                    Ty::Ext(n, a) if n.contains("Dictionary") => {
                        a.get(1).cloned().unwrap_or(Ty::Unknown)
                    }
                    Ty::Ext(n, _) if n == "String" => Ty::prim("char"),
                    Ty::Ext(_, a) => a.first().cloned().unwrap_or(Ty::Unknown),
                    Ty::Class(c, _) => match self
                        .chain(c)
                        .iter()
                        .find_map(|k| k.named("this").into_iter().next())
                    {
                        Some(m) => self.member_type_on(&m, &t, depth),
                        None => self.elem(&t),
                    },
                    _ => Ty::Unknown,
                }
            }
            "member_access_expression" => {
                let (Some(obj), Some(nm)) = (
                    e.child_by_field_name("expression").or_else(|| e.child(0)),
                    e.child_by_field_name("name"),
                ) else {
                    return Ty::Unknown;
                };
                let name = simple_name(nm, src);
                let ot = self.recv_type(f, obj, depth + 1);
                let t = self.member_of(&ot, name, depth);
                if t != Ty::Unknown {
                    return t;
                }
                // A namespace path: `YamlDotNet.Core.Emitter`.
                if matches!(ot, Ty::Unknown | Ty::Ext(..)) {
                    let parts = dotted_parts(&squash(text(e, src)));
                    if parts.len() > 1
                        && let Some(c) = self.dotted_type(&scope_of(f, e), &parts)
                    {
                        return Ty::Class(c, Vec::new());
                    }
                }
                Ty::Unknown
            }
            "conditional_access_expression" => {
                let ot = sub(e.child_by_field_name("condition"));
                match kids(e)
                    .into_iter()
                    .rfind(|x| x.kind() == "member_binding_expression")
                    .and_then(|b| b.child_by_field_name("name"))
                {
                    Some(nm) => self.member_of(&ot, simple_name(nm, src), depth),
                    None => self.elem(&ot),
                }
            }
            "invocation_expression" => self.call_type(f, e, depth),
            _ => Ty::Unknown,
        }
    }

    /// The type of `recv.name` (a value member, a nested type).
    fn member_of(&self, recv: &Ty, name: &str, depth: usize) -> Ty {
        let r = recv.recv();
        match &r {
            Ty::Class(k, _) => match self.value_member(k, name) {
                Some(m) => self.member_type_on(&m, &r, depth),
                None => self.ext_base_member(k, name),
            },
            Ty::Ext(..) | Ty::Array(_) => self.ext_member(&r, name),
            _ => Ty::Unknown,
        }
    }

    /// A member a project type inherits from a type outside the project.
    fn ext_base_member(&self, k: &Cls, name: &str) -> Ty {
        self.ancestors(k)
            .iter()
            .filter(|t| matches!(t, Ty::Ext(n, _) if n != "Object"))
            .map(|t| self.ext_member(t, name))
            .find(|t| *t != Ty::Unknown)
            .unwrap_or(Ty::Unknown)
    }

    /// The result type of a call.
    fn call_type(&self, f: &CFile, call: Node, depth: usize) -> Ty {
        let src = &f.src;
        let Some(func) = call.child_by_field_name("function") else {
            return Ty::Unknown;
        };
        let args = call_args(call, src);
        let argv = args.as_deref();
        let targs = |nm: Node| -> Vec<Ty> {
            if nm.kind() != "generic_name" {
                return Vec::new();
            }
            kids(nm)
                .into_iter()
                .find(|x| x.kind() == "type_argument_list")
                .map(|a| {
                    kids(a)
                        .into_iter()
                        .map(|x| self.ty_of(f, x, depth + 1))
                        .collect()
                })
                .unwrap_or_default()
        };
        let result = |ms: &[Mem], recv: &Ty, ta: Vec<Ty>| -> Ty {
            let Some(m) = ms.first() else {
                return Ty::Unknown;
            };
            let t = self.member_type_on(m, recv, depth);
            let mf = m.file().clone();
            let Some(mn) = node_at(&mf, m.start) else {
                return t;
            };
            let tps = type_params(mn, &mf.src);
            if tps.is_empty() {
                return t;
            }
            let env: HashMap<String, Ty> = if ta.is_empty() {
                self.infer(f, call, m, &tps, recv, argv, depth)
            } else {
                tps.into_iter().zip(ta).collect()
            };
            subst(&t, &env)
        };
        let (recv, nm) = match func.kind() {
            "identifier" | "generic_name" => {
                let name = simple_name(func, src);
                if name == "nameof" {
                    return Ty::ext("String");
                }
                // A delegate held in a local or a field.
                if let Some(t) = self.ident_type(f, func, name, depth) {
                    return delegate_result(&t);
                }
                return match self.unqualified(f, call, name, argv) {
                    Lookup::Found(ms, on) => {
                        let recv = on.map_or(Ty::Unknown, |c| self.own_type(&c));
                        result(&ms, &recv, targs(func))
                    }
                    _ => Ty::Unknown,
                };
            }
            "member_access_expression" => {
                let (Some(obj), Some(nm)) = (
                    func.child_by_field_name("expression")
                        .or_else(|| func.child(0)),
                    func.child_by_field_name("name"),
                ) else {
                    return Ty::Unknown;
                };
                (self.recv_type(f, obj, depth + 1), nm)
            }
            "conditional_access_expression" => {
                let Some(nm) = kids(func)
                    .into_iter()
                    .rfind(|x| x.kind() == "member_binding_expression")
                    .and_then(|b| b.child_by_field_name("name"))
                else {
                    return Ty::Unknown;
                };
                (
                    self.expr_type(
                        f,
                        func.child_by_field_name("condition").unwrap_or(func),
                        depth + 1,
                    ),
                    nm,
                )
            }
            _ => return delegate_result(&self.expr_type(f, func, depth + 1)),
        };
        let name = simple_name(nm, src);
        match self.on_receiver(f, call, &recv, name, argv) {
            Lookup::Found(ms, _) => result(&ms, &recv.recv(), targs(nm)),
            _ => match recv.recv() {
                // A delegate-typed property called as a method.
                Ty::Class(k, _) => match self.value_member(&k, name) {
                    Some(m) => delegate_result(&self.member_type(&m, depth)),
                    None => {
                        let gb = self
                            .ancestors(&k)
                            .iter()
                            .find(|a| matches!(a, Ty::Ext(n, _) if n != "Object"))
                            .cloned();
                        gb.map_or(Ty::Unknown, |g| self.ext_call(&g, name, &targs(nm)))
                    }
                },
                r => self.ext_call(&r, name, &targs(nm)),
            },
        }
    }

    /// A generic method's type arguments, from its arguments' types (`Get(() => new
    /// RecursionLevel(…))` → `T` = `RecursionLevel`).
    #[allow(clippy::too_many_arguments)]
    fn infer(
        &self,
        f: &CFile,
        call: Node,
        m: &Mem,
        tps: &[String],
        recv: &Ty,
        args: Option<&[(Option<String>, Node)]>,
        depth: usize,
    ) -> HashMap<String, Ty> {
        let mut env = HashMap::new();
        let ps = self.param_types(m);
        let ext =
            m.node().is_some_and(|n| is_ext(n, &m.file().src)) && call_receiver(call).is_some();
        if ext && let Some(p) = ps.first() {
            self.unify(&p.1, recv, tps, &mut env);
        }
        for (i, (nm, e)) in args.unwrap_or_default().iter().enumerate() {
            let p = match nm {
                Some(n) => ps.iter().find(|p| p.0 == *n),
                None => ps.get(i + usize::from(ext)),
            };
            let Some(p) = p else { continue };
            if matches!(
                e.kind(),
                "lambda_expression" | "anonymous_method_expression"
            ) {
                if let Ty::Ext(d, fa) = &p.1
                    && d == "Func"
                    && let Some(last) = fa.last()
                {
                    let bt = self.lambda_result(f, *e, depth);
                    self.unify(last, &bt, tps, &mut env);
                }
                continue;
            }
            let at = self.expr_type(f, *e, depth + 1);
            self.unify(&p.1, &at, tps, &mut env);
        }
        env
    }

    /// Binds the type parameters `tps` that `pt` names to the parts of `at`.
    fn unify(&self, pt: &Ty, at: &Ty, tps: &[String], env: &mut HashMap<String, Ty>) {
        match (pt, at) {
            (_, Ty::Unknown | Ty::Null | Ty::Lambda(_)) => {}
            (Ty::Param(n, _), _) if tps.contains(n) => {
                env.entry(n.clone()).or_insert_with(|| at.clone());
            }
            (Ty::Array(p), Ty::Array(a)) => self.unify(p, a, tps, env),
            (Ty::Ext(pn, pa), Ty::Ext(an, aa)) if pn == an => {
                for (p, a) in pa.iter().zip(aa) {
                    self.unify(p, a, tps, env);
                }
            }
            (Ty::Class(pc, pa), Ty::Class(..)) => {
                if let Some(aa) = self.view_as(at, pc, 0) {
                    for (p, a) in pa.iter().zip(&aa) {
                        self.unify(p, a, tps, env);
                    }
                }
            }
            (Ty::Ext(_, pa), _) if pa.len() == 1 => {
                let e = self.elem(at);
                self.unify(&pa[0], &e, tps, env);
            }
            _ => {}
        }
    }

    /// The type a lambda returns: its expression body's, or its first `return`'s.
    fn lambda_result(&self, f: &CFile, l: Node, depth: usize) -> Ty {
        let Some(b) = l.child_by_field_name("body") else {
            return Ty::Unknown;
        };
        if b.kind() != "block" {
            return self.expr_type(f, b, depth + 1);
        }
        let mut stack = vec![b];
        while let Some(n) = stack.pop() {
            if n.kind() == "return_statement" {
                return n
                    .named_child(0)
                    .map_or(Ty::Unknown, |e| self.expr_type(f, e, depth + 1));
            }
            if !matches!(
                n.kind(),
                "lambda_expression" | "anonymous_method_expression" | "local_function_statement"
            ) {
                stack.extend(kids(n).into_iter().rev());
            }
        }
        Ty::Unknown
    }

    /// The type `new(…)` creates: the declared type it initializes or is assigned to.
    fn target_type(&self, f: &CFile, e: Node, depth: usize) -> Ty {
        let mut cur = e;
        while let Some(p) = cur.up() {
            match p.kind() {
                "parenthesized_expression" => cur = p,
                "variable_declarator" => {
                    let Some(d) = p.up().filter(|d| d.kind() == "variable_declaration") else {
                        return Ty::Unknown;
                    };
                    return d
                        .child_by_field_name("type")
                        .filter(|t| t.kind() != "implicit_type")
                        .map_or(Ty::Unknown, |t| self.ty_of(f, t, depth + 1));
                }
                "property_declaration" => {
                    return p
                        .child_by_field_name("type")
                        .map_or(Ty::Unknown, |t| self.ty_of(f, t, depth + 1));
                }
                "arrow_expression_clause" => {
                    let Some(m) = p.up() else {
                        return Ty::Unknown;
                    };
                    let t = m
                        .child_by_field_name("returns")
                        .or_else(|| m.child_by_field_name("type"));
                    return t.map_or(Ty::Unknown, |t| self.ty_of(f, t, depth + 1));
                }
                "assignment_expression" if p.child_by_field_name("right") == Some(cur) => {
                    return p
                        .child_by_field_name("left")
                        .map_or(Ty::Unknown, |l| self.expr_type(f, l, depth + 1));
                }
                "return_statement" => {
                    let m = std::iter::successors(p.up(), |x| x.up())
                        .find(|x| FN_KINDS.contains(&x.kind()) || x.kind() == "lambda_expression");
                    return m
                        .filter(|m| m.kind() != "lambda_expression")
                        .and_then(|m| {
                            m.child_by_field_name("returns")
                                .or_else(|| m.child_by_field_name("type"))
                        })
                        .map_or(Ty::Unknown, |t| self.ty_of(f, t, depth + 1));
                }
                "argument" => {
                    let Some(call) = p.up().and_then(|al| al.up()) else {
                        return Ty::Unknown;
                    };
                    let Some(args) = call_args(call, &f.src) else {
                        return Ty::Unknown;
                    };
                    let Some(pos) = args.iter().position(|(_, x)| *x == cur) else {
                        return Ty::Unknown;
                    };
                    let ms = match call.kind() {
                        "invocation_expression" => self.callee(f, call, depth),
                        _ => Vec::new(),
                    };
                    let Some(m) = ms.first() else {
                        return Ty::Unknown;
                    };
                    let skip = usize::from(
                        m.node().is_some_and(|n| is_ext(n, &m.file().src))
                            && call_receiver(call).is_some(),
                    );
                    let ps = self.param_types(m);
                    let p = match &args[pos].0 {
                        Some(n) => ps.iter().find(|p| p.0 == *n),
                        None => ps.get(pos + skip),
                    };
                    return p.map_or(Ty::Unknown, |p| p.1.clone());
                }
                _ => return Ty::Unknown,
            }
        }
        Ty::Unknown
    }

    /// The methods a call node finds.
    fn callee(&self, f: &CFile, call: Node, depth: usize) -> Vec<Mem> {
        let src = &f.src;
        let Some(func) = call.child_by_field_name("function") else {
            return Vec::new();
        };
        let args = call_args(call, src);
        let argv = args.as_deref();
        let (recv, name) = match func.kind() {
            "identifier" | "generic_name" => {
                return match self.unqualified(f, call, simple_name(func, src), argv) {
                    Lookup::Found(ms, _) => ms,
                    _ => Vec::new(),
                };
            }
            "member_access_expression" => match (
                func.child_by_field_name("expression")
                    .or_else(|| func.child(0)),
                func.child_by_field_name("name"),
            ) {
                (Some(o), Some(n)) => (self.recv_type(f, o, depth + 1), simple_name(n, src)),
                _ => return Vec::new(),
            },
            _ => return Vec::new(),
        };
        match self.on_receiver(f, call, &recv, name, argv) {
            Lookup::Found(ms, _) => ms,
            _ => Vec::new(),
        }
    }

    /// The type of the local, parameter, pattern variable, field or property `name`
    /// seen from `id`; None when no variable of that name is in scope.
    fn ident_type(&self, f: &CFile, id: Node, name: &str, depth: usize) -> Option<Ty> {
        let mut cur = id.up();
        while let Some(a) = cur {
            match a.kind() {
                "lambda_expression" | "anonymous_method_expression" => {
                    if let Some(t) = self.lambda_param(f, a, name, depth) {
                        return Some(t);
                    }
                }
                "local_function_statement" => {
                    if let Some(t) = self.param_named(f, a, name, depth) {
                        return Some(t);
                    }
                }
                "accessor_declaration" if name == "value" => {
                    let m = a.up().and_then(|l| l.up());
                    if let Some(t) = m.and_then(|m| m.child_by_field_name("type")) {
                        return Some(self.ty_of(f, t, depth + 1));
                    }
                }
                k if MEMBER_KINDS.contains(&k) => {
                    if let Some(t) = self.param_named(f, a, name, depth) {
                        return Some(t);
                    }
                    if let Some(t) = self.local_decl(f, a, id, name, depth) {
                        return Some(t);
                    }
                    break;
                }
                k if TYPE_KINDS.contains(&k) => break,
                _ => {}
            }
            cur = a.up();
        }
        for t in enclosing_types(id) {
            let Some(cls) = self.cls_for(f, t) else {
                continue;
            };
            if let Some(m) = self.value_member(&cls, name)
                && !TYPE_KINDS.contains(&m.kind())
            {
                return Some(self.member_type_on(&m, &self.own_type(&cls), depth));
            }
        }
        None
    }

    fn param_named(&self, f: &CFile, m: Node, name: &str, depth: usize) -> Option<Ty> {
        let ps = params_node(m)?;
        for p in kids(ps).into_iter().filter(|x| x.kind() == "parameter") {
            if name_node(p).is_some_and(|n| text(n, &f.src) == name) {
                return Some(
                    p.child_by_field_name("type")
                        .map_or(Ty::Unknown, |t| self.ty_of(f, t, depth + 1)),
                );
            }
        }
        if has_params(ps)
            && ps
                .child_by_field_name("name")
                .is_some_and(|n| text(n, &f.src) == name)
        {
            return Some(
                ps.child_by_field_name("type")
                    .map_or(Ty::Unknown, |t| self.ty_of(f, t, depth + 1)),
            );
        }
        None
    }

    /// The last declaration of local `name` in member `m` before `id`.
    fn local_decl(&self, f: &CFile, m: Node, id: Node, name: &str, depth: usize) -> Option<Ty> {
        let src = &f.src;
        let mut best: Option<(usize, Node)> = None;
        let mut stack = vec![m];
        let at = id.start_byte();
        while let Some(n) = stack.pop() {
            if n.start_byte() >= at {
                continue;
            }
            let decl = match n.kind() {
                "variable_declarator"
                | "declaration_pattern"
                | "declaration_expression"
                | "catch_declaration" => name_node(n).filter(|x| text(*x, src) == name),
                "foreach_statement" => n
                    .child_by_field_name("left")
                    .filter(|x| x.kind() == "identifier" && text(*x, src) == name)
                    .filter(|_| n.end_byte() >= id.end_byte()),
                _ => None,
            };
            if let Some(d) = decl
                && d.end_byte() <= at
                && best.is_none_or(|(b, _)| d.start_byte() > b)
            {
                best = Some((d.start_byte(), n));
            }
            stack.extend(kids(n));
        }
        let (_, n) = best?;
        Some(match n.kind() {
            "variable_declarator" => {
                let decl = n.up().filter(|d| d.kind() == "variable_declaration");
                match decl.and_then(|d| d.child_by_field_name("type")) {
                    Some(t) if t.kind() != "implicit_type" => self.ty_of(f, t, depth + 1),
                    _ => {
                        let nm = name_node(n);
                        let v = kids(n)
                            .into_iter()
                            .find(|x| Some(*x) != nm && x.kind() != "bracketed_argument_list");
                        v.map_or(Ty::Unknown, |v| self.expr_type(f, v, depth + 1))
                    }
                }
            }
            "foreach_statement" => match n.child_by_field_name("type") {
                Some(t) if t.kind() != "implicit_type" => self.ty_of(f, t, depth + 1),
                _ => {
                    let r = n
                        .child_by_field_name("right")
                        .map_or(Ty::Unknown, |r| self.expr_type(f, r, depth + 1));
                    self.elem(&r.recv())
                }
            },
            "declaration_expression" => match n.child_by_field_name("type") {
                Some(t) if t.kind() != "implicit_type" => self.ty_of(f, t, depth + 1),
                _ => self.out_type(f, n, depth),
            },
            _ => match n.child_by_field_name("type") {
                Some(t) if t.kind() != "implicit_type" => self.ty_of(f, t, depth + 1),
                _ => Ty::Unknown,
            },
        })
    }

    /// The type of `out var x`: the parameter's, or a dictionary's value for
    /// `TryGetValue`.
    fn out_type(&self, f: &CFile, d: Node, depth: usize) -> Ty {
        let Some(arg) = d.up().filter(|a| a.kind() == "argument") else {
            return Ty::Unknown;
        };
        let Some(call) = arg
            .up()
            .and_then(|al| al.up())
            .filter(|c| c.kind() == "invocation_expression")
        else {
            return Ty::Unknown;
        };
        let Some(args) = call_args(call, &f.src) else {
            return Ty::Unknown;
        };
        let Some(pos) = args.iter().position(|(_, x)| *x == d) else {
            return Ty::Unknown;
        };
        if let Some(m) = self.callee(f, call, depth + 1).first() {
            let skip = usize::from(
                m.node().is_some_and(|n| is_ext(n, &m.file().src)) && call_receiver(call).is_some(),
            );
            return match &args[pos].0 {
                Some(n) => self.param_types(m).into_iter().find(|p| p.0 == *n),
                None => self.param_types(m).into_iter().nth(pos + skip),
            }
            .map_or(Ty::Unknown, |p| p.1);
        }
        let name = call
            .child_by_field_name("function")
            .and_then(|x| x.child_by_field_name("name"))
            .map_or("", |n| simple_name(n, &f.src));
        let recv = call_receiver(call).map_or(Ty::Unknown, |r| self.recv_type(f, r, depth + 1));
        let recv = match recv.recv() {
            Ty::Class(k, _) => self
                .ancestors(&k)
                .iter()
                .find(|a| matches!(a, Ty::Ext(n, _) if n.contains("Dictionary")))
                .cloned()
                .unwrap_or(Ty::Unknown),
            r => r,
        };
        match (name, &recv) {
            ("TryGetValue", Ty::Ext(_, a)) if a.len() == 2 && pos == 1 => a[1].clone(),
            ("TryGetValue" | "TryPeek" | "TryDequeue" | "TryPop", Ty::Ext(_, a))
                if a.len() == 1 =>
            {
                a[0].clone()
            }
            _ => Ty::Unknown,
        }
    }

    /// A lambda parameter's type: written, or from the delegate type the lambda is
    /// stored as or passed as, or the element of the sequence a LINQ call runs on.
    /// None: the lambda has no parameter `name`.
    fn lambda_param(&self, f: &CFile, l: Node, name: &str, depth: usize) -> Option<Ty> {
        let src = &f.src;
        let ps = l.child_by_field_name("parameters")?;
        let idx = match ps.kind() {
            "implicit_parameter" => (text(ps, src) == name).then_some(0)?,
            _ => {
                let all: Vec<Node> = kids(ps)
                    .into_iter()
                    .filter(|x| x.kind() == "parameter")
                    .collect();
                let i = all
                    .iter()
                    .position(|p| name_node(*p).is_some_and(|n| text(n, src) == name))?;
                if let Some(t) = all[i].child_by_field_name("type") {
                    return Some(self.ty_of(f, t, depth + 1));
                }
                i
            }
        };
        if depth > DEPTH {
            return Some(Ty::Unknown);
        }
        let mut cur = l;
        while let Some(p) = cur.up() {
            match p.kind() {
                "parenthesized_expression" | "cast_expression" => cur = p,
                "variable_declarator" => {
                    let t = p
                        .up()
                        .and_then(|d| d.child_by_field_name("type"))
                        .filter(|t| t.kind() != "implicit_type")
                        .map_or(Ty::Unknown, |t| self.ty_of(f, t, depth + 1));
                    return Some(self.delegate_param(&t, idx));
                }
                "assignment_expression" => {
                    let t = p
                        .child_by_field_name("left")
                        .map_or(Ty::Unknown, |x| self.expr_type(f, x, depth + 1));
                    return Some(self.delegate_param(&t, idx));
                }
                "argument" => {
                    let Some(call) = p
                        .up()
                        .and_then(|al| al.up())
                        .filter(|c| c.kind() == "invocation_expression")
                    else {
                        return Some(Ty::Unknown);
                    };
                    let args = call_args(call, src).unwrap_or_default();
                    let pos = args.iter().position(|(_, x)| *x == cur)?;
                    let ms = self.callee(f, call, depth + 1);
                    if let Some(m) = ms.first() {
                        let skip = usize::from(
                            m.node().is_some_and(|n| is_ext(n, &m.file().src))
                                && call_receiver(call).is_some(),
                        );
                        let ps = self.param_types(m);
                        let pt = match &args[pos].0 {
                            Some(n) => ps.iter().find(|p| p.0 == *n),
                            None => ps.get(pos + skip),
                        };
                        if let Some(pt) = pt {
                            let t = self.delegate_param(&pt.1, idx);
                            if t != Ty::Unknown {
                                return Some(t);
                            }
                        }
                    }
                    // A LINQ call or a collection method: its element.
                    if let Some(r) = call_receiver(call)
                        && (pos == 0 || idx == 0)
                    {
                        let rt = self.recv_type(f, r, depth + 1).recv();
                        let m = call
                            .child_by_field_name("function")
                            .and_then(|x| x.child_by_field_name("name"))
                            .map_or("", |n| simple_name(n, src));
                        return Some(match (m, idx) {
                            ("Aggregate", 1) | (_, 0) => self.elem(&rt),
                            _ => Ty::Unknown,
                        });
                    }
                    return Some(Ty::Unknown);
                }
                _ => return Some(Ty::Unknown),
            }
        }
        Some(Ty::Unknown)
    }

    /// The `idx`th parameter type of a delegate type (`Func<A, B>`, `Action<A>`, a
    /// project delegate).
    fn delegate_param(&self, t: &Ty, idx: usize) -> Ty {
        match t {
            Ty::Ext(n, a) if n == "Expression" => a
                .first()
                .map_or(Ty::Unknown, |x| self.delegate_param(x, idx)),
            Ty::Ext(n, a) if n == "Func" => {
                if idx + 1 < a.len() {
                    a[idx].clone()
                } else {
                    Ty::Unknown
                }
            }
            Ty::Ext(n, a)
                if matches!(
                    n.as_str(),
                    "Action" | "Predicate" | "Comparison" | "Converter" | "EventHandler"
                ) =>
            {
                a.get(idx).cloned().unwrap_or(Ty::Unknown)
            }
            Ty::Class(c, _) if c.0.kind == "delegate_declaration" => {
                let Some((f, s)) = c.0.parts.first() else {
                    return Ty::Unknown;
                };
                let Some(n) = node_at(f, *s) else {
                    return Ty::Unknown;
                };
                params_node(n)
                    .and_then(|ps| {
                        kids(ps)
                            .into_iter()
                            .filter(|x| x.kind() == "parameter")
                            .nth(idx)
                    })
                    .and_then(|p| p.child_by_field_name("type"))
                    .map_or(Ty::Unknown, |t| self.ty_of(f, t, 0))
            }
            _ => Ty::Unknown,
        }
    }

    /// What an unqualified call `name(args)` at `at` finds: a local function, a method
    /// of an enclosing type or its bases, a `using static` type's method.
    fn unqualified(
        &self,
        f: &CFile,
        at: Node,
        name: &str,
        args: Option<&[(Option<String>, Node)]>,
    ) -> Lookup {
        let argc = args.map(<[_]>::len);
        // Local functions: visible in the whole block they are declared in.
        let mut cur = at.up();
        while let Some(a) = cur {
            if MEMBER_KINDS.contains(&a.kind()) || is_type(a) {
                break;
            }
            if matches!(a.kind(), "block" | "switch_section") {
                let locals: Vec<Node> = kids(a)
                    .into_iter()
                    .filter(|x| {
                        x.kind() == "local_function_statement"
                            && name_node(*x).is_some_and(|n| text(n, &f.src) == name)
                            && arity(*x).ok(argc)
                            && targs_ok(*x, &f.src, type_arg_count(at))
                    })
                    .collect();
                if !locals.is_empty()
                    && let Some(cls) = enclosing_types(a)
                        .into_iter()
                        .next()
                        .and_then(|t| self.cls_for(f, t))
                    && let Some(part) = cls.0.parts.iter().position(|(pf, _)| pf.path == f.path)
                {
                    let ms = locals
                        .iter()
                        .map(|x| Mem {
                            cls: cls.clone(),
                            part,
                            start: x.start_byte(),
                        })
                        .collect();
                    return Lookup::Found(self.fit(f, args, ms, 0), None);
                }
            }
            cur = a.up();
        }
        // A base type outside the project may declare it: the call reaches the target
        // only if the target has that base too (`TagDirectiveCollection`, a
        // `KeyedCollection`, calls its own `Add(x)`, not `OrderedDictionary.Add`).
        let mut unsure = false;
        let mut ext_bases: Vec<String> = Vec::new();
        for t in enclosing_types(at) {
            let Some(cls) = self.cls_for(f, t) else {
                continue;
            };
            let ms = self.resolve_call(f, &cls, name, type_arg_count(at), args);
            if !ms.is_empty() {
                return Lookup::Found(ms, Some(cls));
            }
            for a in self.ancestors(&cls).iter() {
                if let Ty::Ext(n, _) = a
                    && n != "Object"
                    && !ext_bases.contains(n)
                {
                    ext_bases.push(n.clone());
                }
            }
        }
        let s = scope_of(f, at);
        for st in &s.statics {
            match self.dotted_type(&s, &dotted_parts(st)) {
                Some(c) => {
                    let ms = self.resolve_call(f, &c, name, type_arg_count(at), args);
                    if !ms.is_empty() {
                        return Lookup::Found(ms, Some(c));
                    }
                }
                None => unsure = true,
            }
        }
        if unsure {
            Lookup::Unsure
        } else if !ext_bases.is_empty() {
            Lookup::Inherited(ext_bases)
        } else {
            Lookup::None
        }
    }

    /// Every extension method named `name` in the project.
    fn extensions(&self, name: &str) -> Rc<Vec<Mem>> {
        if let Some(e) = self.exts.borrow().get(name) {
            return e.clone();
        }
        let scan = self.scan();
        let mut out = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        for &i in &scan.statics {
            let Some(f) = self.file(&scan.files[i]) else {
                continue;
            };
            if !f.src.contains(name) {
                continue;
            }
            let mut stack = vec![f.tree.root_node()];
            while let Some(n) = stack.pop() {
                if is_type(n) {
                    if n.kind() == "class_declaration"
                        && has_modifier(n, &f.src, "static")
                        && let Some(c) = self.cls_for(&f, n)
                        && seen.insert(c.0.key.clone())
                    {
                        out.extend(
                            c.named(name)
                                .into_iter()
                                .filter(|m| m.node().is_some_and(|x| is_ext(x, &m.file().src))),
                        );
                    }
                    continue;
                }
                if matches!(
                    n.kind(),
                    "compilation_unit"
                        | "namespace_declaration"
                        | "file_scoped_namespace_declaration"
                        | "declaration_list"
                        | "preproc_if"
                        | "preproc_elif"
                        | "preproc_else"
                ) {
                    stack.extend(kids(n));
                }
            }
        }
        let out = Rc::new(out);
        self.exts.borrow_mut().insert(name.to_string(), out.clone());
        out
    }

    /// The extension methods in scope at `at` that a call `recv.name(args)` can bind,
    /// the most specific receivers first.
    fn ext_candidates(
        &self,
        f: &CFile,
        at: Node,
        recv: &Ty,
        name: &str,
        args: Option<&[(Option<String>, Node)]>,
    ) -> Vec<Mem> {
        let all = self.extensions(name);
        if all.is_empty() {
            return Vec::new();
        }
        let s = scope_of(f, at);
        let argc = args.map(|a| a.len() + 1);
        let cands: Vec<(Mem, Ty)> = all
            .iter()
            .filter(|m| {
                (s.visible(&m.cls.0.ns)
                    || s.statics
                        .iter()
                        .any(|x| m.cls.0.key.starts_with(&format!("{x}`"))))
                    && m.node().is_some_and(|n| {
                        arity(n).ok(argc) && targs_ok(n, &m.file().src, type_arg_count(at))
                    })
            })
            .filter_map(|m| {
                let this = self.param_types(m).into_iter().next()?.1;
                self.fits(recv, &this).then(|| (m.clone(), this))
            })
            .collect();
        if cands.len() < 2 {
            return cands.into_iter().map(|x| x.0).collect();
        }
        // The most specific receiver: one whose `this` type fits every other's.
        let best: Vec<Mem> = cands
            .iter()
            .filter(|(_, t)| {
                !matches!(t, Ty::Param(..) | Ty::Unknown)
                    && cands.iter().all(|(_, u)| self.fits(t, u))
            })
            .map(|x| x.0.clone())
            .collect();
        let ms = if best.is_empty() {
            cands.into_iter().map(|x| x.0).collect()
        } else {
            best
        };
        self.fit(f, args, ms, 1)
    }

    /// What `recv.name(args)` finds: an instance method that fits, else an extension
    /// method in scope, else a method of any arity.
    fn on_receiver(
        &self,
        f: &CFile,
        at: Node,
        recv: &Ty,
        name: &str,
        args: Option<&[(Option<String>, Node)]>,
    ) -> Lookup {
        let r = recv.recv();
        if let Ty::Class(k, _) = &r {
            let ms = self.resolve_call(f, k, name, type_arg_count(at), args);
            if !ms.is_empty() {
                return Lookup::Found(ms, Some(k.clone()));
            }
        }
        if !matches!(r, Ty::Unknown) {
            let ex = self.ext_candidates(f, at, &r, name, args);
            if !ex.is_empty() {
                return Lookup::Found(ex, None);
            }
        }
        match r {
            Ty::Class(k, _) => {
                let ms = self.resolve_method(&k, name, None);
                if ms.is_empty() {
                    match self
                        .ancestors(&k)
                        .iter()
                        .find(|t| matches!(t, Ty::Ext(n, _) if n != "Object"))
                    {
                        Some(Ty::Ext(n, _)) => Lookup::Ext(n.clone()),
                        _ => Lookup::None,
                    }
                } else {
                    Lookup::Found(ms, Some(k))
                }
            }
            Ty::Unknown => Lookup::Unsure,
            Ty::Ext(n, _) => Lookup::Ext(n),
            _ => Lookup::None,
        }
    }

    /// The tests a constructor or a per-test hook of `cls` runs for: xUnit builds the
    /// test class (and so its base classes) for each of its tests; NUnit and MSTest run
    /// a base class's `[SetUp]` / `[TestInitialize]` for a subclass's tests.
    fn hooked_tests(&self, cls: &Cls) -> Rc<Tests> {
        if let Some(t) = self.hooked.borrow().get(&cls.0.key) {
            return t.clone();
        }
        let mut out = Vec::new();
        let mut todo = vec![cls.clone()];
        let mut seen: HashSet<String> = HashSet::new();
        let scan = self.scan();
        while let Some(c) = todo.pop() {
            if !seen.insert(c.0.key.clone()) {
                continue;
            }
            for (f, s) in &c.0.parts {
                let Some(n) = node_at(f, *s) else { continue };
                let Some(b) = n.child_by_field_name("body") else {
                    continue;
                };
                for m in body_members(b) {
                    if is_test_method(m, &f.src)
                        && let Some(nm) = name_node(m)
                    {
                        out.push((text(nm, &f.src).to_string(), nm.start_position().row + 1));
                    }
                }
            }
            // Subclasses: the types whose base list names `c`.
            let word = c.name().to_string();
            for p in &scan.files {
                let Some(f) = self.file(p) else { continue };
                if !f.src.contains(&word) {
                    continue;
                }
                let mut stack = vec![f.tree.root_node()];
                while let Some(n) = stack.pop() {
                    if n.kind() == "base_list" {
                        let names_c = kids(n).into_iter().any(|b| {
                            let t = if b.kind() == "primary_constructor_base_type" {
                                b.child_by_field_name("type")
                            } else {
                                Some(b)
                            };
                            t.is_some_and(|t| {
                                text(t, &f.src).contains(&word)
                                    && matches!(self.ty_of(&f, t, 0), Ty::Class(ref k, _) if *k == c)
                            })
                        });
                        if names_c && let Some(d) = n.up().and_then(|d| self.cls_for(&f, d)) {
                            todo.push(d);
                        }
                        continue;
                    }
                    if matches!(
                        n.kind(),
                        "compilation_unit"
                            | "namespace_declaration"
                            | "file_scoped_namespace_declaration"
                            | "declaration_list"
                            | "preproc_if"
                            | "preproc_elif"
                            | "preproc_else"
                    ) || is_type(n)
                    {
                        stack.extend(kids(n));
                    }
                }
            }
        }
        out.sort();
        out.dedup();
        let out = Rc::new(out);
        self.hooked
            .borrow_mut()
            .insert(cls.0.key.clone(), out.clone());
        out
    }
}

/// The base types of a few types outside the project that arguments and extension
/// receivers often have.
fn ext_bases(n: &str) -> &'static [&'static str] {
    match n {
        "Type" | "FieldInfo" | "PropertyInfo" | "EventInfo" | "MethodBase" => &["MemberInfo"],
        "TypeInfo" => &["Type", "MemberInfo"],
        "MethodInfo" | "ConstructorInfo" => &["MethodBase", "MemberInfo"],
        "StringReader" | "StreamReader" => &["TextReader", "IDisposable"],
        "StringWriter" | "StreamWriter" => &["TextWriter", "IDisposable"],
        "MemoryStream" | "FileStream" | "BufferedStream" => &["Stream", "IDisposable"],
        _ => &[],
    }
}

fn is_interface_name(n: &str) -> bool {
    let mut c = n.chars();
    c.next() == Some('I') && c.next().is_some_and(char::is_uppercase)
}

/// `A.B<C>.D` → [`A`, `B`, `D`].
fn dotted_parts(t: &str) -> Vec<String> {
    let mut s = String::new();
    let mut depth = 0usize;
    for ch in t.chars() {
        match ch {
            '<' => depth += 1,
            '>' => depth = depth.saturating_sub(1),
            _ if depth == 0 && !ch.is_whitespace() => s.push(ch),
            _ => {}
        }
    }
    s.split('.')
        .filter(|p| !p.is_empty())
        .map(str::to_string)
        .collect()
}

fn subst(t: &Ty, env: &HashMap<String, Ty>) -> Ty {
    match t {
        Ty::Param(n, _) => env.get(n).cloned().unwrap_or_else(|| t.clone()),
        Ty::Class(c, a) => Ty::Class(c.clone(), a.iter().map(|x| subst(x, env)).collect()),
        Ty::Ext(n, a) => Ty::Ext(n.clone(), a.iter().map(|x| subst(x, env)).collect()),
        Ty::Array(x) => Ty::Array(Box::new(subst(x, env))),
        _ => t.clone(),
    }
}

/// The result of calling a value of delegate type `t` (`Func<A, B>` → `B`).
fn delegate_result(t: &Ty) -> Ty {
    match t {
        Ty::Ext(n, a) if n == "Func" => a.last().cloned().unwrap_or(Ty::Unknown),
        _ => Ty::Unknown,
    }
}

/// The receiver node of a call `x.M(…)` (None for `M(…)`).
fn call_receiver(call: Node) -> Option<Node> {
    let func = call.child_by_field_name("function")?;
    match func.kind() {
        "member_access_expression" => func
            .child_by_field_name("expression")
            .or_else(|| func.child(0)),
        "conditional_access_expression" => func.child_by_field_name("condition"),
        _ => None,
    }
}

/// The type arguments a call or member access writes (`M<A, B>(…)`: 2).
fn type_arg_count(at: Node) -> usize {
    let n = match at.kind() {
        "invocation_expression" => match at.child_by_field_name("function") {
            Some(f) => f,
            None => return 0,
        },
        _ => at,
    };
    let nm = match n.kind() {
        "member_access_expression" | "member_binding_expression" => n.child_by_field_name("name"),
        "conditional_access_expression" => kids(n)
            .into_iter()
            .rfind(|x| x.kind() == "member_binding_expression")
            .and_then(|b| b.child_by_field_name("name")),
        _ => Some(n),
    };
    nm.filter(|x| x.kind() == "generic_name")
        .and_then(|g| {
            kids(g)
                .into_iter()
                .find(|x| x.kind() == "type_argument_list")
        })
        .map_or(0, |l| kids(l).len())
}

/// A method with these type parameters can be called with `k` type arguments: as many,
/// or none when its parameters name every type parameter (they are inferred).
fn targs_ok(m: Node, src: &str, k: usize) -> bool {
    let tps = type_params(m, src);
    if k > 0 {
        return tps.len() == k;
    }
    if tps.is_empty() {
        return true;
    }
    let ps = params_node(m).map_or("", |p| text(p, src));
    tps.iter().all(|t| {
        ps.split(|c: char| !(c.is_alphanumeric() || c == '_'))
            .any(|w| w == t)
    })
}

/// `n` is inside the argument of `nameof(…)`.
fn in_nameof(n: Node, src: &str) -> bool {
    let mut cur = n.up();
    while let Some(a) = cur {
        if a.kind() == "argument_list"
            && let Some(call) = a.up().filter(|c| c.kind() == "invocation_expression")
            && call
                .child_by_field_name("function")
                .is_some_and(|f| f.kind() == "identifier" && text(f, src) == "nameof")
        {
            return true;
        }
        if a.kind().ends_with("_statement") || MEMBER_KINDS.contains(&a.kind()) {
            return false;
        }
        cur = a.up();
    }
    false
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum TKind {
    Method,
    Ctor,
    Prop,
}

struct Target {
    def: Def,
    cls: Cls,
    kind: TKind,
    /// The declaration's start byte (the class's for a type-line constructor target).
    start: usize,
    ar: Ar,
    /// An extension method (`ar` counts its `this` parameter).
    ext: bool,
    /// A constructor target with its own parameters (the type has several).
    ctor_specific: bool,
    /// The parameters (a method a call on a base type finds must have the same ones).
    params: Vec<(String, Ty, bool)>,
}

fn find_target(cx: &Cx, f: &Rc<CFile>, name: &str, at_line: usize) -> Option<Target> {
    let src = &f.src;
    let mut hits: Vec<(Target, bool)> = Vec::new();
    let mut stack = vec![f.tree.root_node()];
    while let Some(n) = stack.pop() {
        stack.extend(kids(n));
        let kind = n.kind();
        let tk = match kind {
            "method_declaration" | "local_function_statement" => TKind::Method,
            "constructor_declaration" => TKind::Ctor,
            "property_declaration" => TKind::Prop,
            "class_declaration" | "struct_declaration" | "record_declaration" => TKind::Ctor,
            _ => continue,
        };
        let Some(nm) = name_node(n) else { continue };
        if text(nm, src) != name {
            continue;
        }
        if kind == "constructor_declaration" && has_modifier(n, src, "static") {
            continue;
        }
        let cls_node = if is_type(n) {
            Some(n)
        } else {
            n.up().and_then(|p| enclosing_types(p).into_iter().next())
        };
        let Some(cls) = cls_node.and_then(|c| cx.cls_for(f, c)) else {
            continue;
        };
        let line = nm.start_position().row + 1;
        let ctor_specific = kind == "constructor_declaration"
            && cls
                .named(".ctor")
                .iter()
                .filter(|m| {
                    m.node()
                        .is_some_and(|x| !has_modifier(x, &m.file().src, "static"))
                })
                .count()
                > 1;
        let def = Def {
            path: f.path.clone(),
            line,
            impl_type: Some(cls.name().to_string()),
            in_trait: cls.is_interface(),
            trait_impl: None,
            has_self: !is_type(n) && !has_modifier(n, src, "static"),
            free: false,
            krate: String::new(),
            module: cls.0.ns.split('.').map(str::to_string).collect(),
            first_row: n.start_position().row,
            last_row: n.end_position().row,
        };
        let part = cls
            .0
            .parts
            .iter()
            .position(|(pf, _)| pf.path == f.path)
            .unwrap_or(0);
        let params = cx.param_types(&Mem {
            cls: cls.clone(),
            part,
            start: n.start_byte(),
        });
        hits.push((
            Target {
                def,
                cls,
                kind: tk,
                start: n.start_byte(),
                ar: arity(n),
                ext: is_ext(n, src),
                ctor_specific,
                params,
            },
            line == at_line,
        ));
    }
    if let Some(i) = hits.iter().position(|(_, exact)| *exact) {
        return Some(hits.swap_remove(i).0);
    }
    hits.into_iter()
        .filter(|(t, _)| t.def.first_row < at_line && at_line <= t.def.last_row + 1)
        .min_by_key(|(t, _)| t.def.last_row - t.def.first_row)
        .map(|x| x.0)
}

type Verdict3 = (Verdict, bool, Option<(String, usize)>);

/// Two parameter lists a method and its override or implementation can have: as many,
/// of the same types (a type parameter or an unknown type matches any).
fn same_params(a: &[(String, Ty, bool)], b: &[(String, Ty, bool)]) -> bool {
    fn same(x: &Ty, y: &Ty) -> bool {
        match (x, y) {
            (Ty::Unknown | Ty::Param(..), _) | (_, Ty::Unknown | Ty::Param(..)) => true,
            (Ty::Class(c, _), Ty::Class(d, _)) => c == d,
            (Ty::Ext(n, _), Ty::Ext(m, _)) | (Ty::Prim(n), Ty::Prim(m)) => n == m,
            (Ty::Array(x), Ty::Array(y)) => same(x, y),
            _ => false,
        }
    }
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.2 == y.2 && same(&x.1, &y.1))
}

/// The verdict on what a lookup found, for the target.
fn found_verdict(
    cx: &Cx,
    l: Lookup,
    t: &Target,
    argc: Option<usize>,
    name: &str,
) -> (Verdict, bool) {
    let other = (Verdict::Other, false);
    match l {
        Lookup::Found(ms, on) => {
            if ms.iter().any(|m| m.is(&t.def.path, t.start)) {
                let v = if ms.len() == 1 {
                    Verdict::This
                } else {
                    Verdict::Possible
                };
                return (v, false);
            }
            // A call on a base type or an interface: the target overrides or
            // implements what it finds.
            if let Some(k) = on
                && !ms.is_empty()
                && t.ar.ok(argc)
                && cx.is_ancestor(&k, &t.cls)
                && ms
                    .iter()
                    .any(|m| same_params(&cx.param_types(m), &t.params))
            {
                return (Verdict::Possible, true);
            }
            other
        }
        // A call the target cannot take (`Add(x)` for `Add(key, value)`) is another method.
        Lookup::Unsure if t.ar.ok(argc) || (t.ext && t.ar.ok(argc.map(|a| a + 1))) => {
            (Verdict::Possible, false)
        }
        Lookup::Unsure => other,
        Lookup::Inherited(ns)
            if t.ar.ok(argc)
                && cx
                    .ancestors(&t.cls)
                    .iter()
                    .any(|a| matches!(a, Ty::Ext(m, _) if ns.contains(m))) =>
        {
            (Verdict::Possible, false)
        }
        Lookup::Inherited(_) => other,
        Lookup::Ext(n) => {
            let base = cx
                .ancestors(&t.cls)
                .iter()
                .any(|a| matches!(a, Ty::Ext(m, _) if *m == n));
            if base && (n != "Object" || OBJECT_METHODS.contains(&name)) {
                (Verdict::Possible, true)
            } else {
                other
            }
        }
        Lookup::None => other,
    }
}

/// The node a member name is in: `M` itself, or `M<T>`.
fn name_unit(id: Node) -> Node {
    match id.up() {
        Some(p) if p.kind() == "generic_name" && p.named_child(0) == Some(id) => p,
        _ => id,
    }
}

/// The verdict on one occurrence `id` of the target's name, whether it is a call on a
/// base type (`dispatch`), and the caller to give the line instead of its member.
fn occurrence(cx: &Cx, f: &Rc<CFile>, id: Node, t: &Target, name: &str) -> Verdict3 {
    let other = (Verdict::Other, false, None);
    if in_nameof(id, &f.src) {
        return other;
    }
    match t.kind {
        TKind::Ctor => ctor_occurrence(cx, f, id, t).unwrap_or(other),
        TKind::Method => {
            let (v, d) = method_occurrence(cx, f, id, t, name);
            (v, d, None)
        }
        TKind::Prop => {
            let (v, d) = prop_occurrence(cx, f, id, t, name);
            (v, d, None)
        }
    }
}

/// The call whose function is `x`.
fn call_of(x: Node) -> Option<Node> {
    x.up().filter(|c| {
        c.kind() == "invocation_expression" && c.child_by_field_name("function") == Some(x)
    })
}

fn method_occurrence(cx: &Cx, f: &Rc<CFile>, id: Node, t: &Target, name: &str) -> (Verdict, bool) {
    let other = (Verdict::Other, false);
    let nn = name_unit(id);
    let Some(p) = nn.up() else { return other };
    let src = &f.src;
    match p.kind() {
        "invocation_expression" if p.child_by_field_name("function") == Some(nn) => {
            if cx.ident_type(f, nn, name, 0).is_some() {
                return other;
            }
            let args = call_args(p, src);
            let argc = args.as_ref().map(Vec::len);
            found_verdict(
                cx,
                cx.unqualified(f, p, name, args.as_deref()),
                t,
                argc,
                name,
            )
        }
        "member_access_expression" if p.child_by_field_name("name") == Some(nn) => {
            let Some(obj) = p.child_by_field_name("expression").or_else(|| p.child(0)) else {
                return other;
            };
            let recv = cx.recv_type(f, obj, 0);
            let call = call_of(p);
            if call.is_none() && !matches!(recv.recv(), Ty::Class(..) | Ty::Unknown) {
                return other;
            }
            let args = call.and_then(|c| call_args(c, src));
            let argc = args.as_ref().map(Vec::len);
            found_verdict(
                cx,
                cx.on_receiver(f, p, &recv, name, args.as_deref()),
                t,
                argc,
                name,
            )
        }
        "member_binding_expression" if p.child_by_field_name("name") == Some(nn) => {
            let Some(ca) = p
                .up()
                .filter(|x| x.kind() == "conditional_access_expression")
            else {
                return other;
            };
            let recv = ca
                .child_by_field_name("condition")
                .map_or(Ty::Unknown, |c| cx.expr_type(f, c, 0));
            let call = call_of(ca);
            if call.is_none() && !matches!(recv.recv(), Ty::Class(..) | Ty::Unknown) {
                return other;
            }
            let args = call.and_then(|c| call_args(c, src));
            let argc = args.as_ref().map(Vec::len);
            found_verdict(
                cx,
                cx.on_receiver(f, ca, &recv, name, args.as_deref()),
                t,
                argc,
                name,
            )
        }
        // A method group: `Action a = M;`, `Run(M)`, `x.E += M`.
        "argument"
        | "variable_declarator"
        | "assignment_expression"
        | "return_statement"
        | "arrow_expression_clause"
        | "cast_expression" => {
            if p.child_by_field_name("name") == Some(nn)
                || (p.kind() == "assignment_expression"
                    && p.child_by_field_name("left") == Some(nn))
                || cx.ident_type(f, nn, name, 0).is_some()
            {
                return other;
            }
            found_verdict(cx, cx.unqualified(f, nn, name, None), t, None, name)
        }
        _ => other,
    }
}

fn prop_occurrence(cx: &Cx, f: &Rc<CFile>, id: Node, t: &Target, name: &str) -> (Verdict, bool) {
    let other = (Verdict::Other, false);
    let Some(p) = id.up() else { return other };
    let on = |recv: Ty| -> (Verdict, bool) {
        match recv.recv() {
            Ty::Class(k, _) => match cx.value_member(&k, name) {
                Some(m) if m.is(&t.def.path, t.start) => (Verdict::This, false),
                Some(_) if cx.is_ancestor(&k, &t.cls) => (Verdict::Possible, true),
                _ => other,
            },
            Ty::Unknown => (Verdict::Possible, false),
            _ => other,
        }
    };
    match p.kind() {
        "member_access_expression" if p.child_by_field_name("name") == Some(id) => {
            let obj = p.child_by_field_name("expression").or_else(|| p.child(0));
            on(obj.map_or(Ty::Unknown, |o| cx.recv_type(f, o, 0)))
        }
        "member_binding_expression" if p.child_by_field_name("name") == Some(id) => {
            let recv = p
                .up()
                .and_then(|ca| ca.child_by_field_name("condition"))
                .map_or(Ty::Unknown, |c| cx.expr_type(f, c, 0));
            on(recv)
        }
        "assignment_expression"
            if p.child_by_field_name("left") == Some(id)
                && p.up().is_some_and(|i| i.kind() == "initializer_expression") =>
        {
            let created = p.up().and_then(|i| i.up()).filter(|c| {
                matches!(
                    c.kind(),
                    "object_creation_expression" | "implicit_object_creation_expression"
                )
            });
            on(created.map_or(Ty::Unknown, |c| cx.expr_type(f, c, 0)))
        }
        _ => {
            if p.child_by_field_name("name") == Some(id)
                || matches!(p.kind(), "argument" if p.child_by_field_name("name") == Some(id))
            {
                return other;
            }
            // A bare name: a local or parameter hides the property.
            let mut cur = id.up();
            while let Some(a) = cur {
                if MEMBER_KINDS.contains(&a.kind())
                    || a.kind() == "local_function_statement"
                    || a.kind() == "lambda_expression"
                {
                    if a.kind() == "lambda_expression" {
                        if cx.lambda_param(f, a, name, 0).is_some() {
                            return other;
                        }
                    } else if cx.param_named(f, a, name, 0).is_some()
                        || (MEMBER_KINDS.contains(&a.kind())
                            && cx.local_decl(f, a, id, name, 0).is_some())
                    {
                        return other;
                    }
                }
                if is_type(a) {
                    break;
                }
                cur = a.up();
            }
            for ty in enclosing_types(id) {
                let Some(cls) = cx.cls_for(f, ty) else {
                    continue;
                };
                if let Some(m) = cx.value_member(&cls, name) {
                    return if m.is(&t.def.path, t.start) {
                        (Verdict::This, false)
                    } else {
                        other
                    };
                }
            }
            other
        }
    }
}

fn ctor_occurrence(cx: &Cx, f: &Rc<CFile>, id: Node, t: &Target) -> Option<Verdict3> {
    let mut tn = id;
    while let Some(p) = tn.up() {
        match p.kind() {
            "generic_name" if p.named_child(0) == Some(tn) => tn = p,
            "qualified_name" if p.child_by_field_name("name") == Some(tn) => tn = p,
            _ => break,
        }
    }
    let a = tn.up()?;
    let is_target = |x: Node| matches!(cx.ty_of(f, x, 0), Ty::Class(ref c, _) if *c == t.cls);
    match a.kind() {
        "object_creation_expression" if a.child_by_field_name("type") == Some(tn) => {
            if !is_target(tn) {
                return None;
            }
            if !t.ctor_specific {
                return Some((Verdict::This, false, None));
            }
            let args = call_args(a, &f.src);
            let argc = args.as_ref().map(Vec::len);
            let ctors: Vec<Mem> = t
                .cls
                .named(".ctor")
                .into_iter()
                .filter(|m| {
                    m.node().is_some_and(|n| {
                        !has_modifier(n, &m.file().src, "static") && arity(n).ok(argc)
                    })
                })
                .collect();
            let ms = cx.fit(f, args.as_deref(), ctors, 0);
            if !ms.iter().any(|m| m.is(&t.def.path, t.start)) {
                return None;
            }
            Some((
                if ms.len() == 1 {
                    Verdict::This
                } else {
                    Verdict::Possible
                },
                false,
                None,
            ))
        }
        "base_list" | "primary_constructor_base_type" => {
            if t.cls.is_interface() || !is_target(tn) {
                return None;
            }
            let d = enclosing_types(a).into_iter().next()?;
            let dn = name_node(d)?;
            Some((
                Verdict::This,
                false,
                Some((text(dn, &f.src).to_string(), dn.start_position().row + 1)),
            ))
        }
        _ => None,
    }
}

/// The identifier nodes on 1-based `line` whose text is `name`.
fn ids_on_line<'t>(f: &'t CFile, line: usize, name: &str) -> Vec<Node<'t>> {
    let Some((start, row)) = f.line_text(line) else {
        return Vec::new();
    };
    if name.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut i = 0;
    while let Some(k) = row.cut(i..).find(name) {
        let s = i + k;
        let e = s + name.len();
        i = e;
        if word::word_before(row, s, &['@']) || word::word_at(row, e, &[]) {
            continue;
        }
        if let Some(n) = f
            .tree
            .root_node()
            .descendant_for_byte_range(start + s, start + e)
            && n.kind() == "identifier"
            && n.start_byte() == start + s
            && n.end_byte() == start + e
        {
            out.push(n);
        }
    }
    out
}

/// The `Add` calls of the collection initializers whose `new` is on 1-based `line`:
/// `new T { a, { k, v } }` calls `T.Add(a)` and `T.Add(k, v)`. An object initializer
/// (`new T { X = 1 }`) calls none.
fn initializer_adds(cx: &Cx, f: &Rc<CFile>, line: usize, t: &Target) -> Vec<(Verdict, bool)> {
    let Some((start, row)) = f.line_text(line) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut i = 0;
    while let Some(k) = row.cut(i..).find("new") {
        let s = i + k;
        let e = s + 3;
        i = e;
        if !word::whole(row, s, e, &['@']) {
            continue;
        }
        let Some(c) = f
            .tree
            .root_node()
            .descendant_for_byte_range(start + s, start + e)
            .and_then(|n| n.up())
            .filter(|c| {
                c.start_byte() == start + s
                    && matches!(
                        c.kind(),
                        "object_creation_expression" | "implicit_object_creation_expression"
                    )
            })
        else {
            continue;
        };
        let Some(init) = kids(c)
            .into_iter()
            .find(|x| x.kind() == "initializer_expression")
        else {
            continue;
        };
        let elems: Vec<Node> = kids(init)
            .into_iter()
            .filter(|x| !matches!(x.kind(), "assignment_expression" | "comment"))
            .collect();
        if elems.is_empty() {
            continue;
        }
        let ty = cx.expr_type(f, c, 0);
        for el in elems {
            let args: Vec<(Option<String>, Node)> = if el.kind() == "initializer_expression" {
                kids(el)
                    .into_iter()
                    .filter(|a| a.kind() != "comment")
                    .map(|a| (None, a))
                    .collect()
            } else {
                vec![(None, el)]
            };
            let argc = Some(args.len());
            out.push(found_verdict(
                cx,
                cx.on_receiver(f, c, &ty, "Add", Some(&args)),
                t,
                argc,
                "Add",
            ));
        }
    }
    out
}

/// The member a node is in, by the keys' rule: (name, line of the name, is a test).
fn member_of_node(chain: &[Node], src: &str) -> Option<(String, usize, bool)> {
    let n = *chain.first()?;
    let mut found: Option<(usize, Node, String, usize)> = None;
    for (k, &a) in chain.iter().enumerate() {
        let hit = match a.kind() {
            "local_function_statement"
            | "method_declaration"
            | "constructor_declaration"
            | "destructor_declaration"
            | "property_declaration"
            | "event_declaration" => {
                name_node(a).map(|nm| (text(nm, src).to_string(), nm.start_position().row + 1))
            }
            "indexer_declaration" => {
                let mut c = a.walk();
                let th = a.children(&mut c).find(|x| x.kind() == "this");
                Some(("this".to_string(), th.unwrap_or(a).start_position().row + 1))
            }
            "operator_declaration" => {
                let mut c = a.walk();
                let op = a
                    .children(&mut c)
                    .skip_while(|x| x.kind() != "operator")
                    .nth(1);
                Some((
                    format!("operator {}", op.map_or("", |o| text(o, src))),
                    a.start_position().row + 1,
                ))
            }
            "conversion_operator_declaration" => Some((
                format!(
                    "operator {}",
                    a.child_by_field_name("type").map_or("", |t| text(t, src))
                ),
                a.start_position().row + 1,
            )),
            k if TYPE_KINDS.contains(&k) => {
                name_node(a).map(|nm| (text(nm, src).to_string(), nm.start_position().row + 1))
            }
            _ => None,
        };
        if let Some((nm, line)) = hit {
            // The name of a declaration is not in it.
            if name_node(a) != Some(n) {
                found = Some((k, a, nm, line));
                break;
            }
        }
    }
    let (k, node, nm, line) = found?;
    let mut test = is_test_method(node, src);
    // A local function in a test is part of the test: only the test runs it.
    if node.kind() == "local_function_statement" {
        for &u in &chain[k + 1..] {
            if u.kind() == "method_declaration" {
                if is_test_method(u, src)
                    && let Some(un) = name_node(u)
                {
                    return Some((text(un, src).to_string(), un.start_position().row + 1, true));
                }
                break;
            }
        }
        test = false;
    }
    Some((nm, line, test))
}

/// [`Spec::enclosing_fns`] for one line: the member around the line's first `name` that
/// is not a declaration's own name.
fn enclosing_one(f: &CFile, name: &str, line: usize) -> LineFn {
    let ids = ids_on_line(f, line, name);
    let pick = ids
        .iter()
        .copied()
        .find(|n| {
            n.up().is_none_or(|p| {
                name_node(p) != Some(*n)
                    || p.kind() == "member_access_expression"
                    || p.kind() == "member_binding_expression"
            })
        })
        .or_else(|| ids.first().copied())
        .or_else(|| {
            let (start, row) = f.line_text(line)?;
            let col = row.len() - row.trim_start().len();
            f.tree
                .root_node()
                .descendant_for_byte_range(start + col, start + col)
        });
    let Some(n) = pick else {
        return LineFn::default();
    };
    match member_of_node(&up::up(f.tree.root_node(), n), &f.src) {
        Some((c, l, test)) => LineFn {
            caller: Some(c),
            caller_line: Some(l),
            caller_test: test,
            defines: None,
        },
        None => LineFn::default(),
    }
}

fn enclosing(cx: &Cx, name: &str, lines: &[(String, usize)]) -> Vec<LineFn> {
    lines
        .iter()
        .map(|(p, line)| match cx.file(p) {
            Some(f) => enclosing_one(&f, name, *line),
            None => LineFn::default(),
        })
        .collect()
}

/// The member or type whose name is on 1-based `line`.
fn decl_at(f: &CFile, line: usize) -> Option<Node<'_>> {
    let mut stack = vec![f.tree.root_node()];
    let mut best = None;
    while let Some(n) = stack.pop() {
        if n.start_position().row + 1 > line || n.end_position().row + 1 < line {
            continue;
        }
        if (FN_KINDS.contains(&n.kind()) || is_type(n))
            && name_node(n).is_some_and(|nm| nm.start_position().row + 1 == line)
        {
            best = Some(n);
        }
        stack.extend(kids(n));
    }
    best
}

/// [`Spec::setup_groups`] for a test class `cls`: bit `g` says an instance field
/// initializer or a constructor of `cls` or of a project base type names a word of
/// `groups[g]`.
fn setup_mask(cx: &Cx, cls: &Cls, groups: &[Vec<String>]) -> u64 {
    let mut ids: HashSet<&str> = HashSet::new();
    let chain = cx.chain(cls);
    for c in &chain {
        for (f, s) in &c.0.parts {
            let Some(body) = node_at(f, *s).and_then(|n| n.child_by_field_name("body")) else {
                continue;
            };
            for m in body_members(body) {
                let setup = match m.kind() {
                    "field_declaration" | "constructor_declaration" => {
                        !has_modifier(m, &f.src, "static")
                    }
                    _ => false,
                };
                if !setup {
                    continue;
                }
                let mut stack = vec![m];
                while let Some(n) = stack.pop() {
                    if n.kind() == "identifier" {
                        ids.insert(text(n, &f.src));
                    }
                    stack.extend(kids(n));
                }
            }
        }
    }
    let mut mask = 0u64;
    for (g, words) in groups.iter().enumerate() {
        if words.iter().any(|w| ids.contains(w.as_str())) {
            mask |= 1 << g;
        }
    }
    mask
}

/// Most runtime types [`dispatch_needs`] names; past it, any test may run the call.
const DISPATCH_TYPES: usize = 32;

/// An interface or an abstract type: no object has it as its runtime type.
fn is_abstract(c: &Cls) -> bool {
    c.is_interface()
        || c.0
            .parts
            .iter()
            .any(|(f, s)| node_at(f, *s).is_some_and(|n| has_modifier(n, &f.src, "abstract")))
}

/// [`Spec::dispatch_needs`]: a call through an interface or base type runs method `m`
/// of type X only on an object whose runtime type inherits it: X itself (not
/// abstract), or a concrete project type below X where no type between declares `m`
/// again with the same parameters. A test names such a type, or a member that creates
/// one ([`creators`]). None: one of them is a default the library creates itself.
fn dispatch_needs(cx: &Cx, callee_at: &str) -> Option<Vec<String>> {
    let (path, line) = parse_at(callee_at).ok()?;
    let f = cx.file(&path)?;
    let m = decl_at(&f, line)?;
    if m.kind() != "method_declaration" || has_modifier(m, &f.src, "static") {
        return None;
    }
    let name = text(name_node(m)?, &f.src).to_string();
    let ar = arity(m);
    let x = cx.cls_for(&f, enclosing_types(m.up()?).into_iter().next()?)?;
    if x.0.is_static {
        return None;
    }
    let mut runtime: Vec<Cls> = Vec::new();
    if !is_abstract(&x) {
        runtime.push(x.clone());
    }
    for d in cx.all_types().iter() {
        {
            if *d == x || is_abstract(d) || !cx.is_ancestor(&x, d) {
                continue;
            }
            let again = cx.chain(d).iter().take_while(|c| **c != x).any(|c| {
                c.named(&name).iter().any(|k| {
                    k.node()
                        .is_some_and(|k| k.kind() == "method_declaration" && arity(k) == ar)
                })
            });
            if !again {
                runtime.push(d.clone());
            }
            if runtime.len() > DISPATCH_TYPES {
                return None;
            }
        }
    }
    if runtime.is_empty() {
        return None;
    }
    let mut words = Vec::new();
    for r in &runtime {
        words.push(r.name().to_string());
        words.extend(creators(cx, r)?);
    }
    words.sort();
    words.dedup();
    Some(words)
}

/// Most names [`creators`] follows up from a runtime type; past it, any test may run
/// the call.
const CREATOR_WORDS: usize = 24;

/// The members of `r`'s project (the nearest directory up with a `.csproj`), outside
/// tests, that create `r` when they run: a method, a property or a static field that
/// names it in code (outside `r` itself), then the members that name those, up to
/// [`CREATOR_WORDS`] names. None: a constructor, an instance field or a type-level use
/// is on that chain (the library makes `r` by default: YamlDotNet's `Deserializer()`
/// builds a `NodeValueDeserializer` through `BuildValueDeserializer`).
fn creators(cx: &Cx, r: &Cls) -> Option<Vec<String>> {
    let (home, _) = r.0.parts.first()?;
    let mut dir = Path::new(&home.path).parent();
    let project = loop {
        let Some(d) = dir else { break String::new() };
        let csproj = crate::walk_order::read_dir(cx.root.join(d)).is_ok_and(|es| {
            es.flatten()
                .any(|e| e.path().extension().is_some_and(|x| x == "csproj"))
        });
        if csproj {
            break crate::index_path::slash(d);
        }
        dir = d.parent();
    };
    let mut names: Vec<String> = vec![r.name().to_string()];
    let mut next = 0;
    while next < names.len() {
        let name = names[next].clone();
        // `r`'s own body (`Instance = new R()`) is not a creation by someone else.
        let found = if next == 0 {
            cx.named_in(&project, &name, Some(r))?
        } else {
            cx.named_in(&project, &name, None)?
        };
        next += 1;
        for w in found.iter() {
            if !names.contains(w) {
                names.push(w.clone());
                if names.len() > CREATOR_WORDS {
                    return None;
                }
            }
        }
    }
    names.remove(0);
    Some(names)
}

/// A file of a test project (`YamlDotNet.Test/…`) or under a test directory.
fn test_path(p: &str) -> bool {
    let parts: Vec<&str> = p.split('/').collect();
    parts[..parts.len().saturating_sub(1)].iter().any(|d| {
        let l = d.to_ascii_lowercase();
        l == "test" || l == "tests" || l.ends_with(".test") || l.ends_with(".tests")
    }) || {
        let file = parts.last().copied().unwrap_or("");
        let stem = file.strip_suffix(".cs").unwrap_or(file);
        stem.ends_with("Test") || stem.ends_with("Tests")
    }
}

/// The tests walk's depth for C# (`Spec::walk_depth`).
const WALK_DEPTH: usize = 12;
/// The tests walk's function cap for C# (`Spec::walk_functions`).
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

fn unparen(n: Node) -> Node {
    if n.kind() == "parenthesized_expression"
        && let Some(x) = n.named_child(0)
    {
        return x;
    }
    n
}

fn is_statement(n: Node) -> bool {
    n.kind().ends_with("_statement") || n.kind() == "block"
}

/// The guard of a use: the innermost `if` / `while` / `for` / `foreach` condition,
/// `switch` case, `? :`, `&&` / `||` / `??` left side or `x?.` around it, the early
/// exits before it in each enclosing block (`if (C) return;` → `unless C`,
/// `ArgumentNullException.ThrowIfNull(x)` → `unless x == null`), and up to
/// [`OUTER_GUARDS`] conditions around the innermost one.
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
    let mut prev = n;
    let mut cur = n.up();
    while let Some(c) = cur {
        let full = cond.is_some() && outer.len() >= OUTER_GUARDS;
        match c.kind() {
            k if MEMBER_KINDS.contains(&k) || k == "local_function_statement" => break,
            _ if is_type(c) => break,
            "if_statement" | "conditional_expression" if !full => {
                if let Some(cn) = c.child_by_field_name("condition")
                    && cn != prev
                {
                    let els = if c.child_by_field_name("alternative") == Some(prev) {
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
                    && let Some(v) = c.child_by_field_name("right")
                {
                    push(
                        (row(v), format!("foreach {}", flat(v, src))),
                        &mut cond,
                        &mut outer,
                    );
                }
            }
            "switch_section" if cond.is_none() => {
                let labels: Vec<Node> = kids(c).into_iter().filter(|x| !is_statement(*x)).collect();
                if !labels.contains(&prev) {
                    let value = c
                        .up()
                        .and_then(|b| b.up())
                        .and_then(|s| s.child_by_field_name("value"))
                        .map(|v| flat(unparen(v), src))
                        .unwrap_or_default();
                    let pat = if labels.is_empty() {
                        "default".to_string()
                    } else {
                        labels
                            .iter()
                            .map(|l| flat(*l, src))
                            .collect::<Vec<_>>()
                            .join(", ")
                    };
                    cond = Some((row(c), format!("switch {value} => case {pat}")));
                }
            }
            "switch_expression_arm" if cond.is_none() => {
                let ks = kids(c);
                if ks.last() == Some(&prev) && ks.len() > 1 {
                    let value = c
                        .up()
                        .and_then(|s| s.named_child(0))
                        .map(|v| flat(unparen(v), src))
                        .unwrap_or_default();
                    let pat = ks[..ks.len() - 1]
                        .iter()
                        .map(|x| flat(*x, src))
                        .collect::<Vec<_>>()
                        .join(" ");
                    cond = Some((row(c), format!("switch {value} => case {pat}")));
                }
            }
            "binary_expression" if cond.is_none() => {
                let op = c.child_by_field_name("operator").map(|o| text(o, src));
                if let Some(op @ ("&&" | "||" | "??")) = op
                    && c.child_by_field_name("right") == Some(prev)
                    && let Some(left) = c.child_by_field_name("left")
                {
                    cond = Some((row(left), format!("{} {op}", flat(left, src))));
                }
            }
            "conditional_access_expression" if cond.is_none() => {
                if let Some(cn) = c.child_by_field_name("condition")
                    && cn != prev
                {
                    cond = Some((row(cn), format!("if {} != null", flat(cn, src))));
                }
            }
            "block" | "switch_section" => {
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
            _ => {}
        }
        prev = c;
        cur = c.up();
    }
    ((cond, exits), outer)
}

/// The guard an early exit before a line sets: `if (C) return;` → `unless C`
/// (`if (!C)` → `if C`); `ArgumentNullException.ThrowIfNull(x)` → `unless x == null`.
fn exit_guard(x: Node, src: &str) -> Option<Guard> {
    if x.kind() == "expression_statement"
        && let Some(call) = x
            .named_child(0)
            .filter(|e| e.kind() == "invocation_expression")
        && let Some(func) = call.child_by_field_name("function")
        && func.kind() == "member_access_expression"
        && func
            .child_by_field_name("name")
            .is_some_and(|n| text(n, src).starts_with("ThrowIf"))
    {
        let a = call_args(call, src)?.into_iter().next()?.1;
        let what = text(func.child_by_field_name("name")?, src);
        let g = match what {
            "ThrowIfNull" => format!("unless {} == null", flat(a, src)),
            _ => format!("unless {}", flat(call, src)),
        };
        return Some((x.start_position().row + 1, g));
    }
    if x.kind() != "if_statement" || x.child_by_field_name("alternative").is_some() {
        return None;
    }
    let body = x.child_by_field_name("consequence")?;
    let last = if body.kind() == "block" {
        kids(body).into_iter().rfind(|c| c.kind() != "comment")?
    } else {
        body
    };
    let exits = match last.kind() {
        "return_statement" | "continue_statement" | "break_statement" | "throw_statement" => true,
        "yield_statement" => text(last, src).contains("break"),
        _ => false,
    };
    if !exits {
        return None;
    }
    let c = unparen(x.child_by_field_name("condition")?);
    let g = if c.kind() == "prefix_unary_expression" && text(c, src).starts_with('!') {
        format!("if {}", flat(unparen(c.named_child(0)?), src))
    } else {
        format!("unless {}", flat(c, src))
    };
    Some((c.start_position().row + 1, g))
}

/// The names the member at 1-based `line` binds: parameters, locals, `foreach` and
/// `catch` variables, pattern variables, lambda parameters. A guard word that is one is
/// not a setting a test makes.
fn bound_names(f: &CFile, line: usize) -> HashSet<String> {
    let mut out = HashSet::new();
    let Some(m) = decl_at(f, line) else {
        return out;
    };
    let src = &f.src;
    let mut stack = vec![m];
    while let Some(n) = stack.pop() {
        match n.kind() {
            "parameter"
            | "variable_declarator"
            | "catch_declaration"
            | "declaration_pattern"
            | "declaration_expression"
            | "local_function_statement" => {
                if let Some(nm) = name_node(n)
                    && nm.kind() == "identifier"
                {
                    out.insert(text(nm, src).to_string());
                }
            }
            "parameter_list" if has_params(n) => {
                if let Some(nm) = name_node(n) {
                    out.insert(text(nm, src).to_string());
                }
            }
            "foreach_statement" => {
                if let Some(l) = n.child_by_field_name("left")
                    && l.kind() == "identifier"
                {
                    out.insert(text(l, src).to_string());
                }
            }
            "implicit_parameter" => {
                out.insert(text(n, src).to_string());
            }
            _ => {}
        }
        stack.extend(kids(n));
    }
    out
}

impl Spec for CSharpSpec {
    fn language(&self) -> Language {
        Language::CSharp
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
        table::CSHARP.bodies_name(root, lines, words)
    }

    fn bodies_name_groups(
        &self,
        root: &Path,
        lines: &[(String, usize)],
        groups: &[Vec<String>],
    ) -> Vec<u64> {
        table::CSHARP.bodies_name_groups(root, lines, groups)
    }

    fn setup_groups(
        &self,
        root: &Path,
        tests: &[(String, usize)],
        groups: &[Vec<String>],
    ) -> Vec<u64> {
        let cx = Cx::shared(root);
        let mut by_cls: HashMap<String, u64> = HashMap::new();
        tests
            .iter()
            .map(|(p, line)| {
                let Some(f) = cx.file(p) else { return 0 };
                let Some(cls) = decl_at(&f, *line)
                    .and_then(|m| enclosing_types(m.up()?).into_iter().next())
                    .and_then(|n| cx.cls_for(&f, n))
                else {
                    return 0;
                };
                *by_cls
                    .entry(cls.0.key.clone())
                    .or_insert_with(|| setup_mask(&cx, &cls, groups))
            })
            .collect()
    }

    fn walk_depth(&self) -> usize {
        WALK_DEPTH
    }

    /// A collection initializer (`new T { a, { k, v } }`) calls `T.Add` without naming it.
    fn implicit_words(&self, name: &str) -> &'static [&'static str] {
        if name == "Add" { &["new"] } else { &[] }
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

    /// A top-level type of the project only: a nested `Builder` names every test, and
    /// a type outside the project (`string`) is in every test file.
    fn type_words(&self, root: &Path, def_path: &str, impl_type: &str) -> Vec<String> {
        let cx = Cx::shared(root);
        let Some(f) = cx.file(def_path) else {
            return Vec::new();
        };
        let top = enclosing_top(&f, impl_type);
        match top.and_then(|n| cx.cls_for(&f, n)) {
            Some(c) if c.0.outer.is_none() => vec![impl_type.to_string()],
            _ => Vec::new(),
        }
    }

    fn guard_stop_words(&self) -> &'static [&'static str] {
        &[
            "if",
            "null",
            "this",
            "base",
            "else",
            "var",
            "new",
            "return",
            "throw",
            "true",
            "false",
            "is",
            "not",
            "and",
            "or",
            "default",
            "typeof",
            "nameof",
            "switch",
            "case",
            "foreach",
            "while",
            "for",
            "in",
            "out",
            "ref",
            "Count",
            "Length",
            "Any",
            "Contains",
            "ContainsKey",
            "TryGetValue",
            "IsNullOrEmpty",
            "IsNullOrWhiteSpace",
            "Equals",
            "ToString",
            "GetType",
            "HasValue",
            "Value",
            "string",
            "String",
            "int",
            "bool",
            "char",
            "object",
            "Type",
            "Empty",
            "Key",
            "Keys",
            "Values",
            "First",
            "Last",
            "StartsWith",
            "EndsWith",
            "ArgumentNullException",
            "ThrowIfNull",
        ]
    }

    fn dispatch_needs(&self, root: &Path, callee_at: &str) -> Option<Vec<String>> {
        dispatch_needs(&Cx::shared(root), callee_at)
    }

    fn hook_tests(&self, root: &Path, path: &str, line: usize) -> Option<Vec<(String, usize)>> {
        let cx = Cx::shared(root);
        let f = cx.file(path)?;
        let m = decl_at(&f, line)?;
        let cls_node = match m.kind() {
            "constructor_declaration" if !has_modifier(m, &f.src, "static") => {
                enclosing_types(m.up()?).into_iter().next()?
            }
            "class_declaration" | "record_declaration" => m,
            "method_declaration" => {
                let attrs = attributes(m, &f.src);
                if attrs.iter().any(|a| ALL_HOOKS.contains(&a.as_str())) {
                    return Some(Vec::new());
                }
                if !attrs.iter().any(|a| EACH_HOOKS.contains(&a.as_str())) {
                    return None;
                }
                enclosing_types(m.up()?).into_iter().next()?
            }
            _ => return None,
        };
        let cls = cx.cls_for(&f, cls_node)?;
        let tests = cx.hooked_tests(&cls);
        (!tests.is_empty()).then(|| tests.to_vec())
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
            bail!("at: no method, constructor or property `{name}` is defined at {at}");
        };
        let cs: Vec<(String, usize)> = lines.iter().filter(|(p, _)| is_cs(p)).cloned().collect();
        let fns = enclosing(&cx, name, &cs);
        let fn_of: HashMap<&(String, usize), &LineFn> = cs.iter().zip(fns.iter()).collect();
        let mut out = Vec::new();
        for l in lines {
            let (p, line) = l;
            if *p == target.def.path && *line == target.def.line {
                continue;
            }
            let f = is_cs(p).then(|| cx.file(p)).flatten();
            let mut verdict = Verdict::Other;
            let mut dispatch = false;
            let mut caller_as: Option<(String, usize)> = None;
            if let Some(f) = &f {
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
                if target.kind == TKind::Method && name == "Add" {
                    for (v, d) in initializer_adds(&cx, f, *line, &target) {
                        if v > verdict {
                            verdict = v;
                            dispatch = d;
                        } else if v == verdict {
                            dispatch &= d;
                        }
                    }
                }
            }
            let mut lf = fn_of.get(l).copied().cloned().unwrap_or_default();
            if let Some((c, cl)) = caller_as {
                lf.caller = Some(c);
                lf.caller_line = Some(cl);
                lf.caller_test = false;
            }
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

/// The type declaration named `name` in a file (the outermost one).
fn enclosing_top<'t>(f: &'t CFile, name: &str) -> Option<Node<'t>> {
    let mut stack = vec![f.tree.root_node()];
    let mut out = Vec::new();
    while let Some(n) = stack.pop() {
        if is_type(n) && name_node(n).is_some_and(|x| text(x, &f.src) == name) {
            out.push(n);
        }
        stack.extend(kids(n));
    }
    out.into_iter().min_by_key(|n| enclosing_types(*n).len())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A wide letter is part of a type name (C# names take any letter); the scan read
    /// bytes, and `class 中X` declared `X`.
    #[test]
    fn declared_names_read_wide_letters() {
        let src =
            "class 中X {}\nrecord struct Y中 {}\n/* class Z */ interface I1 {}\nclass _é {}\n";
        assert_eq!(declared_names(src), ["中X", "Y中", "I1", "_é"]);
    }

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
                if crate::bind::rust::names_word(l, name) {
                    lines.push((p.to_string(), i + 1));
                }
            }
        }
        let b = CSHARP.bind(dir, at, name, &lines, &|_| Vec::new()).unwrap();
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

    const NODE: &str = "namespace A;\n\
public abstract class Node : INode\n\
{\n\
    public virtual int Size() => 0;\n\
    public int Size(int extra, int more = 1) => extra;\n\
}\n\
public interface INode { int Size(); }\n";
    const ELEMENT: &str = "namespace A\n\
{\n\
    public partial class Element : Node\n\
    {\n\
        public override int Size() => 1;\n\
        public Element First { get; } = null;\n\
    }\n\
    public partial class Element\n\
    {\n\
        public Element Next() => this;\n\
        void Own() { Size(); this.Size(); }\n\
    }\n\
}\n";
    const USE: &str = "using A;\n\
using System.Collections.Generic;\n\
namespace B;\n\
class Use\n\
{\n\
    private Element field;\n\
    void Run(Element e, Node n, INode i, List<Element> els, string s, object o)\n\
    {\n\
        n.Size();\n\
        n.Size(1);\n\
        n.Size(extra: 1, more: 2);\n\
        i.Size();\n\
        var v = new Element();\n\
        v.Size();\n\
        foreach (var x in els) { x.Size(); }\n\
        ((Node)o).Size(2);\n\
        (o as Node)?.Size();\n\
        if (o is Node m) { m.Size(); }\n\
        Element t = new();\n\
        field.Next().First.Size();\n\
        unknown.Size();\n\
        nameof(Node.Size);\n\
    }\n\
}\n";

    #[test]
    fn a_method_is_used_through_typed_receivers_and_overloads() {
        let files = [
            ("src/A/Node.cs", NODE),
            ("src/A/Element.cs", ELEMENT),
            ("src/B/Use.cs", USE),
        ];
        let u = "src/B/Use.cs";
        // The one-argument overload.
        let v = bind_in(&files, "src/A/Node.cs:5", "Size");
        assert_eq!(of(&v, Verdict::This), vec![at(u, 10), at(u, 11), at(u, 16)]);
        // The virtual method: calls on `Node`; `Element` overrides it.
        let v = bind_in(&files, "src/A/Node.cs:4", "Size");
        assert_eq!(of(&v, Verdict::This), vec![at(u, 9), at(u, 17), at(u, 18)]);
        // The override: `Element` receivers; `Node` and `INode` calls dispatch to it.
        let v = bind_in(&files, "src/A/Element.cs:5", "Size");
        assert_eq!(
            of(&v, Verdict::This),
            vec![at("src/A/Element.cs", 11), at(u, 14), at(u, 15), at(u, 20)]
        );
        let poss: Vec<_> = v
            .iter()
            .filter(|x| x.2 == Verdict::Possible)
            .map(|x| (x.1, x.3))
            .collect();
        assert_eq!(
            poss,
            vec![(9, true), (12, true), (17, true), (18, true), (21, false)]
        );
        assert!(of(&v, Verdict::Other).contains(&at(u, 22)));
    }

    #[test]
    fn an_extension_method_is_chosen_by_its_receiver() {
        let ext = "using System.Collections.Generic;\n\
namespace A.Ext;\n\
public static class Exts\n\
{\n\
    public static int Go(this object o) => 0;\n\
    public static int Go(this IEnumerable<int> xs) => 1;\n\
    public static int Go(this string s, int n) => 2;\n\
}\n";
        let k = "namespace A;\n\
public class K { public int Go() => 3; }\n\
public class J { }\n";
        let u = "using System.Collections.Generic;\n\
using A;\n\
using A.Ext;\n\
class U\n\
{\n\
    void Run(J j, K k, List<int> xs, string s)\n\
    {\n\
        j.Go();\n\
        k.Go();\n\
        xs.Go();\n\
        s.Go(1);\n\
        Exts.Go(j);\n\
    }\n\
}\n";
        let files = [("A/Exts.cs", ext), ("A/K.cs", k), ("U.cs", u)];
        let v = bind_in(&files, "A/Exts.cs:5", "Go");
        assert_eq!(of(&v, Verdict::This), vec![at("U.cs", 8), at("U.cs", 12)]);
        let v = bind_in(&files, "A/Exts.cs:6", "Go");
        assert_eq!(of(&v, Verdict::This), vec![at("U.cs", 10)]);
        let v = bind_in(&files, "A/Exts.cs:7", "Go");
        assert_eq!(of(&v, Verdict::This), vec![at("U.cs", 11)]);
        // An instance method wins over an extension.
        let v = bind_in(&files, "A/K.cs:2", "Go");
        assert_eq!(of(&v, Verdict::This), vec![at("U.cs", 9)]);
    }

    #[test]
    fn a_test_class_constructor_runs_for_each_of_its_tests() {
        let dir = tempfile::tempdir().unwrap();
        let base = "namespace T;\n\
public class Helper\n\
{\n\
    public Helper() { Build(); }\n\
    void Build() { }\n\
}\n";
        let t = "using Xunit;\n\
namespace T;\n\
public class ATests : Helper\n\
{\n\
    public ATests() { }\n\
    [Fact]\n\
    public void One() { }\n\
    [Theory]\n\
    [InlineData(1)]\n\
    public void Two(int x) { }\n\
    public void NotATest() { }\n\
}\n";
        write(
            dir.path(),
            &[("T.Test/Helper.cs", base), ("T.Test/ATests.cs", t)],
        );
        let want = Some(vec![("One".to_string(), 7), ("Two".to_string(), 10)]);
        assert_eq!(CSHARP.hook_tests(dir.path(), "T.Test/ATests.cs", 5), want);
        assert_eq!(CSHARP.hook_tests(dir.path(), "T.Test/Helper.cs", 4), want);
        assert_eq!(CSHARP.hook_tests(dir.path(), "T.Test/ATests.cs", 7), None);
        assert_eq!(CSHARP.hook_tests(dir.path(), "T.Test/Helper.cs", 5), None);
    }

    #[test]
    fn nunit_and_mstest_hooks_run_for_each_test_of_their_class() {
        let dir = tempfile::tempdir().unwrap();
        let base = "using NUnit.Framework;\n\
namespace T;\n\
public class Fixture\n\
{\n\
    [SetUp]\n\
    public void Init() { }\n\
    [OneTimeSetUp]\n\
    public void Once() { }\n\
    public void Helper() { }\n\
}\n";
        let t = "using NUnit.Framework;\n\
namespace T;\n\
public class ATests : Fixture\n\
{\n\
    [TearDown]\n\
    public void Done() { }\n\
    [Test]\n\
    public void One() { }\n\
    [TestCase(1)]\n\
    public void Two(int x) { }\n\
}\n";
        let ms = "using Microsoft.VisualStudio.TestTools.UnitTesting;\n\
namespace T;\n\
[TestClass]\n\
public class BTests\n\
{\n\
    [TestInitialize]\n\
    public void Init() { }\n\
    [ClassInitialize]\n\
    public static void Once(TestContext c) { }\n\
    [TestMethod]\n\
    public void Three() { }\n\
}\n";
        write(
            dir.path(),
            &[
                ("T.Test/Fixture.cs", base),
                ("T.Test/ATests.cs", t),
                ("T.Test/BTests.cs", ms),
            ],
        );
        let a = Some(vec![("One".to_string(), 8), ("Two".to_string(), 10)]);
        // A base class's `[SetUp]` runs for a subclass's tests.
        assert_eq!(CSHARP.hook_tests(dir.path(), "T.Test/Fixture.cs", 6), a);
        assert_eq!(CSHARP.hook_tests(dir.path(), "T.Test/ATests.cs", 6), a);
        assert_eq!(
            CSHARP.hook_tests(dir.path(), "T.Test/BTests.cs", 7),
            Some(vec![("Three".to_string(), 11)])
        );
        // Once per class: no one test.
        assert_eq!(
            CSHARP.hook_tests(dir.path(), "T.Test/Fixture.cs", 8),
            Some(vec![])
        );
        assert_eq!(
            CSHARP.hook_tests(dir.path(), "T.Test/BTests.cs", 9),
            Some(vec![])
        );
        // Not a hook.
        assert_eq!(CSHARP.hook_tests(dir.path(), "T.Test/Fixture.cs", 9), None);
        assert_eq!(CSHARP.hook_tests(dir.path(), "T.Test/ATests.cs", 8), None);
    }

    #[test]
    fn an_edit_is_seen_by_the_next_bind() {
        let dir = tempfile::tempdir().unwrap();
        let k = "namespace A;\npublic class K { public void Go() { } }\n";
        let u1 = "using A;\nclass U { void R(K k) { k.Go(); } }\n";
        let u2 = "using A;\nclass U { void R(object k) { k.Go(); } }\n";
        write(dir.path(), &[("K.cs", k), ("U.cs", u1)]);
        let v = bind_at(dir.path(), &[("K.cs", k), ("U.cs", u1)], "K.cs:2", "Go");
        assert_eq!(of(&v, Verdict::This), vec![at("U.cs", 2)]);
        // A new size and mtime: the kept `Cx` is dropped once its stamps are checked.
        std::thread::sleep(std::time::Duration::from_millis(20));
        write(dir.path(), &[("U.cs", u2)]);
        SHARED.with(|s| {
            if let Some(cx) = s.borrow().as_ref() {
                cx.checked.set(std::time::Instant::now() - 2 * RECHECK);
            }
        });
        let v = bind_at(dir.path(), &[("K.cs", k), ("U.cs", u2)], "K.cs:2", "Go");
        assert_eq!(of(&v, Verdict::This), Vec::<(String, usize)>::new());
    }

    #[test]
    fn the_caller_is_the_member_around_the_use() {
        let dir = tempfile::tempdir().unwrap();
        let src = "class C\n\
{\n\
    int f = Go();\n\
    int P => Go();\n\
    int this[int i] => Go();\n\
    C() { Go(); }\n\
    int Go() => 1;\n\
    void M() { int L() => Go(); }\n\
}\n";
        write(dir.path(), &[("C.cs", src)]);
        let lines: Vec<(String, usize)> = [3, 4, 5, 6, 8]
            .iter()
            .map(|&l| ("C.cs".to_string(), l))
            .collect();
        let got: Vec<Option<String>> = CSHARP
            .enclosing_fns(dir.path(), "Go", &lines)
            .into_iter()
            .map(|l| l.caller)
            .collect();
        let want: Vec<Option<String>> = ["C", "P", "this", "C", "L"]
            .iter()
            .map(|s| Some(s.to_string()))
            .collect();
        assert_eq!(got, want);
    }

    #[test]
    fn a_call_through_a_base_type_needs_a_test_to_name_a_type_that_inherits_it() {
        let dir = tempfile::tempdir().unwrap();
        let base = "namespace T;\n\
public interface IFactory { void Done(object v); }\n\
public abstract class FactoryBase : IFactory\n\
{\n\
    public virtual void Done(object v) { }\n\
}\n\
public class DefaultFactory : FactoryBase\n\
{\n\
    public override void Done(object v) { }\n\
}\n\
public class LambdaFactory : FactoryBase { }\n\
public sealed class Sub : LambdaFactory { }\n";
        let builder = "namespace T;\n\
public class Builder\n\
{\n\
    IFactory f;\n\
    public Builder() { f = MakeDefault(); }\n\
    IFactory MakeDefault() { return new DefaultFactory(); }\n\
    // LambdaFactory in a comment is not a creation.\n\
    public Builder WithFactory() { f = new LambdaFactory(); return this; }\n\
}\n";
        let t = "namespace T;\n\
public class ATests { public void One() { new Sub(); } }\n";
        write(
            dir.path(),
            &[
                ("T/T.csproj", "<Project />\n"),
                ("T/Factory.cs", base),
                ("T/Builder.cs", builder),
                ("T.Test/ATests.cs", t),
            ],
        );
        // `FactoryBase.Done` runs for a `LambdaFactory` or a `Sub` (not `DefaultFactory`,
        // which declares `Done` again); the library creates one only in `WithFactory`.
        let want = ["LambdaFactory", "Sub", "WithFactory"]
            .map(String::from)
            .to_vec();
        assert_eq!(
            CSHARP.dispatch_needs(dir.path(), "T/Factory.cs:5"),
            Some(want)
        );
        // `DefaultFactory` is a default: the constructor makes one through `MakeDefault`.
        assert_eq!(CSHARP.dispatch_needs(dir.path(), "T/Factory.cs:9"), None);
        // Every type below `IFactory` declares `Done` again on the way, and `Builder` is
        // not a method.
        assert_eq!(CSHARP.dispatch_needs(dir.path(), "T/Factory.cs:2"), None);
        assert_eq!(CSHARP.dispatch_needs(dir.path(), "T/Builder.cs:2"), None);
    }

    #[test]
    fn collection_initializers_call_add() {
        // `Helpers.Dict` inside `namespace Lib.Model` is `Lib.Helpers.Dict`.
        let dict = "namespace Lib.Helpers\n\
{\n\
    public class Dict<K, V>\n\
    {\n\
        public void Add(K key, V value) { }\n\
        public void Add(K key) { }\n\
        public int X { get; set; }\n\
    }\n\
}\n";
        let model = "namespace Lib.Model\n\
{\n\
    public class Node\n\
    {\n\
        private readonly Helpers.Dict<int, string> d = new();\n\
        public void Load() { d.Add(1, \"a\"); }\n\
    }\n\
}\n";
        let t = "using Lib.Helpers;\n\
namespace T;\n\
public class DTests\n\
{\n\
    public void Pairs()\n\
    {\n\
        var d = new Dict<int, string>\n\
        {\n\
            { 3, \"x\" },\n\
        };\n\
    }\n\
    public void Keys() { var d = new Dict<int, string>() { 1, 2 }; }\n\
    public void Props() { var d = new Dict<int, string> { X = 1 }; }\n\
    public void Lists() { var l = new System.Collections.Generic.List<int> { 1 }; }\n\
}\n";
        let files = [
            ("Lib/Dict.cs", dict),
            ("Lib/Node.cs", model),
            ("T/DTests.cs", t),
        ];
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), &files);
        let mut lines = Vec::new();
        for (p, src) in &files {
            for (i, l) in src.lines().enumerate() {
                if crate::bind::rust::names_word(l, "Add")
                    || crate::bind::rust::names_word(l, "new")
                {
                    lines.push((p.to_string(), i + 1));
                }
            }
        }
        let verdicts = |at: &str| -> Vec<(String, usize, Verdict)> {
            CSHARP
                .bind(dir.path(), at, "Add", &lines, &|_| Vec::new())
                .unwrap()
                .lines
                .into_iter()
                .filter(|l| l.verdict != Verdict::Other)
                .map(|l| (l.path, l.line, l.verdict))
                .collect()
        };
        let this = |p: &str, l: usize| (p.to_string(), l, Verdict::This);
        assert_eq!(
            verdicts("Lib/Dict.cs:5"),
            vec![this("Lib/Node.cs", 6), this("T/DTests.cs", 7)]
        );
        assert_eq!(verdicts("Lib/Dict.cs:6"), vec![this("T/DTests.cs", 12)]);
    }

    #[test]
    fn foreach_over_a_generic_project_dictionary() {
        // The element of `Map<Item, Item>` is `KeyValuePair<Item, Item>`, through the base
        // interface's type parameters.
        let files = [
            (
                "A/Map.cs",
                "using System.Collections.Generic;\n\
namespace A;\n\
public interface IMap<TKey, TValue> : IDictionary<TKey, TValue> { }\n\
public class Map<TKey, TValue> : IMap<TKey, TValue> { }\n\
public class Item { public void Run() { } }\n",
            ),
            (
                "A/Use.cs",
                "namespace A;\n\
public class Use\n\
{\n\
    Map<Item, Item> items;\n\
    void Each() { foreach (var e in items) { e.Key.Run(); e.Value.Run(); } }\n\
}\n",
            ),
        ];
        let v = bind_in(&files, "A/Map.cs:5", "Run");
        assert_eq!(of(&v, Verdict::This), vec![at("A/Use.cs", 5)]);
    }
}
