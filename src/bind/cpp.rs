//! The C++ spec: L1 from the C++ table, L2 (`--at`: the uses of one function or
//! method) from C++'s own name rules, L3 (the tests walk) with C++ guards and gtest
//! fixture hooks (`.context/MULTI_LANGUAGE_PLAN.md`, step 6g).
//!
//! A use is the one the compiler would resolve:
//! - `x.m(…)`, `x->m(…)`: `x`'s type is read from what is written (a local's,
//!   parameter's or field's declared type, `auto x = new T(…)` / `T(…)` /
//!   `std::make_unique<T>(…)` / a cast, a method's return type, `this`, `a[i]` and a
//!   range-`for` over an array or a container, smart pointers). The method is looked up
//!   in that class, then its bases; among same-name methods, by the number of
//!   arguments. A call on a base whose method is `virtual`: `possible`, with `dispatch`.
//!   An unknown type: a use when no other class declares the name, else `possible`.
//! - `m(…)` in a method (inline, out of line, or a gtest `TEST_F` body: the fixture's
//!   method): the class and its bases first, then the enclosing classes. Else a free
//!   function: the one in the innermost enclosing namespace that declares one (an
//!   anonymous namespace and `static` are their file's own; `using namespace`), by the
//!   number of arguments.
//! - `K::m`, `ns::f`: the class `K` (no dispatch) or the namespace `ns`.
//! - A prototype of the target (in its class, or a free one): a use that calls nothing
//!   (`import`).
//! - Never: another function's definition, a field, a local or parameter named `m`
//!   and the uses in its scope, a member of another class.
//!
//! Classes are found by name through the index (`Spec::type_def_pattern`), and known by
//! their qualified name (`leveldb::TableBuilder::Rep`).

use crate::bind::cut::Cut;
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::{Duration, Instant};

use super::up::{Climb, Indexed, ParseIndexed};
use anyhow::{Result, bail};
use tree_sitter::{Node, Parser};

use super::Spec;
use super::model::*;
use super::table;
use super::word;
use crate::models::Language;

pub(crate) struct CppSpec;
pub(crate) static CPP: CppSpec = CppSpec;

/// The deepest expression or type the resolver follows.
const DEPTH: usize = 24;
/// Most ancestors kept per class.
const ANCESTORS: usize = 32;
/// Most files a cached [`Cx`] keeps before the next call starts a new one.
const CX_FILES: usize = 4000;
/// How long the class caches of a [`Cx`] are kept: one `--at` or one walk.
const CACHE_TTL: Duration = Duration::from_secs(5);
/// Two-type templates: `pair` (`.first`, `.second`) and the maps (a loop gives pairs).
const PAIRS: &[&str] = &[
    "pair",
    "map",
    "unordered_map",
    "multimap",
    "unordered_multimap",
    "flat_map",
];
/// The tests walk's depth for C++ (`Spec::walk_depth`). leveldb's tests reach
/// `BlockBuilder::Reset` through 9 callers (`DBTest` → `Open` → `Recover` → … →
/// `WriteBlock`); the default 8 stopped short of them.
const WALK_DEPTH: usize = 12;
/// The tests walk's function cap for C++ (`Spec::walk_functions`).
const WALK_FUNCTIONS: usize = 900;

/// Templates whose objects act as their first argument (`p->m()` on a
/// `std::unique_ptr<T>` calls `T::m`).
const SMART: &[&str] = &[
    "unique_ptr",
    "shared_ptr",
    "weak_ptr",
    "optional",
    "atomic",
    "reference_wrapper",
    "scoped_refptr",
    "NoDestructor",
];
/// Templates whose elements are their first argument (`v[i]`, `for (x : v)`).
const SEQ: &[&str] = &[
    "vector",
    "deque",
    "list",
    "array",
    "set",
    "unordered_set",
    "multiset",
    "span",
    "initializer_list",
    "forward_list",
];
/// gtest macros whose first argument is the fixture class the body is a method of.
const FIXTURE_TESTS: &[&str] = &["TEST_F", "TEST_P", "TYPED_TEST", "TYPED_TEST_P"];
/// gtest's base classes for fixtures.
const GTEST_BASES: &[&str] = &["Test", "TestWithParam", "WithParamInterface"];

fn text<'s>(n: Node, src: &'s str) -> &'s str {
    src.cut(n.byte_range())
}

fn kids(n: Node) -> Vec<Node> {
    let mut c = n.walk();
    n.named_children(&mut c).collect()
}

fn is_class_node(n: Node) -> bool {
    matches!(
        n.kind(),
        "class_specifier" | "struct_specifier" | "union_specifier"
    )
}

fn is_header(p: &str) -> bool {
    let ext = p.rsplit_once('.').map_or("", |(_, e)| e);
    matches!(
        ext,
        "h" | "hh" | "hpp" | "hxx" | "inc" | "inl" | "ipp" | "tcc"
    ) || !p.contains('.')
}

/// One parsed file (C++ or C: both through tree-sitter-cpp, export macros blanked).
struct PFile {
    path: String,
    src: String,
    tree: Indexed,
    stamp: (u64, u128),
    /// The byte where each line starts.
    starts: Vec<usize>,
    /// The type aliases the file declares (`typedef T Name;`, `using Name = T;`): name
    /// → (the byte range of the class body it is in, if any; the byte range of `T`).
    /// Read on first use.
    aliases: std::cell::OnceCell<HashMap<String, Vec<AliasAt>>>,
}

/// One alias: the class body it is declared in (None: a namespace), and its type.
type AliasAt = (Option<(usize, usize)>, (usize, usize));

impl PFile {
    fn line_of(&self, n: Node) -> usize {
        n.start_position().row + 1
    }

    /// The type `name` aliases where byte `at` is: an alias in a class body around
    /// `at` (C++ looks in the class first), else one in a namespace.
    fn alias(&self, name: &str, at: usize) -> Option<Node<'_>> {
        let map = self.aliases.get_or_init(|| {
            let mut out: HashMap<String, Vec<AliasAt>> = HashMap::new();
            let mut stack = vec![self.tree.root_node()];
            while let Some(n) = stack.pop() {
                let mut found: Vec<(String, (usize, usize))> = Vec::new();
                match n.kind() {
                    "type_definition" => {
                        if let Some(t) = n.child_by_field_name("type") {
                            let mut c = n.walk();
                            for d in n.children_by_field_name("declarator", &mut c) {
                                if d.kind() == "type_identifier" {
                                    found.push((
                                        text(d, &self.src).to_string(),
                                        (t.start_byte(), t.end_byte()),
                                    ));
                                }
                            }
                        }
                    }
                    "alias_declaration" => {
                        if let (Some(nm), Some(t)) =
                            (n.child_by_field_name("name"), n.child_by_field_name("type"))
                        {
                            found.push((
                                text(nm, &self.src).to_string(),
                                (t.start_byte(), t.end_byte()),
                            ));
                        }
                    }
                    // Not inside a function body: a local alias is its own.
                    "compound_statement" => continue,
                    _ => {}
                }
                for (name, ty) in found {
                    let scope = class_around(n).map(|c| (c.start_byte(), c.end_byte()));
                    out.entry(name).or_default().push((scope, ty));
                }
                stack.extend(kids(n));
            }
            out
        });
        let all = map.get(name)?;
        let inside = all
            .iter()
            .filter(|(sc, _)| sc.is_some_and(|(a, b)| a <= at && at < b))
            .min_by_key(|(sc, _)| sc.map_or(usize::MAX, |(a, b)| b - a));
        let &(_, (a, b)) = inside.or_else(|| all.iter().find(|(sc, _)| sc.is_none()))?;
        self.tree.root_node().descendant_for_byte_range(a, b)
    }
}

/// A class definition (with a body), known by its qualified name.
#[derive(Clone, Debug)]
struct ClassRef {
    key: String,
    name: String,
    path: String,
    /// The class specifier's first byte.
    byte: usize,
}

impl PartialEq for ClassRef {
    fn eq(&self, o: &Self) -> bool {
        self.key == o.key
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum MemKind {
    Method,
    Field,
    /// A nested type, a `using` alias, an enumerator: hides the name, calls nothing.
    Other,
}

/// One member of a class.
#[derive(Clone, Debug)]
struct Member {
    kind: MemKind,
    is_static: bool,
    is_virtual: bool,
    /// Parameters: (without a default, at most; `usize::MAX`: variadic).
    arity: (usize, usize),
    path: String,
    /// The declaration's byte range (`field_declaration`, `function_definition`, …).
    decl: (usize, usize),
    /// The declarator's byte range (arrays and pointers of a field).
    declarator: (usize, usize),
}

/// What a class declares, by name.
#[derive(Default)]
struct Members {
    by_name: HashMap<String, Vec<Member>>,
}

/// The type of an expression.
#[derive(Clone, Debug)]
enum Ty {
    Unknown,
    /// A type outside the project (`std::string`, `int`).
    External,
    /// The project classes the name resolves to (more than one: ambiguous).
    Class(Vec<ClassRef>),
    /// An array or a container of the element type.
    Seq(Box<Ty>),
    /// `std::pair<A, B>` (`.first`, `.second`).
    Pair(Box<Ty>, Box<Ty>),
    /// `std::map<K, V>` and the like: a loop gives `Pair(K, V)`, `m[k]` gives `V`.
    Map(Box<Ty>, Box<Ty>),
}

#[derive(Default)]
struct Caches {
    made: Option<Instant>,
    named: HashMap<String, Rc<Vec<ClassRef>>>,
    members: HashMap<String, Rc<Members>>,
    bases: HashMap<String, Rc<Vec<ClassRef>>>,
    ancestors: HashMap<String, Rc<Vec<ClassRef>>>,
}

/// The parsed files of one root (a walk binds dozens of functions of the same files).
struct Cx {
    root: PathBuf,
    parser: RefCell<Parser>,
    files: RefCell<HashMap<String, Option<Rc<PFile>>>>,
    caches: RefCell<Caches>,
}

thread_local! {
    static CPP_CX: RefCell<Option<Rc<Cx>>> = const { RefCell::new(None) };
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
    let kept = CPP_CX
        .with(|c| c.borrow().clone())
        .filter(|cx| cx.root == root && cx.files.borrow().len() <= CX_FILES);
    if let Some(cx) = kept {
        return Ok(cx);
    }
    let mut parser = Parser::new();
    parser.set_language(&tree_sitter_cpp::LANGUAGE.into())?;
    let cx = Rc::new(Cx {
        root: root.to_path_buf(),
        parser: RefCell::new(parser),
        files: RefCell::new(HashMap::new()),
        caches: RefCell::new(Caches::default()),
    });
    CPP_CX.with(|c| *c.borrow_mut() = Some(cx.clone()));
    Ok(cx)
}

/// A file the C++ grammar reads: C++ or C by its extension (a `.h` header, a `.c` file
/// that calls an `extern "C"` function). The lines of a search name files of every
/// language, and tree-sitter-cpp's error recovery is quadratic on some of them: a
/// JavaScript file of 20,000 nested `() =>` next to the target took `--at` over 150 s
/// (2.8.0, 2026-12-13).
fn is_c_family(path: &str) -> bool {
    path.rsplit_once('.')
        .is_some_and(|(_, e)| matches!(Language::from_extension(e), Language::C | Language::Cpp))
}

impl Cx {
    /// The parsed file, read again when its size or mtime changed. None for a file of
    /// another language ([`is_c_family`]).
    fn file(&self, path: &str) -> Option<Rc<PFile>> {
        if !is_c_family(path) {
            return None;
        }
        let full = self.root.join(path);
        let st = stamp(&full)?;
        if let Some(Some(f)) = self.files.borrow().get(path)
            && f.stamp == st
        {
            return Some(f.clone());
        }
        let f = std::fs::read(&full).ok().and_then(|b| {
            let raw = String::from_utf8_lossy(&b);
            let src = crate::parsers::cpp::grammar_text(&raw).into_owned();
            let tree = self.parser.borrow_mut().parse_indexed(&src)?;
            let starts = std::iter::once(0)
                .chain(src.match_indices('\n').map(|(i, _)| i + 1))
                .collect();
            Some(Rc::new(PFile {
                path: path.to_string(),
                src,
                tree,
                stamp: st,
                starts,
                aliases: Default::default(),
            }))
        });
        self.files.borrow_mut().insert(path.to_string(), f.clone());
        f
    }

    /// The class caches, emptied when older than [`CACHE_TTL`].
    fn caches(&self) -> std::cell::RefMut<'_, Caches> {
        let mut c = self.caches.borrow_mut();
        if c.made.is_none_or(|t| t.elapsed() > CACHE_TTL) {
            *c = Caches {
                made: Some(Instant::now()),
                ..Default::default()
            };
        }
        c
    }
}

// ---------------------------------------------------------------------------------
// Names and scopes
// ---------------------------------------------------------------------------------

/// The innermost name of a declarator (`*f(void)` → `f`, `K::m(…)` → `m`).
fn decl_name(mut d: Node) -> Option<Node> {
    for _ in 0..DEPTH {
        match d.kind() {
            "identifier" | "field_identifier" | "destructor_name" | "operator_name"
            | "type_identifier" => return Some(d),
            "qualified_identifier" => d = d.child_by_field_name("name")?,
            "template_function" | "template_method" => d = d.child_by_field_name("name")?,
            "reference_declarator" | "parenthesized_declarator" | "attributed_declarator" => {
                d = *kids(d)
                    .iter()
                    .find(|k| !k.kind().starts_with("type_qualifier"))?
            }
            _ => d = d.child_by_field_name("declarator")?,
        }
    }
    None
}

/// The function declarator a declarator is (`*f(…)` → `f(…)`). None: not a function.
fn fn_declarator(mut d: Node) -> Option<Node> {
    for _ in 0..DEPTH {
        match d.kind() {
            "function_declarator" => {
                // `int (*f)(void)` is a pointer to a function: a variable.
                let inner = d.child_by_field_name("declarator")?;
                return (inner.kind() != "parenthesized_declarator").then_some(d);
            }
            "pointer_declarator" | "init_declarator" => d = d.child_by_field_name("declarator")?,
            "reference_declarator" | "attributed_declarator" => {
                d = *kids(d)
                    .iter()
                    .find(|k| !k.kind().starts_with("type_qualifier"))?
            }
            _ => return None,
        }
    }
    None
}

/// Whether a declarator makes an array (`LRUCache shard_[16]`).
fn is_array(mut d: Node) -> bool {
    for _ in 0..DEPTH {
        match d.kind() {
            "array_declarator" => return true,
            "pointer_declarator" | "init_declarator" => match d.child_by_field_name("declarator") {
                Some(x) => d = x,
                None => return false,
            },
            "reference_declarator" | "attributed_declarator" | "parenthesized_declarator" => {
                match d.named_child(0) {
                    Some(x) => d = x,
                    None => return false,
                }
            }
            _ => return false,
        }
    }
    false
}

/// `(min, max)` parameters of a function declarator.
fn arity_of(fd: Node, src: &str) -> (usize, usize) {
    let Some(ps) = fd.child_by_field_name("parameters") else {
        return (0, 0);
    };
    let (mut min, mut max) = (0usize, 0usize);
    for p in kids(ps) {
        match p.kind() {
            "parameter_declaration" => {
                // `(void)`
                if p.child_by_field_name("declarator").is_none()
                    && p.child_by_field_name("type")
                        .is_some_and(|t| text(t, src) == "void")
                {
                    continue;
                }
                min += 1;
                max += 1;
            }
            "optional_parameter_declaration" => max += 1,
            "variadic_parameter_declaration" | "variadic_parameter" => max = usize::MAX,
            _ => {}
        }
    }
    if text(ps, src).contains("...") {
        max = usize::MAX;
    }
    (min, max)
}

fn arity_ok((min, max): (usize, usize), argc: Option<usize>) -> bool {
    argc.is_none_or(|n| min <= n && n <= max)
}

/// The number of arguments of a call (`f(a, b)` → 2).
fn arg_count(call: Node) -> Option<usize> {
    let args = call.child_by_field_name("arguments")?;
    Some(kids(args).iter().filter(|k| k.kind() != "comment").count())
}

fn has_storage(n: Node, src: &str, word: &str) -> bool {
    let mut c = n.walk();
    n.children(&mut c)
        .any(|x| x.kind() == "storage_class_specifier" && text(x, src) == word)
}

fn has_virtual(n: Node) -> bool {
    let mut c = n.walk();
    n.children(&mut c).any(|x| x.kind() == "virtual")
}

/// The parts of a type or scope name: `port::Mutex` → `[port, Mutex]`; `::X` →
/// `["", X]`. Template arguments are dropped; the outermost template's node is kept.
fn name_parts<'t>(n: Node<'t>, src: &str) -> Option<(Vec<String>, Option<Node<'t>>)> {
    let mut parts = Vec::new();
    let mut tmpl = None;
    let mut cur = n;
    for _ in 0..DEPTH {
        match cur.kind() {
            // `K::~K`, `K::operator==`: the class part is what a caller needs.
            "type_identifier"
            | "namespace_identifier"
            | "identifier"
            | "field_identifier"
            | "destructor_name"
            | "operator_name" => {
                parts.push(text(cur, src).to_string());
                return Some((parts, tmpl));
            }
            "template_type" | "template_function" | "template_method" => {
                tmpl = Some(cur);
                parts.push(text(cur.child_by_field_name("name")?, src).to_string());
                return Some((parts, tmpl));
            }
            "qualified_identifier" => {
                match cur.child_by_field_name("scope") {
                    None => parts.push(String::new()),
                    Some(s) => match s.kind() {
                        "namespace_identifier" | "type_identifier" => {
                            parts.push(text(s, src).to_string())
                        }
                        "template_type" => {
                            parts.push(text(s.child_by_field_name("name")?, src).to_string())
                        }
                        _ => return None,
                    },
                }
                cur = cur.child_by_field_name("name")?;
            }
            "nested_namespace_specifier" => {
                for k in kids(cur) {
                    parts.push(text(k, src).to_string());
                }
                return Some((parts, tmpl));
            }
            _ => return None,
        }
    }
    None
}

/// The namespaces around `n`, outermost first. An anonymous one is `(anon PATH)`: its
/// names are its file's own.
fn ns_of(f: &PFile, n: Node) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = n.up();
    while let Some(c) = cur {
        if c.kind() == "namespace_definition" {
            match c.child_by_field_name("name") {
                None => out.push(format!("(anon {})", f.path)),
                Some(nm) => {
                    let mut ps = name_parts(nm, &f.src).map(|x| x.0).unwrap_or_default();
                    ps.reverse();
                    out.extend(ps);
                }
            }
        }
        cur = c.up();
    }
    out.reverse();
    out
}

/// The qualified name of a class node: its namespaces, the classes around it, its name.
fn class_key(f: &PFile, cls: Node) -> Option<String> {
    let (mut own, _) = name_parts(cls.child_by_field_name("name")?, &f.src)?;
    if own.first().is_some_and(String::is_empty) {
        own.remove(0);
        return Some(own.join("::"));
    }
    let mut parts: Vec<String> = Vec::new();
    let mut cur = cls.up();
    while let Some(c) = cur {
        if c.kind() == "namespace_definition" {
            match c.child_by_field_name("name") {
                None => parts.push(format!("(anon {})", f.path)),
                Some(nm) => {
                    let mut ps = name_parts(nm, &f.src).map(|x| x.0).unwrap_or_default();
                    ps.reverse();
                    parts.extend(ps);
                }
            }
        } else if is_class_node(c)
            && let Some(nm) = c.child_by_field_name("name")
            && let Some((mut ps, _)) = name_parts(nm, &f.src)
        {
            ps.reverse();
            parts.extend(ps);
        }
        cur = c.up();
    }
    parts.reverse();
    parts.extend(own);
    Some(parts.join("::"))
}

/// The scope prefixes a name is looked up in from a namespace list, innermost first:
/// `[a, b]` → `a::b`, `a`, ``.
fn prefixes_of(parts: &[String]) -> Vec<String> {
    (0..=parts.len())
        .rev()
        .map(|i| parts[..i].join("::"))
        .collect()
}

/// The scope prefixes of a class key, the class first: `a::K` → `a::K`, `a`, ``.
fn class_prefixes(key: &str) -> Vec<String> {
    let parts: Vec<String> = key.split("::").map(str::to_string).collect();
    prefixes_of(&parts)
}

fn join_key(prefix: &str, parts: &[String]) -> String {
    if prefix.is_empty() {
        parts.join("::")
    } else {
        format!("{prefix}::{}", parts.join("::"))
    }
}

/// The class specifier (with a body) whose first byte is `byte`.
fn class_node(f: &PFile, byte: usize) -> Option<Node<'_>> {
    let mut n = f.tree.root_node().descendant_for_byte_range(byte, byte)?;
    loop {
        if is_class_node(n) && n.start_byte() == byte && n.child_by_field_name("body").is_some() {
            return Some(n);
        }
        n = n.up()?;
    }
}

/// The node with exactly this byte range and a kind in `kinds`.
fn node_at<'t>(f: &'t PFile, (s, e): (usize, usize)) -> Option<Node<'t>> {
    let mut n = f.tree.root_node().descendant_for_byte_range(s, e)?;
    loop {
        if n.start_byte() == s && n.end_byte() == e {
            return Some(n);
        }
        n = n.up()?;
        if n.start_byte() < s || n.end_byte() > e {
            return None;
        }
    }
}

/// The byte of each whole-word `name` on 1-based `line`.
fn words_on_line(f: &PFile, line: usize, name: &str) -> Vec<usize> {
    let Some(&start) = line.checked_sub(1).and_then(|i| f.starts.get(i)) else {
        return Vec::new();
    };
    if start >= f.src.len() {
        return Vec::new();
    }
    let row = f.src.cut(start..).split('\n').next().unwrap_or("");
    row.match_indices(name)
        .filter(|(s, _)| word::whole(row, *s, s + name.len(), &[]))
        .map(|(s, _)| start + s)
        .collect()
}

/// The function definition around `n` (a lambda counts as part of the function it
/// is in).
fn enclosing_fn(n: Node) -> Option<Node> {
    let mut cur = n.up();
    while let Some(c) = cur {
        if c.kind() == "function_definition" {
            return Some(c);
        }
        cur = c.up();
    }
    None
}

/// The class body a node is directly a member of (through templates and `#if`).
fn member_of_class(n: Node) -> Option<Node> {
    let mut cur = n.up();
    while let Some(c) = cur {
        match c.kind() {
            "field_declaration_list" => return c.up().filter(|p| is_class_node(*p)),
            "template_declaration"
            | "preproc_if"
            | "preproc_ifdef"
            | "preproc_else"
            | "preproc_elif"
            | "access_specifier" => {}
            _ => return None,
        }
        cur = c.up();
    }
    None
}

/// The class around `n` (any depth).
fn class_around(n: Node) -> Option<Node> {
    let mut cur = n.up();
    while let Some(c) = cur {
        if is_class_node(c) && c.child_by_field_name("body").is_some() {
            return Some(c);
        }
        cur = c.up();
    }
    None
}

/// The gtest fixture name of a `TEST_F(Fixture, Name)` function definition.
fn fixture_of<'s>(func: Node, src: &'s str) -> Option<&'s str> {
    let fd = func.child_by_field_name("declarator")?;
    if fd.kind() != "function_declarator" {
        return None;
    }
    let m = fd.child_by_field_name("declarator")?;
    if m.kind() != "identifier" || !FIXTURE_TESTS.contains(&text(m, src)) {
        return None;
    }
    let ps = fd.child_by_field_name("parameters")?;
    let first = kids(ps).into_iter().next()?;
    let t = first.child_by_field_name("type")?;
    (t.kind() == "type_identifier").then(|| text(t, src))
}

// ---------------------------------------------------------------------------------
// The resolver
// ---------------------------------------------------------------------------------

/// The context of a use: its file, its namespaces, and the class whose method it is in.
struct Ctx {
    ns: Vec<String>,
    cls: Option<ClassRef>,
    /// The function is a method whose class could not be found (`K::f` with no `K`).
    lost_class: bool,
}

struct R<'a> {
    cx: &'a Cx,
    td: &'a dyn Fn(&str) -> Vec<(String, usize)>,
}

impl R<'_> {
    /// Every project class named `name` (its last part).
    fn classes_named(&self, name: &str) -> Rc<Vec<ClassRef>> {
        if let Some(v) = self.cx.caches().named.get(name) {
            return v.clone();
        }
        let mut out: Vec<ClassRef> = Vec::new();
        let mut seen: HashSet<(String, usize)> = HashSet::new();
        for (p, line) in (self.td)(name) {
            if !seen.insert((p.clone(), line)) {
                continue;
            }
            let Some(f) = self.cx.file(&p) else { continue };
            let Some(&start) = line.checked_sub(1).and_then(|i| f.starts.get(i)) else {
                continue;
            };
            let end = f.starts.get(line).copied().unwrap_or(f.src.len());
            let mut stack = vec![f.tree.root_node()];
            while let Some(n) = stack.pop() {
                if n.end_byte() <= start || n.start_byte() >= end.max(start + 1) {
                    if n.start_byte() >= end {
                        continue;
                    }
                    if n.end_byte() <= start {
                        continue;
                    }
                }
                if is_class_node(n)
                    && n.child_by_field_name("body").is_some()
                    && let Some(nm) = n.child_by_field_name("name")
                    && f.line_of(nm) == line
                    && name_parts(nm, &f.src)
                        .is_some_and(|(ps, _)| ps.last().is_some_and(|l| l == name))
                    && let Some(key) = class_key(&f, n)
                    && !out.iter().any(|c| c.key == key)
                {
                    out.push(ClassRef {
                        key,
                        name: name.to_string(),
                        path: p.clone(),
                        byte: n.start_byte(),
                    });
                }
                stack.extend(kids(n));
            }
        }
        let v = Rc::new(out);
        self.cx.caches().named.insert(name.to_string(), v.clone());
        v
    }

    /// The classes `parts` names, looked up from `prefixes` (innermost first). Empty:
    /// no project class has that name.
    fn resolve_class(&self, parts: &[String], prefixes: &[String]) -> Vec<ClassRef> {
        let Some(last) = parts.last() else {
            return Vec::new();
        };
        let all = self.classes_named(last);
        if all.is_empty() {
            return Vec::new();
        }
        if parts.first().is_some_and(String::is_empty) {
            let key = parts[1..].join("::");
            return all.iter().filter(|c| c.key == key).cloned().collect();
        }
        for p in prefixes {
            let key = join_key(p, parts);
            let hit: Vec<ClassRef> = all.iter().filter(|c| c.key == key).cloned().collect();
            if !hit.is_empty() {
                return hit;
            }
            // A class's nested types are looked up in its bases too.
            if let Some(cls) = self.class_by_key(p) {
                for a in self.ancestors(&cls).iter() {
                    let key = join_key(&a.key, parts);
                    let hit: Vec<ClassRef> = all.iter().filter(|c| c.key == key).cloned().collect();
                    if !hit.is_empty() {
                        return hit;
                    }
                }
            }
        }
        // `using namespace`, or a scope the lookup does not model: by the name's end.
        let tail = parts.join("::");
        all.iter()
            .filter(|c| c.key == tail || c.key.ends_with(&format!("::{tail}")))
            .cloned()
            .collect()
    }

    /// The class with this qualified name, if it is a class.
    fn class_by_key(&self, key: &str) -> Option<ClassRef> {
        let name = key.rsplit("::").next()?;
        if name.is_empty() || name.starts_with('(') {
            return None;
        }
        self.classes_named(name)
            .iter()
            .find(|c| c.key == key)
            .cloned()
    }

    /// The scope prefixes of a use context, innermost first.
    fn ctx_prefixes(&self, ctx: &Ctx) -> Vec<String> {
        let mut out = match &ctx.cls {
            Some(c) => class_prefixes(&c.key),
            None => Vec::new(),
        };
        for p in prefixes_of(&ctx.ns) {
            if !out.contains(&p) {
                out.push(p);
            }
        }
        out
    }

    /// The context of a node in `f`.
    fn ctx_of(&self, f: &PFile, n: Node) -> Ctx {
        let ns = ns_of(f, n);
        let mut ctx = Ctx {
            ns,
            cls: None,
            lost_class: false,
        };
        let func = enclosing_fn(n);
        // In a class body (an inline method, a field initializer).
        let in_class = match func {
            Some(fun) => member_of_class(fun).or_else(|| {
                // A local class's method: its class.
                class_around(fun)
                    .filter(|c| c.start_byte() > enclosing_fn(fun).map_or(0, |o| o.start_byte()))
            }),
            None => class_around(n),
        };
        if let Some(c) = in_class {
            if let Some(key) = class_key(f, c) {
                let name = key.rsplit("::").next().unwrap_or("").to_string();
                ctx.cls = Some(ClassRef {
                    key,
                    name,
                    path: f.path.clone(),
                    byte: c.start_byte(),
                });
            }
            return ctx;
        }
        let Some(fun) = func else { return ctx };
        let prefixes = prefixes_of(&ctx.ns);
        if let Some(fx) = fixture_of(fun, &f.src) {
            let cs = self.resolve_class(&[fx.to_string()], &prefixes);
            ctx.cls = cs.into_iter().next();
            return ctx;
        }
        // An out-of-line method: `R K::m(…) {`.
        let Some(fd) = fun
            .child_by_field_name("declarator")
            .and_then(fn_declarator)
        else {
            return ctx;
        };
        let Some(q) = fd.child_by_field_name("declarator") else {
            return ctx;
        };
        if q.kind() == "qualified_identifier"
            && let Some((mut parts, _)) = name_parts(q, &f.src)
        {
            parts.pop();
            if !parts.is_empty() {
                let cs = self.resolve_class(&parts, &prefixes);
                match cs.into_iter().next() {
                    Some(c) => ctx.cls = Some(c),
                    None => {
                        // A namespace qualifier (`void ns::f() {`).
                        if !parts
                            .iter()
                            .any(|p| p.chars().next().is_some_and(char::is_uppercase))
                        {
                            ctx.ns.extend(parts);
                        } else {
                            ctx.lost_class = true;
                        }
                    }
                }
            }
        }
        ctx
    }

    /// What a class declares, by name.
    fn members(&self, cls: &ClassRef) -> Rc<Members> {
        if let Some(m) = self.cx.caches().members.get(&cls.key) {
            return m.clone();
        }
        let mut out = Members::default();
        if let Some(f) = self.cx.file(&cls.path)
            && let Some(c) = class_node(&f, cls.byte)
            && let Some(body) = c.child_by_field_name("body")
        {
            let mut stack: Vec<Node> = kids(body);
            while let Some(n) = stack.pop() {
                match n.kind() {
                    "template_declaration"
                    | "preproc_if"
                    | "preproc_ifdef"
                    | "preproc_else"
                    | "preproc_elif" => stack.extend(kids(n)),
                    "field_declaration" | "declaration" | "function_definition" => {
                        let is_static = has_storage(n, &f.src, "static");
                        let is_virtual = has_virtual(n);
                        let mut c = n.walk();
                        let decls: Vec<Node> =
                            n.children_by_field_name("declarator", &mut c).collect();
                        for d in decls {
                            let Some(id) = decl_name(d) else { continue };
                            let fd = fn_declarator(d);
                            let kind = if fd.is_some() {
                                MemKind::Method
                            } else {
                                MemKind::Field
                            };
                            out.by_name
                                .entry(text(id, &f.src).to_string())
                                .or_default()
                                .push(Member {
                                    kind,
                                    is_static,
                                    is_virtual,
                                    arity: fd.map_or((0, 0), |fd| arity_of(fd, &f.src)),
                                    path: f.path.clone(),
                                    decl: (n.start_byte(), n.end_byte()),
                                    declarator: (d.start_byte(), d.end_byte()),
                                });
                        }
                        // `struct Rep { … } rep_;`, `enum E { A, B }`: the nested type.
                        if let Some(t) = n.child_by_field_name("type")
                            && (is_class_node(t) || t.kind() == "enum_specifier")
                            && let Some(nm) = t.child_by_field_name("name")
                        {
                            out.by_name
                                .entry(text(nm, &f.src).to_string())
                                .or_default()
                                .push(Member {
                                    kind: MemKind::Other,
                                    is_static: true,
                                    is_virtual: false,
                                    arity: (0, 0),
                                    path: f.path.clone(),
                                    decl: (n.start_byte(), n.end_byte()),
                                    declarator: (n.start_byte(), n.end_byte()),
                                });
                        }
                    }
                    "alias_declaration" | "type_definition" => {
                        let nm = n
                            .child_by_field_name("name")
                            .or_else(|| n.child_by_field_name("declarator").and_then(decl_name));
                        if let Some(nm) = nm {
                            out.by_name
                                .entry(text(nm, &f.src).to_string())
                                .or_default()
                                .push(Member {
                                    kind: MemKind::Other,
                                    is_static: true,
                                    is_virtual: false,
                                    arity: (0, 0),
                                    path: f.path.clone(),
                                    decl: (n.start_byte(), n.end_byte()),
                                    declarator: (n.start_byte(), n.end_byte()),
                                });
                        }
                    }
                    _ => {}
                }
            }
        }
        let m = Rc::new(out);
        self.cx.caches().members.insert(cls.key.clone(), m.clone());
        m
    }

    /// The project classes a class derives from directly.
    fn bases(&self, cls: &ClassRef) -> Rc<Vec<ClassRef>> {
        if let Some(b) = self.cx.caches().bases.get(&cls.key) {
            return b.clone();
        }
        // Mark it first: a class that names itself in its bases ends here.
        self.cx
            .caches()
            .bases
            .insert(cls.key.clone(), Rc::new(Vec::new()));
        let mut out = Vec::new();
        if let Some(f) = self.cx.file(&cls.path)
            && let Some(c) = class_node(&f, cls.byte)
        {
            let clause = kids(c)
                .into_iter()
                .find(|k| k.kind() == "base_class_clause");
            // The enclosing scope: the class's own key without its name.
            let mut prefixes = class_prefixes(&cls.key);
            prefixes.remove(0);
            if let Some(clause) = clause {
                for b in kids(clause) {
                    if let Some((parts, _)) = name_parts(b, &f.src) {
                        for r in self.resolve_class(&parts, &prefixes) {
                            if r.key != cls.key && !out.contains(&r) {
                                out.push(r);
                            }
                        }
                    }
                }
            }
        }
        let v = Rc::new(out);
        self.cx.caches().bases.insert(cls.key.clone(), v.clone());
        v
    }

    /// Every ancestor of a class, nearest first.
    fn ancestors(&self, cls: &ClassRef) -> Rc<Vec<ClassRef>> {
        if let Some(a) = self.cx.caches().ancestors.get(&cls.key) {
            return a.clone();
        }
        let mut out: Vec<ClassRef> = Vec::new();
        let mut queue: std::collections::VecDeque<ClassRef> =
            self.bases(cls).iter().cloned().collect();
        while let Some(c) = queue.pop_front() {
            if out.len() >= ANCESTORS || c.key == cls.key || out.contains(&c) {
                continue;
            }
            queue.extend(self.bases(&c).iter().cloned());
            out.push(c);
        }
        let v = Rc::new(out);
        self.cx
            .caches()
            .ancestors
            .insert(cls.key.clone(), v.clone());
        v
    }

    fn is_ancestor(&self, a: &ClassRef, of: &ClassRef) -> bool {
        self.ancestors(of).contains(a)
    }

    /// C++ member lookup: the class's own members named `name`, else those of its bases
    /// (several bases: every one that has it).
    fn lookup(&self, cls: &ClassRef, name: &str, depth: usize) -> Vec<(ClassRef, Vec<Member>)> {
        if let Some(ms) = self.members(cls).by_name.get(name) {
            return vec![(cls.clone(), ms.clone())];
        }
        if depth > ANCESTORS {
            return Vec::new();
        }
        let mut out: Vec<(ClassRef, Vec<Member>)> = Vec::new();
        for b in self.bases(cls).iter() {
            for (c, ms) in self.lookup(b, name, depth + 1) {
                if !out.iter().any(|(x, _)| *x == c) {
                    out.push((c, ms));
                }
            }
        }
        out
    }

    // --- types ----------------------------------------------------------------------

    /// The type a type node names, looked up from `prefixes`.
    fn ty_of_type(
        &self,
        f: &PFile,
        t: Node,
        prefixes: &[String],
        tparams: &[String],
        depth: usize,
    ) -> Ty {
        if depth > DEPTH {
            return Ty::Unknown;
        }
        match t.kind() {
            "primitive_type" | "sized_type_specifier" | "enum_specifier" => Ty::External,
            "type_descriptor" => match t.child_by_field_name("type") {
                Some(x) => self.ty_of_type(f, x, prefixes, tparams, depth + 1),
                None => Ty::Unknown,
            },
            "class_specifier" | "struct_specifier" | "union_specifier" => {
                match t.child_by_field_name("name") {
                    Some(nm) => self.ty_of_type(f, nm, prefixes, tparams, depth + 1),
                    None => Ty::Unknown,
                }
            }
            "type_identifier" | "qualified_identifier" | "template_type" => {
                let Some((parts, tmpl)) = name_parts(t, &f.src) else {
                    return Ty::Unknown;
                };
                let last = parts.last().map_or("", String::as_str);
                if parts.len() == 1 && tparams.iter().any(|p| p == last) {
                    return Ty::Unknown;
                }
                let nth_arg = |i: usize| {
                    tmpl.and_then(|tt| tt.child_by_field_name("arguments"))
                        .and_then(|a| {
                            kids(a)
                                .into_iter()
                                .filter(|k| k.kind() == "type_descriptor")
                                .nth(i)
                        })
                        .map(|a| self.ty_of_type(f, a, prefixes, tparams, depth + 1))
                };
                let first_arg = || nth_arg(0);
                if tmpl.is_some() && PAIRS.contains(&last) {
                    let two = (
                        nth_arg(0).unwrap_or(Ty::Unknown),
                        nth_arg(1).unwrap_or(Ty::Unknown),
                    );
                    return if last == "pair" {
                        Ty::Pair(Box::new(two.0), Box::new(two.1))
                    } else {
                        Ty::Map(Box::new(two.0), Box::new(two.1))
                    };
                }
                if tmpl.is_some() && SMART.contains(&last) {
                    return first_arg().unwrap_or(Ty::Unknown);
                }
                if tmpl.is_some() && SEQ.contains(&last) {
                    return Ty::Seq(Box::new(first_arg().unwrap_or(Ty::Unknown)));
                }
                if parts.first().is_some_and(|p| p == "std") {
                    return Ty::External;
                }
                // `typedef SkipList<const char*, KeyComparator> Table;` in this file (in
                // `MemTable`, it hides the class `leveldb::Table`).
                if parts.len() == 1
                    && let Some(t2) = f.alias(last, t.start_byte())
                    && t2.start_byte() != t.start_byte()
                {
                    return self.ty_of_type(f, t2, prefixes, tparams, depth + 1);
                }
                let cs = self.resolve_class(&parts, prefixes);
                if !cs.is_empty() {
                    return Ty::Class(cs);
                }
                Ty::External
            }
            _ => Ty::Unknown,
        }
    }

    /// The type of a variable declared by `decl` (a declaration, parameter, field or
    /// `for (x : xs)`) through the declarator `d`.
    fn decl_ty(&self, f: &Rc<PFile>, decl: Node, d: Node, ctx: &Ctx, depth: usize) -> Ty {
        let prefixes = self.ctx_prefixes(ctx);
        let tparams = template_params(decl, &f.src);
        let Some(t) = decl.child_by_field_name("type") else {
            return Ty::Unknown;
        };
        if t.kind() == "placeholder_type_specifier" {
            if decl.kind() == "for_range_loop" {
                match decl.child_by_field_name("right") {
                    Some(r) => elem(self.expr_ty(f, r, ctx, depth + 1)),
                    None => Ty::Unknown,
                }
            } else {
                // `auto x = e;`, `auto x(e);`, `auto x{e};`
                let init = if d.kind() == "init_declarator" {
                    d.child_by_field_name("value").and_then(|v| match v.kind() {
                        "argument_list" | "initializer_list" => v.named_child(0),
                        _ => Some(v),
                    })
                } else {
                    None
                };
                match init {
                    Some(e) => self.expr_ty(f, e, ctx, depth + 1),
                    None => Ty::Unknown,
                }
            }
        } else {
            let base = self.ty_of_type(f, t, &prefixes, &tparams, depth + 1);
            if decl.kind() == "for_range_loop" {
                base
            } else if is_array(d) {
                Ty::Seq(Box::new(base))
            } else {
                base
            }
        }
    }

    /// The type of the variable `name` used at `id`: a local, a parameter, a field of
    /// the method's class, a variable of the file.
    fn var_ty(&self, f: &Rc<PFile>, id: Node, name: &str, ctx: &Ctx, depth: usize) -> Ty {
        if let Some((decl, d)) = local_decl(id, &f.src, name) {
            return self.decl_ty(f, decl, d, ctx, depth + 1);
        }
        if let Some(cls) = &ctx.cls {
            let found = self.lookup(cls, name, 0);
            if let Some((c, ms)) = found.first()
                && let Some(m) = ms.first()
            {
                return match m.kind {
                    MemKind::Field => self.member_ty(c, m, depth + 1),
                    _ => Ty::Unknown,
                };
            }
        }
        // A variable of the file, at namespace level.
        let mut stack = vec![f.tree.root_node()];
        while let Some(n) = stack.pop() {
            match n.kind() {
                "translation_unit"
                | "declaration_list"
                | "namespace_definition"
                | "linkage_specification"
                | "preproc_if"
                | "preproc_ifdef"
                | "preproc_else" => stack.extend(kids(n)),
                "declaration" => {
                    let mut c = n.walk();
                    let ds: Vec<Node> = n.children_by_field_name("declarator", &mut c).collect();
                    for d in ds {
                        if fn_declarator(d).is_none()
                            && decl_name(d).is_some_and(|x| text(x, &f.src) == name)
                        {
                            let fctx = Ctx {
                                ns: ns_of(f, n),
                                cls: None,
                                lost_class: false,
                            };
                            return self.decl_ty(f, n, d, &fctx, depth + 1);
                        }
                    }
                }
                _ => {}
            }
        }
        Ty::Unknown
    }

    /// The type of a field, or the return type of a method, of class `c`.
    fn member_ty(&self, c: &ClassRef, m: &Member, depth: usize) -> Ty {
        if depth > DEPTH {
            return Ty::Unknown;
        }
        let Some(f) = self.cx.file(&m.path) else {
            return Ty::Unknown;
        };
        let Some(decl) = node_at(&f, m.decl) else {
            return Ty::Unknown;
        };
        let Some(t) = decl.child_by_field_name("type") else {
            return Ty::Unknown;
        };
        let prefixes = class_prefixes(&c.key);
        let tparams = template_params(decl, &f.src);
        let base = self.ty_of_type(&f, t, &prefixes, &tparams, depth + 1);
        match (m.kind, node_at(&f, m.declarator)) {
            (MemKind::Field, Some(d)) if is_array(d) => Ty::Seq(Box::new(base)),
            _ => base,
        }
    }

    /// The type of an expression.
    fn expr_ty(&self, f: &Rc<PFile>, e: Node, ctx: &Ctx, depth: usize) -> Ty {
        if depth > DEPTH {
            return Ty::Unknown;
        }
        let src = &f.src;
        match e.kind() {
            "identifier" => self.var_ty(f, e, text(e, src), ctx, depth + 1),
            "this" => match &ctx.cls {
                Some(c) => Ty::Class(vec![c.clone()]),
                None => Ty::Unknown,
            },
            "parenthesized_expression" => match e.named_child(0) {
                Some(x) => self.expr_ty(f, x, ctx, depth + 1),
                None => Ty::Unknown,
            },
            "pointer_expression" => match e.child_by_field_name("argument") {
                Some(x) => self.expr_ty(f, x, ctx, depth + 1),
                None => Ty::Unknown,
            },
            "subscript_expression" => match e.child_by_field_name("argument") {
                Some(x) => match self.expr_ty(f, x, ctx, depth + 1) {
                    Ty::Map(_, v) => *v,
                    t => elem(t),
                },
                None => Ty::Unknown,
            },
            "conditional_expression" => match e.child_by_field_name("consequence") {
                Some(x) => self.expr_ty(f, x, ctx, depth + 1),
                None => Ty::Unknown,
            },
            "assignment_expression" => match e.child_by_field_name("left") {
                Some(x) => self.expr_ty(f, x, ctx, depth + 1),
                None => Ty::Unknown,
            },
            "cast_expression" => match e.child_by_field_name("type") {
                Some(t) => {
                    let p = self.ctx_prefixes(ctx);
                    self.ty_of_type(f, t, &p, &[], depth + 1)
                }
                None => Ty::Unknown,
            },
            "new_expression" => match e.child_by_field_name("type") {
                Some(t) => {
                    let p = self.ctx_prefixes(ctx);
                    self.ty_of_type(f, t, &p, &[], depth + 1)
                }
                None => Ty::Unknown,
            },
            "field_expression" => {
                let (Some(a), Some(fld)) = (
                    e.child_by_field_name("argument"),
                    e.child_by_field_name("field"),
                ) else {
                    return Ty::Unknown;
                };
                let t = self.expr_ty(f, a, ctx, depth + 1);
                let fname = decl_name(fld).map_or("", |x| text(x, src));
                match (t, fname) {
                    (Ty::Pair(a, _), "first") => *a,
                    (Ty::Pair(_, b), "second") => *b,
                    (t, _) => self.on_ty(&t, fname, MemKind::Field, depth + 1),
                }
            }
            "call_expression" => {
                let Some(func) = e.child_by_field_name("function") else {
                    return Ty::Unknown;
                };
                match func.kind() {
                    "field_expression" => {
                        let (Some(a), Some(fld)) = (
                            func.child_by_field_name("argument"),
                            func.child_by_field_name("field"),
                        ) else {
                            return Ty::Unknown;
                        };
                        let t = self.expr_ty(f, a, ctx, depth + 1);
                        let mname = decl_name(fld).map_or("", |x| text(x, src));
                        self.on_ty(&t, mname, MemKind::Method, depth + 1)
                    }
                    "identifier" => {
                        let g = text(func, src);
                        if let Some(cls) = &ctx.cls {
                            let found = self.lookup(cls, g, 0);
                            if let Some((c, ms)) = found.first()
                                && let Some(m) = ms.iter().find(|m| m.kind == MemKind::Method)
                            {
                                return self.member_ty(c, m, depth + 1);
                            }
                        }
                        // `T(…)`: a temporary of a class.
                        let p = self.ctx_prefixes(ctx);
                        let cs = self.resolve_class(&[g.to_string()], &p);
                        if cs.is_empty() {
                            Ty::Unknown
                        } else {
                            Ty::Class(cs)
                        }
                    }
                    "template_function" | "qualified_identifier" => {
                        let Some((parts, tmpl)) = name_parts(func, src) else {
                            return Ty::Unknown;
                        };
                        let last = parts.last().map_or("", String::as_str);
                        let p = self.ctx_prefixes(ctx);
                        let targ = || {
                            tmpl.and_then(|tt| tt.child_by_field_name("arguments"))
                                .and_then(|a| {
                                    kids(a).into_iter().find(|k| k.kind() == "type_descriptor")
                                })
                                .map(|a| self.ty_of_type(f, a, &p, &[], depth + 1))
                        };
                        if matches!(
                            last,
                            "static_cast"
                                | "reinterpret_cast"
                                | "dynamic_cast"
                                | "const_cast"
                                | "make_unique"
                                | "make_shared"
                                | "down_cast"
                                | "implicit_cast"
                                | "bit_cast"
                        ) {
                            return targ().unwrap_or(Ty::Unknown);
                        }
                        if parts.len() >= 2 && !parts[0].is_empty() || parts.len() >= 3 {
                            let scope: Vec<String> = parts[..parts.len() - 1]
                                .iter()
                                .filter(|s| !s.is_empty())
                                .cloned()
                                .collect();
                            let cs = self.resolve_class(&scope, &p);
                            for c in &cs {
                                let found = self.lookup(c, last, 0);
                                if let Some((k, ms)) = found.first()
                                    && let Some(m) = ms.iter().find(|m| m.kind == MemKind::Method)
                                {
                                    return self.member_ty(k, m, depth + 1);
                                }
                            }
                            // `ns::T(…)`: a temporary.
                            let cs = self.resolve_class(&parts, &p);
                            if !cs.is_empty() {
                                return Ty::Class(cs);
                            }
                        }
                        Ty::Unknown
                    }
                    _ => Ty::Unknown,
                }
            }
            _ => Ty::Unknown,
        }
    }

    /// The type of member `name` (a field, or a method's return) on a value of type `t`.
    fn on_ty(&self, t: &Ty, name: &str, want: MemKind, depth: usize) -> Ty {
        let Ty::Class(cs) = t else {
            return Ty::Unknown;
        };
        for c in cs {
            for (k, ms) in self.lookup(c, name, 0) {
                if let Some(m) = ms.iter().find(|m| m.kind == want) {
                    return self.member_ty(&k, m, depth + 1);
                }
            }
        }
        Ty::Unknown
    }
}

/// The element type of a container or an array.
fn elem(t: Ty) -> Ty {
    match t {
        Ty::Seq(e) => *e,
        Ty::Map(k, v) => Ty::Pair(k, v),
        _ => Ty::Unknown,
    }
}

/// The template parameter names around a declaration.
fn template_params(n: Node, src: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = Some(n);
    while let Some(c) = cur {
        if c.kind() == "template_declaration"
            && let Some(ps) = c.child_by_field_name("parameters")
        {
            for p in kids(ps) {
                let nm = p
                    .child_by_field_name("name")
                    .or_else(|| kids(p).into_iter().find(|k| k.kind() == "type_identifier"));
                if let Some(nm) = nm {
                    out.push(text(nm, src).to_string());
                }
            }
        }
        cur = c.up();
    }
    out
}

/// The declaration of a local or a parameter named `name` in scope at `id`: (the
/// declaration, its declarator).
fn local_decl<'t>(id: Node<'t>, src: &str, name: &str) -> Option<(Node<'t>, Node<'t>)> {
    let pos = id.start_byte();
    let declares = |decl: Node<'t>| -> Option<Node<'t>> {
        let mut c = decl.walk();
        let ds: Vec<Node<'t>> = decl.children_by_field_name("declarator", &mut c).collect();
        ds.into_iter()
            .find(|d| decl_name(*d).is_some_and(|x| text(x, src) == name))
    };
    let params = |ps: Node<'t>| -> Option<(Node<'t>, Node<'t>)> {
        kids(ps).into_iter().find_map(|q| {
            let d = q.child_by_field_name("declarator")?;
            decl_name(d)
                .filter(|x| text(*x, src) == name)
                .map(|_| (q, d))
        })
    };
    let mut n = id;
    while let Some(p) = n.up() {
        match p.kind() {
            "compound_statement" => {
                for s in kids(p) {
                    if s.end_byte() > pos {
                        break;
                    }
                    if s.kind() == "declaration"
                        && let Some(d) = declares(s)
                    {
                        return Some((s, d));
                    }
                }
            }
            "for_statement" => {
                if let Some(i) = p.child_by_field_name("initializer")
                    && i.kind() == "declaration"
                    && let Some(d) = declares(i)
                {
                    return Some((i, d));
                }
            }
            "for_range_loop" => {
                if let Some(d) = p.child_by_field_name("declarator")
                    && decl_name(d).is_some_and(|x| text(x, src) == name)
                    && p.child_by_field_name("right") != Some(n)
                {
                    return Some((p, d));
                }
            }
            "condition_clause" => {
                for k in kids(p) {
                    let decl = if k.kind() == "init_statement" {
                        k.named_child(0)
                    } else {
                        Some(k)
                    };
                    if let Some(decl) = decl
                        && decl.kind() == "declaration"
                        && decl.end_byte() <= pos
                        && let Some(d) = declares(decl)
                    {
                        return Some((decl, d));
                    }
                }
            }
            "if_statement" | "while_statement" | "switch_statement" => {
                if let Some(cc) = p.child_by_field_name("condition")
                    && cc != n
                {
                    for k in kids(cc) {
                        let decl = if k.kind() == "init_statement" {
                            k.named_child(0)
                        } else {
                            Some(k)
                        };
                        if let Some(decl) = decl
                            && decl.kind() == "declaration"
                            && let Some(d) = declares(decl)
                        {
                            return Some((decl, d));
                        }
                    }
                }
            }
            "lambda_expression" => {
                if let Some(ps) = p
                    .child_by_field_name("declarator")
                    .and_then(|d| d.child_by_field_name("parameters"))
                    && let Some(x) = params(ps)
                {
                    return Some(x);
                }
            }
            "catch_clause" => {
                if let Some(ps) = p.child_by_field_name("parameters")
                    && let Some(x) = params(ps)
                {
                    return Some(x);
                }
            }
            "function_definition" => {
                if let Some(fd) = p.child_by_field_name("declarator").and_then(fn_declarator)
                    && let Some(ps) = fd.child_by_field_name("parameters")
                    && let Some(x) = params(ps)
                {
                    return Some(x);
                }
                return None;
            }
            _ => {}
        }
        n = p;
    }
    None
}

/// `n` is in a block the preprocessor drops: `#if 0` (not its `#else`), the `#else`
/// of `#if 1`.
fn disabled(n: Node, src: &str) -> bool {
    let cond = |p: Node| {
        p.child_by_field_name("condition")
            .map(|c| text(c, src).trim().to_string())
    };
    let mut prev = n;
    let mut cur = n.up();
    while let Some(c) = cur {
        match c.kind() {
            "preproc_if" | "preproc_elif" => {
                let alt = c.child_by_field_name("alternative");
                let in_alt = alt == Some(prev);
                let in_cond = c.child_by_field_name("condition") == Some(prev);
                match cond(c).as_deref() {
                    Some("0" | "false") if !in_alt && !in_cond => return true,
                    Some("1" | "true") if in_alt => return true,
                    _ => {}
                }
            }
            _ => {}
        }
        prev = c;
        cur = c.up();
    }
    false
}

/// `id` (a value) goes into a field, an array element or an initializer list, where
/// nothing calls it.
fn stored_value(id: Node) -> bool {
    let mut n = id;
    while let Some(p) = n.up() {
        match p.kind() {
            "parenthesized_expression"
            | "cast_expression"
            | "pointer_expression"
            | "qualified_identifier" => n = p,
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

// ---------------------------------------------------------------------------------
// The target and its uses
// ---------------------------------------------------------------------------------

/// The function or method `--at` names.
struct Target {
    line: usize,
    /// The method's class; None: a free function.
    class: Option<ClassRef>,
    is_static: bool,
    /// A free function's namespaces (with the qualifier of `ns::f() {`).
    ns: Vec<String>,
    /// A free function with internal linkage (`static`, an anonymous namespace).
    internal: bool,
    arity: (usize, usize),
    first_row: usize,
    last_row: usize,
    /// A constructor of `class`: its uses are the lines that build a `class`.
    ctor: bool,
    /// The class line itself (`--at` on `class K {`): every constructor, the implicit
    /// ones too.
    any_ctor: bool,
}

/// A free function named like the target, from one of the files the lines are in.
#[derive(Clone, Debug)]
struct FreeDecl {
    ns: Vec<String>,
    /// Internal linkage: its file.
    internal: Option<String>,
    arity: (usize, usize),
}

impl FreeDecl {
    /// The function this declaration is part of: its namespace, its parameter count,
    /// and its file when internal (a prototype and its definition are one function).
    fn same_fn(&self, o: &FreeDecl) -> bool {
        self.ns == o.ns && self.arity.1 == o.arity.1 && self.internal == o.internal
    }
}

/// The free functions named `name` that `f` declares or defines.
fn free_decls(f: &PFile, name: &str) -> Vec<(FreeDecl, usize, bool)> {
    let mut out = Vec::new();
    let mut stack = vec![f.tree.root_node()];
    while let Some(n) = stack.pop() {
        match n.kind() {
            "translation_unit"
            | "declaration_list"
            | "namespace_definition"
            | "linkage_specification"
            | "template_declaration"
            | "preproc_if"
            | "preproc_ifdef"
            | "preproc_else"
            | "preproc_elif" => stack.extend(kids(n)),
            "function_definition" | "declaration" => {
                let mut c = n.walk();
                let ds: Vec<Node> = n.children_by_field_name("declarator", &mut c).collect();
                for d in ds {
                    let Some(fd) = fn_declarator(d) else { continue };
                    let Some(q) = fd.child_by_field_name("declarator") else {
                        continue;
                    };
                    let Some(id) = decl_name(q) else { continue };
                    if text(id, &f.src) != name {
                        continue;
                    }
                    let mut ns = ns_of(f, n);
                    if q.kind() == "qualified_identifier"
                        && let Some((mut parts, _)) = name_parts(q, &f.src)
                    {
                        parts.pop();
                        // `void K::m() {`: a method (a class qualifier), not free.
                        if parts
                            .last()
                            .is_some_and(|p| p.chars().next().is_some_and(char::is_uppercase))
                        {
                            continue;
                        }
                        if parts.first().is_some_and(String::is_empty) {
                            ns.clear();
                            parts.remove(0);
                        }
                        ns.extend(parts);
                    }
                    let anon = ns.iter().any(|s| s.starts_with("(anon "));
                    let internal =
                        (has_storage(n, &f.src, "static") || anon).then(|| f.path.clone());
                    out.push((
                        FreeDecl {
                            ns,
                            internal,
                            arity: arity_of(fd, &f.src),
                        },
                        f.line_of(id),
                        n.kind() == "function_definition",
                    ));
                }
            }
            _ => {}
        }
    }
    out
}

/// The definition (or prototype) of `name` whose name is on `at_line`.
fn find_target<'t>(f: &'t PFile, name: &str, at_line: usize) -> Option<(Node<'t>, Node<'t>)> {
    let mut stack = vec![f.tree.root_node()];
    let mut proto = None;
    while let Some(n) = stack.pop() {
        if n.start_position().row + 1 > at_line || n.end_position().row + 1 < at_line {
            continue;
        }
        if matches!(
            n.kind(),
            "function_definition" | "field_declaration" | "declaration"
        ) {
            let mut c = n.walk();
            let ds: Vec<Node> = n.children_by_field_name("declarator", &mut c).collect();
            for d in ds {
                if let Some(fd) = fn_declarator(d)
                    && let Some(id) = fd.child_by_field_name("declarator").and_then(decl_name)
                    && text(id, &f.src) == name
                    && f.line_of(id) == at_line
                {
                    if n.kind() == "function_definition" {
                        return Some((n, fd));
                    }
                    proto = Some((n, fd));
                }
            }
        }
        stack.extend(kids(n));
    }
    proto
}

/// The class definition named `name` whose name is on `at_line`.
fn class_at<'t>(f: &'t PFile, name: &str, at_line: usize) -> Option<Node<'t>> {
    let mut stack = vec![f.tree.root_node()];
    while let Some(n) = stack.pop() {
        if n.start_position().row + 1 > at_line || n.end_position().row + 1 < at_line {
            continue;
        }
        if is_class_node(n)
            && n.child_by_field_name("body").is_some()
            && let Some(nm) = n.child_by_field_name("name")
            && f.line_of(nm) == at_line
            && name_parts(nm, &f.src).is_some_and(|(ps, _)| ps.last().is_some_and(|l| l == name))
        {
            return Some(n);
        }
        stack.extend(kids(n));
    }
    None
}

/// What one whole-word `name` is.
enum Occ<'t> {
    /// `x.m(…)`, `x->m`: the receiver, the call's argument count.
    Member(Node<'t>, Option<usize>),
    /// `A::B::m(…)`: the qualifier parts, the argument count.
    Qualified(Vec<String>, Option<usize>, Node<'t>),
    /// `m(…)` or `m` as a value.
    Bare(Option<usize>, Node<'t>),
    /// A declaration of a method in a class body: the class node, its arity, whether it
    /// is a definition.
    InClass(Node<'t>, (usize, usize), bool),
    /// A free function's prototype or definition at namespace level.
    Free(FreeDecl, bool),
    /// In a `#define` body.
    Macro,
    /// Anything else: a field, a variable, a local in scope, a type, a comment.
    Other,
}

fn call_argc(n: Node) -> Option<usize> {
    let p = n.up()?;
    (p.kind() == "call_expression" && p.child_by_field_name("function") == Some(n))
        .then(|| arg_count(p))
        .flatten()
}

fn occurrence<'t>(f: &'t PFile, at: usize, name: &str) -> Occ<'t> {
    let Some(n) = f
        .tree
        .root_node()
        .descendant_for_byte_range(at, at + name.len())
    else {
        return Occ::Other;
    };
    match n.kind() {
        "identifier" | "field_identifier" => {}
        "type_identifier" => return vexing_call(f, n),
        "preproc_arg" => return Occ::Macro,
        _ => return Occ::Other,
    }
    let Some(mut p) = n.up() else {
        return Occ::Other;
    };
    let mut x = n;
    // `x.f<T>()`, `f<T>()`
    if matches!(p.kind(), "template_method" | "template_function")
        && p.child_by_field_name("name") == Some(n)
    {
        x = p;
        match p.up() {
            Some(q) => p = q,
            None => return Occ::Other,
        }
    }
    match p.kind() {
        "field_expression" if p.child_by_field_name("field") == Some(x) => {
            let Some(recv) = p.child_by_field_name("argument") else {
                return Occ::Other;
            };
            return Occ::Member(recv, call_argc(p));
        }
        "qualified_identifier" if p.child_by_field_name("name") == Some(x) => {
            // Climb to the outermost `a::b::m`.
            let mut top = p;
            while let Some(q) = top.up().filter(|q| {
                q.kind() == "qualified_identifier" && q.child_by_field_name("name") == Some(top)
            }) {
                top = q;
            }
            let Some((mut parts, _)) = name_parts(top, &f.src) else {
                return Occ::Other;
            };
            parts.pop();
            match top.up().map(|q| q.kind()) {
                Some("function_declarator") => {
                    return declaration_occ(f, top, name);
                }
                Some("using_declaration") => return Occ::Other,
                _ => {}
            }
            return Occ::Qualified(parts, call_argc(top), top);
        }
        "function_declarator" if p.child_by_field_name("declarator") == Some(x) => {
            return declaration_occ(f, x, name);
        }
        "preproc_def"
        | "preproc_function_def"
        | "preproc_defined"
        | "preproc_ifdef"
        | "field_initializer"
        | "using_declaration"
        | "goto_statement"
        | "labeled_statement" => return Occ::Other,
        _ => {}
    }
    if n.kind() == "field_identifier" {
        return Occ::Other;
    }
    // A variable's or a parameter's own name.
    if matches!(
        p.kind(),
        "init_declarator"
            | "pointer_declarator"
            | "reference_declarator"
            | "array_declarator"
            | "parameter_declaration"
            | "optional_parameter_declaration"
            | "declaration"
            | "field_declaration"
    ) && (p.child_by_field_name("declarator") == Some(x) || (p.kind() == "reference_declarator"))
    {
        return Occ::Other;
    }
    if local_decl(n, &f.src, name).is_some() {
        return Occ::Other;
    }
    Occ::Bare(call_argc(x), x)
}

/// `Random rnd(test::RandomSeed());` in a body: tree-sitter reads a function `rnd`
/// whose parameter has the type `test::RandomSeed()` (the "most vexing parse"). The
/// compiler knows `RandomSeed` is a function, so the line calls it (leveldb: 4 of the
/// 9 `RandomSeed` calls).
fn vexing_call<'t>(f: &'t PFile, n: Node<'t>) -> Occ<'t> {
    let mut top = n;
    while let Some(q) = top.up().filter(|q| {
        q.kind() == "qualified_identifier" && q.child_by_field_name("name") == Some(top)
    }) {
        top = q;
    }
    let Some(pd) = top.up().filter(|p| {
        p.kind() == "parameter_declaration" && p.child_by_field_name("type") == Some(top)
    }) else {
        return Occ::Other;
    };
    let Some(afd) = pd
        .child_by_field_name("declarator")
        .filter(|d| d.kind() == "abstract_function_declarator")
    else {
        return Occ::Other;
    };
    let Some(decl) = pd
        .up()
        .and_then(|l| l.up())
        .filter(|d| d.kind() == "function_declarator")
        .and_then(|d| d.up())
        .filter(|d| d.kind() == "declaration")
    else {
        return Occ::Other;
    };
    if enclosing_fn(decl).is_none() {
        return Occ::Other;
    }
    let argc = afd.child_by_field_name("parameters").map(|ps| {
        kids(ps)
            .iter()
            .filter(|k| k.kind().ends_with("parameter_declaration"))
            .count()
    });
    if top.kind() == "qualified_identifier" {
        let Some((mut parts, _)) = name_parts(top, &f.src) else {
            return Occ::Other;
        };
        parts.pop();
        return Occ::Qualified(parts, argc, top);
    }
    Occ::Bare(argc, top)
}

/// A declaration naming `name` (the declarator's name node `id`, in a
/// function declarator).
fn declaration_occ<'t>(f: &'t PFile, id: Node<'t>, name: &str) -> Occ<'t> {
    let Some(fd) = id.up() else {
        return Occ::Other;
    };
    if fd.kind() != "function_declarator" {
        return Occ::Other;
    }
    // The declaration holding the function declarator.
    let mut decl = fd;
    while let Some(p) = decl.up() {
        decl = p;
        if matches!(
            p.kind(),
            "function_definition"
                | "field_declaration"
                | "declaration"
                | "friend_declaration"
                | "parameter_declaration"
                | "type_definition"
        ) {
            break;
        }
    }
    let is_def = decl.kind() == "function_definition";
    if decl.up().is_some_and(|p| p.kind() == "friend_declaration")
        || matches!(
            decl.kind(),
            "friend_declaration" | "parameter_declaration" | "type_definition"
        )
    {
        return Occ::Other;
    }
    if let Some(cls) = member_of_class(decl) {
        return Occ::InClass(cls, arity_of(fd, &f.src), is_def);
    }
    if id.kind() == "qualified_identifier" {
        // `R K::m(…) {` or `R ns::f(…) {`
        return match free_decls_of(f, decl, fd, id, name) {
            Some(fdl) => Occ::Free(fdl, is_def),
            None => Occ::Other,
        };
    }
    // Inside a function body: a local declaration, not a prototype the target has.
    if enclosing_fn(decl).is_some() {
        return Occ::Other;
    }
    match free_decls_of(f, decl, fd, id, name) {
        Some(fdl) => Occ::Free(fdl, is_def),
        None => Occ::Other,
    }
}

/// The [`FreeDecl`] of one free declaration (None: `K::m` of a class).
fn free_decls_of(f: &PFile, decl: Node, fd: Node, q: Node, _name: &str) -> Option<FreeDecl> {
    let mut ns = ns_of(f, decl);
    if q.kind() == "qualified_identifier" {
        let (mut parts, _) = name_parts(q, &f.src)?;
        parts.pop();
        if parts
            .last()
            .is_some_and(|p| p.chars().next().is_some_and(char::is_uppercase))
        {
            return None;
        }
        if parts.first().is_some_and(String::is_empty) {
            ns.clear();
            parts.remove(0);
        }
        ns.extend(parts);
    }
    let anon = ns.iter().any(|s| s.starts_with("(anon "));
    let internal = (has_storage(decl, &f.src, "static") || anon).then(|| f.path.clone());
    Some(FreeDecl {
        ns,
        internal,
        arity: arity_of(fd, &f.src),
    })
}

/// The `using` lines of a file outside functions and classes: `using namespace a::b;`
/// (`namespace: true`) and `using a::b::f;`, as their parts.
struct Usings {
    namespaces: Vec<Vec<String>>,
    names: Vec<Vec<String>>,
}

fn using_namespaces(f: &PFile) -> Usings {
    let mut out = Usings {
        namespaces: Vec::new(),
        names: Vec::new(),
    };
    let mut stack = vec![f.tree.root_node()];
    while let Some(n) = stack.pop() {
        if n.kind() == "using_declaration" {
            let t = text(n, &f.src);
            if let Some(rest) = t.trim().strip_prefix("using") {
                let (is_ns, rest) = match rest.trim_start().strip_prefix("namespace") {
                    Some(r) => (true, r),
                    None => (false, rest),
                };
                let parts: Vec<String> = rest
                    .trim()
                    .trim_end_matches(';')
                    .trim()
                    .trim_start_matches("::")
                    .split("::")
                    .map(|s| s.trim().to_string())
                    .collect();
                if is_ns {
                    out.namespaces.push(parts);
                } else {
                    out.names.push(parts);
                }
            }
            continue;
        }
        if matches!(
            n.kind(),
            "function_definition" | "class_specifier" | "struct_specifier"
        ) {
            continue;
        }
        stack.extend(kids(n));
    }
    out
}

/// Combine the verdicts of the classes a receiver may be.
fn combine(vs: &[(Verdict, bool)]) -> (Verdict, bool) {
    if vs.is_empty() {
        return (Verdict::Other, false);
    }
    let dispatch = vs.iter().any(|(_, d)| *d);
    if vs.iter().all(|(v, _)| *v == Verdict::This) {
        (Verdict::This, dispatch)
    } else if vs.iter().all(|(v, _)| *v == Verdict::Other) {
        (Verdict::Other, false)
    } else {
        (Verdict::Possible, dispatch)
    }
}

/// The binder of one `--at` target.
struct Bound<'a> {
    r: R<'a>,
    t: Target,
    name: String,
    at_path: String,
    /// The classes that declare a member named like the target (from the lines).
    declaring: Vec<String>,
    /// The free functions named like the target, from the lines' files.
    frees: Vec<(String, FreeDecl)>,
    target_free: Option<FreeDecl>,
    usings: RefCell<HashMap<String, Rc<Usings>>>,
    /// By path: a C file that has a function of the target's name of its own.
    c_owns: RefCell<HashMap<String, bool>>,
}

impl Bound<'_> {
    /// `f` is a C file that defines a function named like the target, or declares
    /// one `static`: each of its `name`s is that function. C has one name per
    /// function, and a C++ function reaches C only by `extern "C"`, whose name would
    /// clash with this one. The C++ rule (same namespace and arity: one function)
    /// took a C file's call of its own `target()` as a call of the C++ `target()`.
    fn c_owns(&self, f: &PFile) -> bool {
        if let Some(&o) = self.c_owns.borrow().get(&f.path) {
            return o;
        }
        let o = crate::bind::lang_of(&self.r.cx.root, &f.path) == Language::C
            && free_decls(f, &self.name)
                .iter()
                .any(|(d, _, is_def)| *is_def || d.internal.is_some());
        self.c_owns.borrow_mut().insert(f.path.clone(), o);
        o
    }

    /// The target among the same-name members of its class, by the arguments.
    fn method_fit(&self, ms: &[Member], argc: Option<usize>) -> Verdict {
        let methods: Vec<&Member> = ms.iter().filter(|m| m.kind == MemKind::Method).collect();
        if methods.is_empty() {
            return Verdict::Other;
        }
        if methods.len() == 1 {
            return if arity_ok(self.t.arity, argc) || argc.is_none() {
                Verdict::This
            } else {
                Verdict::Other
            };
        }
        // Overloads: the target is the one with its arity (its in-class declaration).
        if !arity_ok(self.t.arity, argc) {
            return Verdict::Other;
        }
        let fits = methods.iter().filter(|m| arity_ok(m.arity, argc)).count();
        if fits <= 1 {
            Verdict::This
        } else {
            Verdict::Possible
        }
    }

    /// The verdict of a member lookup's result. `virtual_ok`: a call through a base
    /// whose method is virtual may run the target (not for `K::m`).
    fn found_verdict(
        &self,
        found: &[(ClassRef, Vec<Member>)],
        argc: Option<usize>,
        virtual_ok: bool,
    ) -> (Verdict, bool) {
        let Some(k) = &self.t.class else {
            return (Verdict::Other, false);
        };
        let vs: Vec<(Verdict, bool)> = found
            .iter()
            .map(|(c, ms)| {
                if c == k {
                    (self.method_fit(ms, argc), false)
                } else if virtual_ok && ms.iter().any(|m| m.is_virtual) && self.r.is_ancestor(c, k)
                {
                    (Verdict::Possible, true)
                } else {
                    (Verdict::Other, false)
                }
            })
            .collect();
        combine(&vs)
    }

    /// The verdict of `x.m(…)` on a receiver of type `t`.
    fn on_receiver(&self, t: &Ty, argc: Option<usize>) -> (Verdict, bool) {
        let Some(k) = &self.t.class else {
            return (Verdict::Other, false);
        };
        match t {
            Ty::External | Ty::Seq(_) | Ty::Pair(..) | Ty::Map(..) => (Verdict::Other, false),
            Ty::Unknown => {
                // No other class declares the name: the target.
                if self.declaring.iter().all(|c| *c == k.key) {
                    let ms = self.r.members(k);
                    let v = ms
                        .by_name
                        .get(&self.name)
                        .map_or(Verdict::This, |ms| self.method_fit(ms, argc));
                    (v, false)
                } else {
                    (Verdict::Possible, false)
                }
            }
            Ty::Class(cs) => {
                let vs: Vec<(Verdict, bool)> = cs
                    .iter()
                    .map(|c| {
                        let found = self.r.lookup(c, &self.name, 0);
                        if found.is_empty() {
                            // A base outside the project may have it.
                            (Verdict::Other, false)
                        } else {
                            self.found_verdict(&found, argc, true)
                        }
                    })
                    .collect();
                combine(&vs)
            }
        }
    }

    fn usings(&self, f: &PFile) -> Rc<Usings> {
        if let Some(u) = self.usings.borrow().get(&f.path) {
            return u.clone();
        }
        let u = Rc::new(using_namespaces(f));
        self.usings.borrow_mut().insert(f.path.clone(), u.clone());
        u
    }

    /// The free functions a bare `name(…)` in `f` (namespaces `ns`) may call, by the
    /// innermost namespace that declares one.
    /// `adl`: the namespaces of the arguments' classes (argument-dependent lookup adds
    /// their functions to an unqualified call's candidates).
    fn free_verdict(
        &self,
        f: &PFile,
        ns: &[String],
        qual: Option<&[String]>,
        argc: Option<usize>,
        adl: &[Vec<String>],
    ) -> Verdict {
        let Some(tf) = &self.target_free else {
            return Verdict::Other;
        };
        // An anonymous namespace is transparent in its own file.
        let own = |d: &FreeDecl| -> Option<Vec<String>> {
            if let Some(p) = &d.internal
                && *p != f.path
                && !is_header(p)
            {
                return None;
            }
            let mut out = Vec::new();
            for s in &d.ns {
                if let Some(p) = s.strip_prefix("(anon ").and_then(|s| s.strip_suffix(')')) {
                    if p != f.path && !is_header(p) {
                        return None;
                    }
                    continue;
                }
                out.push(s.clone());
            }
            Some(out)
        };
        let use_ns: Vec<String> = ns
            .iter()
            .filter(|s| !s.starts_with("(anon "))
            .cloned()
            .collect();
        let mut cands: Vec<(usize, &FreeDecl)> = Vec::new();
        let mut by_adl: Vec<&FreeDecl> = Vec::new();
        let usings = self.usings(f);
        for (_, d) in &self.frees {
            let Some(dns) = own(d) else { continue };
            if qual.is_none() && adl.contains(&dns) {
                by_adl.push(d);
            }
            let depth = match qual {
                Some(q) if q.first().is_some_and(String::is_empty) => {
                    // `::ns::f`: from the global namespace only.
                    if dns[..] != q[1..] {
                        continue;
                    }
                    1
                }
                Some(q) => {
                    let q: Vec<String> = q.iter().filter(|s| !s.is_empty()).cloned().collect();
                    // `ns::f`: `ns` from an enclosing namespace, else by its end.
                    let mut hit = None;
                    for i in (0..=use_ns.len()).rev() {
                        let mut want = use_ns[..i].to_vec();
                        want.extend(q.iter().cloned());
                        if dns == want {
                            hit = Some(i + 1);
                            break;
                        }
                    }
                    match hit {
                        Some(h) => h,
                        None if dns.ends_with(&q) => 0,
                        None => continue,
                    }
                }
                None => {
                    let declared = |u: &Vec<String>| {
                        u.last().is_some_and(|l| *l == self.name) && u[..u.len() - 1] == dns[..]
                    };
                    if usings.names.iter().any(declared) {
                        // `using ns::f;` declares `f` where it stands.
                        use_ns.len() + 2
                    } else if dns.len() <= use_ns.len() && use_ns[..dns.len()] == dns[..] {
                        dns.len() + 1
                    } else if usings.namespaces.iter().any(|u| dns.ends_with(u)) {
                        0
                    } else {
                        continue;
                    }
                }
            };
            cands.push((depth, d));
        }
        if cands.is_empty() && by_adl.is_empty() {
            // Nothing declared in view: argument-dependent lookup, or an include the
            // lines do not show.
            return if tf
                .internal
                .as_ref()
                .is_some_and(|p| *p != f.path && !is_header(p))
            {
                Verdict::Other
            } else {
                Verdict::Possible
            };
        }
        let best = cands.iter().map(|(d, _)| *d).max().unwrap_or(0);
        let fits: Vec<&FreeDecl> = cands
            .iter()
            .filter(|(d, _)| *d == best)
            .map(|(_, d)| *d)
            .chain(by_adl)
            .filter(|d| arity_ok(d.arity, argc))
            .collect();
        let target_in = fits.iter().any(|d| d.same_fn(tf));
        let others = fits.iter().any(|d| !d.same_fn(tf));
        match (target_in, others) {
            (true, false) => Verdict::This,
            (true, true) => Verdict::Possible,
            (false, _) => Verdict::Other,
        }
    }

    /// The namespaces argument-dependent lookup searches for `call`: those around each
    /// argument's project class (`leveldb::Options` → `leveldb`).
    fn adl_namespaces(&self, f: &Rc<PFile>, call: Node, ctx: &Ctx) -> Vec<Vec<String>> {
        let mut out: Vec<Vec<String>> = Vec::new();
        let Some(args) = call.child_by_field_name("arguments") else {
            return out;
        };
        for a in kids(args) {
            let mut t = self.r.expr_ty(f, a, ctx, 0);
            if let Ty::Seq(e) = t {
                t = *e;
            }
            if let Ty::Class(cs) = t {
                for c in cs {
                    let parts: Vec<String> = c.key.split("::").map(str::to_string).collect();
                    for i in 1..parts.len() {
                        let ns: Vec<String> = parts[..i]
                            .iter()
                            .filter(|s| !s.starts_with("(anon "))
                            .cloned()
                            .collect();
                        if !ns.is_empty() && !out.contains(&ns) {
                            out.push(ns);
                        }
                    }
                }
            }
        }
        out
    }

    /// A constructor target: the verdict of a whole-word `K` that builds a `K` (`new
    /// K(…)`, `K x(…)`, `K x;`, `K x[n];`, `K(…)`, `K{…}`, `std::make_unique<K>(…)`,
    /// `: K(…)` in a derived constructor, a base class, a field of type `K`), by the
    /// number of arguments. A pointer, a reference, a parameter, a return type: Other.
    fn ctor_verdict(&self, f: &Rc<PFile>, b: usize) -> (Verdict, bool, bool, bool) {
        let other = (Verdict::Other, false, false, false);
        let Some(k) = &self.t.class else {
            return other;
        };
        let Some(n) = f
            .tree
            .root_node()
            .descendant_for_byte_range(b, b + self.name.len())
        else {
            return other;
        };
        if !matches!(
            n.kind(),
            "identifier" | "type_identifier" | "field_identifier" | "namespace_identifier"
        ) {
            return other;
        }
        // The whole type name: `ns::K`, `K<T>`.
        let mut x = n;
        while let Some(p) = x.up() {
            let up = matches!(p.kind(), "qualified_identifier" | "template_type")
                && p.child_by_field_name("name") == Some(x);
            if !up {
                break;
            }
            x = p;
        }
        let Some(p) = x.up() else {
            return other;
        };
        let count =
            |a: Option<Node>| a.map(|a| kids(a).iter().filter(|k| k.kind() != "comment").count());
        let argc: Option<usize> = match p.kind() {
            "new_expression" if p.child_by_field_name("type") == Some(x) => {
                Some(count(p.child_by_field_name("arguments")).unwrap_or(0))
            }
            "declaration" | "field_declaration" if p.child_by_field_name("type") == Some(x) => {
                let mut c = p.walk();
                let ds: Vec<Node> = p.children_by_field_name("declarator", &mut c).collect();
                // `K x(a, b);` in a body: the grammar reads a function declaration
                // when the arguments are plain names (C++'s "most vexing parse").
                let in_body = enclosing_fn(p).is_some();
                let built = ds.into_iter().find_map(|d| match d.kind() {
                    "identifier" | "field_identifier" | "array_declarator" => Some(Some(0)),
                    "function_declarator" if in_body => {
                        let n = count(d.child_by_field_name("parameters")).unwrap_or(0);
                        (n > 0).then_some(Some(n))
                    }
                    "init_declarator" => match d.child_by_field_name("value") {
                        Some(v) if matches!(v.kind(), "argument_list" | "initializer_list") => {
                            Some(count(Some(v)))
                        }
                        _ => None,
                    },
                    _ => None,
                });
                match built {
                    Some(a) => a,
                    None => return other,
                }
            }
            "call_expression" if p.child_by_field_name("function") == Some(x) => {
                count(p.child_by_field_name("arguments"))
            }
            "compound_literal_expression" if p.child_by_field_name("type") == Some(x) => {
                count(p.child_by_field_name("value"))
            }
            "type_descriptor" => {
                // `std::make_unique<K>(…)`
                let Some(tal) = p.up().filter(|a| a.kind() == "template_argument_list") else {
                    return other;
                };
                if kids(tal).first() != Some(&p) {
                    return other;
                }
                let Some(tfn) = tal.up().filter(|t| t.kind() == "template_function") else {
                    return other;
                };
                let nm = tfn
                    .child_by_field_name("name")
                    .map_or("", |n| text(n, &f.src));
                if !matches!(
                    nm,
                    "make_unique" | "make_shared" | "MakeUnique" | "MakeShared"
                ) {
                    return other;
                }
                let mut top = tfn;
                while let Some(q) = top.up().filter(|q| {
                    q.kind() == "qualified_identifier" && q.child_by_field_name("name") == Some(top)
                }) {
                    top = q;
                }
                match top.up().filter(|c| {
                    c.kind() == "call_expression" && c.child_by_field_name("function") == Some(top)
                }) {
                    Some(c) => count(c.child_by_field_name("arguments")),
                    None => return other,
                }
            }
            // `Derived(…) : K(…)`
            "field_initializer" => count(
                kids(p)
                    .into_iter()
                    .find(|a| matches!(a.kind(), "argument_list" | "initializer_list")),
            ),
            // `class D : public K`: D's constructors build a K (the default one unless a
            // `: K(…)` says otherwise).
            "base_class_clause" => Some(0),
            _ => return other,
        };
        let ctx = self.r.ctx_of(f, x);
        let prefixes = self.r.ctx_prefixes(&ctx);
        let Some((parts, _)) = name_parts(x, &f.src) else {
            return other;
        };
        let cs = self.r.resolve_class(&parts, &prefixes);
        if !cs.contains(k) {
            return other;
        }
        let v = if self.t.any_ctor {
            Verdict::This
        } else {
            match self.r.members(k).by_name.get(&k.name) {
                Some(ms) => self.method_fit(ms, argc),
                None => Verdict::This,
            }
        };
        let v = if cs.len() > 1 && v == Verdict::This {
            Verdict::Possible
        } else {
            v
        };
        (v, false, false, false)
    }

    /// The verdict, `dispatch`, `import` and `stored` of one whole-word `name`.
    fn verdict(&self, f: &Rc<PFile>, b: usize) -> (Verdict, bool, bool, bool) {
        let name = self.name.as_str();
        if self.c_owns(f)
            || f.tree
                .root_node()
                .descendant_for_byte_range(b, b + name.len())
                .is_some_and(|n| disabled(n, &f.src))
        {
            return (Verdict::Other, false, false, false);
        }
        if self.t.ctor {
            return self.ctor_verdict(f, b);
        }
        let occ = occurrence(f, b, name);
        let method = self.t.class.is_some();
        match occ {
            Occ::Other => (Verdict::Other, false, false, false),
            Occ::Macro => (Verdict::Possible, false, false, false),
            Occ::InClass(cls, arity, is_def) => {
                let Some(k) = &self.t.class else {
                    return (Verdict::Other, false, false, false);
                };
                let same = class_key(f, cls).is_some_and(|key| key == k.key);
                if same && !is_def && arity.1 == self.t.arity.1 {
                    (Verdict::This, false, true, false)
                } else {
                    (Verdict::Other, false, false, false)
                }
            }
            Occ::Free(d, is_def) => match &self.target_free {
                Some(tf) if !is_def && d.same_fn(tf) => (Verdict::This, false, true, false),
                _ => (Verdict::Other, false, false, false),
            },
            Occ::Member(recv, argc) => {
                if !method {
                    return (Verdict::Other, false, false, false);
                }
                let ctx = self.r.ctx_of(f, recv);
                let t = self.r.expr_ty(f, recv, &ctx, 0);
                let (v, d) = self.on_receiver(&t, argc);
                (v, d, false, false)
            }
            Occ::Qualified(parts, argc, node) => {
                let ctx = self.r.ctx_of(f, node);
                let prefixes = self.r.ctx_prefixes(&ctx);
                let scope: Vec<String> = parts.iter().filter(|s| !s.is_empty()).cloned().collect();
                // `PosixDefaultEnv::f()` with `using PosixDefaultEnv = SingletonEnv<PosixEnv>;`
                let aliased = match scope.as_slice() {
                    [one] => f.alias(one, node.start_byte()).and_then(|t| {
                        match self.r.ty_of_type(f, t, &prefixes, &[], 0) {
                            Ty::Class(cs) => Some(cs),
                            _ => None,
                        }
                    }),
                    _ => None,
                };
                let cs = if let Some(cs) = aliased {
                    cs
                } else if scope.is_empty() {
                    Vec::new()
                } else {
                    self.r.resolve_class(&parts, &prefixes)
                };
                let stored = argc.is_none() && stored_value(node);
                if !cs.is_empty() {
                    if !method {
                        return (Verdict::Other, false, false, false);
                    }
                    let vs: Vec<(Verdict, bool)> = cs
                        .iter()
                        .map(|c| self.found_verdict(&self.r.lookup(c, name, 0), argc, false))
                        .collect();
                    let (v, d) = combine(&vs);
                    return (v, d, false, stored && v == Verdict::This);
                }
                if method {
                    // `K::m` where `K` is no class the index knows: by the name.
                    let k = self.t.class.as_ref().map(|k| k.name.as_str()).unwrap_or("");
                    if scope.last().is_some_and(|s| s == k) {
                        return (Verdict::Possible, false, false, false);
                    }
                    return (Verdict::Other, false, false, false);
                }
                let v = self.free_verdict(f, &ctx.ns, Some(&parts), argc, &[]);
                (v, false, false, stored && v == Verdict::This)
            }
            Occ::Bare(argc, node) => {
                let ctx = self.r.ctx_of(f, node);
                let stored = argc.is_none() && stored_value(node);
                // The method's class, its bases, then the classes around it.
                let mut classes: Vec<ClassRef> = ctx.cls.iter().cloned().collect();
                if let Some(c) = &ctx.cls {
                    let mut parts: Vec<&str> = c.key.split("::").collect();
                    while parts.len() > 1 {
                        parts.pop();
                        if let Some(o) = self.r.class_by_key(&parts.join("::")) {
                            classes.push(o);
                        }
                    }
                }
                for c in &classes {
                    let found = self.r.lookup(c, name, 0);
                    if found.is_empty() {
                        continue;
                    }
                    if !method {
                        return (Verdict::Other, false, false, false);
                    }
                    // `m()` is `this->m()`: virtual.
                    let (v, d) = self.found_verdict(&found, argc, true);
                    return (v, d, false, stored && v == Verdict::This);
                }
                if method {
                    // A method named on its own in a function whose class is lost.
                    let v = if ctx.lost_class {
                        Verdict::Possible
                    } else {
                        Verdict::Other
                    };
                    return (v, false, false, false);
                }
                let adl = match node.up() {
                    Some(call)
                        if call.kind() == "call_expression" && argc.is_some_and(|n| n > 0) =>
                    {
                        self.adl_namespaces(f, call, &ctx)
                    }
                    _ => Vec::new(),
                };
                let v = self.free_verdict(f, &ctx.ns, None, argc, &adl);
                (v, false, false, stored && v == Verdict::This)
            }
        }
    }
}

/// The classes that declare a member `name` in the files of `lines` (in a class body,
/// or `R K::name(…) {` out of line).
fn declaring_classes(r: &R, lines: &[(String, usize)], name: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut seen: HashSet<(&str, usize)> = HashSet::new();
    for (p, line) in lines {
        if !seen.insert((p.as_str(), *line)) {
            continue;
        }
        let Some(f) = r.cx.file(p) else { continue };
        for b in words_on_line(&f, *line, name) {
            let Some(n) = f
                .tree
                .root_node()
                .descendant_for_byte_range(b, b + name.len())
            else {
                continue;
            };
            if !matches!(n.kind(), "identifier" | "field_identifier") {
                continue;
            }
            let mut id = n;
            if let Some(q) = n.up().filter(|q| q.kind() == "qualified_identifier") {
                id = q;
            }
            if !id.up().is_some_and(|p| {
                p.kind() == "function_declarator" && p.child_by_field_name("declarator") == Some(id)
            }) {
                continue;
            }
            let key = if id.kind() == "qualified_identifier" {
                let Some((mut parts, _)) = name_parts(id, &f.src) else {
                    continue;
                };
                parts.pop();
                if !parts
                    .last()
                    .is_some_and(|p| p.chars().next().is_some_and(char::is_uppercase))
                {
                    continue;
                }
                let ctx = Ctx {
                    ns: ns_of(&f, id),
                    cls: None,
                    lost_class: false,
                };
                let prefixes = r.ctx_prefixes(&ctx);
                match r.resolve_class(&parts, &prefixes).into_iter().next() {
                    Some(c) => c.key,
                    None => format!("?{}", parts.join("::")),
                }
            } else {
                let Some(decl) = id.up().and_then(|fd| {
                    let mut d = fd;
                    while let Some(p) = d.up() {
                        d = p;
                        if matches!(
                            p.kind(),
                            "function_definition" | "field_declaration" | "declaration"
                        ) {
                            return Some(p);
                        }
                    }
                    None
                }) else {
                    continue;
                };
                let Some(cls) = member_of_class(decl) else {
                    continue;
                };
                let Some(key) = class_key(&f, cls) else {
                    continue;
                };
                key
            };
            if !out.contains(&key) {
                out.push(key);
            }
        }
    }
    out
}

/// The function definition whose name is on 1-based `line`.
fn fn_at_line(f: &PFile, line: usize) -> Option<Node<'_>> {
    let mut stack = vec![f.tree.root_node()];
    while let Some(n) = stack.pop() {
        if n.start_position().row + 1 > line || n.end_position().row + 1 < line {
            continue;
        }
        if n.kind() == "function_definition"
            && let Some(id) = n
                .child_by_field_name("declarator")
                .and_then(fn_declarator)
                .and_then(|fd| fd.child_by_field_name("declarator"))
                .and_then(decl_name)
            && f.line_of(id) == line
        {
            return Some(n);
        }
        stack.extend(kids(n));
    }
    None
}

// ---------------------------------------------------------------------------------
// Guards (L3)
// ---------------------------------------------------------------------------------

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

/// A condition without its parentheses or its `condition_clause`.
fn bare_cond(mut c: Node) -> Node {
    for _ in 0..4 {
        match c.kind() {
            "condition_clause" => match c.child_by_field_name("value") {
                Some(v) => c = v,
                None => return c,
            },
            "parenthesized_expression" => match c.named_child(0) {
                Some(v) => c = v,
                None => return c,
            },
            _ => return c,
        }
    }
    c
}

/// The guard of a use (`c::guard_of` in C++'s syntax): the innermost `if` / `while` /
/// `for` condition, `switch … case`, `?:` or `&&` / `||` left side around it, the early
/// exits before it in each enclosing block, and up to [`OUTER_GUARDS`] conditions
/// around the innermost one.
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
    let mut callee = n;
    while let Some(p) = callee.up().filter(|p| {
        matches!(
            p.kind(),
            "field_expression" | "qualified_identifier" | "template_function" | "template_method"
        ) && p
            .child_by_field_name("field")
            .or(p.child_by_field_name("name"))
            == Some(callee)
    }) {
        callee = p;
    }
    let called = callee.up().is_some_and(|p| {
        p.kind() == "call_expression" && p.child_by_field_name("function") == Some(callee)
    });
    if !called {
        let mut up = callee.up();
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
            "function_definition" | "lambda_expression" => break,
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
            "for_range_loop" if !full => {
                if c.child_by_field_name("body") == Some(prev)
                    && let Some(r) = c.child_by_field_name("right")
                {
                    let d = c
                        .child_by_field_name("declarator")
                        .map_or(String::new(), |d| flat(d, src));
                    push(
                        (row(r), format!("for {d} : {}", flat(r, src))),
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
                if let Some(op @ ("&&" | "||" | "and" | "or")) = op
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
/// (`if (!C)` → `if C`). `return`, `continue`, `break`, `goto`, `throw`, `abort()`,
/// `exit(…)` exit.
fn exit_guard(x: Node, src: &str) -> Option<Guard> {
    if x.kind() != "if_statement" || x.child_by_field_name("alternative").is_some() {
        return None;
    }
    let body = x.child_by_field_name("consequence")?;
    let last = if body.kind() == "compound_statement" {
        kids(body).into_iter().rfind(|c| c.kind() != "comment")?
    } else {
        body
    };
    let exits = match last.kind() {
        "return_statement" | "continue_statement" | "break_statement" | "goto_statement"
        | "throw_statement" => true,
        "expression_statement" => last
            .named_child(0)
            .filter(|e| e.kind() == "call_expression")
            .and_then(|e| e.child_by_field_name("function"))
            .is_some_and(|f| {
                matches!(
                    text(f, src),
                    "abort" | "exit" | "_exit" | "std::abort" | "std::exit"
                )
            }),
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
        ("unary_expression", Some("!" | "not")) => {
            format!("if {}", flat(c.child_by_field_name("argument")?, src))
        }
        _ => format!("unless {}", flat(c, src)),
    };
    Some((c.start_position().row + 1, g))
}

// ---------------------------------------------------------------------------------
// gtest fixtures (L3)
// ---------------------------------------------------------------------------------

/// The classes of `f` that are gtest fixtures: they derive from `testing::Test` (or
/// `TestWithParam`), or from a fixture of the same file. By name.
fn fixtures(f: &PFile) -> HashSet<String> {
    let mut bases: Vec<(String, Vec<String>)> = Vec::new();
    let mut stack = vec![f.tree.root_node()];
    while let Some(n) = stack.pop() {
        if is_class_node(n)
            && n.child_by_field_name("body").is_some()
            && let Some(nm) = n.child_by_field_name("name")
            && let Some(clause) = kids(n)
                .into_iter()
                .find(|k| k.kind() == "base_class_clause")
        {
            let bs: Vec<String> = kids(clause)
                .into_iter()
                .filter_map(|b| name_parts(b, &f.src))
                .filter_map(|(ps, _)| ps.last().cloned())
                .collect();
            bases.push((text(nm, &f.src).to_string(), bs));
        }
        if !matches!(n.kind(), "function_definition") {
            stack.extend(kids(n));
        }
    }
    let mut out: HashSet<String> = HashSet::new();
    loop {
        let before = out.len();
        for (c, bs) in &bases {
            if bs
                .iter()
                .any(|b| GTEST_BASES.contains(&b.as_str()) || out.contains(b))
            {
                out.insert(c.clone());
            }
        }
        if out.len() == before {
            break;
        }
    }
    // A fixture's subclasses are fixtures; a test's fixture is its own class.
    let _ = &bases;
    out
}

/// The gtest tests of `f` whose fixture is `fixture` or derives from it in `f`, as
/// (`Suite.Name`, line).
fn fixture_tests(f: &PFile, fixture: &str) -> Vec<(String, usize)> {
    // Fixtures that derive from `fixture` in this file.
    let mut family: HashSet<String> = HashSet::from([fixture.to_string()]);
    let mut stack = vec![f.tree.root_node()];
    let mut edges: Vec<(String, Vec<String>)> = Vec::new();
    let mut tests: Vec<(String, String, usize)> = Vec::new();
    while let Some(n) = stack.pop() {
        if is_class_node(n)
            && n.child_by_field_name("body").is_some()
            && let Some(nm) = n.child_by_field_name("name")
            && let Some(clause) = kids(n)
                .into_iter()
                .find(|k| k.kind() == "base_class_clause")
        {
            let bs: Vec<String> = kids(clause)
                .into_iter()
                .filter_map(|b| name_parts(b, &f.src))
                .filter_map(|(ps, _)| ps.last().cloned())
                .collect();
            edges.push((text(nm, &f.src).to_string(), bs));
        }
        if n.kind() == "function_definition" {
            if let Some(fx) = fixture_of(n, &f.src)
                && let Some(fd) = n.child_by_field_name("declarator")
                && let Some(ps) = fd.child_by_field_name("parameters")
            {
                let parts: Vec<String> = kids(ps)
                    .into_iter()
                    .map(|p| text(p, &f.src).trim().to_string())
                    .collect();
                if parts.len() == 2 {
                    let line = fd
                        .child_by_field_name("declarator")
                        .map_or(f.line_of(n), |m| f.line_of(m));
                    tests.push((fx.to_string(), format!("{}.{}", parts[0], parts[1]), line));
                }
            }
            continue;
        }
        stack.extend(kids(n));
    }
    loop {
        let before = family.len();
        for (c, bs) in &edges {
            if bs.iter().any(|b| family.contains(b)) {
                family.insert(c.clone());
            }
        }
        if family.len() == before {
            break;
        }
    }
    let mut out: Vec<(String, usize)> = tests
        .into_iter()
        .filter(|(fx, _, _)| family.contains(fx))
        .map(|(_, t, l)| (t, l))
        .collect();
    out.sort_by_key(|(_, l)| *l);
    out
}

impl Spec for CppSpec {
    fn language(&self) -> Language {
        Language::Cpp
    }

    fn enclosing_fns(&self, root: &Path, name: &str, lines: &[(String, usize)]) -> Vec<LineFn> {
        table::CPP.enclosing_fns(root, name, lines)
    }

    fn in_test_code(&self, root: &Path, lines: &[(String, usize)]) -> Vec<bool> {
        table::CPP.in_test_code(root, lines)
    }

    fn bodies_name(&self, root: &Path, lines: &[(String, usize)], words: &[String]) -> Vec<bool> {
        table::CPP.bodies_name(root, lines, words)
    }

    fn bodies_name_groups(
        &self,
        root: &Path,
        lines: &[(String, usize)],
        groups: &[Vec<String>],
    ) -> Vec<u64> {
        table::CPP.bodies_name_groups(root, lines, groups)
    }

    /// A class definition: `class|struct|union [EXPORT_MACRO] [Outer::]T [final]` and a
    /// base clause, a body or the end of the line (not `class T;`).
    fn type_def_pattern(&self, t: &str) -> Option<String> {
        Some(format!(
            r"\b(class|struct|union)\s+([A-Z][A-Z0-9_]*\s+)?(\w+::)*{}\b\s*(final\b\s*)?($|\{{|:[^:])",
            regex::escape(t)
        ))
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
                cx.file(p)
                    .and_then(|f| {
                        words_on_line(&f, *line, name).into_iter().find_map(|b| {
                            let n = f
                                .tree
                                .root_node()
                                .descendant_for_byte_range(b, b + name.len())?;
                            matches!(n.kind(), "identifier" | "field_identifier")
                                .then(|| guard_of(n, &f.src))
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
            if matches!(
                n.kind(),
                "parameter_declaration"
                    | "optional_parameter_declaration"
                    | "declaration"
                    | "for_range_loop"
            ) {
                let mut c = n.walk();
                let ds: Vec<Node> = n.children_by_field_name("declarator", &mut c).collect();
                for d in ds {
                    if fn_declarator(d).is_none()
                        && let Some(id) = decl_name(d)
                    {
                        out.insert(text(id, &f.src).to_string());
                    }
                }
            }
            stack.extend(kids(n));
        }
        out
    }

    fn guard_stop_words(&self) -> &'static [&'static str] {
        &[
            "NULL",
            "nullptr",
            "true",
            "false",
            "this",
            "std",
            "auto",
            "bool",
            "sizeof",
            "int",
            "void",
            "char",
            "const",
            "unsigned",
            "signed",
            "long",
            "short",
            "size_t",
            "ssize_t",
            "uint8_t",
            "uint16_t",
            "uint32_t",
            "uint64_t",
            "int8_t",
            "int16_t",
            "int32_t",
            "int64_t",
            "struct",
            "class",
            "union",
            "enum",
            "if",
            "switch",
            "case",
            "default",
            "value",
            "passed",
            "for",
            "while",
            "assert",
            "string",
            "size",
            "empty",
            "ok",
            "static_cast",
            "reinterpret_cast",
            "const_cast",
            "dynamic_cast",
            "memcmp",
            "memcpy",
            "memset",
            "strlen",
            "strcmp",
            "begin",
            "end",
            "push_back",
            "data",
        ]
    }

    /// A gtest fixture's constructor, destructor, `SetUp` or `TearDown`: gtest runs it
    /// for each test of the fixture (and of the fixtures that derive from it in its
    /// file).
    fn walk_depth(&self) -> usize {
        WALK_DEPTH
    }

    fn hub_by_callers(&self) -> bool {
        true
    }

    fn walk_functions(&self) -> usize {
        WALK_FUNCTIONS
    }

    fn hook_tests(&self, root: &Path, path: &str, line: usize) -> Option<Vec<(String, usize)>> {
        let cx = shared_cx(root).ok()?;
        let f = cx.file(path)?;
        let Some(func) = fn_at_line(&f, line) else {
            // A fixture's class line (its fields' and bases' constructors run for each
            // of its tests).
            let mut stack = vec![f.tree.root_node()];
            while let Some(n) = stack.pop() {
                if n.start_position().row + 1 > line || n.end_position().row + 1 < line {
                    continue;
                }
                if is_class_node(n)
                    && n.child_by_field_name("body").is_some()
                    && let Some(nm) = n.child_by_field_name("name")
                    && f.line_of(nm) == line
                {
                    let cls = text(nm, &f.src).to_string();
                    if !fixtures(&f).contains(&cls) {
                        return None;
                    }
                    let tests = fixture_tests(&f, &cls);
                    return (!tests.is_empty()).then_some(tests);
                }
                stack.extend(kids(n));
            }
            return None;
        };
        let fd = func
            .child_by_field_name("declarator")
            .and_then(fn_declarator)?;
        let q = fd.child_by_field_name("declarator")?;
        let id = decl_name(q)?;
        let nm = text(id, &f.src).trim_start_matches('~').trim().to_string();
        let cls_name = if let Some(c) = member_of_class(func) {
            text(c.child_by_field_name("name")?, &f.src).to_string()
        } else if q.kind() == "qualified_identifier" {
            let (mut parts, _) = name_parts(q, &f.src)?;
            parts.pop();
            parts.pop()?
        } else {
            return None;
        };
        let hook = nm == cls_name || matches!(nm.as_str(), "SetUp" | "TearDown");
        if !hook || !fixtures(&f).contains(&cls_name) {
            return None;
        }
        let tests = fixture_tests(&f, &cls_name);
        (!tests.is_empty()).then_some(tests)
    }

    fn bind(
        &self,
        root: &Path,
        at: &str,
        name: &str,
        lines: &[(String, usize)],
        type_defs: &dyn Fn(&str) -> Vec<(String, usize)>,
    ) -> Result<Binding> {
        let (at_path, at_line) = parse_at(at)?;
        let cx = shared_cx(root)?;
        let Some(tf) = cx.file(&at_path) else {
            bail!("at: cannot read {at_path}")
        };
        let r = R {
            cx: &cx,
            td: type_defs,
        };
        let (t, class, target_free) = if let Some((node, fd)) = find_target(&tf, name, at_line) {
            let q = fd
                .child_by_field_name("declarator")
                .expect("find_target checked the declarator");
            let ctx = r.ctx_of(&tf, q);
            let in_class = member_of_class(node).is_some();
            let class = if in_class || q.kind() == "qualified_identifier" {
                ctx.cls.clone()
            } else {
                None
            };
            let ctor = class.as_ref().is_some_and(|c| c.name == name);
            if q.kind() == "qualified_identifier" && class.is_none() && ctx.lost_class {
                bail!("at: the class of `{name}` at {at} is not found");
            }
            let mut arity = arity_of(fd, &tf.src);
            let mut is_static = has_storage(node, &tf.src, "static");
            // An out-of-line method: its declaration in the class has the default arguments
            // and `static`.
            if let Some(c) = &class
                && !in_class
                && let Some(ms) = r.members(c).by_name.get(name)
                && let Some(m) = ms
                    .iter()
                    .find(|m| m.kind == MemKind::Method && m.arity.1 == arity.1)
            {
                arity = m.arity;
                is_static |= m.is_static;
            }
            let target_free = if class.is_none() {
                free_decls_of(&tf, node, fd, q, name)
            } else {
                None
            };
            let t = Target {
                line: at_line,
                class: class.clone(),
                is_static,
                ns: target_free
                    .as_ref()
                    .map(|d| d.ns.clone())
                    .unwrap_or_default(),
                internal: target_free.as_ref().is_some_and(|d| d.internal.is_some()),
                arity,
                first_row: node.start_position().row,
                last_row: node.end_position().row,
                ctor,
                any_ctor: false,
            };
            (t, class, target_free)
        } else if let Some(cn) = class_at(&tf, name, at_line) {
            let Some(key) = class_key(&tf, cn) else {
                bail!("at: the class `{name}` at {at} has no name the binder reads");
            };
            let c = ClassRef {
                key,
                name: name.to_string(),
                path: at_path.clone(),
                byte: cn.start_byte(),
            };
            let t = Target {
                line: at_line,
                class: Some(c.clone()),
                is_static: false,
                ns: Vec::new(),
                internal: false,
                arity: (0, usize::MAX),
                first_row: cn.start_position().row,
                last_row: cn.end_position().row,
                ctor: true,
                any_ctor: true,
            };
            (t, Some(c), None)
        } else {
            bail!("at: no function, method or class `{name}` is defined at {at}");
        };
        // A destructor `~K` runs where a `K` is built (at the end of its scope, or at its
        // `delete`): its uses are the constructions of `K`, as for the class line.
        // leveldb's `MutexLock l(&mutex_);` unlocks in `~MutexLock`.
        let dtor = name
            .strip_prefix('~')
            .filter(|k| class.as_ref().is_some_and(|c| c.name == *k));
        let t = if dtor.is_some() {
            Target {
                is_static: false,
                arity: (0, usize::MAX),
                ctor: true,
                any_ctor: true,
                ..t
            }
        } else {
            t
        };
        let name = dtor.unwrap_or(name);
        // The free functions of the same name the lines' files declare.
        let mut frees: Vec<(String, FreeDecl)> = Vec::new();
        if let Some(td) = &target_free {
            frees.push((at_path.clone(), td.clone()));
            let mut files: Vec<&str> = lines.iter().map(|(p, _)| p.as_str()).collect();
            files.sort();
            files.dedup();
            for p in files {
                if let Some(f) = cx.file(p) {
                    for (d, _, _) in free_decls(&f, name) {
                        if !frees
                            .iter()
                            .any(|(_, x)| x.same_fn(&d) && x.arity == d.arity)
                        {
                            frees.push((p.to_string(), d));
                        }
                    }
                }
            }
        }
        let mut declaring = if class.is_some() {
            declaring_classes(&r, lines, name)
        } else {
            Vec::new()
        };
        if let Some(c) = &class
            && !declaring.contains(&c.key)
        {
            declaring.push(c.key.clone());
        }
        let b = Bound {
            r,
            t,
            name: name.to_string(),
            at_path: at_path.clone(),
            declaring,
            frees,
            target_free,
            usings: RefCell::new(HashMap::new()),
            c_owns: RefCell::new(HashMap::new()),
        };
        let mut out = Vec::new();
        for (p, line) in lines {
            if *p == b.at_path && *line == b.t.line {
                continue;
            }
            let (mut verdict, mut dispatch) = (Verdict::Other, false);
            let (mut uses, mut stores, mut imports) = (0usize, 0usize, 0usize);
            let mut lf = LineFn::default();
            if let Some(f) = cx.file(p) {
                lf = table::CPP.enclosing_fn(p, &f.src, &f.tree, name, *line);
                for at in words_on_line(&f, *line, name) {
                    let (v, d, import, stored) = b.verdict(&f, at);
                    // A field or a base class of `C` is built when a `C` is: the line
                    // is in the class `C` (`--at` on its class line).
                    if v != Verdict::Other
                        && lf.caller.is_none()
                        && b.t.ctor
                        && let Some(n) = f
                            .tree
                            .root_node()
                            .descendant_for_byte_range(at, at + name.len())
                        && let Some(c) = class_around(n)
                        && let Some(nm) = c.child_by_field_name("name")
                        && let Some((ps, _)) = name_parts(nm, &f.src)
                    {
                        lf.caller = ps.last().cloned();
                        lf.caller_line = Some(f.line_of(nm));
                    }
                    if v != Verdict::Other {
                        if import {
                            imports += 1;
                        } else {
                            uses += 1;
                            stores += usize::from(stored);
                        }
                    }
                    if v > verdict {
                        verdict = v;
                        dispatch = d;
                    } else if v == verdict {
                        dispatch |= d;
                    }
                }
            }
            out.push(BoundLine {
                path: p.clone(),
                line: *line,
                verdict,
                caller: lf.caller,
                caller_line: lf.caller_line,
                caller_test: lf.caller_test,
                import: imports > 0 && uses == 0,
                dispatch: dispatch && verdict == Verdict::Possible,
                stored: verdict == Verdict::This && uses > 0 && uses == stores,
            });
        }
        let ns = b.t.ns.clone();
        Ok(Binding {
            target: Def {
                path: at_path,
                line: at_line,
                impl_type: class.as_ref().map(|c| c.name.clone()),
                in_trait: false,
                trait_impl: None,
                has_self: class.is_some() && !b.t.is_static,
                free: class.is_none(),
                krate: String::new(),
                module: if b.t.internal { Vec::new() } else { ns },
                first_row: b.t.first_row,
                last_row: b.t.last_row,
            },
            lines: out,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bind `name` at `at` over the files; every line naming `name` outside a `//`
    /// comment is a line. Classes are found by the same regex the index runs.
    fn bind_in(
        files: &[(&str, &str)],
        at: &str,
        name: &str,
    ) -> Vec<(String, usize, Verdict, bool)> {
        let dir = tempfile::tempdir().unwrap();
        let mut lines = Vec::new();
        // The walk searches `K` for a destructor `~K`.
        let word = name.strip_prefix('~').unwrap_or(name);
        for (p, src) in files {
            let full = dir.path().join(p);
            std::fs::create_dir_all(full.parent().unwrap()).unwrap();
            std::fs::write(&full, src).unwrap();
            for (i, l) in src.lines().enumerate() {
                let w = regex::Regex::new(&format!(r"\b{}\b", regex::escape(word))).unwrap();
                if w.is_match(l) && !l.trim_start().starts_with("//") {
                    lines.push((p.to_string(), i + 1));
                }
            }
        }
        let owned: Vec<(String, String)> = files
            .iter()
            .map(|(p, s)| (p.to_string(), s.to_string()))
            .collect();
        let td = move |t: &str| -> Vec<(String, usize)> {
            let re = regex::Regex::new(&CPP.type_def_pattern(t).unwrap()).unwrap();
            let mut out = Vec::new();
            for (p, s) in &owned {
                for (i, l) in s.lines().enumerate() {
                    if re.is_match(l) {
                        out.push((p.clone(), i + 1));
                    }
                }
            }
            out
        };
        let b = CPP.bind(dir.path(), at, name, &lines, &td).unwrap();
        b.lines
            .into_iter()
            .map(|l| (l.path, l.line, l.verdict, l.import))
            .collect()
    }

    fn of(v: &[(String, usize, Verdict, bool)], want: Verdict) -> Vec<(String, usize)> {
        v.iter()
            .filter(|(_, _, x, imp)| *x == want && !imp)
            .map(|(p, l, _, _)| (p.clone(), *l))
            .collect()
    }

    fn at(p: &str, l: usize) -> (String, usize) {
        (p.to_string(), l)
    }

    /// A C file that has its own `target` calls it, not the C++ one: the C++ rule
    /// (same namespace and arity: one function) took `b.c:2` as a use, `c.c:2` as a
    /// possible one. A C file that only declares or calls it may reach an `extern "C"`
    /// C++ function.
    #[test]
    fn a_c_file_with_its_own_function_calls_it() {
        let v = bind_in(
            &[
                (
                    "a.cpp",
                    "int target() { return 1; }\nint f() { return target(); }\n",
                ),
                (
                    "b.c",
                    "int target(void) { return 2; }\nint g(void) { return target(); }\n",
                ),
                (
                    "c.c",
                    "static int target(void) { return 3; }\nint h(void) { return target(); }\n",
                ),
                (
                    "d.c",
                    "int target(void);\nint k(void) { return target(); }\n",
                ),
                ("e.c", "int m(void) { return target(); }\n"),
            ],
            "a.cpp:1",
            "target",
        );
        assert_eq!(
            of(&v, Verdict::This),
            vec![at("a.cpp", 2), at("d.c", 2), at("e.c", 1)]
        );
        assert_eq!(of(&v, Verdict::Possible), Vec::<(String, usize)>::new());
        let imports: Vec<(String, usize)> = v
            .iter()
            .filter(|(_, _, x, imp)| *x == Verdict::This && *imp)
            .map(|(p, l, _, _)| (p.clone(), *l))
            .collect();
        assert_eq!(
            imports,
            vec![at("d.c", 1)],
            "a prototype declares, it calls nothing"
        );
    }

    const STATUS_H: &str = r#"namespace leveldb {
class LEVELDB_EXPORT Status {
 public:
  bool IsNotFound() const { return code() == 1; }
  int code() const { return 1; }
};
class Other {
 public:
  bool IsNotFound() const;
};
}  // namespace leveldb
"#;

    #[test]
    fn a_method_is_used_through_typed_receivers() {
        let use_cc = r#"namespace leveldb {
struct Holder { Status st; Other* other; };
Status Get();
void F(Status* s, const Holder& h, Other o) {
  if (s->IsNotFound()) return;
  h.st.IsNotFound();
  h.other->IsNotFound();
  o.IsNotFound();
  Status local = Get();
  local.IsNotFound();
  auto x = Status();
  x.IsNotFound();
  Get().IsNotFound();
}
}  // namespace leveldb
"#;
        let v = bind_in(
            &[("include/status.h", STATUS_H), ("db/use.cc", use_cc)],
            "include/status.h:4",
            "IsNotFound",
        );
        assert_eq!(
            of(&v, Verdict::This),
            vec![
                at("db/use.cc", 5),
                at("db/use.cc", 6),
                at("db/use.cc", 10),
                at("db/use.cc", 12),
            ]
        );
        assert!(of(&v, Verdict::Other).contains(&at("db/use.cc", 7)));
        assert!(of(&v, Verdict::Other).contains(&at("db/use.cc", 8)));
        assert!(of(&v, Verdict::Other).contains(&at("include/status.h", 9)));
    }

    #[test]
    fn a_bare_call_finds_the_method_of_its_class_then_free_functions() {
        let src = r#"namespace leveldb {
static void Save(int x) {}
class Iter {
 public:
  void Save(int x);
  void Run();
};
void Iter::Save(int x) {}
void Iter::Run() {
  Save(1);
}
void Free() {
  Save(2);
}
}  // namespace leveldb
"#;
        let v = bind_in(&[("table/iter.cc", src)], "table/iter.cc:8", "Save");
        assert_eq!(of(&v, Verdict::This), vec![at("table/iter.cc", 10)]);
        let v = bind_in(&[("table/iter.cc", src)], "table/iter.cc:2", "Save");
        assert_eq!(of(&v, Verdict::This), vec![at("table/iter.cc", 13)]);
    }

    #[test]
    fn a_free_function_is_found_by_namespace_and_linkage() {
        let h = "namespace leveldb {\nvoid Encode(char* d, int v);\n}\n";
        let cc = "namespace leveldb {\nvoid Encode(char* d, int v) {}\n}\n";
        let user = r#"namespace leveldb {
void A(char* p) { Encode(p, 1); }
void B(char* p) { leveldb::Encode(p, 2); }
}
namespace other {
static void Encode(char* d, int v) {}
void C(char* p) { Encode(p, 3); }
}
"#;
        let v = bind_in(
            &[
                ("util/coding.h", h),
                ("util/coding.cc", cc),
                ("db/user.cc", user),
            ],
            "util/coding.cc:2",
            "Encode",
        );
        assert_eq!(
            of(&v, Verdict::This),
            vec![at("db/user.cc", 2), at("db/user.cc", 3)]
        );
        assert!(
            v.iter().any(|(p, l, x, imp)| p == "util/coding.h"
                && *l == 2
                && *x == Verdict::This
                && *imp)
        );
        assert!(of(&v, Verdict::Other).contains(&at("db/user.cc", 7)));
    }

    #[test]
    fn a_static_method_is_found_through_its_class() {
        let src = r#"namespace leveldb {
class WriteBatchInternal {
 public:
  static int Count(const int* b);
};
class Cache { public: int Count(); };
int WriteBatchInternal::Count(const int* b) { return 0; }
void F(Cache* c, const int* b) {
  WriteBatchInternal::Count(b);
  c->Count();
}
}
"#;
        let v = bind_in(&[("db/wb.cc", src)], "db/wb.cc:7", "Count");
        assert_eq!(of(&v, Verdict::This), vec![at("db/wb.cc", 9)]);
        assert!(of(&v, Verdict::Other).contains(&at("db/wb.cc", 10)));
    }

    #[test]
    fn a_fixture_method_is_called_from_its_tests() {
        let src = r#"namespace leveldb {
class DBImpl { public: int TEST_Compact(int a); };
class DBTest : public testing::Test {
 public:
  DBTest() { Reopen(); }
  DBImpl* dbfull() { return impl_; }
  void Reopen() {}
  DBImpl* impl_;
};
int DBImpl::TEST_Compact(int a) { return a; }
TEST_F(DBTest, Compact) {
  dbfull()->TEST_Compact(1);
}
}
"#;
        let v = bind_in(
            &[("db/db_test.cc", src)],
            "db/db_test.cc:10",
            "TEST_Compact",
        );
        assert_eq!(of(&v, Verdict::This), vec![at("db/db_test.cc", 12)]);
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("db")).unwrap();
        std::fs::write(dir.path().join("db/db_test.cc"), src).unwrap();
        assert_eq!(
            CPP.hook_tests(dir.path(), "db/db_test.cc", 5),
            Some(vec![("DBTest.Compact".to_string(), 11)])
        );
        assert_eq!(CPP.hook_tests(dir.path(), "db/db_test.cc", 7), None);
    }

    #[test]
    fn a_constructor_is_used_where_its_class_is_built() {
        let src = r#"namespace leveldb {
class TableBuilder {
 public:
  TableBuilder(const Options& o, WritableFile* f);
  TableBuilder();
};
TableBuilder::TableBuilder(const Options& o, WritableFile* f) {}
TableBuilder::TableBuilder() {}
void Build(const Options& o, WritableFile* f) {
  TableBuilder* b = new TableBuilder(o, f);
  TableBuilder local(o, f);
  TableBuilder empty;
  auto u = std::make_unique<TableBuilder>(o, f);
  TableBuilder* p;
}
class Holder {
  TableBuilder builder_;
};
}
"#;
        let v = bind_in(&[("table/tb.cc", src)], "table/tb.cc:7", "TableBuilder");
        assert_eq!(
            of(&v, Verdict::This),
            vec![
                at("table/tb.cc", 10),
                at("table/tb.cc", 11),
                at("table/tb.cc", 13)
            ]
        );
        let v = bind_in(&[("table/tb.cc", src)], "table/tb.cc:8", "TableBuilder");
        assert_eq!(
            of(&v, Verdict::This),
            vec![at("table/tb.cc", 12), at("table/tb.cc", 17)]
        );
        // The class line: every construction.
        let v = bind_in(&[("table/tb.cc", src)], "table/tb.cc:2", "TableBuilder");
        assert_eq!(
            of(&v, Verdict::This),
            vec![
                at("table/tb.cc", 10),
                at("table/tb.cc", 11),
                at("table/tb.cc", 12),
                at("table/tb.cc", 13),
                at("table/tb.cc", 17),
            ]
        );
    }

    #[test]
    fn argument_dependent_lookup_finds_a_free_function() {
        let repair = "namespace leveldb {\nStatus RepairDB(const char* n, const Options& o) { return Status(); }\n}\n";
        let c = r#"namespace leveldb { struct Options { int x; }; }
struct leveldb_options_t { leveldb::Options rep; };
void leveldb_repair_db(leveldb_options_t* options, const char* name) {
  RepairDB(name, options->rep);
  RepairDB(name, 1);
}
"#;
        let v = bind_in(
            &[("db/repair.cc", repair), ("db/c.cc", c)],
            "db/repair.cc:2",
            "RepairDB",
        );
        assert_eq!(of(&v, Verdict::This), vec![at("db/c.cc", 4)]);
        assert_eq!(of(&v, Verdict::Possible), vec![at("db/c.cc", 5)]);
    }

    #[test]
    fn a_bare_call_to_a_virtual_method_may_run_an_override() {
        let src = r#"class Constructor {
 public:
  void Finish() { FinishImpl(1); }
  virtual int FinishImpl(int x) = 0;
};
class TableConstructor : public Constructor {
 public:
  int FinishImpl(int x) override;
};
int TableConstructor::FinishImpl(int x) { return x; }
"#;
        let v = bind_in(
            &[("table/t_test.cc", src)],
            "table/t_test.cc:10",
            "FinishImpl",
        );
        assert_eq!(of(&v, Verdict::Possible), vec![at("table/t_test.cc", 3)]);
    }

    #[test]
    fn a_call_read_as_a_parameter_type_is_a_call() {
        let util =
            "namespace leveldb {\nnamespace test {\ninline int RandomSeed() { return 1; }\n}\n}\n";
        let t = r#"namespace leveldb {
class Random { public: explicit Random(int s); };
void Run() {
  Random rnd(test::RandomSeed());
  const int seed = test::RandomSeed() + 1;
}
}
"#;
        let v = bind_in(
            &[("util/testutil.h", util), ("db/skiplist_test.cc", t)],
            "util/testutil.h:3",
            "RandomSeed",
        );
        assert_eq!(
            of(&v, Verdict::This),
            vec![at("db/skiplist_test.cc", 4), at("db/skiplist_test.cc", 5)]
        );
    }

    #[test]
    fn a_pair_member_has_its_type() {
        let src = r#"namespace leveldb {
class InternalKey { public: std::string DebugString() const; };
std::string InternalKey::DebugString() const { return ""; }
class Other { public: std::string DebugString() const; };
class VersionEdit {
  std::vector<std::pair<int, InternalKey>> compact_pointers_;
  std::map<int, Other> others_;
  void Dump() {
    compact_pointers_[0].second.DebugString();
    others_[1].DebugString();
    for (const auto& kv : others_) kv.second.DebugString();
  }
};
}
"#;
        let v = bind_in(
            &[("db/version_edit.cc", src)],
            "db/version_edit.cc:3",
            "DebugString",
        );
        assert_eq!(of(&v, Verdict::This), vec![at("db/version_edit.cc", 9)]);
        assert!(of(&v, Verdict::Possible).is_empty());
    }

    #[test]
    fn a_field_typed_by_an_alias_has_the_aliased_class() {
        let sl = r#"namespace leveldb {
template <typename Key, class Comparator>
class SkipList {
 public:
  void Insert(const Key& key);
};
template <typename Key, class Comparator>
void SkipList<Key, Comparator>::Insert(const Key& key) {}
}
"#;
        let mt = r#"namespace leveldb {
class Cache { public: void Insert(int k); static void Make(); };
class Table { public: void Insert(int k); };
using Caches = Cache;
void Init() { Caches::Make(); }
class MemTable {
  typedef SkipList<const char*, int> Table;
  using Other = Cache;
  Table table_;
  Other cache_;
  void Add() {
    table_.Insert("a");
    cache_.Insert(1);
  }
};
}
"#;
        let v = bind_in(
            &[("db/skiplist.h", sl), ("db/memtable.h", mt)],
            "db/skiplist.h:8",
            "Insert",
        );
        assert_eq!(of(&v, Verdict::This), vec![at("db/memtable.h", 12)]);
        assert!(of(&v, Verdict::Possible).is_empty());
        let v = bind_in(&[("db/memtable.h", mt)], "db/memtable.h:2", "Make");
        assert_eq!(of(&v, Verdict::This), vec![at("db/memtable.h", 5)]);
    }

    #[test]
    fn a_destructor_runs_where_its_class_is_built() {
        let src = r#"namespace leveldb {
class Mutex { public: void Unlock(); };
class MutexLock {
 public:
  explicit MutexLock(Mutex* mu) : mu_(mu) {}
  ~MutexLock() { mu_->Unlock(); }
 private:
  Mutex* const mu_;
};
void F(Mutex* m) {
  MutexLock l(m);
}
MutexLock* G(Mutex* m) { return new MutexLock(m); }
}
"#;
        let v = bind_in(&[("port/lock.h", src)], "port/lock.h:6", "~MutexLock");
        assert_eq!(
            of(&v, Verdict::This),
            vec![at("port/lock.h", 11), at("port/lock.h", 13)]
        );
    }
}
