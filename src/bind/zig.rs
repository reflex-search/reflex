//! The Zig spec: L1 from the Zig table, L2 (`--at`: the uses of one function) from a
//! small resolver of Zig's names and types (`.context/MULTI_LANGUAGE_PLAN.md`, step 6h).
//!
//! A use is the one the compiler would resolve:
//! - A bare `f`: Zig's scopes. The innermost container (struct, enum, union, opaque, or
//!   the file) around the line that declares `f`, unless a local, a parameter or a
//!   capture named `f` is in scope first. A `const f = X.f;` alias is followed.
//! - `Q.f`: the container that `Q` is or holds a value of. `Q` is a type (`Foo`,
//!   `Self`, `@This()`, an `@import`ed file, `Gen(u8)`, a `from: FromMethods(@This())`
//!   decl) or a value (a parameter `self: *Self`, a local `var x = try Foo.init(…)`, a
//!   field `self.reader`, a capture `for (items) |it|` / `if (opt) |v|` / a `switch`
//!   prong of a tagged union, an element `xs[i]`). Code the project does not define
//!   (`std`, `builtin`, a module `build.zig` does not name) holds no project function.
//! - `.f(…)` (a decl literal): the result type (`const x: Foo = .init(…)`, a `return`,
//!   a field's default, `x.field = .init(…)`).
//! - A receiver the resolver cannot type (an `anytype` or `comptime T: type`
//!   parameter, a member it does not find): the target's when no other function, field
//!   or declaration of the project is named `f`, else `possible`.
//! - Never: a field named `f`, `.f = …` in an initializer, an enum literal `.f`,
//!   another function's definition, a string or a comment.
//!
//! A `const f = X.f;` alias line names the function and calls nothing (`import`). A
//! function stored as a value (`.formatDetect = formatDetect`) runs where it is called:
//! the walk does not go up from it (`stored`).

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::rc::Rc;

use anyhow::{Result, bail};
use tree_sitter::{Node, Parser, Tree};

use super::Spec;
use super::model::*;
use super::table;
use crate::models::Language;

pub(crate) struct ZigSpec;
pub(crate) static ZIG: ZigSpec = ZigSpec;

const CONTAINERS: &[&str] = &[
    "struct_declaration",
    "enum_declaration",
    "union_declaration",
    "opaque_declaration",
];

/// Deepest resolution chain (a cycle, or a long chain of aliases).
const DEPTH: u8 = 40;

/// A declaration of a container.
#[derive(Clone, Debug)]
enum Decl {
    /// A function: the byte of its name.
    Fn(usize),
    /// A `const` / `var`: the byte of its name, its type's range and its value's.
    Var {
        at: usize,
        ty: Option<(usize, usize)>,
        value: Option<(usize, usize)>,
    },
}

/// A container: a struct, enum, union or opaque type, or the file (index 0).
struct Cont {
    kind: &'static str,
    decls: HashMap<String, Decl>,
    /// Fields by name, with the range of their type (None: an enum tag).
    fields: HashMap<String, Option<(usize, usize)>>,
    /// `usingnamespace X;` (Zig before 0.15): the ranges of `X`.
    usings: Vec<(usize, usize)>,
}

/// One parsed Zig file.
struct ZFile {
    path: Rc<str>,
    src: String,
    tree: Tree,
    stamp: (u64, u128),
    starts: Vec<usize>,
    conts: Vec<Cont>,
    /// Container index by the byte range of its node.
    by_range: HashMap<(usize, usize), usize>,
}

/// What an expression is, as far as the resolver can tell.
#[derive(Clone, Debug, PartialEq)]
enum Ent {
    /// A container type (or a namespace): its file and its index there.
    Type(Rc<str>, usize),
    /// A value of a container type (or a pointer, slice, array or optional of one).
    Val(Rc<str>, usize),
    /// A function: its file and the byte of its name.
    Func(Rc<str>, usize),
    /// Code the project does not define (`std`, a number, a string), or an error.
    Ext,
    /// A `std` generic of a project type `T` (its file and container): 0 the type
    /// (`std.ArrayList(T)`), 1 a value of it (the list), 2 one of its methods (a call
    /// returns a `T`: `list.pop()`). `list.items` is a slice of `T`.
    Std(Rc<str>, usize, u8),
    /// One of several (the branches of a `switch` or an `if`, the `return`s of a
    /// function): nothing says which.
    Any(Rc<[Ent]>),
    /// A container a generic function returned, with the call that built it.
    Gen(Rc<Gen>),
    Unknown,
}

/// A container a generic function returned (`from: FromMethods(@This())`): its
/// `comptime T: type` parameters read as that call's arguments, in a method's return
/// type and a field's type.
#[derive(Clone, Debug, PartialEq)]
struct Gen {
    /// The container: `Type` or `Val`.
    base: Ent,
    /// The generic function: its file and the byte of its name.
    gfn: (Rc<str>, usize),
    /// The call: its file and byte range.
    site: (Rc<str>, usize, usize),
}

/// `e` without the call that built it.
fn plain(e: Ent) -> Ent {
    match e {
        Ent::Gen(g) => g.base.clone(),
        e => e,
    }
}

fn is_type(e: &Ent) -> bool {
    match e {
        Ent::Type(..) => true,
        Ent::Gen(g) => matches!(g.base, Ent::Type(..)),
        _ => false,
    }
}

/// The type of a value (`Val` → `Type`); anything else unchanged.
fn to_type(e: Ent) -> Ent {
    match e {
        Ent::Val(p, c) => Ent::Type(p, c),
        Ent::Gen(g) => match &g.base {
            Ent::Val(p, c) => Ent::Gen(Rc::new(Gen {
                base: Ent::Type(p.clone(), *c),
                ..(*g).clone()
            })),
            _ => Ent::Gen(g),
        },
        e => e,
    }
}

fn to_val(e: Ent) -> Ent {
    match e {
        Ent::Gen(g) => match &g.base {
            Ent::Type(p, c) => Ent::Gen(Rc::new(Gen {
                base: Ent::Val(p.clone(), *c),
                ..(*g).clone()
            })),
            _ => Ent::Unknown,
        },
        Ent::Type(p, c) => Ent::Val(p, c),
        Ent::Std(p, c, 0) => Ent::Std(p, c, 1),
        Ent::Any(xs) => any_of(xs.iter().cloned().map(to_val).collect()),
        Ent::Ext => Ent::Ext,
        _ => Ent::Unknown,
    }
}

/// The alternatives as one entity: nested sets flattened, duplicates dropped.
fn any_of(xs: Vec<Ent>) -> Ent {
    let mut out: Vec<Ent> = Vec::new();
    for x in xs {
        let inner: Vec<Ent> = match x {
            Ent::Any(ys) => ys.to_vec(),
            x => vec![x],
        };
        for y in inner {
            if !out.contains(&y) {
                out.push(y);
            }
        }
    }
    match out.len() {
        0 => Ent::Unknown,
        1 => out.pop().unwrap_or(Ent::Unknown),
        _ => Ent::Any(out.into()),
    }
}

/// One verdict for several alternatives: the target's when all are, `possible` when
/// some may be.
fn combine(vs: impl Iterator<Item = Verdict>) -> Verdict {
    let vs: Vec<Verdict> = vs.collect();
    if !vs.is_empty() && vs.iter().all(|v| *v == Verdict::This) {
        Verdict::This
    } else if vs.iter().any(|v| *v != Verdict::Other) {
        Verdict::Possible
    } else {
        Verdict::Other
    }
}

/// A branch value that never produces one (`unreachable`, `@compileError(…)`, a
/// `return`).
fn noreturn(n: Node, src: &str) -> bool {
    match n.kind() {
        "return_expression" | "break_expression" | "continue_expression" => true,
        "builtin_function" => child_of_kind(n, "builtin_identifier")
            .is_some_and(|b| matches!(text(b, src), "@compileError" | "@panic" | "@trap")),
        _ => text(n, src) == "unreachable",
    }
}

/// What `X.name` is.
enum Member {
    /// A function, or a declaration whose value is one.
    Func(Ent),
    /// A field, or a declaration that is not a function.
    Value,
    /// No member of that name.
    Missing,
}

/// Memo key of a resolved node: (file path, start byte, end byte, query).
type MemoKey = (Rc<str>, usize, usize, u8);

/// The parsed files of one root (a walk binds dozens of functions of the same files).
struct Cx {
    root: PathBuf,
    parser: RefCell<Parser>,
    files: RefCell<HashMap<String, Option<Rc<ZFile>>>>,
    /// Resolved expressions and types by (file, start, end, kind of question).
    memo: RefCell<HashMap<MemoKey, Ent>>,
    /// Module names `build.zig` gives files (`b.addModule("zigimg", …)`).
    modules: RefCell<Option<HashMap<String, String>>>,
}

/// Most files a cached [`Cx`] keeps before the next call starts a new one.
const CX_FILES: usize = 4000;

thread_local! {
    static ZIG_CX: RefCell<Option<Rc<Cx>>> = const { RefCell::new(None) };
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
    let kept = ZIG_CX
        .with(|c| c.borrow().clone())
        .filter(|cx| cx.root == root && cx.files.borrow().len() <= CX_FILES);
    if let Some(cx) = kept {
        return Ok(cx);
    }
    let mut parser = Parser::new();
    parser.set_language(&tree_sitter_zig::LANGUAGE.into())?;
    let cx = Rc::new(Cx {
        root: root.to_path_buf(),
        parser: RefCell::new(parser),
        files: RefCell::new(HashMap::new()),
        memo: RefCell::new(HashMap::new()),
        modules: RefCell::new(None),
    });
    ZIG_CX.with(|c| *c.borrow_mut() = Some(cx.clone()));
    Ok(cx)
}

fn text<'s>(n: Node, src: &'s str) -> &'s str {
    &src[n.byte_range()]
}

fn named<'t>(n: Node<'t>) -> Vec<Node<'t>> {
    let mut c = n.walk();
    n.named_children(&mut c).collect()
}

fn child_of_kind<'t>(n: Node<'t>, kind: &str) -> Option<Node<'t>> {
    named(n).into_iter().find(|x| x.kind() == kind)
}

fn is_container(kind: &str) -> bool {
    CONTAINERS.contains(&kind)
}

/// The name, type and value of a `const` / `var` declaration.
fn var_parts(vd: Node) -> Option<(Node, Option<Node>, Option<Node>)> {
    let ty = vd.child_by_field_name("type");
    let (mut name, mut eq, mut value) = (None, false, None);
    let mut c = vd.walk();
    for ch in vd.children(&mut c) {
        if !ch.is_named() {
            eq |= ch.kind() == "=";
            continue;
        }
        if !eq && name.is_none() && ch.kind() == "identifier" {
            name = Some(ch);
        } else if eq && value.is_none() {
            value = Some(ch);
        }
    }
    Some((name?, ty, value))
}

fn range(n: Node) -> (usize, usize) {
    (n.start_byte(), n.end_byte())
}

/// The declarations and fields of a container node (or the file's root).
fn members(n: Node, src: &str) -> Cont {
    let mut out = Cont {
        kind: match n.kind() {
            "source_file" => "file",
            "enum_declaration" => "enum",
            "union_declaration" => "union",
            "opaque_declaration" => "opaque",
            _ => "struct",
        },
        decls: HashMap::new(),
        fields: HashMap::new(),
        usings: Vec::new(),
    };
    for ch in named(n) {
        match ch.kind() {
            "function_declaration" => {
                if let Some(nm) = ch.child_by_field_name("name") {
                    out.decls
                        .insert(text(nm, src).to_string(), Decl::Fn(nm.start_byte()));
                }
            }
            "variable_declaration" => {
                if let Some((nm, ty, value)) = var_parts(ch) {
                    out.decls.insert(
                        text(nm, src).to_string(),
                        Decl::Var {
                            at: nm.start_byte(),
                            ty: ty.map(range),
                            value: value.map(range),
                        },
                    );
                }
            }
            "container_field" => {
                let ty = ch.child_by_field_name("type");
                match ch.child_by_field_name("name") {
                    Some(nm) => {
                        out.fields.insert(text(nm, src).to_string(), ty.map(range));
                    }
                    // An enum tag parses as a field with only a "type".
                    None => {
                        if let Some(t) = ty {
                            out.fields.insert(text(t, src).to_string(), None);
                        }
                    }
                }
            }
            "using_namespace_declaration" => {
                if let Some(x) = named(ch).into_iter().last() {
                    out.usings.push(range(x));
                }
            }
            _ => {}
        }
    }
    out
}

fn build_conts(tree: &Tree, src: &str) -> (Vec<Cont>, HashMap<(usize, usize), usize>) {
    let root = tree.root_node();
    let mut conts = vec![members(root, src)];
    let mut by_range = HashMap::new();
    let mut stack = vec![root];
    while let Some(n) = stack.pop() {
        for ch in named(n) {
            if is_container(ch.kind()) {
                by_range.insert(range(ch), conts.len());
                conts.push(members(ch, src));
            }
            stack.push(ch);
        }
    }
    (conts, by_range)
}

/// `dir/arg` relative to the root, with `.` and `..` resolved; None when it leaves the
/// root.
fn join_rel(dir: &str, arg: &str) -> Option<String> {
    let mut parts: Vec<&str> = dir.split('/').filter(|s| !s.is_empty()).collect();
    for s in arg.split('/') {
        match s {
            "" | "." => {}
            ".." => {
                parts.pop()?;
            }
            s => parts.push(s),
        }
    }
    Some(parts.join("/"))
}

/// Module names to files from `build.zig`: `b.addModule("name", .{ .root_source_file =
/// b.path("p") })`, `const m = b.createModule(…)` and `x.addImport("name", m)`.
fn build_modules(src: &str) -> HashMap<String, String> {
    let mut out = HashMap::new();
    let mut vars: HashMap<String, String> = HashMap::new();
    let def = regex::Regex::new(
        r#"(?s)(?:const\s+(\w+)\s*=\s*)?\w+\.(?:addModule\(\s*"([^"]+)"\s*,|createModule\()\s*\.\{.*?\.root_source_file\s*=\s*\w+\.path\(\s*"([^"]+)""#,
    )
    .expect("module regex");
    for c in def.captures_iter(src) {
        let path = c[3].trim_start_matches("./").to_string();
        if let Some(v) = c.get(1) {
            vars.insert(v.as_str().to_string(), path.clone());
        }
        if let Some(n) = c.get(2) {
            out.insert(n.as_str().to_string(), path);
        }
    }
    let imp =
        regex::Regex::new(r#"\.addImport\(\s*"([^"]+)"\s*,\s*(\w+)\s*\)"#).expect("import regex");
    for c in imp.captures_iter(src) {
        if let Some(p) = vars.get(&c[2]) {
            out.entry(c[1].to_string()).or_insert_with(|| p.clone());
        }
    }
    out
}

impl Cx {
    /// The parsed file, read again when its size or mtime changed.
    fn file(&self, path: &str) -> Option<Rc<ZFile>> {
        let full = self.root.join(path);
        let st = stamp(&full)?;
        if let Some(Some(f)) = self.files.borrow().get(path)
            && f.stamp == st
        {
            return Some(f.clone());
        }
        let seen = self.files.borrow().contains_key(path);
        let f = std::fs::read_to_string(&full).ok().and_then(|src| {
            let tree = self.parser.borrow_mut().parse(&src, None)?;
            let starts = std::iter::once(0)
                .chain(src.match_indices('\n').map(|(i, _)| i + 1))
                .collect();
            let (conts, by_range) = build_conts(&tree, &src);
            Some(Rc::new(ZFile {
                path: path.into(),
                src,
                tree,
                stamp: st,
                starts,
                conts,
                by_range,
            }))
        });
        if seen {
            // What was resolved through the old text may be wrong now.
            self.memo.borrow_mut().clear();
        }
        self.files.borrow_mut().insert(path.to_string(), f.clone());
        f
    }

    fn module(&self, name: &str) -> Option<String> {
        if self.modules.borrow().is_none() {
            let m = std::fs::read_to_string(self.root.join("build.zig"))
                .map(|s| build_modules(&s))
                .unwrap_or_default();
            *self.modules.borrow_mut() = Some(m);
        }
        if let Some(p) = self.modules.borrow().as_ref().and_then(|m| m.get(name)) {
            return Some(p.clone());
        }
        [format!("{name}.zig"), format!("src/{name}.zig")]
            .into_iter()
            .find(|c| self.root.join(c).is_file())
    }

    /// `@import(arg)` in file `from`.
    fn import(&self, from: &str, arg: &str) -> Ent {
        if arg.ends_with(".zig") {
            let dir = from.rsplit_once('/').map_or("", |x| x.0);
            return match join_rel(dir, arg) {
                Some(p) if self.root.join(&p).is_file() => Ent::Type(p.into(), 0),
                _ => Ent::Ext,
            };
        }
        if matches!(arg, "std" | "builtin" | "root") || arg.contains('.') {
            return Ent::Ext;
        }
        self.module(arg)
            .map_or(Ent::Ext, |p| Ent::Type(p.into(), 0))
    }

    fn memo_get(&self, f: &ZFile, n: Node, q: u8) -> Option<Ent> {
        self.memo
            .borrow()
            .get(&(f.path.clone(), n.start_byte(), n.end_byte(), q))
            .cloned()
    }

    fn memo_put(&self, f: &ZFile, n: Node, q: u8, e: &Ent) {
        self.memo
            .borrow_mut()
            .insert((f.path.clone(), n.start_byte(), n.end_byte(), q), e.clone());
    }

    /// The node of a range of `f` (the smallest one that spans it).
    fn node_at<'t>(f: &'t ZFile, r: (usize, usize)) -> Option<Node<'t>> {
        f.tree.root_node().descendant_for_byte_range(r.0, r.1)
    }

    /// The container index of the innermost container around `n` (the file: 0).
    fn enclosing_cont(f: &ZFile, n: Node) -> usize {
        let mut cur = n.parent();
        while let Some(c) = cur {
            if is_container(c.kind())
                && let Some(&i) = f.by_range.get(&range(c))
            {
                return i;
            }
            cur = c.parent();
        }
        0
    }

    /// The type a type expression denotes.
    fn type_ent(&self, f: &Rc<ZFile>, n: Node, d: u8) -> Ent {
        if d > DEPTH {
            return Ent::Unknown;
        }
        match n.kind() {
            "pointer_type"
            | "nullable_type"
            | "slice_type"
            | "array_type"
            | "type_expression"
            | "primary_type_expression"
            | "comptime_type_expression"
            | "parenthesized_expression" => named(n)
                .into_iter()
                .rfind(|x| {
                    !matches!(
                        x.kind(),
                        "address_space" | "byte_alignment" | "link_section" | "comment"
                    )
                })
                .map_or(Ent::Unknown, |x| self.type_ent(f, x, d + 1)),
            "error_union_type" => n
                .child_by_field_name("ok")
                .map_or(Ent::Unknown, |x| self.type_ent(f, x, d + 1)),
            "builtin_type" => match text(n, &f.src) {
                "anytype" | "type" => Ent::Unknown,
                _ => Ent::Ext,
            },
            _ => {
                let ty = |x: &Ent| is_type(x) || matches!(x, Ent::Ext | Ent::Std(_, _, 0));
                match self.expr_ent(f, n, d + 1) {
                    e if ty(&e) => e,
                    Ent::Any(xs) if xs.iter().all(ty) => Ent::Any(xs),
                    _ => Ent::Unknown,
                }
            }
        }
    }

    /// What an expression is.
    fn expr_ent(&self, f: &Rc<ZFile>, n: Node, d: u8) -> Ent {
        if d > DEPTH {
            return Ent::Unknown;
        }
        if let Some(e) = self.memo_get(f, n, 0) {
            return e;
        }
        // A cycle reads Unknown.
        self.memo_put(f, n, 0, &Ent::Unknown);
        let e = self.expr_ent_uncached(f, n, d);
        self.memo_put(f, n, 0, &e);
        e
    }

    fn expr_ent_uncached(&self, f: &Rc<ZFile>, n: Node, d: u8) -> Ent {
        let src = &f.src;
        let first = || named(n).into_iter().find(|x| x.kind() != "comment");
        match n.kind() {
            "identifier" => match lookup(f, n, text(n, src)) {
                Some(found) => self.found_ent(f, found, d + 1),
                None => Ent::Unknown,
            },
            "field_expression" => {
                let Some(m) = n.child_by_field_name("member") else {
                    return Ent::Unknown;
                };
                match n.child_by_field_name("object") {
                    Some(o) => {
                        let base = self.expr_ent(f, o, d + 1);
                        match self.member(base, text(m, src), d + 1) {
                            (Member::Func(e), _) => e,
                            (_, e) => e,
                        }
                    }
                    None => Ent::Unknown,
                }
            }
            "call_expression" => {
                let Some(callee) = n.child_by_field_name("function") else {
                    return Ent::Unknown;
                };
                match self.expr_ent(f, callee, d + 1) {
                    Ent::Func(p, s) => {
                        let r = self.fn_ret(&p, s, d + 1);
                        self.instantiate(f, n, callee, (p, s), r, d)
                    }
                    Ent::Any(xs) => any_of(
                        xs.iter()
                            .map(|x| match x {
                                Ent::Func(p, s) => self.fn_ret(p, *s, d + 1),
                                _ => Ent::Unknown,
                            })
                            .collect(),
                    ),
                    Ent::Std(p, c, 1) => Ent::Std(p, c, 1),
                    Ent::Std(p, c, 2) => Ent::Val(p, c),
                    Ent::Ext => self.std_call(f, n, callee, d),
                    _ => Ent::Unknown,
                }
            }
            "switch_expression" => {
                let vals: Vec<Ent> = named(n)
                    .into_iter()
                    .filter(|c| c.kind() == "switch_case")
                    .filter_map(|c| named(c).into_iter().rfind(|x| x.kind() != "comment"))
                    .filter(|x| !noreturn(*x, src))
                    .map(|x| self.expr_ent(f, x, d + 1))
                    .collect();
                any_of(vals)
            }
            "if_expression" => {
                let cond = n.child_by_field_name("condition");
                let mut vals = Vec::new();
                for ch in named(n) {
                    if Some(ch) == cond || matches!(ch.kind(), "payload" | "comment") {
                        continue;
                    }
                    let x = if ch.kind() == "else_clause" {
                        named(ch)
                            .into_iter()
                            .rfind(|x| !matches!(x.kind(), "payload" | "comment"))
                    } else {
                        Some(ch)
                    };
                    if let Some(x) = x.filter(|x| !noreturn(*x, src)) {
                        vals.push(self.expr_ent(f, x, d + 1));
                    }
                }
                any_of(vals)
            }
            "builtin_function" => self.builtin_ent(f, n, d),
            k if is_container(k) => f
                .by_range
                .get(&range(n))
                .map_or(Ent::Unknown, |&i| Ent::Type(f.path.clone(), i)),
            "struct_initializer" => first()
                .filter(|x| x.kind() != "initializer_list")
                .map_or(Ent::Unknown, |x| to_val(self.type_ent(f, x, d + 1))),
            "try_expression"
            | "parenthesized_expression"
            | "comptime_expression"
            | "null_coercion_expression"
            | "dereference_expression"
            | "nosuspend_expression"
            | "await_expression"
            | "catch_expression" => first().map_or(Ent::Unknown, |x| self.expr_ent(f, x, d + 1)),
            "unary_expression" => {
                let op = n.child_by_field_name("operator").map(|o| text(o, src));
                match (op, n.child_by_field_name("argument")) {
                    (Some("&"), Some(a)) => self.expr_ent(f, a, d + 1),
                    _ => Ent::Ext,
                }
            }
            "binary_expression" => {
                let op = n.child_by_field_name("operator").map(|o| text(o, src));
                match (op, n.child_by_field_name("left")) {
                    (Some("orelse"), Some(l)) => self.expr_ent(f, l, d + 1),
                    _ => Ent::Ext,
                }
            }
            "index_expression" => match n
                .child_by_field_name("object")
                .map(|o| self.expr_ent(f, o, d + 1))
            {
                Some(e @ (Ent::Val(..) | Ent::Ext | Ent::Any(_) | Ent::Gen(_))) => e,
                _ => Ent::Unknown,
            },
            // tree-sitter-zig reads `!x.ok()` as the type `!x` (no error set): in an
            // expression it is a `!` before `x`'s chain.
            "error_union_type" if n.child_by_field_name("error").is_none() => n
                .child_by_field_name("ok")
                .map_or(Ent::Unknown, |x| self.expr_ent(f, x, d + 1)),
            "pointer_type" | "nullable_type" | "slice_type" | "array_type" | "error_union_type" => {
                self.type_ent(f, n, d + 1)
            }
            "integer"
            | "float"
            | "string"
            | "multiline_string"
            | "character"
            | "boolean"
            | "builtin_type"
            | "error_type"
            | "error_set_declaration" => Ent::Ext,
            _ => match text(n, src) {
                "null" | "undefined" | "true" | "false" | "unreachable" => Ent::Ext,
                _ => Ent::Unknown,
            },
        }
    }

    fn builtin_ent(&self, f: &Rc<ZFile>, n: Node, d: u8) -> Ent {
        let src = &f.src;
        let Some(b) = child_of_kind(n, "builtin_identifier") else {
            return Ent::Unknown;
        };
        let args = child_of_kind(n, "arguments").map(named).unwrap_or_default();
        match text(b, src) {
            "@import" => {
                let s = args
                    .first()
                    .and_then(|a| child_of_kind(*a, "string_content"))
                    .map(|s| text(s, src));
                s.map_or(Ent::Ext, |s| self.import(&f.path, s))
            }
            "@This" => Ent::Type(f.path.clone(), Self::enclosing_cont(f, n)),
            "@as" => args
                .first()
                .map_or(Ent::Unknown, |t| to_val(self.type_ent(f, *t, d + 1))),
            "@TypeOf" => match args.first().map(|a| self.expr_ent(f, *a, d + 1)) {
                Some(e @ (Ent::Val(..) | Ent::Gen(_))) if !is_type(&e) => to_type(e),
                Some(Ent::Ext) => Ent::Ext,
                _ => Ent::Unknown,
            },
            "@constCast" | "@volatileCast" => args
                .first()
                .map_or(Ent::Unknown, |a| self.expr_ent(f, *a, d + 1)),
            "@field" | "@ptrCast" | "@alignCast" | "@fieldParentPtr" | "@bitCast" | "@call"
            | "@ptrFromInt" | "@FieldType" | "@Type" | "@typeInfo" | "@unionInit" | "@Struct"
            | "@Union" | "@Enum" => Ent::Unknown,
            _ => Ent::Ext,
        }
    }

    /// A call of code the project does not define, with a project type `T` among its
    /// arguments: a type made of it when the callee is capitalized (`std.ArrayList(T)`),
    /// else a `T` (`reader.takeStruct(T, .big)`, `allocator.create(T)`).
    fn std_call(&self, f: &Rc<ZFile>, call: Node, callee: Node, d: u8) -> Ent {
        let fname = match callee.kind() {
            "field_expression" => callee.child_by_field_name("member"),
            _ => Some(callee),
        }
        .map_or("", |x| text(x, &f.src));
        let args: Vec<Node> = named(call)
            .into_iter()
            .filter(|x| *x != callee && x.kind() != "comment")
            .collect();
        // `std.meta.activeTag(u)`, `std.meta.Tag(U)`: the tag type of a tagged union.
        if matches!(fname, "activeTag" | "Tag")
            && let Some(a) = args.first()
        {
            return match (fname, plain(self.expr_ent(f, *a, d + 1))) {
                ("activeTag", Ent::Val(p, c)) => to_val(self.union_tag(&p, c, d + 1)),
                ("Tag", Ent::Type(p, c)) => self.union_tag(&p, c, d + 1),
                _ => Ent::Ext,
            };
        }
        let types: Vec<(Rc<str>, usize)> = args
            .iter()
            .filter_map(|x| match plain(self.expr_ent(f, *x, d + 1)) {
                Ent::Type(p, c) => Some((p, c)),
                _ => None,
            })
            .collect();
        if fname.starts_with(|c: char| c.is_ascii_uppercase()) {
            // `std.AutoHashMap(K, V)`: the values.
            types
                .last()
                .map_or(Ent::Ext, |(p, c)| Ent::Std(p.clone(), *c, 0))
        } else {
            types
                .first()
                .map_or(Ent::Ext, |(p, c)| Ent::Val(p.clone(), *c))
        }
    }

    /// The tag type of the union container `c` of `path` (`union(PixelFormat)`): `Ext`
    /// for a plain or `union(enum)` one.
    fn union_tag(&self, path: &Rc<str>, c: usize, d: u8) -> Ent {
        let Some(f) = self.file(path) else {
            return Ent::Unknown;
        };
        let Some(r) = f.by_range.iter().find(|(_, i)| **i == c).map(|(r, _)| *r) else {
            return Ent::Unknown;
        };
        let Some(u) = Self::node_at(&f, r).filter(|u| u.kind() == "union_declaration") else {
            return Ent::Ext;
        };
        let mut cur = u.walk();
        for ch in u.children(&mut cur) {
            if ch.kind() == "{" {
                break;
            }
            if ch.is_named() && ch.kind() != "comment" {
                return self.type_ent(&f, ch, d + 1);
            }
        }
        Ent::Ext
    }

    /// What a call of the function `gfn` gives when it returned `r`. A container from a
    /// generic function (`fn G(comptime T: type) type`) remembers the call. A method of
    /// such a container whose return type is one of the function's `comptime`
    /// parameters returns that argument (`Colorf32.from.rgba(…)` → a `Colorf32`).
    fn instantiate(
        &self,
        f: &Rc<ZFile>,
        call: Node,
        callee: Node,
        gfn: (Rc<str>, usize),
        r: Ent,
        d: u8,
    ) -> Ent {
        match r {
            Ent::Type(..) => {
                let generic = self.file(&gfn.0).is_some_and(|gf| {
                    fn_decl_at(&gf, gfn.1).is_some_and(|fd| {
                        fd.child_by_field_name("type")
                            .is_some_and(|t| text(t, &gf.src) == "type")
                    })
                });
                if !generic {
                    return r;
                }
                Ent::Gen(Rc::new(Gen {
                    base: r,
                    gfn,
                    site: (f.path.clone(), call.start_byte(), call.end_byte()),
                }))
            }
            Ent::Unknown => {
                let recv = (callee.kind() == "field_expression")
                    .then(|| callee.child_by_field_name("object"))
                    .flatten();
                let Some(Ent::Gen(g)) = recv.map(|o| self.expr_ent(f, o, d + 1)) else {
                    return r;
                };
                let Some(mf) = self.file(&gfn.0) else {
                    return r;
                };
                match fn_decl_at(&mf, gfn.1).and_then(|fd| fd.child_by_field_name("type")) {
                    Some(t) => self.subst(&g, &mf, t, d + 1),
                    None => r,
                }
            }
            r => r,
        }
    }

    /// The value of the type node `ty` of `f` when it names a `comptime` parameter of
    /// `g`'s generic function: the argument `g`'s call passed for it.
    fn subst(&self, g: &Gen, f: &Rc<ZFile>, ty: Node, d: u8) -> Ent {
        if d > DEPTH {
            return Ent::Unknown;
        }
        let mut t = ty;
        loop {
            let inner = match t.kind() {
                "pointer_type"
                | "nullable_type"
                | "slice_type"
                | "array_type"
                | "type_expression"
                | "primary_type_expression"
                | "comptime_type_expression"
                | "parenthesized_expression" => named(t).into_iter().rfind(|x| {
                    !matches!(
                        x.kind(),
                        "address_space" | "byte_alignment" | "link_section" | "comment"
                    )
                }),
                "error_union_type" => t.child_by_field_name("ok"),
                _ => break,
            };
            match inner {
                Some(x) => t = x,
                None => return Ent::Unknown,
            }
        }
        if t.kind() != "identifier" || *f.path != *g.gfn.0 {
            return Ent::Unknown;
        }
        let Some(Found::Param(prm)) = lookup(f, t, text(t, &f.src)) else {
            return Ent::Unknown;
        };
        let Some(gfd) = fn_decl_at(f, g.gfn.1) else {
            return Ent::Unknown;
        };
        let params: Vec<Node> = child_of_kind(gfd, "parameters")
            .map(named)
            .unwrap_or_default()
            .into_iter()
            .filter(|x| x.kind() == "parameter")
            .collect();
        let Some(i) = params.iter().position(|x| *x == prm) else {
            return Ent::Unknown;
        };
        let Some(sf) = self.file(&g.site.0) else {
            return Ent::Unknown;
        };
        let Some(call) =
            Self::node_at(&sf, (g.site.1, g.site.2)).filter(|c| c.kind() == "call_expression")
        else {
            return Ent::Unknown;
        };
        let callee = call.child_by_field_name("function");
        let args: Vec<Node> = named(call)
            .into_iter()
            .filter(|x| Some(*x) != callee && x.kind() != "comment")
            .collect();
        args.get(i)
            .map_or(Ent::Unknown, |a| to_val(self.type_ent(&sf, *a, d + 1)))
    }

    /// What a name found by [`lookup`] is.
    fn found_ent(&self, f: &Rc<ZFile>, found: Found, d: u8) -> Ent {
        match found {
            Found::Decl(ci, decl) => self.decl_ent(f, ci, &decl, d),
            Found::Local(vd) => match var_parts(vd) {
                Some((_, ty, value)) => self.var_ent(f, ty, value, d),
                None => Ent::Unknown,
            },
            Found::Param(p) => p
                .child_by_field_name("type")
                .map_or(Ent::Unknown, |t| to_val(self.type_ent(f, t, d + 1))),
            Found::Capture(n, pl, k) => self.capture_ent(f, n, pl, k, d),
        }
    }

    fn decl_ent(&self, f: &Rc<ZFile>, _ci: usize, decl: &Decl, d: u8) -> Ent {
        match decl {
            Decl::Fn(s) => Ent::Func(f.path.clone(), *s),
            Decl::Var { ty, value, .. } => {
                let ty = ty.and_then(|r| Self::node_at(f, r));
                let value = value.and_then(|r| Self::node_at(f, r));
                self.var_ent(f, ty, value, d)
            }
        }
    }

    fn var_ent(&self, f: &Rc<ZFile>, ty: Option<Node>, value: Option<Node>, d: u8) -> Ent {
        if let Some(t) = ty
            && text(t, &f.src) != "type"
        {
            return to_val(self.type_ent(f, t, d + 1));
        }
        value.map_or(Ent::Unknown, |v| self.expr_ent(f, v, d + 1))
    }

    /// A capture: `for (xs) |x|` (an element of `xs`), `if (opt) |v|` / `while (it.next())
    /// |v|` (the payload of an optional), a `switch` prong of a tagged union (the field's
    /// type), an error (`catch |e|`, `else |e|`).
    fn capture_ent(&self, f: &Rc<ZFile>, n: Node, pl: Node, k: usize, d: u8) -> Ent {
        match n.kind() {
            "for_statement" | "for_expression" => {
                let inputs: Vec<Node> = named(n)
                    .into_iter()
                    .take_while(|x| *x != pl)
                    .filter(|x| !matches!(x.kind(), "block_label" | "comment"))
                    .collect();
                match inputs.get(k) {
                    Some(x) if x.kind() == "range_expression" => Ent::Ext,
                    Some(x) => match self.expr_ent(f, *x, d + 1) {
                        e @ (Ent::Val(..) | Ent::Ext | Ent::Any(_) | Ent::Gen(_)) => e,
                        _ => Ent::Unknown,
                    },
                    None => Ent::Unknown,
                }
            }
            "if_statement" | "if_expression" | "while_statement" | "while_expression" => {
                match n
                    .child_by_field_name("condition")
                    .map(|c| self.expr_ent(f, c, d + 1))
                {
                    Some(e @ (Ent::Val(..) | Ent::Ext | Ent::Any(_) | Ent::Gen(_))) => e,
                    _ => Ent::Unknown,
                }
            }
            "switch_case" => {
                let Some(sw) = n.parent() else {
                    return Ent::Unknown;
                };
                let subject = named(sw)
                    .into_iter()
                    .find(|x| !matches!(x.kind(), "block_label" | "comment"));
                let Some(Ent::Val(p, c)) = subject.map(|s| plain(self.expr_ent(f, s, d + 1)))
                else {
                    return Ent::Unknown;
                };
                let tags: Vec<String> = named(n)
                    .into_iter()
                    .take_while(|x| *x != pl)
                    .filter(|x| {
                        x.kind() == "field_expression" && x.child_by_field_name("object").is_none()
                    })
                    .filter_map(|x| x.child_by_field_name("member"))
                    .map(|m| text(m, &f.src).to_string())
                    .collect();
                let Some(uf) = self.file(&p) else {
                    return Ent::Unknown;
                };
                let mut out: Option<Ent> = None;
                for t in &tags {
                    let e = match uf.conts.get(c).and_then(|u| u.fields.get(t)) {
                        Some(Some(r)) => Self::node_at(&uf, *r)
                            .map_or(Ent::Unknown, |x| to_val(self.type_ent(&uf, x, d + 1))),
                        _ => Ent::Unknown,
                    };
                    match &out {
                        None => out = Some(e),
                        Some(o) if *o == e => {}
                        Some(_) => return Ent::Unknown,
                    }
                }
                out.unwrap_or(Ent::Unknown)
            }
            _ => Ent::Ext,
        }
    }

    /// What a call of the function named at byte `s` of `path` returns: the value of its
    /// return type, or for a function that returns `type`, the container it returns.
    fn fn_ret(&self, path: &Rc<str>, s: usize, d: u8) -> Ent {
        if d > DEPTH {
            return Ent::Unknown;
        }
        let Some(f) = self.file(path) else {
            return Ent::Unknown;
        };
        let Some(fd) = fn_decl_at(&f, s) else {
            return Ent::Unknown;
        };
        if let Some(e) = self.memo_get(&f, fd, 1) {
            return e;
        }
        self.memo_put(&f, fd, 1, &Ent::Unknown);
        let ret = fd.child_by_field_name("type");
        let rt = ret.map_or("", |r| text(r, &f.src));
        // A function that returns a type (`fn Gen(comptime T: type) type`) or a function
        // (`fn ScaleValue(comptime T: type) fn (anytype) T`): what its `return`s give.
        let by_returns = rt == "type" || rt.starts_with("fn") || rt.starts_with("*const fn");
        let e = match ret {
            Some(_) if by_returns => {
                let mut out = Vec::new();
                if let Some(body) = fd.child_by_field_name("body") {
                    for r in returns(body) {
                        if let Some(x) = named(r).into_iter().find(|x| x.kind() != "comment") {
                            // `return Deflate(container)`: another type function's type.
                            match self.expr_ent(&f, x, d + 1) {
                                e @ (Ent::Type(..) | Ent::Func(..) | Ent::Gen(_)) => out.push(e),
                                Ent::Any(xs) => out.extend(
                                    xs.iter()
                                        .filter(|e| {
                                            matches!(e, Ent::Type(..) | Ent::Func(..) | Ent::Gen(_))
                                        })
                                        .cloned(),
                                ),
                                _ => {}
                            }
                        }
                    }
                }
                any_of(out)
            }
            Some(r) => to_val(self.type_ent(&f, r, d + 1)),
            None => Ent::Unknown,
        };
        self.memo_put(&f, fd, 1, &e);
        e
    }

    /// `base.name`: the member and what it is.
    fn member(&self, base: Ent, name: &str, d: u8) -> (Member, Ent) {
        if d > DEPTH {
            return (Member::Missing, Ent::Unknown);
        }
        let (p, c, is_val) = match base {
            Ent::Type(p, c) => (p, c, false),
            Ent::Val(p, c) => (p, c, true),
            Ent::Ext => return (Member::Value, Ent::Ext),
            Ent::Std(p, c, 0) => return (Member::Value, Ent::Std(p, c, 1)),
            Ent::Std(p, c, 1) if name == "items" => return (Member::Value, Ent::Val(p, c)),
            Ent::Std(p, c, 1) => return (Member::Value, Ent::Std(p, c, 2)),
            Ent::Std(..) => return (Member::Value, Ent::Unknown),
            Ent::Any(xs) => {
                let es = xs.iter().map(|x| self.member(x.clone(), name, d + 1).1);
                return (Member::Value, any_of(es.collect()));
            }
            Ent::Gen(g) => {
                let (m, e) = self.member(g.base.clone(), name, d + 1);
                // A field whose type is a `comptime` parameter: the call's argument.
                if e == Ent::Unknown
                    && matches!(m, Member::Value)
                    && let Ent::Val(p, c) = &g.base
                    && let Some(f) = self.file(p)
                    && let Some(Some(r)) = f.conts.get(*c).and_then(|k| k.fields.get(name))
                    && let Some(x) = Self::node_at(&f, *r)
                {
                    return (m, self.subst(&g, &f, x, d + 1));
                }
                return (m, e);
            }
            _ => return (Member::Missing, Ent::Unknown),
        };
        let Some(f) = self.file(&p) else {
            return (Member::Missing, Ent::Unknown);
        };
        let Some(cont) = f.conts.get(c) else {
            return (Member::Missing, Ent::Unknown);
        };
        if let Some(fr) = cont.fields.get(name) {
            if !is_val && !matches!(cont.kind, "enum" | "union") {
                return (Member::Missing, Ent::Unknown);
            }
            let e = match fr {
                _ if !is_val => Ent::Val(p.clone(), c),
                Some(r) => Self::node_at(&f, *r)
                    .map_or(Ent::Unknown, |x| to_val(self.type_ent(&f, x, d + 1))),
                None => Ent::Val(p.clone(), c),
            };
            return (Member::Value, e);
        }
        if let Some(decl) = cont.decls.get(name) {
            let e = self.decl_ent(&f, c, decl, d + 1);
            return match e {
                Ent::Func(..) => (Member::Func(e.clone()), e),
                e => (Member::Value, e),
            };
        }
        for u in cont.usings.clone() {
            let Some(x) = Self::node_at(&f, u) else {
                continue;
            };
            let t = self.expr_ent(&f, x, d + 1);
            if is_type(&t) {
                let (m, e) = self.member(t, name, d + 1);
                if !matches!(m, Member::Missing) {
                    return (m, e);
                }
            }
        }
        (Member::Missing, Ent::Unknown)
    }

    /// The type of an initializer: `T{ … }`, or an anonymous `.{ … }` by where its value
    /// goes ([`Cx::expected_type`]).
    fn init_type(&self, f: &Rc<ZFile>, init: Node, d: u8) -> Ent {
        if d > DEPTH {
            return Ent::Unknown;
        }
        match init.kind() {
            "struct_initializer" => named(init)
                .into_iter()
                .find(|x| x.kind() != "initializer_list")
                .map_or(Ent::Unknown, |x| self.type_ent(f, x, d + 1)),
            "anonymous_struct_initializer" => self.expected_type(f, init, d + 1),
            _ => Ent::Unknown,
        }
    }

    /// The type a decl literal `.name(…)` gets from where its value goes: a declaration's
    /// type, a `return`, a field's default, an assignment, a typed initializer.
    fn expected_type(&self, f: &Rc<ZFile>, call: Node, d: u8) -> Ent {
        let mut n = call;
        while let Some(p) = n.parent() {
            match p.kind() {
                "try_expression" | "parenthesized_expression" | "comptime_expression" => n = p,
                // `&.{ … }`: a pointer to the literal (`type_ent` reads through pointers).
                "unary_expression"
                    if p.child_by_field_name("operator")
                        .is_some_and(|o| text(o, &f.src) == "&") =>
                {
                    n = p
                }
                "variable_declaration" => {
                    return p
                        .child_by_field_name("type")
                        .map_or(Ent::Unknown, |t| self.type_ent(f, t, d + 1));
                }
                "container_field" => {
                    return p
                        .child_by_field_name("type")
                        .map_or(Ent::Unknown, |t| self.type_ent(f, t, d + 1));
                }
                "return_expression" => {
                    let mut up = p.parent();
                    while let Some(u) = up {
                        if u.kind() == "function_declaration" {
                            return u
                                .child_by_field_name("type")
                                .map_or(Ent::Unknown, |t| self.type_ent(f, t, d + 1));
                        }
                        up = u.parent();
                    }
                    return Ent::Unknown;
                }
                "assignment_expression" if p.child_by_field_name("right") == Some(n) => {
                    let Some(l) = p.child_by_field_name("left") else {
                        return Ent::Unknown;
                    };
                    // `.field = .init(…)` in a typed initializer `T{ … }`.
                    if l.kind() == "field_expression" && l.child_by_field_name("object").is_none() {
                        let init = p
                            .parent()
                            .filter(|x| x.kind() == "initializer_list")
                            .and_then(|x| x.parent());
                        let Some(si) = init else {
                            return Ent::Unknown;
                        };
                        let t = to_val(self.init_type(f, si, d + 1));
                        let m = l
                            .child_by_field_name("member")
                            .map(|m| text(m, &f.src).to_string());
                        return match m {
                            Some(m) => to_type(self.member(t, &m, d + 1).1),
                            None => Ent::Unknown,
                        };
                    }
                    return match self.expr_ent(f, l, d + 1) {
                        e @ (Ent::Val(..) | Ent::Gen(_)) if !is_type(&e) => to_type(e),
                        Ent::Ext => Ent::Ext,
                        _ => Ent::Unknown,
                    };
                }
                _ => return Ent::Unknown,
            }
        }
        Ent::Unknown
    }
}

/// The `return` expressions of a function body, not those of functions or containers
/// nested in it.
fn returns(body: Node) -> Vec<Node> {
    let mut out = Vec::new();
    let mut stack = vec![body];
    while let Some(n) = stack.pop() {
        if n.kind() == "return_expression" {
            out.push(n);
            continue;
        }
        for ch in named(n) {
            if ch.kind() != "function_declaration" && !is_container(ch.kind()) {
                stack.push(ch);
            }
        }
    }
    out.sort_by_key(|n| n.start_byte());
    out
}

/// The function declaration whose name starts at byte `s`.
fn fn_decl_at(f: &ZFile, s: usize) -> Option<Node<'_>> {
    let id = f.tree.root_node().descendant_for_byte_range(s, s + 1)?;
    let fd = id.parent()?;
    (fd.kind() == "function_declaration" && fd.child_by_field_name("name") == Some(id))
        .then_some(fd)
}

/// What a name refers to, by Zig's scopes.
enum Found<'t> {
    /// A declaration of container `.0` of the same file.
    Decl(usize, Decl),
    /// A local `const` / `var` (its declaration).
    Local(Node<'t>),
    /// A parameter.
    Param(Node<'t>),
    /// A capture: the construct, its payload and the name's index in it.
    Capture(Node<'t>, Node<'t>, usize),
}

/// The declaration `name` at `at` refers to: the innermost local, parameter or capture
/// in scope, else the innermost container around it that declares `name`.
fn lookup<'t>(f: &'t ZFile, at: Node<'t>, name: &str) -> Option<Found<'t>> {
    let pos = at.start_byte();
    let src = &f.src;
    let mut cur = at.parent();
    while let Some(n) = cur {
        match n.kind() {
            "block" => {
                let mut found = None;
                for s in named(n) {
                    if s.start_byte() >= pos {
                        break;
                    }
                    if s.kind() == "variable_declaration"
                        && var_parts(s).is_some_and(|(nm, ..)| text(nm, src) == name)
                    {
                        found = Some(s);
                    }
                }
                if let Some(s) = found {
                    return Some(Found::Local(s));
                }
            }
            "function_declaration" => {
                if let Some(ps) = child_of_kind(n, "parameters") {
                    for p in named(ps) {
                        if p.child_by_field_name("name")
                            .is_some_and(|x| text(x, src) == name)
                        {
                            return Some(Found::Param(p));
                        }
                    }
                }
            }
            "for_statement" | "for_expression" | "if_statement" | "if_expression"
            | "while_statement" | "while_expression" | "switch_case" | "catch_expression"
            | "else_clause" | "errdefer_statement" => {
                if let Some(pl) = child_of_kind(n, "payload")
                    && pl.end_byte() <= pos
                    && let Some(k) = named(pl)
                        .into_iter()
                        .filter(|x| x.kind() == "identifier")
                        .position(|x| text(x, src) == name)
                {
                    return Some(Found::Capture(n, pl, k));
                }
            }
            "source_file" => {
                return f.conts[0]
                    .decls
                    .get(name)
                    .map(|d| Found::Decl(0, d.clone()));
            }
            k if is_container(k) => {
                if let Some(&ci) = f.by_range.get(&range(n))
                    && let Some(d) = f.conts[ci].decls.get(name)
                {
                    return Some(Found::Decl(ci, d.clone()));
                }
            }
            _ => {}
        }
        cur = n.parent();
    }
    None
}

/// The byte of each whole-word `name` on 1-based `line` (`starts`: each line's byte).
fn words_on_line(src: &str, starts: &[usize], line: usize, name: &str) -> Vec<usize> {
    let Some(&start) = line.checked_sub(1).and_then(|i| starts.get(i)) else {
        return Vec::new();
    };
    if start >= src.len() {
        return Vec::new();
    }
    let row = src[start..].split('\n').next().unwrap_or("");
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

/// What one whole-word `name` on a line is.
struct Occ {
    verdict: Verdict,
    /// A `const name = X.name;` alias: it names the function and calls nothing.
    alias: bool,
    /// The function is a value that goes into a field or an initializer.
    stored: bool,
    /// Stored into a field of this project type (`FormatInterface{ .writeImage = … }`):
    /// a call of that field on a value of the type may run the function.
    iface: Option<Ent>,
    /// A call of a field of this project type (`format_interface.writeImage(…)`).
    field_call: Option<Ent>,
    /// The use is a call (`f(…)`, `x.f(…)`), not the function as a value.
    called: bool,
}

/// What the binder knows of the target.
struct Target {
    ent: Ent,
    /// The verdict on a receiver the resolver cannot type, and on a member a resolved
    /// container does not declare.
    unknown: Verdict,
}

impl Cx {
    fn occurrence(&self, f: &Rc<ZFile>, at: usize, name: &str, t: &Target) -> Occ {
        let other = Occ {
            verdict: Verdict::Other,
            alias: false,
            stored: false,
            iface: None,
            field_call: None,
            called: false,
        };
        let Some(id) = f
            .tree
            .root_node()
            .descendant_for_byte_range(at, at + name.len())
        else {
            return other;
        };
        if id.kind() != "identifier" {
            return other;
        }
        let Some(p) = id.parent() else {
            return other;
        };
        let is_name = |field: &str| p.child_by_field_name(field) == Some(id);
        let verdict_of = |e: &Ent| verdict_of(e, &t.ent);
        match p.kind() {
            // `test name { … }` (a doctest) names the function and calls nothing.
            "test_declaration" => return other,
            "function_declaration" | "parameter" | "container_field" if is_name("name") => {
                return other;
            }
            "payload" => return other,
            "variable_declaration" if var_parts(p).is_some_and(|(nm, ..)| nm == id) => {
                // `const name = X.name;`
                let value = var_parts(p).and_then(|(_, _, v)| v);
                let e = value.map_or(Ent::Unknown, |v| self.expr_ent(f, v, 0));
                let v = verdict_of(&e);
                return Occ {
                    verdict: v,
                    alias: v == Verdict::This,
                    ..other
                };
            }
            _ => {}
        }
        let mut field_call = None;
        let (use_node, verdict) = if p.kind() == "field_expression" && is_name("member") {
            let fe = p;
            let in_init = fe.parent().is_some_and(|a| {
                a.kind() == "assignment_expression" && a.child_by_field_name("left") == Some(fe)
            });
            let v = match fe.child_by_field_name("object") {
                // `.name = v` in an initializer: a field.
                None if in_init => Verdict::Other,
                None => {
                    let call = fe.parent().filter(|c| {
                        c.kind() == "call_expression"
                            && c.child_by_field_name("function") == Some(fe)
                    });
                    match call {
                        // An enum literal.
                        None => Verdict::Other,
                        Some(c) => match self.expected_type(f, c, 0) {
                            e @ (Ent::Type(..) | Ent::Any(_) | Ent::Gen(_)) => {
                                self.member_verdict(e, name, t)
                            }
                            Ent::Ext | Ent::Std(..) => Verdict::Other,
                            _ => t.unknown,
                        },
                    }
                }
                Some(o) => {
                    let base = self.expr_ent(f, o, 0);
                    let called = fe.parent().is_some_and(|c| {
                        c.kind() == "call_expression"
                            && c.child_by_field_name("function") == Some(fe)
                    });
                    if called
                        && let Ent::Val(q, c) = plain(base.clone())
                        && self.file(&q).is_some_and(|qf| {
                            qf.conts.get(c).is_some_and(|k| k.fields.contains_key(name))
                        })
                    {
                        field_call = Some(Ent::Type(q, c));
                    }
                    self.member_verdict(base, name, t)
                }
            };
            (fe, v)
        } else {
            let v = match lookup(f, id, name) {
                // The target is a `const` (a vtable the walk goes up through).
                Some(Found::Decl(_, Decl::Var { at, .. }))
                    if Ent::Func(f.path.clone(), at) == t.ent =>
                {
                    Verdict::This
                }
                Some(Found::Decl(ci, d)) => match self.decl_ent(f, ci, &d, 0) {
                    Ent::Unknown if matches!(d, Decl::Var { .. }) => t.unknown,
                    e => verdict_of(&e),
                },
                // `const f = color.ScaleValue(T); f(x)`: a local that holds the function.
                Some(found) => verdict_of(&self.found_ent(f, found, 0)),
                None => Verdict::Other,
            };
            (id, v)
        };
        let called = use_node.parent().is_some_and(|c| {
            c.kind() == "call_expression" && c.child_by_field_name("function") == Some(use_node)
        });
        let store = (!called).then(|| use_node.parent()).flatten().filter(|a| {
            a.kind() == "assignment_expression"
                && a.child_by_field_name("right") == Some(use_node)
                && a.child_by_field_name("left")
                    .is_some_and(|l| matches!(l.kind(), "field_expression" | "index_expression"))
        });
        // Where it is stored: an initializer's type, or the assigned object's.
        let into = store.map(|a| {
            match a
                .parent()
                .filter(|x| x.kind() == "initializer_list")
                .and_then(|x| x.parent())
            {
                Some(init) => self.init_type(f, init, 0),
                None => a
                    .child_by_field_name("left")
                    .and_then(|l| l.child_by_field_name("object"))
                    .map_or(Ent::Unknown, |o| to_type(plain(self.expr_ent(f, o, 0)))),
            }
        });
        // Code outside the project calls what goes into its types (`std.Io.Writer.VTable{
        // .drain = drain }`), for whoever builds the value: not stored. A container's
        // `const sRGB = RgbColorspace{ .to_gamma = sRGB_TransferFunctions.toGamma }` is run
        // by whoever uses `sRGB`: the walk goes up through it.
        let outside = matches!(into, Some(Ent::Ext | Ent::Std(..)));
        let in_const = store.is_some() && top_var(f, use_node.start_byte()).is_some();
        Occ {
            verdict,
            alias: false,
            stored: store.is_some() && !outside && !in_const,
            iface: into.filter(is_type).map(plain),
            field_call,
            called,
        }
    }

    fn member_verdict(&self, base: Ent, name: &str, t: &Target) -> Verdict {
        match base {
            Ent::Ext | Ent::Std(..) => Verdict::Other,
            Ent::Any(xs) => combine(xs.iter().map(|x| self.member_verdict(x.clone(), name, t))),
            Ent::Type(..) | Ent::Val(..) | Ent::Gen(_) if self.decl_is(&base, name, &t.ent) => {
                Verdict::This
            }
            Ent::Type(..) | Ent::Val(..) | Ent::Gen(_) => match self.member(base, name, 0) {
                (Member::Func(e), _) => verdict_of(&e, &t.ent),
                (Member::Value, e) => verdict_of(&e, &t.ent),
                (Member::Missing, _) => t.unknown,
            },
            _ => t.unknown,
        }
    }
}

/// The tests walk's depth for Zig (`Spec::walk_depth`): zigimg's PNG tests reach
/// `SlidingWindow.lookahead` through 13 callers (`writeToFilePath` → `writeToFile` →
/// `internalWrite` → `writeImage` → … → `drain` → `compress` → `tokenize`); 8 and
/// 12 stopped short of them.
const WALK_DEPTH: usize = 16;

/// Most conditions around the innermost one a guard keeps.
const OUTER_GUARDS: usize = 3;
/// Most early exits a guard keeps.
const EXIT_GUARDS: usize = 3;

/// The text of `x` on one line, at most 100 characters.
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

/// The operand of a negated condition `!C`: tree-sitter-zig reads `!x` as the type
/// `!x` and `!f(a)` as a call of the type `!f`.
fn negated(c: Node, src: &str) -> Option<String> {
    let neg_type =
        |x: Node| x.kind() == "error_union_type" && x.child_by_field_name("error").is_none();
    let t = flat(c, src);
    let ok = match c.kind() {
        "unary_expression" => c
            .child_by_field_name("operator")
            .is_some_and(|o| text(o, src) == "!"),
        "call_expression" => c.child_by_field_name("function").is_some_and(neg_type),
        _ => neg_type(c),
    };
    ok.then(|| t.trim_start_matches('!').trim_start().to_string())
}

/// `if C` (`if !C` → `unless C`), with the prefix `pre`.
fn when(c: Node, src: &str, pre: &str) -> String {
    match negated(c, src) {
        Some(x) => format!("{pre}unless {x}"),
        None => format!("{pre}if {}", flat(c, src)),
    }
}

/// A statement that leaves the block (`return`, `break`, `continue`, `unreachable`,
/// `@panic(…)`), or a block that ends with one.
fn exits(x: Node, src: &str) -> bool {
    let last = match x.kind() {
        "block_expression" | "block" | "labeled_statement" => {
            let b = if x.kind() == "block" {
                Some(x)
            } else {
                child_of_kind(x, "block")
            };
            b.and_then(|b| named(b).into_iter().rfind(|c| c.kind() != "comment"))
        }
        _ => Some(x),
    };
    let Some(last) = last else {
        return false;
    };
    let last = if last.kind() == "expression_statement" {
        last.named_child(0).unwrap_or(last)
    } else {
        last
    };
    noreturn(last, src)
}

/// The guard an early exit before a line sets: `if (C) return …;` → `unless C`
/// (`if (!C)` → `if C`); `const v = x orelse return;` → `unless x == null`.
fn exit_guard(x: Node, src: &str) -> Option<Guard> {
    let row = |n: Node| n.start_position().row + 1;
    match x.kind() {
        "if_statement" if child_of_kind(x, "else_clause").is_none() => {
            let body = x.child_by_field_name("body")?;
            if !exits(body, src) {
                return None;
            }
            let c = bare_cond(x.child_by_field_name("condition")?);
            let g = match negated(c, src) {
                Some(t) => format!("if {t}"),
                None => format!("unless {}", flat(c, src)),
            };
            Some((row(c), g))
        }
        "variable_declaration" | "expression_statement" | "assignment_expression" => {
            let v = named(x).into_iter().rfind(|c| c.kind() != "comment")?;
            let v = if v.kind() == "try_expression" {
                v.named_child(0)?
            } else {
                v
            };
            match v.kind() {
                "binary_expression"
                    if v.child_by_field_name("operator")
                        .is_some_and(|o| text(o, src) == "orelse")
                        && v.child_by_field_name("right")
                            .is_some_and(|r| exits(r, src)) =>
                {
                    let l = v.child_by_field_name("left")?;
                    Some((row(l), format!("unless {} == null", flat(l, src))))
                }
                _ => None,
            }
        }
        _ => None,
    }
}

/// The guard of a use (`c::guard_of` in Zig's syntax): the innermost `if` / `while` /
/// `for` condition, `switch … =>` prong, `and` / `or` / `orelse` / `catch` left side
/// around it, the early exits before it in each enclosing block, and up to
/// [`OUTER_GUARDS`] conditions around the innermost one.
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
            "function_declaration" | "test_declaration" => break,
            "if_statement" | "if_expression" if !full => {
                if let Some(cn) = c.child_by_field_name("condition")
                    && cn != prev
                {
                    let cn = bare_cond(cn);
                    // The `else` branch: an `else_clause` (a statement), or the second
                    // value of an `if` expression.
                    let values: Vec<Node> = named(c)
                        .into_iter()
                        .filter(|x| {
                            Some(*x) != c.child_by_field_name("condition")
                                && !matches!(x.kind(), "payload" | "comment")
                        })
                        .collect();
                    let els = prev.kind() == "else_clause"
                        || (c.kind() == "if_expression"
                            && values.len() > 1
                            && values.last() == Some(&prev)
                            && values.first() != Some(&prev));
                    push(
                        (row(cn), when(cn, src, if els { "else of " } else { "" })),
                        &mut cond,
                        &mut outer,
                    );
                }
            }
            "while_statement" | "while_expression" if !full => {
                if c.child_by_field_name("body") == Some(prev)
                    && let Some(cn) = c.child_by_field_name("condition")
                {
                    push(
                        (row(cn), format!("while {}", flat(bare_cond(cn), src))),
                        &mut cond,
                        &mut outer,
                    );
                }
            }
            "for_statement" | "for_expression" if !full => {
                if c.child_by_field_name("body") == Some(prev) {
                    let ins: Vec<String> = named(c)
                        .into_iter()
                        .take_while(|x| x.kind() != "payload")
                        .filter(|x| x.kind() != "comment")
                        .map(|x| flat(x, src))
                        .collect();
                    push(
                        (row(c), format!("for {}", ins.join(", "))),
                        &mut cond,
                        &mut outer,
                    );
                }
            }
            "switch_case" if !full => {
                let parts: Vec<Node> = named(c)
                    .into_iter()
                    .filter(|x| x.kind() != "comment")
                    .collect();
                // The use is in the value, not in a pattern.
                if parts.last() == Some(&prev) {
                    let on = c
                        .parent()
                        .and_then(|sw| {
                            named(sw)
                                .into_iter()
                                .find(|x| !matches!(x.kind(), "block_label" | "comment"))
                        })
                        .map(|v| format!("switch {}", flat(bare_cond(v), src)))
                        .unwrap_or_else(|| "switch".to_string());
                    let pats: Vec<String> = parts[..parts.len() - 1]
                        .iter()
                        .filter(|x| x.kind() != "payload")
                        .map(|x| flat(*x, src))
                        .collect();
                    let pat = if pats.is_empty() {
                        "else".to_string()
                    } else {
                        pats.join(", ")
                    };
                    push((row(c), format!("{on} => {pat}")), &mut cond, &mut outer);
                }
            }
            "binary_expression" if cond.is_none() => {
                let op = c.child_by_field_name("operator").map(|o| text(o, src));
                if c.child_by_field_name("right") == Some(prev)
                    && let Some(left) = c.child_by_field_name("left")
                {
                    match op {
                        Some(op @ ("and" | "or")) => {
                            cond = Some((row(left), format!("{} {op}", flat(left, src))));
                        }
                        Some("orelse") => {
                            cond = Some((row(left), format!("if {} == null", flat(left, src))));
                        }
                        _ => {}
                    }
                }
            }
            "catch_expression" if cond.is_none() => {
                if let Some(l) = c.named_child(0)
                    && l != prev
                {
                    cond = Some((row(l), format!("if {} fails", flat(l, src))));
                }
            }
            _ => {}
        }
        if c.kind() == "block" {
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
        prev = c;
        cur = c.parent();
    }
    ((cond, exits_), outer)
}

/// The function or test whose name (or `test` keyword) is on 1-based `line`.
fn fn_at_line(f: &ZFile, line: usize) -> Option<Node<'_>> {
    let mut stack = vec![f.tree.root_node()];
    while let Some(n) = stack.pop() {
        if n.start_position().row + 1 > line || n.end_position().row + 1 < line {
            continue;
        }
        match n.kind() {
            "function_declaration" => {
                let id = n.child_by_field_name("name")?;
                if id.start_position().row + 1 == line {
                    return Some(n);
                }
            }
            "test_declaration" if n.start_position().row + 1 == line => return Some(n),
            _ => {}
        }
        stack.extend(named(n));
    }
    None
}

impl Cx {
    /// Whether `base.name` is the `const` / `var` the target `target` names.
    fn decl_is(&self, base: &Ent, name: &str, target: &Ent) -> bool {
        let (Ent::Type(p, c) | Ent::Val(p, c)) = plain(base.clone()) else {
            return false;
        };
        self.file(&p).is_some_and(|f| {
            f.conts.get(c).and_then(|k| k.decls.get(name)).is_some_and(
                |d| matches!(d, Decl::Var { at, .. } if Ent::Func(f.path.clone(), *at) == *target),
            )
        })
    }
}

/// The `const` / `var` declared in a container (not in a function) whose value holds
/// byte `b` of `f`: its name and the line of its name.
fn top_var(f: &ZFile, b: usize) -> Option<(String, usize)> {
    let mut cur = f.tree.root_node().descendant_for_byte_range(b, b)?;
    while let Some(p) = cur.parent() {
        match p.kind() {
            "function_declaration" | "test_declaration" => return None,
            "variable_declaration"
                if p.parent()
                    .is_some_and(|c| c.kind() == "source_file" || is_container(c.kind())) =>
            {
                let (nm, ..) = var_parts(p)?;
                return Some((text(nm, &f.src).to_string(), nm.start_position().row + 1));
            }
            _ => cur = p,
        }
    }
    None
}

/// Whether `e` is the target `target`: the target's when it is, `possible` when it is
/// one of several alternatives.
fn verdict_of(e: &Ent, target: &Ent) -> Verdict {
    match e {
        Ent::Func(..) if e == target => Verdict::This,
        Ent::Any(xs) => combine(xs.iter().map(|x| verdict_of(x, target))),
        _ => Verdict::Other,
    }
}

/// The function definition named `name` on 1-based `line` of `f`: its node.
fn find_target<'t>(f: &'t ZFile, name: &str, line: usize) -> Option<Node<'t>> {
    words_on_line(&f.src, &f.starts, line, name)
        .into_iter()
        .find_map(|b| {
            let id = f
                .tree
                .root_node()
                .descendant_for_byte_range(b, b + name.len())?;
            let fd = id.parent()?;
            match fd.kind() {
                "function_declaration" => {
                    (fd.child_by_field_name("name") == Some(id)).then_some(fd)
                }
                // A container's `const vtable = .{ .drain = drain }`: the tests walk goes up
                // through the value that holds a function.
                "variable_declaration" => (var_parts(fd).is_some_and(|(nm, ..)| nm == id)
                    && fd
                        .parent()
                        .is_some_and(|c| c.kind() == "source_file" || is_container(c.kind())))
                .then_some(fd),
                _ => None,
            }
        })
}

/// The name of the container at node `c` (None: the file): the declaration it is the
/// value of, or the function that returns it (`fn Gen(comptime T: type) type`).
fn cont_name(f: &ZFile, c: Option<Node>) -> Option<String> {
    let Some(c) = c else {
        let fields = !f.conts[0].fields.is_empty();
        return fields.then(|| {
            let base = f.path.rsplit('/').next().unwrap_or(&f.path);
            base.trim_end_matches(".zig").to_string()
        });
    };
    let mut n = c;
    while let Some(p) = n.parent() {
        match p.kind() {
            "variable_declaration" => {
                return var_parts(p).map(|(nm, ..)| text(nm, &f.src).to_string());
            }
            "function_declaration" => {
                return p
                    .child_by_field_name("name")
                    .map(|nm| text(nm, &f.src).to_string());
            }
            "source_file" => return None,
            k if is_container(k) => return None,
            _ => n = p,
        }
    }
    None
}

/// Whether the project's files among `files` declare `name` anywhere but at the
/// target (another function, a field, a `const`).
fn others_named(cx: &Cx, files: &[&str], name: &str, target: &Ent) -> bool {
    files.iter().any(|p| {
        let Some(f) = cx.file(p) else { return false };
        f.conts.iter().any(|c| {
            c.fields.contains_key(name)
                || c.decls.get(name).is_some_and(|d| match d {
                    Decl::Fn(s) => Ent::Func(f.path.clone(), *s) != *target,
                    Decl::Var { at, .. } => Ent::Func(f.path.clone(), *at) != *target,
                })
        })
    })
}

fn is_zig(p: &str) -> bool {
    p.ends_with(".zig")
}

impl Spec for ZigSpec {
    fn language(&self) -> Language {
        Language::Zig
    }

    fn enclosing_fns(&self, root: &Path, name: &str, lines: &[(String, usize)]) -> Vec<LineFn> {
        table::ZIG.enclosing_fns(root, name, lines)
    }

    fn in_test_code(&self, root: &Path, lines: &[(String, usize)]) -> Vec<bool> {
        table::ZIG.in_test_code(root, lines)
    }

    fn bodies_name(&self, root: &Path, lines: &[(String, usize)], words: &[String]) -> Vec<bool> {
        table::ZIG.bodies_name(root, lines, words)
    }

    fn bodies_name_groups(
        &self,
        root: &Path,
        lines: &[(String, usize)],
        groups: &[Vec<String>],
    ) -> Vec<u64> {
        table::ZIG.bodies_name_groups(root, lines, groups)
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
                let f = is_zig(p).then(|| cx.file(p)).flatten();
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

    /// The parameters, locals and captures of the function named on `path:line`.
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
                "parameter" => {
                    if let Some(id) = n.child_by_field_name("name") {
                        out.insert(text(id, &f.src).to_string());
                    }
                }
                "variable_declaration" => {
                    if let Some((id, _, _)) = var_parts(n) {
                        out.insert(text(id, &f.src).to_string());
                    }
                }
                "payload" => {
                    for id in named(n).into_iter().filter(|x| x.kind() == "identifier") {
                        out.insert(text(id, &f.src).to_string());
                    }
                }
                _ => {}
            }
            // A nested container's functions bind their own names.
            if n == func || !is_container(n.kind()) {
                stack.extend(named(n));
            }
        }
        out
    }

    fn guard_stop_words(&self) -> &'static [&'static str] {
        &[
            "null",
            "undefined",
            "true",
            "false",
            "and",
            "or",
            "orelse",
            "catch",
            "try",
            "if",
            "else",
            "switch",
            "while",
            "for",
            "return",
            "break",
            "continue",
            "unreachable",
            "error",
            "fails",
            "std",
            "mem",
            "meta",
            "math",
            "testing",
            "debug",
            "eql",
            "len",
            "items",
            "self",
            "Self",
            "u8",
            "u16",
            "u32",
            "u64",
            "usize",
            "i8",
            "i16",
            "i32",
            "i64",
            "isize",
            "f16",
            "f32",
            "f64",
            "bool",
            "void",
            "anytype",
            "comptime",
            "as",
            "intCast",
            "truncate",
            "bitCast",
            "ptrCast",
            "floatFromInt",
            "intFromFloat",
            "sizeOf",
            "bitSizeOf",
            "TypeOf",
            "typeInfo",
            "hasDecl",
            "hasField",
            "field",
            "tagName",
            "This",
            "min",
            "max",
            "activeTag",
            "expect",
            "expectEqual",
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
        let Some(fd) = find_target(&tf, name, at_line) else {
            bail!("at: no function `{name}` is defined at {at}");
        };
        let name_node = match fd.kind() {
            "variable_declaration" => var_parts(fd).map(|(nm, ..)| nm),
            _ => fd.child_by_field_name("name"),
        }
        .expect("a named definition");
        let ent = Ent::Func(tf.path.clone(), name_node.start_byte());
        let ci = Cx::enclosing_cont(&tf, fd);
        let cnode = (ci != 0)
            .then(|| {
                tf.by_range
                    .iter()
                    .find(|(_, i)| **i == ci)
                    .and_then(|(r, _)| Cx::node_at(&tf, *r))
            })
            .flatten();
        let impl_type = cont_name(&tf, cnode);
        let has_self = child_of_kind(fd, "parameters")
            .and_then(|ps| named(ps).into_iter().find(|x| x.kind() == "parameter"))
            .is_some_and(|p| {
                p.child_by_field_name("name")
                    .is_some_and(|x| text(x, &tf.src) == "self")
                    || p.child_by_field_name("type").is_some_and(|t| {
                        plain(to_val(cx.type_ent(&tf, t, 0))) == Ent::Val(tf.path.clone(), ci)
                    })
            });
        let mut files: Vec<&str> = lines
            .iter()
            .map(|(p, _)| p.as_str())
            .filter(|p| is_zig(p))
            .collect();
        files.push(&at_path);
        files.sort_unstable();
        files.dedup();
        let unknown = if others_named(&cx, &files, name, &ent) {
            Verdict::Possible
        } else {
            Verdict::This
        };
        let t = Target { ent, unknown };
        // Each line's occurrences (byte, what it is), and where it goes into a project
        // interface type.
        let mut per_line: Vec<(LineFn, Vec<(usize, Occ)>)> = Vec::new();
        let mut ifaces: Vec<Ent> = Vec::new();
        for (p, line) in lines {
            let mut lf = LineFn::default();
            let mut occs = Vec::new();
            if !(*p == at_path && *line == at_line)
                && is_zig(p)
                && let Some(f) = cx.file(p)
            {
                lf = table::ZIG.enclosing_fn(p, &f.src, &f.tree, name, *line);
                for b in words_on_line(&f.src, &f.starts, *line, name) {
                    let o = cx.occurrence(&f, b, name, &t);
                    if o.verdict == Verdict::This
                        && let Some(i) = &o.iface
                        && !ifaces.contains(i)
                    {
                        ifaces.push(i.clone());
                    }
                    occs.push((b, o));
                }
            }
            per_line.push((lf, occs));
        }
        let mut out = Vec::new();
        for ((p, line), (mut lf, occs)) in lines.iter().zip(per_line) {
            if *p == at_path && *line == at_line {
                continue;
            }
            let (mut verdict, mut alias, mut uses, mut stores) =
                (Verdict::Other, false, 0usize, 0usize);
            let mut dispatch = false;
            let mut first_value = None;
            for (b, o) in &occs {
                let mut v = o.verdict;
                // `format_interface.writeImage(…)` on the type the target goes into.
                if v == Verdict::Other && o.field_call.as_ref().is_some_and(|c| ifaces.contains(c))
                {
                    v = Verdict::Possible;
                    dispatch = true;
                }
                if v == Verdict::This {
                    if o.alias {
                        alias = true;
                    } else {
                        uses += 1;
                        stores += usize::from(o.stored);
                        if !o.called {
                            first_value.get_or_insert(*b);
                        }
                    }
                }
                verdict = verdict.max(v);
            }
            // A function value in a container's `const vtable = .{ .drain = drain }`: the
            // walk goes up through `vtable`. A call there (`const sRGB =
            // RgbColorspace.init(…)`) runs at compile time, in no test: no caller.
            if verdict == Verdict::This
                && lf.caller.is_none()
                && let Some(b) = first_value
                && let Some(f) = cx.file(p)
                && let Some((v, vl)) = top_var(&f, b)
            {
                lf.caller = Some(v);
                lf.caller_line = Some(vl);
                lf.caller_test = false;
            }
            out.push(BoundLine {
                path: p.clone(),
                line: *line,
                verdict,
                caller: lf.caller,
                caller_line: lf.caller_line,
                caller_test: lf.caller_test,
                import: alias && verdict == Verdict::This,
                dispatch: dispatch && verdict == Verdict::Possible,
                stored: verdict == Verdict::This && uses > 0 && uses == stores,
            });
        }
        let free = !has_self && impl_type.is_none();
        Ok(Binding {
            target: Def {
                path: at_path,
                line: at_line,
                impl_type,
                in_trait: false,
                trait_impl: None,
                has_self,
                free,
                krate: String::new(),
                module: Vec::new(),
                first_row: fd.start_position().row,
                last_row: fd.end_position().row,
            },
            lines: out,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bind_in(files: &[(&str, &str)], at: &str, name: &str) -> Vec<(String, usize, Verdict)> {
        bind_lines(files, at, name)
            .into_iter()
            .map(|l| (l.path, l.line, l.verdict))
            .collect()
    }

    fn bind_lines(files: &[(&str, &str)], at: &str, name: &str) -> Vec<BoundLine> {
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
        ZIG.bind(dir.path(), at, name, &lines, &|_| Vec::new())
            .unwrap()
            .lines
    }

    #[test]
    fn interfaces_and_vtables() {
        let a = "\
const std = @import(\"std\");
pub const Iface = struct {
    run: *const fn () void,
};
pub const A = struct {
    pub fn iface() Iface {
        return .{ .run = run };
    }
    fn run() void {}
};
pub fn go(i: Iface) void {
    i.run();
}
pub const W = struct {
    const vtable: std.Io.Writer.VTable = .{
        .drain = drain,
    };
    fn drain() void {}
    pub fn init() std.Io.Writer {
        return .{ .vtable = &vtable };
    }
};
pub const Space = struct {
    pub fn init() Space {
        return .{};
    }
};
pub const space = Space.init();
";
        let row = |ls: &[BoundLine], n: usize| {
            ls.iter().find(|l| l.line == n).map(|l| {
                (
                    l.verdict,
                    l.stored,
                    l.dispatch,
                    l.caller.clone(),
                    l.caller_line,
                )
            })
        };
        // Stored into a project interface: the call of its field may run it.
        let got = bind_lines(&[("a.zig", a)], "a.zig:9", "run");
        assert_eq!(
            row(&got, 7),
            Some((Verdict::This, true, false, Some("iface".into()), Some(6)))
        );
        assert_eq!(
            row(&got, 12),
            Some((Verdict::Possible, false, true, Some("go".into()), Some(11)))
        );
        assert_eq!(row(&got, 3).map(|r| r.0), Some(Verdict::Other));
        // Stored into `std`'s vtable: whoever builds it runs it (here: `vtable`).
        let got = bind_lines(&[("a.zig", a)], "a.zig:18", "drain");
        assert_eq!(
            row(&got, 16),
            Some((Verdict::This, false, false, Some("vtable".into()), Some(15)))
        );
        // The `const` itself binds: `&vtable` in `init`.
        let got = bind_lines(&[("a.zig", a)], "a.zig:15", "vtable");
        assert_eq!(
            row(&got, 20),
            Some((Verdict::This, false, false, Some("init".into()), Some(19)))
        );
        // A call in a container's `const` runs at compile time: no caller.
        let got = bind_lines(&[("a.zig", a)], "a.zig:24", "init");
        assert_eq!(
            row(&got, 28),
            Some((Verdict::This, false, false, None, None))
        );
    }

    fn this_lines(got: &[(String, usize, Verdict)]) -> Vec<(String, usize)> {
        got.iter()
            .filter(|x| x.2 == Verdict::This)
            .map(|x| (x.0.clone(), x.1))
            .collect()
    }

    #[test]
    fn a_method_is_bound_by_its_receivers_type() {
        let a = "\
pub const Lab = struct {
    pub fn toXyz(self: Lab) u32 { _ = self; return 1; }
};
pub const Rgb = struct {
    const Self = @This();
    pub fn toXyz(self: *const Self) u32 { _ = self; return 2; }
    pub fn both(self: Self, l: Lab) u32 { return self.toXyz() + l.toXyz(); }
};
";
        let b = "\
const a = @import(\"a.zig\");
const std = @import(\"std\");
test \"x\" {
    var r = a.Rgb{};
    const l: a.Lab = .{};
    _ = r.toXyz();
    _ = l.toXyz();
    _ = a.Rgb.toXyz(&r);
}
";
        let got = bind_in(&[("a.zig", a), ("b.zig", b)], "a.zig:6", "toXyz");
        assert_eq!(
            this_lines(&got),
            vec![
                ("a.zig".into(), 7),
                ("b.zig".into(), 6),
                ("b.zig".into(), 8)
            ]
        );
    }

    #[test]
    fn generic_containers_fields_and_unions() {
        let a = "\
fn From(comptime T: type) type {
    return struct {
        pub fn rgb(r: u8) T { _ = r; return .{}; }
    };
}
fn To(comptime T: type) type {
    return struct {
        pub fn rgb(self: @This()) T { _ = self; return .{}; }
    };
}
pub const Rgb24 = struct {
    pub const from = From(@This());
    to: To(@This()) = .{},
};
pub const Storage = union(enum) {
    rgb24: []Rgb24,
    none: void,
};
pub fn go(s: Storage) void {
    _ = Rgb24.from.rgb(1);
    switch (s) {
        .rgb24 => |px| { _ = px[0].to.rgb(); },
        else => {},
    }
    for (s.rgb24) |c| _ = c.to.rgb();
}
";
        let got = bind_in(&[("a.zig", a)], "a.zig:8", "rgb");
        assert_eq!(
            this_lines(&got),
            vec![("a.zig".into(), 22), ("a.zig".into(), 25)]
        );
        let got = bind_in(&[("a.zig", a)], "a.zig:3", "rgb");
        assert_eq!(this_lines(&got), vec![("a.zig".into(), 20)]);
    }

    #[test]
    fn comptime_parameters_and_union_tags() {
        let a = "\
const std = @import(\"std\");
fn From(comptime T: type) type {
    return struct {
        pub fn rgb(r: u8) T { _ = r; return .{}; }
    };
}
fn To(comptime T: type) type {
    return struct {
        pub fn hex(self: @This()) u32 { _ = self; _ = T; return 0; }
    };
}
pub const A = struct {
    pub const from = From(@This());
    to: To(@This()) = .{},
};
pub const B = struct {
    pub const from = From(@This());
    pub fn hex(self: B) u32 { _ = self; return 1; }
};
pub const F = enum {
    a,
    pub fn isA(self: F) bool { return self == .a; }
};
pub const U = union(F) {
    a: u8,
    pub fn isA(self: U) bool { _ = self; return false; }
};
pub fn go(u: U) void {
    const x = A.from.rgb(1);
    _ = x.to.hex();
    const y = B.from.rgb(1);
    _ = y.hex();
    const t = std.meta.activeTag(u);
    _ = t.isA();
    _ = u.isA();
}
";
        let got = bind_in(&[("a.zig", a)], "a.zig:9", "hex");
        assert_eq!(this_lines(&got), vec![("a.zig".into(), 30)]);
        assert!(got.iter().all(|g| g.2 != Verdict::Possible), "{got:?}");
        let got = bind_in(&[("a.zig", a)], "a.zig:22", "isA");
        assert_eq!(this_lines(&got), vec![("a.zig".into(), 34)]);
        assert!(got.iter().all(|g| g.2 != Verdict::Possible), "{got:?}");
    }

    #[test]
    fn bare_names_decl_literals_and_std() {
        let a = "\
const std = @import(\"std\");
pub const Foo = struct {
    pub fn init(x: u8) Foo { _ = x; return .{}; }
    pub fn make() Foo { return init(1); }
};
pub fn init(x: u8) u8 { return x; }
test \"t\" {
    const f: Foo = .init(2);
    _ = f;
    var list = std.ArrayList(u8).init(std.testing.allocator);
    defer list.deinit();
    _ = init(3);
}
";
        let got = bind_in(&[("a.zig", a)], "a.zig:3", "init");
        assert_eq!(
            this_lines(&got),
            vec![("a.zig".into(), 4), ("a.zig".into(), 8)]
        );
    }

    #[test]
    fn an_unknown_receiver_is_possible_unless_the_name_is_unique() {
        let a = "\
pub const A = struct { pub fn run(self: A) void { _ = self; } };
pub const B = struct { pub fn run(self: B) void { _ = self; } pub fn solo(self: B) void { _ = self; } };
pub fn go(x: anytype) void { x.run(); x.solo(); }
";
        let got = bind_in(&[("a.zig", a)], "a.zig:1", "run");
        assert_eq!(got.iter().find(|x| x.1 == 3).unwrap().2, Verdict::Possible);
        let got = bind_in(&[("a.zig", a)], "a.zig:2", "solo");
        assert_eq!(got.iter().find(|x| x.1 == 3).unwrap().2, Verdict::This);
    }
}
