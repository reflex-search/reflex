//! The Java spec: L1 from the Java table, L2 (`--at`: the uses of one method or
//! constructor) from Java's own name rules, L3 (the tests walk) with Java guards, calls
//! on a base type the target overrides, and `@BeforeEach` hooks
//! (`.context/MULTI_LANGUAGE_PLAN.md`, step 6).
//!
//! A use is the one javac would resolve:
//! - `x.m(…)`: `x`'s type is read from what is written (a local's, parameter's or
//!   field's declared type, `var x = …`, `new T(…)`, a cast, a method's return type,
//!   `this`, `super`, a type name for a static call, an element of a collection or an
//!   array). The method is looked up in that class, then its superclass and interfaces;
//!   among same-name methods, by the number of arguments. A use when the target is what
//!   the lookup finds. A call on a base type finds the method the target overrides:
//!   `possible`, with `dispatch` (the tests walk follows it). An unknown type:
//!   `possible`.
//! - `m(…)`: the innermost enclosing class (an anonymous class too) that has a method
//!   named `m`, with its superclasses; else a `static` import.
//! - `T::m`, `this::m`, `x::m`: the same lookup, any number of arguments.
//! - A constructor (`--at` on it, or on its class line: every constructor): `new T(…)`,
//!   `T::new`, and `class D extends T` (D's constructors run it; the caller is `D`).
//! - Never: a definition, a field, a local, a type name in a declaration.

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

pub(crate) struct JavaSpec;
pub(crate) static JAVA: JavaSpec = JavaSpec;

/// The deepest expression or type the resolver follows. A builder chain is one level
/// per call: jsoup's `Safelist.relaxed()` chains 25 (12 lost its last calls).
const DEPTH: usize = 48;
/// Most ancestors kept per class.
const ANCESTORS: usize = 64;

const CLASS_KINDS: &[&str] = &[
    "class_declaration",
    "interface_declaration",
    "enum_declaration",
    "record_declaration",
    "annotation_type_declaration",
];

/// Methods every object has: a call on `Object` may run the target's override.
const OBJECT_METHODS: &[&str] = &["toString", "equals", "hashCode", "clone", "finalize"];

fn text<'s>(n: Node, src: &'s str) -> &'s str {
    &src[n.byte_range()]
}

fn is_java(p: &str) -> bool {
    p.ends_with(".java")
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

type MemberNames = HashMap<String, Vec<usize>>;

struct JFile {
    path: String,
    src: String,
    tree: Tree,
    /// The `package` clause ("" for none).
    pkg: String,
    /// Simple name → full name, from `import a.b.C;`.
    imports: HashMap<String, String>,
    /// `import a.b.*;` → `a.b` (a package or a class).
    stars: Vec<String>,
    /// `import static a.b.C.m;` → (`a.b.C`, Some(`m`)); `import static a.b.C.*;` → None.
    statics: Vec<(String, Option<String>)>,
    /// A class's start byte → its members' names → their start bytes, built on first use
    /// (listing the members on each lookup took a third of a jsoup walk, 2026-11-26).
    member_names: RefCell<HashMap<usize, Rc<MemberNames>>>,
}

fn header(path: &str, src: String, tree: Tree) -> JFile {
    let mut pkg = String::new();
    let mut imports = HashMap::new();
    let mut stars = Vec::new();
    let mut statics = Vec::new();
    {
        let root = tree.root_node();
        let mut c = root.walk();
        for n in root.named_children(&mut c) {
            match n.kind() {
                "package_declaration" => {
                    let mut k = n.walk();
                    if let Some(x) = n
                        .named_children(&mut k)
                        .find(|x| matches!(x.kind(), "scoped_identifier" | "identifier"))
                    {
                        pkg = text(x, &src).split_whitespace().collect();
                    }
                }
                "import_declaration" => {
                    let body = text(n, &src)
                        .trim_start_matches("import")
                        .trim()
                        .trim_end_matches(';')
                        .trim();
                    let (is_static, body) = match body.strip_prefix("static") {
                        Some(r) if r.starts_with(char::is_whitespace) => (true, r),
                        _ => (false, body),
                    };
                    let body: String = body.chars().filter(|c| !c.is_whitespace()).collect();
                    if is_static {
                        if let Some(cls) = body.strip_suffix(".*") {
                            statics.push((cls.to_string(), None));
                        } else if let Some((cls, m)) = body.rsplit_once('.') {
                            statics.push((cls.to_string(), Some(m.to_string())));
                        }
                    } else if let Some(p) = body.strip_suffix(".*") {
                        stars.push(p.to_string());
                    } else if let Some((_, simple)) = body.rsplit_once('.') {
                        imports.insert(simple.to_string(), body.clone());
                    }
                }
                _ => {}
            }
        }
    }
    JFile {
        path: path.to_string(),
        src,
        tree,
        pkg,
        imports,
        stars,
        statics,
        member_names: RefCell::new(HashMap::new()),
    }
}

/// Parsed files by path, with the (size, mtime) they were read at.
type FileCache<F> = HashMap<PathBuf, (u64, u128, Rc<F>)>;

thread_local! {
    static PARSER: RefCell<Option<Parser>> = const { RefCell::new(None) };
    /// Parsed files, by full path, with the (size, mtime) they were read at.
    static FILES: RefCell<FileCache<JFile>> = RefCell::new(HashMap::new());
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

fn load(root: &Path, path: &str) -> Option<Rc<JFile>> {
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
            np.set_language(&tree_sitter_java::LANGUAGE.into()).ok()?;
            *p = Some(np);
        }
        p.as_mut()?.parse(&src, None)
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

/// A class: a type declaration, or the body of an anonymous class (`new T() { … }`, an
/// enum constant's body).
#[derive(Clone)]
struct Cls {
    f: Rc<JFile>,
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
        || (n.kind() == "class_body"
            && n.parent().is_some_and(|p| {
                matches!(p.kind(), "object_creation_expression" | "enum_constant")
            }))
}

impl Cls {
    /// The members of this class named `name` (methods, constructors, member classes,
    /// fields), in source order.
    fn named(&self, name: &str) -> Vec<Node<'_>> {
        let idx = self.f.member_names.borrow().get(&self.start).cloned();
        let idx = idx.unwrap_or_else(|| {
            let mut m: HashMap<String, Vec<usize>> = HashMap::new();
            for x in members(self.node()) {
                let names: Vec<String> = if x.kind() == "field_declaration" {
                    let mut c = x.walk();
                    x.children_by_field_name("declarator", &mut c)
                        .filter_map(|d| d.child_by_field_name("name"))
                        .map(|n| text(n, &self.f.src).to_string())
                        .collect()
                } else {
                    x.child_by_field_name("name")
                        .map(|n| vec![text(n, &self.f.src).to_string()])
                        .unwrap_or_default()
                };
                for n in names {
                    m.entry(n).or_default().push(x.start_byte());
                }
            }
            let m = Rc::new(m);
            self.f
                .member_names
                .borrow_mut()
                .insert(self.start, m.clone());
            m
        });
        idx.get(name)
            .map(|v| v.iter().filter_map(|&b| self.member_at(b)).collect())
            .unwrap_or_default()
    }

    /// The member of this class that starts at byte `b`.
    /// Only a member starts at `b` with a class body (or an enum's declarations) around
    /// it: a nested class's members start further on.
    fn member_at(&self, b: usize) -> Option<Node<'_>> {
        let mut n = self.f.tree.root_node().descendant_for_byte_range(b, b)?;
        loop {
            let p = n.parent()?;
            if n.start_byte() == b
                && matches!(
                    p.kind(),
                    "class_body"
                        | "interface_body"
                        | "enum_body"
                        | "enum_body_declarations"
                        | "annotation_type_body"
                )
            {
                return Some(n);
            }
            n = p;
        }
    }

    fn of(f: &Rc<JFile>, n: Node) -> Cls {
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

    /// The simple name ("" for an anonymous class).
    fn name(&self) -> String {
        self.node()
            .child_by_field_name("name")
            .map(|n| text(n, &self.f.src).to_string())
            .unwrap_or_default()
    }

    fn is_interface(&self) -> bool {
        self.node().kind() == "interface_declaration"
    }
}

/// A method declaration.
#[derive(Clone, Debug)]
struct MethodRef {
    cls: Cls,
    start: usize,
}

#[derive(Clone, Debug, PartialEq)]
enum Ty {
    Class(Cls),
    /// A type outside the project (`String`, `List<Element>`): its simple name and type
    /// arguments.
    Ext(String, Vec<Ty>),
    Array(Box<Ty>),
    Prim,
    Unknown,
}

fn body_of(n: Node) -> Option<Node> {
    if n.kind() == "class_body" {
        Some(n)
    } else {
        n.child_by_field_name("body")
    }
}

/// The member declarations of a class (an enum's after its constants too).
fn members(n: Node) -> Vec<Node> {
    let Some(b) = body_of(n) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut c = b.walk();
    for m in b.named_children(&mut c) {
        if m.kind() == "enum_body_declarations" {
            let mut k = m.walk();
            out.extend(m.named_children(&mut k));
        } else {
            out.push(m);
        }
    }
    out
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

/// (parameters, last is `T...`).
fn arity(m: Node) -> (usize, bool) {
    let Some(ps) = m.child_by_field_name("parameters") else {
        return (0, false);
    };
    let mut c = ps.walk();
    let mut n = 0;
    let mut varargs = false;
    for p in ps.named_children(&mut c) {
        match p.kind() {
            "formal_parameter" => n += 1,
            "spread_parameter" => {
                n += 1;
                varargs = true;
            }
            _ => {}
        }
    }
    (n, varargs)
}

fn arity_ok((params, varargs): (usize, bool), argc: Option<usize>) -> bool {
    match argc {
        None => true,
        Some(a) if varargs => a + 1 >= params,
        Some(a) => a == params,
    }
}

fn arg_count(call: Node) -> Option<usize> {
    let a = call.child_by_field_name("arguments")?;
    let mut c = a.walk();
    Some(
        a.named_children(&mut c)
            .filter(|x| !matches!(x.kind(), "line_comment" | "block_comment"))
            .count(),
    )
}

fn is_static(m: Node, src: &str) -> bool {
    let mut c = m.walk();
    m.children(&mut c)
        .any(|x| x.kind() == "modifiers" && text(x, src).split_whitespace().any(|w| w == "static"))
}

/// Annotation names on a declaration (`@BeforeEach` → `BeforeEach`).
fn annotations(m: Node, src: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut c = m.walk();
    for x in m.children(&mut c) {
        if x.kind() != "modifiers" {
            continue;
        }
        let mut k = x.walk();
        for a in x.named_children(&mut k) {
            if matches!(a.kind(), "marker_annotation" | "annotation")
                && let Some(n) = a.child_by_field_name("name")
            {
                let t = text(n, src);
                out.push(t.rsplit('.').next().unwrap_or(t).to_string());
            }
        }
    }
    out
}

/// `Outer<X>.Inner` → [`Outer`, `Inner`].
fn scoped_parts(t: &str) -> Vec<String> {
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
        .filter(|p| !p.is_empty() && !p.starts_with('@'))
        .map(str::to_string)
        .collect()
}

/// A node by (file path, start byte).
type NodeKey = (String, usize);
/// A name and its 1-based line.
type NamedLine = (String, usize);

/// One `bind` call's view of the tree: files, source roots and lookups memoised.
struct Cx {
    root: PathBuf,
    files: RefCell<HashMap<String, Option<Rc<JFile>>>>,
    /// Source roots (directories a package path starts from), relative to the root.
    roots: RefCell<Vec<String>>,
    fqn: RefCell<HashMap<String, Option<Cls>>>,
    /// Directory → the top-level type names its files declare → the file.
    dir_types: RefCell<HashMap<String, Rc<HashMap<String, String>>>>,
    ancestors: RefCell<HashMap<NodeKey, Rc<Vec<Ty>>>>,
}

impl Cx {
    fn new(root: &Path) -> Self {
        Cx {
            root: root.to_path_buf(),
            files: RefCell::new(HashMap::new()),
            roots: RefCell::new(Vec::new()),
            fqn: RefCell::new(HashMap::new()),
            dir_types: RefCell::new(HashMap::new()),
            ancestors: RefCell::new(HashMap::new()),
        }
    }

    fn file(&self, path: &str) -> Option<Rc<JFile>> {
        if let Some(f) = self.files.borrow().get(path) {
            return f.clone();
        }
        let f = is_java(path).then(|| load(&self.root, path)).flatten();
        self.files.borrow_mut().insert(path.to_string(), f.clone());
        if let Some(f) = &f {
            self.add_root(f);
        }
        f
    }

    /// Records the source root of `f` (its directory less its package path), and the
    /// other source sets next to it (`src/main/java` → `src/test/java`).
    fn add_root(&self, f: &JFile) {
        let dir = parent_dir(&f.path);
        let pkg_path = f.pkg.replace('.', "/");
        let root = if pkg_path.is_empty() {
            dir.to_string()
        } else if dir == pkg_path {
            String::new()
        } else if let Some(r) = dir.strip_suffix(&format!("/{pkg_path}")) {
            r.to_string()
        } else {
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
            for set in std::fs::read_dir(self.root.join(&src_dir))
                .into_iter()
                .flatten()
                .flatten()
            {
                let d = join(
                    &src_dir,
                    &format!("{}/{lang}", set.file_name().to_string_lossy()),
                );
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
    }

    /// The top-level types the files of `dir` declare: `Name.java` first, else every
    /// file's types (a second class in a file).
    fn type_file(&self, dir: &str, name: &str) -> Option<String> {
        let own = join(dir, &format!("{name}.java"));
        if self.root.join(&own).is_file() {
            return Some(own);
        }
        let known = self.dir_types.borrow().get(dir).cloned();
        let map = match known {
            Some(m) => m,
            None => {
                let mut m = HashMap::new();
                let mut paths: Vec<String> = std::fs::read_dir(self.root.join(dir))
                    .into_iter()
                    .flatten()
                    .flatten()
                    .map(|e| e.file_name().to_string_lossy().into_owned())
                    .filter(|n| is_java(n))
                    .map(|n| join(dir, &n))
                    .collect();
                paths.sort();
                for p in paths {
                    if let Some(f) = self.file(&p) {
                        let r = f.tree.root_node();
                        let mut c = r.walk();
                        for t in r.named_children(&mut c) {
                            if CLASS_KINDS.contains(&t.kind())
                                && let Some(n) = t.child_by_field_name("name")
                            {
                                m.entry(text(n, &f.src).to_string()).or_insert(p.clone());
                            }
                        }
                    }
                }
                let m = Rc::new(m);
                self.dir_types
                    .borrow_mut()
                    .insert(dir.to_string(), m.clone());
                m
            }
        };
        map.get(name).cloned()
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
            let pkg = parts[..i].join("/");
            let roots = self.roots.borrow().clone();
            for r in roots {
                let dir = join(&r, &pkg);
                let Some(file) = self.type_file(&dir, parts[i]) else {
                    continue;
                };
                let Some(f) = self.file(&file) else { continue };
                let r = f.tree.root_node();
                let mut c = r.walk();
                let top = r.named_children(&mut c).find(|t| {
                    CLASS_KINDS.contains(&t.kind())
                        && t.child_by_field_name("name")
                            .is_some_and(|n| text(n, &f.src) == parts[i])
                });
                let Some(top) = top else { continue };
                let mut cls = Cls::of(&f, top);
                for p in &parts[i + 1..] {
                    match member_class(&cls, p) {
                        Some(n) => cls = n,
                        None => continue 'out,
                    }
                }
                found = Some(cls);
                break 'out;
            }
        }
        self.fqn.borrow_mut().insert(fqn.to_string(), found.clone());
        found
    }

    /// The type a type node names, in its file.
    fn ty_of(&self, f: &Rc<JFile>, t: Node, depth: usize) -> Ty {
        if depth > DEPTH {
            return Ty::Unknown;
        }
        match t.kind() {
            "integral_type" | "floating_point_type" | "boolean_type" | "void_type" => Ty::Prim,
            "array_type" => t.child_by_field_name("element").map_or(Ty::Unknown, |e| {
                Ty::Array(Box::new(self.ty_of(f, e, depth + 1)))
            }),
            "generic_type" => {
                let mut c = t.walk();
                let kids: Vec<Node> = t.named_children(&mut c).collect();
                let base = kids
                    .iter()
                    .find(|k| matches!(k.kind(), "type_identifier" | "scoped_type_identifier"));
                let args: Vec<Ty> = kids
                    .iter()
                    .find(|k| k.kind() == "type_arguments")
                    .map(|a| {
                        let mut k = a.walk();
                        a.named_children(&mut k)
                            .map(|x| self.ty_of(f, x, depth + 1))
                            .collect()
                    })
                    .unwrap_or_default();
                match base.map(|b| self.ty_of(f, *b, depth + 1)) {
                    Some(Ty::Ext(n, _)) => Ty::Ext(n, args),
                    Some(x) => x,
                    None => Ty::Unknown,
                }
            }
            "type_identifier" | "identifier" => self.simple_type(f, t, text(t, &f.src)),
            "scoped_type_identifier" => {
                let parts = scoped_parts(text(t, &f.src));
                self.scoped_type(f, t, &parts)
            }
            "annotated_type" => t
                .named_child(t.named_child_count().saturating_sub(1) as u32)
                .map_or(Ty::Unknown, |x| self.ty_of(f, x, depth + 1)),
            "wildcard" => {
                let mut c = t.walk();
                t.named_children(&mut c)
                    .find(|x| !matches!(x.kind(), "annotation" | "marker_annotation"))
                    .map_or(Ty::Unknown, |x| self.ty_of(f, x, depth + 1))
            }
            _ => Ty::Unknown,
        }
    }

    fn scoped_type(&self, f: &Rc<JFile>, at: Node, parts: &[String]) -> Ty {
        let Some(first) = parts.first() else {
            return Ty::Unknown;
        };
        // `org.jsoup.nodes.Document`: a package first. jsoup's `W3CDom` names its own
        // `Document` so, next to `org.w3c.dom.Document` (2026-11-26).
        let first_ty = if first.starts_with(|c: char| c.is_lowercase()) {
            Ty::Prim
        } else {
            self.simple_type(f, at, first)
        };
        match first_ty {
            Ty::Class(mut c) => {
                for p in &parts[1..] {
                    match member_class(&c, p) {
                        Some(n) => c = n,
                        None => return Ty::Unknown,
                    }
                }
                Ty::Class(c)
            }
            Ty::Unknown => Ty::Unknown,
            _ => match self.class_by_fqn(&parts.join(".")) {
                Some(c) => Ty::Class(c),
                None => Ty::Ext(parts.last().cloned().unwrap_or_default(), Vec::new()),
            },
        }
    }

    /// What a simple type name means at `at`: a type parameter (unknown), an enclosing
    /// or member class, a class of the file, an import, a class of the package, a
    /// `.*` import; else a type outside the project.
    fn simple_type(&self, f: &Rc<JFile>, at: Node, name: &str) -> Ty {
        let mut cur = Some(at);
        while let Some(n) = cur {
            if let Some(tp) = n.child_by_field_name("type_parameters") {
                let mut c = tp.walk();
                let param = tp.named_children(&mut c).find(|p| {
                    let mut k = p.walk();
                    p.named_children(&mut k)
                        .find(|x| matches!(x.kind(), "type_identifier" | "identifier"))
                        .is_some_and(|x| text(x, &f.src) == name)
                });
                if let Some(p) = param {
                    // `T extends Node`: the bound (its base type only: `T extends
                    // Comparable<T>` would name `T` again).
                    let mut k = p.walk();
                    let bound = p
                        .named_children(&mut k)
                        .find(|x| x.kind() == "type_bound")
                        .and_then(|b| b.named_child(0));
                    return match bound {
                        Some(b) if b.kind() == "generic_type" => {
                            let mut k = b.walk();
                            let base = b.named_children(&mut k).find(|x| {
                                matches!(x.kind(), "type_identifier" | "scoped_type_identifier")
                            });
                            base.map_or(Ty::Unknown, |x| self.ty_of(f, x, DEPTH))
                        }
                        Some(b) if b.kind() != "type_identifier" || text(b, &f.src) != name => {
                            self.ty_of(f, b, DEPTH)
                        }
                        _ => Ty::Unknown,
                    };
                }
            }
            cur = n.parent();
        }
        for c in enclosing_classes(at) {
            let cls = Cls::of(f, c);
            if cls.name() == name {
                return Ty::Class(cls);
            }
            if let Some(m) = member_class(&cls, name) {
                return Ty::Class(m);
            }
            // A member type of a supertype (`Method` of the `Connection` interface,
            // in a class that implements it).
            for a in self.ancestors(&cls).iter() {
                if let Ty::Class(sc) = a
                    && let Some(m) = member_class(sc, name)
                {
                    return Ty::Class(m);
                }
            }
        }
        let r = f.tree.root_node();
        let mut c = r.walk();
        if let Some(t) = r.named_children(&mut c).find(|t| {
            CLASS_KINDS.contains(&t.kind())
                && t.child_by_field_name("name")
                    .is_some_and(|n| text(n, &f.src) == name)
        }) {
            return Ty::Class(Cls::of(f, t));
        }
        if let Some(fq) = f.imports.get(name) {
            return self
                .class_by_fqn(fq)
                .map_or_else(|| Ty::Ext(name.to_string(), Vec::new()), Ty::Class);
        }
        // `import static a.Outer.Inner;` imports a member class too.
        for (fq, m) in &f.statics {
            if m.as_deref() == Some(name)
                && let Some(c) = self.class_by_fqn(&format!("{fq}.{name}"))
            {
                return Ty::Class(c);
            }
        }
        let own = if f.pkg.is_empty() {
            name.to_string()
        } else {
            format!("{}.{name}", f.pkg)
        };
        if let Some(c) = self.class_by_fqn(&own) {
            return Ty::Class(c);
        }
        for s in &f.stars {
            if let Some(c) = self.class_by_fqn(&format!("{s}.{name}")) {
                return Ty::Class(c);
            }
        }
        Ty::Ext(name.to_string(), Vec::new())
    }

    /// The superclass (first) and interfaces of a class, and `Object`.
    fn supers(&self, cls: &Cls) -> Vec<Ty> {
        let n = cls.node();
        let f = &cls.f;
        let mut out: Vec<Ty> = super_nodes(n)
            .into_iter()
            .map(|t| self.ty_of(f, t, 0))
            .collect();
        if n.kind() == "class_body"
            && let Some(p) = n.parent().filter(|p| p.kind() == "enum_constant")
            && let Some(e) = enclosing_classes(p).into_iter().next()
        {
            out.push(Ty::Class(Cls::of(f, e)));
        }
        out.push(Ty::Ext("Object".to_string(), Vec::new()));
        out
    }

    /// The first type outside the project with type arguments that `c` extends, with
    /// its arguments carried through project superclasses: `Elements extends
    /// Nodes<Element>`, `Nodes<T> extends ArrayList<T>` → (`ArrayList`, [`Element`]).
    fn generic_base(
        &self,
        c: &Cls,
        env: &HashMap<String, Ty>,
        depth: usize,
    ) -> Option<(String, Vec<Ty>)> {
        if depth > DEPTH {
            return None;
        }
        let f = &c.f;
        for s in super_nodes(c.node()) {
            let (base, args) = if s.kind() == "generic_type" {
                let mut k = s.walk();
                let kids: Vec<Node> = s.named_children(&mut k).collect();
                let base = kids
                    .iter()
                    .copied()
                    .find(|x| matches!(x.kind(), "type_identifier" | "scoped_type_identifier"));
                let args: Vec<Ty> = kids
                    .iter()
                    .find(|x| x.kind() == "type_arguments")
                    .map(|a| {
                        let mut k = a.walk();
                        a.named_children(&mut k)
                            .map(|x| match env.get(text(x, &f.src)) {
                                Some(t) if x.kind() == "type_identifier" => t.clone(),
                                _ => self.ty_of(f, x, 0),
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                (base, args)
            } else {
                (Some(s), Vec::new())
            };
            let Some(base) = base else { continue };
            match self.ty_of(f, base, 0) {
                Ty::Ext(n, _) if !args.is_empty() => return Some((n, args)),
                Ty::Class(d) => {
                    let params = type_params(d.node(), &d.f.src);
                    let env2: HashMap<String, Ty> = params.into_iter().zip(args).collect();
                    if let Some(r) = self.generic_base(&d, &env2, depth + 1) {
                        return Some(r);
                    }
                }
                _ => {}
            }
        }
        None
    }

    /// Every supertype of a class, nearest first (superclasses before interfaces at
    /// each level).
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
                Ty::Class(c) => {
                    if seen.contains(&c.key()) {
                        continue;
                    }
                    seen.push(c.key());
                    queue.extend(self.supers(c));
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
            .any(|t| matches!(t, Ty::Class(c) if c == a))
    }

    /// The methods a call `name(argc args)` on `k` finds: the first class from `k` up
    /// with a method of that name and arity. Several: an overload the count cannot
    /// tell apart.
    fn resolve_method(&self, k: &Cls, name: &str, argc: Option<usize>) -> Vec<MethodRef> {
        let mut chain = vec![k.clone()];
        chain.extend(self.ancestors(k).iter().filter_map(|t| match t {
            Ty::Class(c) => Some(c.clone()),
            _ => None,
        }));
        for pass in [argc, None] {
            for c in &chain {
                let ms: Vec<MethodRef> = c
                    .named(name)
                    .into_iter()
                    .filter(|m| m.kind() == "method_declaration" && arity_ok(arity(*m), pass))
                    .map(|m| MethodRef {
                        cls: c.clone(),
                        start: m.start_byte(),
                    })
                    .collect();
                if !ms.is_empty() {
                    return ms;
                }
            }
            if argc.is_none() {
                break;
            }
        }
        Vec::new()
    }

    /// The overloads among `ms` whose parameter types the arguments of `call` fit
    /// (`select(String)` and `select(Evaluator)` for `el.select("p")`). An argument of
    /// unknown type fits any parameter; when none fit, `ms` as it was.
    fn fit(&self, f: &Rc<JFile>, call: Node, ms: Vec<MethodRef>) -> Vec<MethodRef> {
        if ms.len() < 2 || call.kind() != "method_invocation" {
            return ms;
        }
        let Some(args) = call.child_by_field_name("arguments") else {
            return ms;
        };
        let mut c = args.walk();
        let args: Vec<Ty> = args
            .named_children(&mut c)
            .filter(|x| !matches!(x.kind(), "line_comment" | "block_comment"))
            .map(|a| self.expr_type(f, a, 0))
            .collect();
        let kept: Vec<MethodRef> = ms
            .iter()
            .filter(|m| {
                let ps = self.param_types(m);
                args.iter()
                    .enumerate()
                    .all(|(i, a)| match ps.get(i).or(ps.last()) {
                        Some((p, true)) => {
                            let e = match p {
                                Ty::Array(e) => (**e).clone(),
                                _ => Ty::Unknown,
                            };
                            self.fits(a, &e) || self.fits(a, p)
                        }
                        Some((p, false)) => self.fits(a, p),
                        None => true,
                    })
            })
            .cloned()
            .collect();
        if kept.is_empty() {
            return ms;
        }
        // Java's most specific overload, when every argument's type is known: the one
        // whose parameters fit every other's. jsoup's `fromJsoup(Document)` beside
        // `fromJsoup(Element)`, with `Document extends Element` (2026-11-26).
        if kept.len() > 1 && args.iter().all(|a| !matches!(a, Ty::Unknown)) {
            let ps: Vec<Vec<(Ty, bool)>> = kept.iter().map(|m| self.param_types(m)).collect();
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

    /// A method's parameter types, each with "is `T...`".
    fn param_types(&self, m: &MethodRef) -> Vec<(Ty, bool)> {
        let Some(ps) = self
            .method_node(m)
            .and_then(|n| n.child_by_field_name("parameters"))
        else {
            return Vec::new();
        };
        let f = &m.cls.f;
        let mut c = ps.walk();
        ps.named_children(&mut c)
            .filter_map(|p| match p.kind() {
                "formal_parameter" => Some((
                    p.child_by_field_name("type")
                        .map_or(Ty::Unknown, |t| self.ty_of(f, t, 0)),
                    false,
                )),
                "spread_parameter" => {
                    let mut k = p.walk();
                    let t = p.named_children(&mut k).find(|x| {
                        !matches!(
                            x.kind(),
                            "variable_declarator"
                                | "modifiers"
                                | "annotation"
                                | "marker_annotation"
                        )
                    });
                    Some((
                        Ty::Array(Box::new(t.map_or(Ty::Unknown, |t| self.ty_of(f, t, 0)))),
                        true,
                    ))
                }
                _ => None,
            })
            .collect()
    }

    /// An argument of type `a` can be passed as `p`. Unknown on either side fits.
    fn fits(&self, a: &Ty, p: &Ty) -> bool {
        const BOXED: &[&str] = &[
            "Integer",
            "Long",
            "Double",
            "Float",
            "Short",
            "Byte",
            "Character",
            "Boolean",
            "Number",
        ];
        const OF_STRING: &[&str] = &["String", "CharSequence", "Comparable", "Serializable"];
        match (a, p) {
            (Ty::Unknown, _) | (_, Ty::Unknown) => true,
            (_, Ty::Ext(n, _)) if n == "Object" => true,
            (Ty::Prim, Ty::Prim) => true,
            (Ty::Prim, Ty::Ext(n, _)) | (Ty::Ext(n, _), Ty::Prim) => BOXED.contains(&n.as_str()),
            (Ty::Ext(a, _), Ty::Ext(b, _)) if a == "String" => {
                a == b || OF_STRING.contains(&b.as_str())
            }
            // Two library types: the same, a general one, or a name that ends the other
            // (`ByteArrayInputStream` → `InputStream`, `ArrayList` → `List`). jsoup's
            // `Jsoup.parse(file, null, url)` has `File`, `InputStream` and `Path`
            // overloads (2026-11-26).
            (Ty::Ext(a, _), Ty::Ext(b, _)) => {
                const GENERAL: &[&str] = &[
                    "Iterable",
                    "Collection",
                    "CharSequence",
                    "Comparable",
                    "Serializable",
                    "Closeable",
                    "AutoCloseable",
                    "Appendable",
                    "Readable",
                    "Number",
                    "Throwable",
                    "Exception",
                    "Cloneable",
                    "Runnable",
                ];
                a == b || GENERAL.contains(&b.as_str()) || a.ends_with(b.as_str())
            }
            // A type outside the project is never a project class.
            (Ty::Ext(..), Ty::Class(_)) | (Ty::Prim, Ty::Class(_)) | (Ty::Class(_), Ty::Prim) => {
                false
            }
            (Ty::Class(c), Ty::Class(d)) => c == d || self.is_ancestor(d, c),
            (Ty::Class(c), Ty::Ext(n, _)) => {
                n != "String"
                    && self
                        .ancestors(c)
                        .iter()
                        .any(|t| matches!(t, Ty::Ext(m, _) if m == n) || *t == Ty::Unknown)
            }
            (Ty::Array(x), Ty::Array(y)) => self.fits(x, y),
            (Ty::Array(_), _) | (_, Ty::Array(_)) => false,
        }
    }

    fn method_node<'a>(&self, m: &'a MethodRef) -> Option<Node<'a>> {
        m.cls.member_at(m.start)
    }

    fn return_type(&self, m: &MethodRef, depth: usize) -> Ty {
        self.method_node(m)
            .and_then(|n| n.child_by_field_name("type"))
            .map_or(Ty::Unknown, |t| self.ty_of(&m.cls.f, t, depth + 1))
    }

    /// A field's (or enum constant's, or record component's) type, in `cls` or above.
    fn field_type(&self, cls: &Cls, name: &str) -> Option<Ty> {
        if let Some(t) = self.own_field(cls, name) {
            return Some(t);
        }
        for a in self.ancestors(cls).iter() {
            if let Ty::Class(c) = a
                && let Some(t) = self.own_field(c, name)
            {
                return Some(t);
            }
        }
        None
    }

    fn own_field(&self, cls: &Cls, name: &str) -> Option<Ty> {
        let n = cls.node();
        let f = &cls.f;
        for m in members(n) {
            match m.kind() {
                "field_declaration" | "constant_declaration" => {
                    let mut c = m.walk();
                    for d in m.children_by_field_name("declarator", &mut c) {
                        if d.child_by_field_name("name")
                            .is_some_and(|x| text(x, &f.src) == name)
                        {
                            let t = m
                                .child_by_field_name("type")
                                .map_or(Ty::Unknown, |t| self.ty_of(f, t, 0));
                            return Some(if d.child_by_field_name("dimensions").is_some() {
                                Ty::Array(Box::new(t))
                            } else {
                                t
                            });
                        }
                    }
                }
                "enum_constant"
                    if m.child_by_field_name("name")
                        .is_some_and(|x| text(x, &f.src) == name) =>
                {
                    return Some(Ty::Class(cls.clone()));
                }
                _ => {}
            }
        }
        if n.kind() == "record_declaration"
            && let Some(ps) = n.child_by_field_name("parameters")
        {
            let mut c = ps.walk();
            for p in ps.named_children(&mut c) {
                if p.child_by_field_name("name")
                    .is_some_and(|x| text(x, &f.src) == name)
                {
                    return Some(
                        p.child_by_field_name("type")
                            .map_or(Ty::Unknown, |t| self.ty_of(f, t, 0)),
                    );
                }
            }
        }
        None
    }

    /// The element type of a collection, array, stream or optional.
    fn elem(&self, t: &Ty) -> Ty {
        match t {
            Ty::Array(x) => (**x).clone(),
            Ty::Ext(n, args) if n.ends_with("Map") => args.get(1).cloned().unwrap_or(Ty::Unknown),
            Ty::Ext(_, args) => args.first().cloned().unwrap_or(Ty::Unknown),
            Ty::Class(c) => self
                .generic_base(c, &HashMap::new(), 0)
                .map_or(Ty::Unknown, |(n, args)| self.elem(&Ty::Ext(n, args))),
            _ => Ty::Unknown,
        }
    }

    /// The type of `recv.name(…)` for a receiver outside the project (or a project class
    /// that extends one: `Elements extends ArrayList<Element>`).
    fn ext_call(&self, recv: &Ty, name: &str) -> Ty {
        if name == "toString" {
            return Ty::Ext("String".to_string(), Vec::new());
        }
        let (n, args) = match recv {
            Ty::Ext(n, args) => (n.clone(), args.clone()),
            Ty::Class(c) => match self.generic_base(c, &HashMap::new(), 0) {
                Some(x) => x,
                None => return Ty::Unknown,
            },
            _ => return Ty::Unknown,
        };
        let map = n.ends_with("Map");
        if n == "String"
            && matches!(
                name,
                "format"
                    | "valueOf"
                    | "join"
                    | "substring"
                    | "trim"
                    | "strip"
                    | "toLowerCase"
                    | "toUpperCase"
                    | "replace"
                    | "replaceAll"
                    | "concat"
                    | "repeat"
                    | "intern"
                    | "formatted"
            )
        {
            return Ty::Ext("String".to_string(), Vec::new());
        }
        // `file.toPath()`, `path.toFile()`, `uri.toURL()`: jsoup's `DataUtil.load(File …)`
        // calls the `Path` overload of `load` with `file.toPath()` (2026-11-26).
        if let Some(t) = name.strip_prefix("to")
            && matches!(t, "Path" | "File" | "URI" | "URL" | "Instant" | "Duration")
        {
            return Ty::Ext(t.to_string(), Vec::new());
        }
        match name {
            "get" | "getFirst" | "getLast" | "remove" | "removeFirst" | "removeLast" | "poll"
            | "pollFirst" | "pollLast" | "peek" | "peekFirst" | "peekLast" | "pop" | "next"
            | "previous" | "element" | "orElse" | "orElseThrow" | "orElseGet" | "first"
            | "last" => {
                if map {
                    args.get(1).cloned().unwrap_or(Ty::Unknown)
                } else {
                    args.first().cloned().unwrap_or(Ty::Unknown)
                }
            }
            "stream" | "parallelStream" | "filter" | "sorted" | "distinct" | "limit" | "skip"
            | "iterator" | "listIterator" | "subList" | "descendingIterator" | "reversed"
                if !map =>
            {
                Ty::Ext("Stream".to_string(), args)
            }
            "findFirst" | "findAny" | "max" | "min" => Ty::Ext("Optional".to_string(), args),
            "values" if map => Ty::Ext(
                "Collection".to_string(),
                args.get(1).cloned().into_iter().collect(),
            ),
            "keySet" if map => Ty::Ext(
                "Set".to_string(),
                args.first().cloned().into_iter().collect(),
            ),
            _ => Ty::Unknown,
        }
    }

    /// The type of the local, parameter or field `name` seen from `id`; None when no
    /// variable of that name is in scope.
    fn ident_type(&self, f: &Rc<JFile>, id: Node, name: &str, depth: usize) -> Option<Ty> {
        let mut child = id;
        let mut cur = id.parent();
        while let Some(a) = cur {
            match a.kind() {
                "block" | "constructor_body" | "switch_block_statement_group" | "switch_rule" => {
                    let mut s = child.prev_named_sibling();
                    while let Some(x) = s {
                        if x.kind() == "local_variable_declaration"
                            && let Some(t) = self.decl_type(f, x, name, depth)
                        {
                            return Some(t);
                        }
                        s = x.prev_named_sibling();
                    }
                }
                "enhanced_for_statement" if a.child_by_field_name("body") == Some(child) => {
                    if a.child_by_field_name("name")
                        .is_some_and(|n| text(n, &f.src) == name)
                    {
                        let t = a.child_by_field_name("type");
                        return Some(match t {
                            Some(t) if text(t, &f.src) != "var" => self.ty_of(f, t, depth + 1),
                            _ => a.child_by_field_name("value").map_or(Ty::Unknown, |v| {
                                let vt = self.expr_type(f, v, depth + 1);
                                self.elem(&vt)
                            }),
                        });
                    }
                }
                "for_statement" => {
                    let mut c = a.walk();
                    for i in a.children_by_field_name("init", &mut c) {
                        if i.kind() == "local_variable_declaration"
                            && let Some(t) = self.decl_type(f, i, name, depth)
                        {
                            return Some(t);
                        }
                    }
                }
                "catch_clause" => {
                    let mut c = a.walk();
                    for p in a.named_children(&mut c) {
                        if p.kind() == "catch_formal_parameter"
                            && p.child_by_field_name("name")
                                .is_some_and(|n| text(n, &f.src) == name)
                        {
                            let mut k = p.walk();
                            let t = p
                                .named_children(&mut k)
                                .find(|x| x.kind() == "catch_type")
                                .and_then(|ct| ct.named_child(0));
                            return Some(t.map_or(Ty::Unknown, |t| self.ty_of(f, t, depth + 1)));
                        }
                    }
                }
                "try_with_resources_statement" => {
                    for r in descendants(a, "resource") {
                        if r.child_by_field_name("name")
                            .is_some_and(|n| text(n, &f.src) == name)
                        {
                            return Some(match r.child_by_field_name("type") {
                                Some(t) if text(t, &f.src) != "var" => self.ty_of(f, t, depth + 1),
                                _ => r
                                    .child_by_field_name("value")
                                    .map_or(Ty::Unknown, |v| self.expr_type(f, v, depth + 1)),
                            });
                        }
                    }
                }
                "lambda_expression" => {
                    if let Some(t) = self.lambda_param(f, a, name, depth) {
                        return Some(t);
                    }
                }
                "method_declaration"
                | "constructor_declaration"
                | "compact_constructor_declaration" => {
                    if let Some(ps) = a.child_by_field_name("parameters") {
                        let mut c = ps.walk();
                        for p in ps.named_children(&mut c) {
                            let (pn, pt) = match p.kind() {
                                "formal_parameter" => {
                                    (p.child_by_field_name("name"), p.child_by_field_name("type"))
                                }
                                "spread_parameter" => {
                                    let mut k = p.walk();
                                    let d = p
                                        .named_children(&mut k)
                                        .find(|x| x.kind() == "variable_declarator");
                                    let mut k = p.walk();
                                    let t = p.named_children(&mut k).find(|x| {
                                        !matches!(
                                            x.kind(),
                                            "variable_declarator"
                                                | "modifiers"
                                                | "annotation"
                                                | "marker_annotation"
                                        )
                                    });
                                    (d.and_then(|d| d.child_by_field_name("name")), t)
                                }
                                _ => continue,
                            };
                            if pn.is_some_and(|n| text(n, &f.src) == name) {
                                let t = pt.map_or(Ty::Unknown, |t| self.ty_of(f, t, depth + 1));
                                return Some(if p.kind() == "spread_parameter" {
                                    Ty::Array(Box::new(t))
                                } else {
                                    t
                                });
                            }
                        }
                    }
                    // `x instanceof T t` before the use.
                    for io in descendants(a, "instanceof_expression") {
                        if io.start_byte() < id.start_byte()
                            && io
                                .child_by_field_name("name")
                                .is_some_and(|n| text(n, &f.src) == name)
                        {
                            return Some(
                                io.child_by_field_name("right")
                                    .map_or(Ty::Unknown, |t| self.ty_of(f, t, depth + 1)),
                            );
                        }
                    }
                }
                _ if is_class(a) => {
                    if let Some(t) = self.field_type(&Cls::of(f, a), name) {
                        return Some(t);
                    }
                }
                _ => {}
            }
            child = a;
            cur = a.parent();
        }
        None
    }

    fn decl_type(&self, f: &Rc<JFile>, decl: Node, name: &str, depth: usize) -> Option<Ty> {
        let mut c = decl.walk();
        for d in decl.children_by_field_name("declarator", &mut c) {
            if !d
                .child_by_field_name("name")
                .is_some_and(|n| text(n, &f.src) == name)
            {
                continue;
            }
            let t = decl.child_by_field_name("type");
            let ty = match t {
                Some(t) if text(t, &f.src) == "var" => d
                    .child_by_field_name("value")
                    .map_or(Ty::Unknown, |v| self.expr_type(f, v, depth + 1)),
                Some(t) => self.ty_of(f, t, depth + 1),
                None => Ty::Unknown,
            };
            return Some(if d.child_by_field_name("dimensions").is_some() {
                Ty::Array(Box::new(ty))
            } else {
                ty
            });
        }
        None
    }

    /// A lambda parameter's type: written, or the element of the collection or stream
    /// the lambda is passed to (`els.forEach(el -> …)`).
    fn lambda_param(&self, f: &Rc<JFile>, l: Node, name: &str, depth: usize) -> Option<Ty> {
        let ps = l.child_by_field_name("parameters")?;
        let mut idx = None;
        match ps.kind() {
            "identifier" => {
                if text(ps, &f.src) == name {
                    idx = Some(0);
                }
            }
            "inferred_parameters" => {
                let mut c = ps.walk();
                idx = ps
                    .named_children(&mut c)
                    .position(|x| text(x, &f.src) == name);
            }
            "formal_parameters" => {
                let mut c = ps.walk();
                for p in ps.named_children(&mut c) {
                    if p.child_by_field_name("name")
                        .is_some_and(|n| text(n, &f.src) == name)
                    {
                        return Some(match p.child_by_field_name("type") {
                            Some(t) if text(t, &f.src) != "var" => self.ty_of(f, t, depth + 1),
                            _ => Ty::Unknown,
                        });
                    }
                }
            }
            _ => {}
        }
        let idx = idx?;
        if let Some(t) = self.lambda_target(f, l, idx, depth) {
            return Some(t);
        }
        let call = l
            .parent()
            .filter(|a| a.kind() == "argument_list")
            .and_then(|a| a.parent())
            .filter(|c| c.kind() == "method_invocation");
        let Some(call) = call else {
            return Some(Ty::Unknown);
        };
        let m = call
            .child_by_field_name("name")
            .map(|n| text(n, &f.src))
            .unwrap_or("");
        let Some(obj) = call.child_by_field_name("object") else {
            let ms = match self.unqualified(f, call, m, arg_count(call)) {
                Lookup::Found(_, ms) => ms,
                _ => return Some(Ty::Unknown),
            };
            return Some(
                self.lambda_in(l, call, &ms, idx, depth)
                    .unwrap_or(Ty::Unknown),
            );
        };
        let recv = self.expr_type(f, obj, depth + 1);
        let t = match (m, idx) {
            (
                "forEach" | "removeIf" | "filter" | "anyMatch" | "allMatch" | "noneMatch" | "peek"
                | "takeWhile" | "dropWhile" | "ifPresent" | "forEachOrdered" | "map" | "flatMap"
                | "mapToInt" | "mapToObj",
                0,
            ) => match &recv {
                Ty::Ext(n, args) if n.ends_with("Map") => {
                    args.first().cloned().unwrap_or(Ty::Unknown)
                }
                _ => self.elem(&recv),
            },
            ("forEach", 1) => match &recv {
                Ty::Ext(n, args) if n.ends_with("Map") => {
                    args.get(1).cloned().unwrap_or(Ty::Unknown)
                }
                _ => Ty::Unknown,
            },
            _ => Ty::Unknown,
        };
        if t != Ty::Unknown {
            return Some(t);
        }
        Some(self.lambda_from_param(l, call, &recv, m, idx, depth))
    }

    /// A lambda parameter's type from the declared type it is stored as: `Function<Element,
    /// X> f = el -> …`, also through calls outside the project (`List<Function<Element,
    /// X>> fs = Arrays.asList(el -> …, …)`).
    fn lambda_target(&self, f: &Rc<JFile>, l: Node, idx: usize, depth: usize) -> Option<Ty> {
        let mut cur = l;
        loop {
            let p = cur.parent()?;
            match p.kind() {
                "variable_declarator" if p.child_by_field_name("value") == Some(cur) => {
                    let decl = p.parent()?;
                    let t = decl.child_by_field_name("type")?;
                    let args = functional_args(&self.ty_of(f, t, depth + 1))?;
                    return args.get(idx).or_else(|| args.last()).cloned();
                }
                "argument_list" => {
                    let call = p.parent().filter(|c| c.kind() == "method_invocation")?;
                    // Only through calls outside the project: a project method's own
                    // parameter type says more (`lambda_from_param`).
                    let o = call.child_by_field_name("object")?;
                    if matches!(self.expr_type(f, o, depth + 1), Ty::Class(_)) {
                        return None;
                    }
                    cur = call;
                }
                "parenthesized_expression" => cur = p,
                _ => return None,
            }
        }
    }

    /// A lambda parameter's type from the parameter type of the project method it is
    /// passed to: `Consumer<HtmlTreeBuilder>` → `HtmlTreeBuilder`; a project interface
    /// → its abstract method's parameter.
    fn lambda_from_param(
        &self,
        l: Node,
        call: Node,
        recv: &Ty,
        m: &str,
        idx: usize,
        depth: usize,
    ) -> Ty {
        let argc = arg_count(call);
        let ms = match recv {
            Ty::Class(c) => self.resolve_method(c, m, argc),
            _ => return Ty::Unknown,
        };
        self.lambda_in(l, call, &ms, idx, depth)
            .unwrap_or(Ty::Unknown)
    }

    fn lambda_in(
        &self,
        l: Node,
        call: Node,
        ms: &[MethodRef],
        idx: usize,
        depth: usize,
    ) -> Option<Ty> {
        let m = ms.first()?;
        let node = self.method_node(m)?;
        let args = call.child_by_field_name("arguments")?;
        let mut c = args.walk();
        let pos = args
            .named_children(&mut c)
            .filter(|x| !matches!(x.kind(), "line_comment" | "block_comment"))
            .position(|x| x == l)?;
        let ps = node.child_by_field_name("parameters")?;
        let mut c = ps.walk();
        let p = ps
            .named_children(&mut c)
            .filter(|x| matches!(x.kind(), "formal_parameter" | "spread_parameter"))
            .nth(pos)?;
        let pt = p.child_by_field_name("type")?;
        let mf = &m.cls.f;
        match self.ty_of(mf, pt, depth + 1) {
            Ty::Ext(_, targs) => targs.get(idx).or_else(|| targs.last()).cloned(),
            Ty::Class(i) => {
                let abs = members(i.node()).into_iter().find(|x| {
                    x.kind() == "method_declaration" && x.child_by_field_name("body").is_none()
                })?;
                let aps = abs.child_by_field_name("parameters")?;
                let mut c = aps.walk();
                let ap = aps
                    .named_children(&mut c)
                    .filter(|x| x.kind() == "formal_parameter")
                    .nth(idx)?;
                Some(self.ty_of(&i.f, ap.child_by_field_name("type")?, depth + 1))
            }
            _ => None,
        }
    }

    /// The type of an expression, from what is written.
    fn expr_type(&self, f: &Rc<JFile>, e: Node, depth: usize) -> Ty {
        if depth > DEPTH {
            return Ty::Unknown;
        }
        match e.kind() {
            "identifier" => {
                let name = text(e, &f.src);
                if let Some(t) = self.ident_type(f, e, name, depth) {
                    return t;
                }
                // A field imported with `import static a.C.F;` (or `a.C.*`).
                for (fq, m) in &f.statics {
                    if m.as_deref().is_none_or(|m| m == name)
                        && let Some(c) = self.class_by_fqn(fq)
                        && let Some(t) = self.own_field(&c, name)
                    {
                        return t;
                    }
                }
                match self.simple_type(f, e, name) {
                    Ty::Ext(n, _) if !n.starts_with(|c: char| c.is_uppercase()) => Ty::Unknown,
                    t => t,
                }
            }
            "this" => enclosing_classes(e)
                .into_iter()
                .next()
                .map_or(Ty::Unknown, |c| Ty::Class(Cls::of(f, c))),
            "parenthesized_expression" => e
                .named_child(0)
                .map_or(Ty::Unknown, |x| self.expr_type(f, x, depth + 1)),
            "cast_expression" => e
                .child_by_field_name("type")
                .map_or(Ty::Unknown, |t| self.ty_of(f, t, depth + 1)),
            "object_creation_expression" => e
                .child_by_field_name("type")
                .map_or(Ty::Unknown, |t| self.ty_of(f, t, depth + 1)),
            "array_creation_expression" => e.child_by_field_name("type").map_or(Ty::Unknown, |t| {
                Ty::Array(Box::new(self.ty_of(f, t, depth + 1)))
            }),
            "ternary_expression" => {
                let t = e
                    .child_by_field_name("consequence")
                    .map_or(Ty::Unknown, |x| self.expr_type(f, x, depth + 1));
                if t == Ty::Unknown {
                    e.child_by_field_name("alternative")
                        .map_or(Ty::Unknown, |x| self.expr_type(f, x, depth + 1))
                } else {
                    t
                }
            }
            "array_access" => {
                let a = e
                    .child_by_field_name("array")
                    .map_or(Ty::Unknown, |x| self.expr_type(f, x, depth + 1));
                match a {
                    Ty::Array(x) => *x,
                    _ => Ty::Unknown,
                }
            }
            "assignment_expression" => e
                .child_by_field_name("left")
                .map_or(Ty::Unknown, |x| self.expr_type(f, x, depth + 1)),
            "string_literal" | "text_block" => Ty::Ext("String".to_string(), Vec::new()),
            "class_literal" => Ty::Ext("Class".to_string(), Vec::new()),
            "decimal_integer_literal"
            | "hex_integer_literal"
            | "octal_integer_literal"
            | "binary_integer_literal"
            | "decimal_floating_point_literal"
            | "hex_floating_point_literal"
            | "true"
            | "false"
            | "character_literal" => Ty::Prim,
            "field_access" => {
                let (Some(obj), Some(field)) = (
                    e.child_by_field_name("object"),
                    e.child_by_field_name("field"),
                ) else {
                    return Ty::Unknown;
                };
                if field.kind() == "this" {
                    return self.ty_of(f, obj, depth + 1);
                }
                let fname = text(field, &f.src);
                let ot = if obj.kind() == "super" {
                    self.super_of(f, e)
                } else {
                    self.expr_type(f, obj, depth + 1)
                };
                if let Ty::Class(c) = &ot {
                    if let Some(t) = self.field_type(c, fname) {
                        return t;
                    }
                    if let Some(m) = member_class(c, fname) {
                        return Ty::Class(m);
                    }
                }
                if fname == "length" && matches!(ot, Ty::Array(_)) {
                    return Ty::Prim;
                }
                match self.class_by_fqn(&scoped_parts(text(e, &f.src)).join(".")) {
                    Some(c) => Ty::Class(c),
                    None => Ty::Unknown,
                }
            }
            "method_invocation" => {
                let Some(nm) = e.child_by_field_name("name") else {
                    return Ty::Unknown;
                };
                let name = text(nm, &f.src);
                let argc = arg_count(e);
                let recv = match e.child_by_field_name("object") {
                    None => {
                        return match self.unqualified(f, e, name, argc) {
                            Lookup::Found(_, ms) => ms
                                .first()
                                .map_or(Ty::Unknown, |m| self.return_type(m, depth)),
                            _ => Ty::Unknown,
                        };
                    }
                    Some(o) if o.kind() == "super" => self.super_of(f, e),
                    Some(o) => self.expr_type(f, o, depth + 1),
                };
                match &recv {
                    Ty::Class(c) => {
                        match self.fit(f, e, self.resolve_method(c, name, argc)).first() {
                            Some(m) => self.return_type(m, depth),
                            None => self.ext_call(&recv, name),
                        }
                    }
                    Ty::Ext(..) => self.ext_call(&recv, name),
                    _ => Ty::Unknown,
                }
            }
            _ => Ty::Unknown,
        }
    }

    /// The superclass of the class around `at`.
    fn super_of(&self, f: &Rc<JFile>, at: Node) -> Ty {
        let Some(c) = enclosing_classes(at).into_iter().next() else {
            return Ty::Unknown;
        };
        let cls = Cls::of(f, c);
        if c.kind() == "class_declaration" && c.child_by_field_name("superclass").is_none() {
            return Ty::Ext("Object".to_string(), Vec::new());
        }
        self.supers(&cls).into_iter().next().unwrap_or(Ty::Unknown)
    }

    /// What an unqualified call `name(argc args)` at `at` finds.
    fn unqualified(&self, f: &Rc<JFile>, at: Node, name: &str, argc: Option<usize>) -> Lookup {
        let mut unsure = false;
        for c in enclosing_classes(at) {
            let cls = Cls::of(f, c);
            let ms = self.fit(f, at, self.resolve_method(&cls, name, argc));
            if !ms.is_empty() {
                return Lookup::Found(cls, ms);
            }
            // Inherited from a class outside the project (or one not found).
            unsure |= self
                .ancestors(&cls)
                .iter()
                .any(|t| matches!(t, Ty::Ext(n, _) if n != "Object") || *t == Ty::Unknown);
        }
        for (fq, m) in &f.statics {
            if m.as_deref().is_some_and(|m| m != name) {
                continue;
            }
            match self.class_by_fqn(fq) {
                Some(c) => {
                    let ms = self.fit(f, at, self.resolve_method(&c, name, argc));
                    if !ms.is_empty() {
                        return Lookup::Found(c, ms);
                    }
                }
                None if m.is_some() => return Lookup::None,
                None => unsure = true,
            }
        }
        if unsure { Lookup::Unsure } else { Lookup::None }
    }
}

enum Lookup {
    /// The class the lookup started from, and what it found.
    Found(Cls, Vec<MethodRef>),
    /// Not found, and a class outside the project may have it.
    Unsure,
    None,
}

/// The type nodes a class declaration extends and implements (an anonymous class: the
/// type it is created from).
fn super_nodes<'t>(n: Node<'t>) -> Vec<Node<'t>> {
    let mut out = Vec::new();
    let list = |x: Node<'t>, out: &mut Vec<Node<'t>>| {
        let mut c = x.walk();
        for l in x.named_children(&mut c) {
            if l.kind() == "type_list" {
                let mut k = l.walk();
                out.extend(l.named_children(&mut k));
            }
        }
    };
    match n.kind() {
        "class_declaration" => {
            if let Some(t) = n
                .child_by_field_name("superclass")
                .and_then(|s| s.named_child(0))
            {
                out.push(t);
            }
            if let Some(i) = n.child_by_field_name("interfaces") {
                list(i, &mut out);
            }
        }
        "interface_declaration" => {
            let mut c = n.walk();
            for x in n.named_children(&mut c) {
                if x.kind() == "extends_interfaces" {
                    list(x, &mut out);
                }
            }
        }
        "enum_declaration" | "record_declaration" => {
            if let Some(i) = n.child_by_field_name("interfaces") {
                list(i, &mut out);
            }
        }
        "class_body" => {
            if let Some(t) = n
                .parent()
                .filter(|p| p.kind() == "object_creation_expression")
                .and_then(|p| p.child_by_field_name("type"))
            {
                out.push(t);
            }
        }
        _ => {}
    }
    out
}

/// The type arguments of the first functional interface in `t` (`Function<A, B>`, also
/// inside `List<Function<A, B>>`).
fn functional_args(t: &Ty) -> Option<Vec<Ty>> {
    match t {
        Ty::Ext(n, args)
            if n.ends_with("Function")
                || n.ends_with("Consumer")
                || n.ends_with("Predicate")
                || n.ends_with("Operator") =>
        {
            Some(args.clone())
        }
        Ty::Ext(_, args) => args.iter().find_map(functional_args),
        _ => None,
    }
}

/// A class's type parameter names (`class Nodes<T extends Node>` → [`T`]).
fn type_params(n: Node, src: &str) -> Vec<String> {
    let Some(tp) = n.child_by_field_name("type_parameters") else {
        return Vec::new();
    };
    let mut c = tp.walk();
    tp.named_children(&mut c)
        .filter_map(|p| {
            let mut k = p.walk();
            p.named_children(&mut k)
                .find(|x| matches!(x.kind(), "type_identifier" | "identifier"))
                .map(|x| text(x, src).to_string())
        })
        .collect()
}

fn member_class(c: &Cls, name: &str) -> Option<Cls> {
    c.named(name)
        .into_iter()
        .find(|m| CLASS_KINDS.contains(&m.kind()))
        .map(|m| Cls::of(&c.f, m))
}

fn descendants<'t>(n: Node<'t>, kind: &str) -> Vec<Node<'t>> {
    let mut out = Vec::new();
    let mut stack = vec![n];
    while let Some(x) = stack.pop() {
        if x.kind() == kind {
            out.push(x);
        }
        let mut c = x.walk();
        stack.extend(x.named_children(&mut c));
    }
    out.sort_by_key(|x| x.start_byte());
    out
}

struct Target {
    def: Def,
    cls: Cls,
    /// The method's declaration start; None for a constructor target.
    method: Option<usize>,
    /// A constructor target with its own arity (the class has several); None: every
    /// constructor (the class line, or the only one).
    ctor_arity: Option<(usize, bool)>,
    /// The method's (parameters, varargs).
    arity: (usize, bool),
}

fn find_target(f: &Rc<JFile>, name: &str, at_line: usize) -> Option<Target> {
    let src = &f.src;
    let mut hits: Vec<(Target, bool)> = Vec::new();
    let mut stack = vec![f.tree.root_node()];
    while let Some(n) = stack.pop() {
        let mut c = n.walk();
        stack.extend(n.named_children(&mut c));
        let kind = n.kind();
        let decl = matches!(kind, "method_declaration" | "constructor_declaration")
            || CLASS_KINDS.contains(&kind);
        if !decl || kind == "annotation_type_declaration" {
            continue;
        }
        let Some(nm) = n.child_by_field_name("name") else {
            continue;
        };
        if text(nm, src) != name {
            continue;
        }
        let Some(cls_node) = (if kind == "method_declaration" || kind == "constructor_declaration" {
            n.parent()
                .and_then(|b| enclosing_classes(b).into_iter().next())
        } else {
            Some(n)
        }) else {
            continue;
        };
        let cls = Cls::of(f, cls_node);
        if kind == "interface_declaration" {
            continue;
        }
        let line = nm.start_position().row + 1;
        let ctor_arity = (kind == "constructor_declaration")
            .then(|| {
                let ctors = members(cls_node)
                    .into_iter()
                    .filter(|m| m.kind() == "constructor_declaration")
                    .count();
                (ctors > 1).then(|| arity(n))
            })
            .flatten();
        let module: Vec<String> = f.pkg.split('.').map(str::to_string).collect();
        let def = Def {
            path: f.path.clone(),
            line,
            impl_type: Some(cls.name()).filter(|s| !s.is_empty()),
            in_trait: cls.is_interface(),
            trait_impl: None,
            has_self: kind == "method_declaration" && !is_static(n, src),
            free: false,
            krate: String::new(),
            module,
            first_row: n.start_position().row,
            last_row: n.end_position().row,
        };
        hits.push((
            Target {
                def,
                cls,
                method: (kind == "method_declaration").then(|| n.start_byte()),
                ctor_arity,
                arity: arity(n),
            },
            line == at_line,
        ));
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

/// The verdict on one occurrence `id` of the target's name, whether it is a call on a
/// base type (`dispatch`), and the caller to give the line instead of its function
/// (`class D extends T`: D's constructors).
fn occurrence(
    cx: &Cx,
    f: &Rc<JFile>,
    id: Node,
    t: &Target,
    name: &str,
) -> (Verdict, bool, Option<(String, usize)>) {
    let other = (Verdict::Other, false, None);
    let Some(p) = id.parent() else { return other };
    if t.method.is_none() {
        return ctor_occurrence(cx, f, id, t).unwrap_or(other);
    }
    let (recv, argc) = match p.kind() {
        "method_invocation" if p.child_by_field_name("name") == Some(id) => {
            let argc = arg_count(p);
            let recv = match p.child_by_field_name("object") {
                None => match cx.unqualified(f, p, name, argc) {
                    Lookup::Found(k, ms) => return found_on(cx, &k, &ms, t, argc),
                    Lookup::Unsure => return (Verdict::Possible, false, None),
                    Lookup::None => return other,
                },
                Some(o) if o.kind() == "super" => cx.super_of(f, p),
                Some(o) => cx.expr_type(f, o, 0),
            };
            (recv, argc)
        }
        "method_reference" => {
            let mut c = p.walk();
            let kids: Vec<Node> = p.children(&mut c).collect();
            if kids.last() != Some(&id) {
                return other;
            }
            let Some(left) = kids.first().copied() else {
                return other;
            };
            let recv = match left.kind() {
                "super" => cx.super_of(f, p),
                "type_identifier" | "scoped_type_identifier" | "generic_type" | "array_type" => {
                    cx.ty_of(f, left, 0)
                }
                _ => cx.expr_type(f, left, 0),
            };
            (recv, None)
        }
        _ => return other,
    };
    match &recv {
        Ty::Class(k) => {
            let ms = cx.fit(f, p, cx.resolve_method(k, name, argc));
            found_on(cx, k, &ms, t, argc)
        }
        Ty::Ext(n, _) => {
            let base = cx
                .ancestors(&t.cls)
                .iter()
                .any(|a| matches!(a, Ty::Ext(m, _) if m == n));
            if base && (n != "Object" || OBJECT_METHODS.contains(&name)) {
                (Verdict::Possible, true, None)
            } else {
                other
            }
        }
        Ty::Unknown => (Verdict::Possible, false, None),
        Ty::Array(_) | Ty::Prim => other,
    }
}

/// A call on a receiver of class `k` (`argc` arguments) whose lookup found `ms`.
fn found_on(
    cx: &Cx,
    k: &Cls,
    ms: &[MethodRef],
    t: &Target,
    argc: Option<usize>,
) -> (Verdict, bool, Option<(String, usize)>) {
    let is_target = |m: &MethodRef| m.cls == t.cls && Some(m.start) == t.method;
    if ms.iter().any(is_target) {
        let v = if ms.len() == 1 {
            Verdict::This
        } else {
            Verdict::Possible
        };
        return (v, false, None);
    }
    // A call on a base type: the target overrides what it finds.
    if !ms.is_empty() && arity_ok(t.arity, argc) && cx.is_ancestor(k, &t.cls) {
        return (Verdict::Possible, true, None);
    }
    (Verdict::Other, false, None)
}

fn ctor_occurrence(
    cx: &Cx,
    f: &Rc<JFile>,
    id: Node,
    t: &Target,
) -> Option<(Verdict, bool, Option<NamedLine>)> {
    let mut cur = id.parent();
    let mut child = id;
    while let Some(a) = cur {
        match a.kind() {
            "object_creation_expression" => {
                if a.child_by_field_name("type") != Some(child) {
                    return None;
                }
                if cx.ty_of(f, child, 0) != Ty::Class(t.cls.clone()) {
                    return None;
                }
                let ok = t.ctor_arity.is_none_or(|ar| arity_ok(ar, arg_count(a)));
                return ok.then_some((Verdict::This, false, None));
            }
            "method_reference" => {
                let mut c = a.walk();
                let kids: Vec<Node> = a.children(&mut c).collect();
                let is_new = kids.last().is_some_and(|k| k.kind() == "new");
                return (is_new
                    && kids.first() == Some(&child)
                    && cx.ty_of(f, child, 0) == Ty::Class(t.cls.clone()))
                .then_some((Verdict::This, false, None));
            }
            "superclass" => {
                let d = a.parent()?;
                if cx.ty_of(f, child, 0) != Ty::Class(t.cls.clone()) {
                    return None;
                }
                let dn = d.child_by_field_name("name")?;
                return Some((
                    Verdict::This,
                    false,
                    Some((text(dn, &f.src).to_string(), dn.start_position().row + 1)),
                ));
            }
            "generic_type" | "scoped_type_identifier" | "type_arguments" => {}
            _ => return None,
        }
        // Climb only through the type itself (`new a.B<C>()`), not its type arguments.
        if a.kind() == "type_arguments" {
            return None;
        }
        child = a;
        cur = a.parent();
    }
    None
}

/// The identifier-like nodes on 1-based `line` whose text is `name`.
fn ids_on_line<'t>(f: &'t JFile, line: usize, name: &str) -> Vec<Node<'t>> {
    if line == 0 || name.is_empty() {
        return Vec::new();
    }
    let start = match line {
        0 | 1 => 0,
        _ => match f.src.match_indices('\n').nth(line - 2) {
            Some((i, _)) => i + 1,
            None => return Vec::new(),
        },
    };
    if start >= f.src.len() {
        return Vec::new();
    }
    let text_line = f.src[start..].split('\n').next().unwrap_or("");
    let bytes = text_line.as_bytes();
    let is_word = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b == b'$';
    let mut out = Vec::new();
    let mut i = 0;
    while let Some(k) = text_line[i..].find(name) {
        let s = i + k;
        let e = s + name.len();
        i = e;
        if (s > 0 && is_word(bytes[s - 1])) || (e < bytes.len() && is_word(bytes[e])) {
            continue;
        }
        if let Some(n) = f
            .tree
            .root_node()
            .descendant_for_byte_range(start + s, start + e)
            && matches!(n.kind(), "identifier" | "type_identifier")
            && n.start_byte() == start + s
            && n.end_byte() == start + e
        {
            out.push(n);
        }
    }
    out
}

/// The named class whose body holds 1-based `line`: (its name, its line). A use in a
/// field initializer or an initializer block runs when the class is built.
fn class_at(f: &JFile, line: usize) -> Option<(String, usize)> {
    let row = f.src.split('\n').nth(line.checked_sub(1)?)?;
    let start: usize = f.src.split('\n').take(line - 1).map(|l| l.len() + 1).sum();
    let col = row.len() - row.trim_start().len();
    let n = f
        .tree
        .root_node()
        .descendant_for_byte_range(start + col, start + col)?;
    let c = enclosing_classes(n)
        .into_iter()
        .find(|c| CLASS_KINDS.contains(&c.kind()))?;
    let nm = c.child_by_field_name("name")?;
    Some((text(nm, &f.src).to_string(), nm.start_position().row + 1))
}

/// The method or constructor whose name is on 1-based `line`.
fn decl_at(f: &JFile, line: usize) -> Option<Node<'_>> {
    let mut stack = vec![f.tree.root_node()];
    while let Some(n) = stack.pop() {
        if n.start_position().row + 1 > line || n.end_position().row + 1 < line {
            continue;
        }
        if matches!(n.kind(), "method_declaration" | "constructor_declaration")
            && n.child_by_field_name("name")
                .is_some_and(|nm| nm.start_position().row + 1 == line)
        {
            return Some(n);
        }
        let mut c = n.walk();
        stack.extend(n.named_children(&mut c));
    }
    None
}

/// Per-test hooks: JUnit runs them around each test of their class.
const EACH_HOOKS: &[&str] = &["BeforeEach", "AfterEach", "Before", "After"];
/// Hooks around all the tests of a class: they run for no one test.
const ALL_HOOKS: &[&str] = &["BeforeAll", "AfterAll", "BeforeClass", "AfterClass"];

impl Spec for JavaSpec {
    fn language(&self) -> Language {
        Language::Java
    }

    fn enclosing_fns(&self, root: &Path, name: &str, lines: &[(String, usize)]) -> Vec<LineFn> {
        enclosing(&Cx::new(root), name, lines)
    }

    /// `FILES`, a per-thread cache of parsed files.
    fn keeps_files_per_thread(&self) -> bool {
        true
    }

    fn in_test_code(&self, root: &Path, lines: &[(String, usize)]) -> Vec<bool> {
        table::JAVA.in_test_code(root, lines)
    }

    fn bodies_name(&self, root: &Path, lines: &[(String, usize)], words: &[String]) -> Vec<bool> {
        table::JAVA.bodies_name(root, lines, words)
    }

    fn binds(&self) -> bool {
        true
    }

    fn walks(&self) -> bool {
        true
    }

    /// jsoup's tests reach the tree builder's states through about 10 calls
    /// (`Jsoup.parse` → `Parser` → `TreeBuilder.parse` → `runParser` → `stepParser` →
    /// `process` → a state's `process` → …): 8 levels cut them (2026-11-26).
    fn walk_depth(&self) -> usize {
        WALK_DEPTH
    }

    /// jsoup's `HtmlTreeBuilder.process` has 46 uses, most from the state methods the
    /// walk came through: 24 callers in all. As a hub it cut every path to
    /// `Jsoup.parse` (2026-11-26). On Rust the rule changes 36 of 938 walks.
    fn hub_by_callers(&self) -> bool {
        true
    }

    /// A call on a base type reaches every override: jsoup's walks from the parser
    /// pass 300 functions (24 of 41 tune probes, 2026-11-26).
    fn walk_functions(&self) -> usize {
        WALK_FUNCTIONS
    }

    fn guard_parts_outer(
        &self,
        root: &Path,
        name: &str,
        lines: &[(String, usize)],
    ) -> Vec<(GuardParts, Vec<Guard>)> {
        let cx = Cx::new(root);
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
        Cx::new(root)
            .file(path)
            .map(|f| bound_names(&f, line))
            .unwrap_or_default()
    }

    fn hook_tests(&self, root: &Path, path: &str, line: usize) -> Option<Vec<(String, usize)>> {
        let f = Cx::new(root).file(path)?;
        let m = decl_at(&f, line)?;
        let ann = annotations(m, &f.src);
        if ann.iter().any(|a| ALL_HOOKS.contains(&a.as_str())) {
            return Some(Vec::new());
        }
        if !ann.iter().any(|a| EACH_HOOKS.contains(&a.as_str())) {
            return None;
        }
        let cls = enclosing_classes(m.parent()?).into_iter().next()?;
        let mut out = Vec::new();
        for x in members(cls) {
            if x.kind() != "method_declaration" {
                continue;
            }
            let a = annotations(x, &f.src);
            if a.iter()
                .any(|a| a.ends_with("Test") || a == "TestFactory" || a == "TestTemplate")
                && let Some(nm) = x.child_by_field_name("name")
            {
                out.push((text(nm, &f.src).to_string(), nm.start_position().row + 1));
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
        let cx = Cx::new(root);
        let Some(tf) = cx.file(&at_path) else {
            bail!("at: cannot read {at_path}")
        };
        let Some(target) = find_target(&tf, name, at_line) else {
            bail!("at: no method or constructor `{name}` is defined at {at}");
        };
        let java: Vec<(String, usize)> =
            lines.iter().filter(|(p, _)| is_java(p)).cloned().collect();
        let fns = enclosing(&cx, name, &java);
        let fn_of: HashMap<&(String, usize), &LineFn> = java.iter().zip(fns.iter()).collect();
        let mut out = Vec::new();
        for l in lines {
            let (p, line) = l;
            if *p == target.def.path && *line == target.def.line {
                continue;
            }
            let f = is_java(p).then(|| cx.file(p)).flatten();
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
            }
            let mut lf = fn_of.get(l).copied().cloned().unwrap_or_default();
            if let Some((c, cl)) = caller_as {
                lf.caller = Some(c);
                lf.caller_line = Some(cl);
                lf.caller_test = false;
            } else if lf.caller.is_none()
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

/// [`Spec::enclosing_fns`] on the parsed files of `cx`.
fn enclosing(cx: &Cx, name: &str, lines: &[(String, usize)]) -> Vec<LineFn> {
    lines
        .iter()
        .map(|(p, line)| match cx.file(p) {
            Some(f) => table::JAVA.enclosing_fn(p, &f.src, &f.tree, name, *line),
            None => LineFn::default(),
        })
        .collect()
}

/// The tests walk's depth for Java (`Spec::walk_depth`).
const WALK_DEPTH: usize = 12;
/// The tests walk's function cap for Java (`Spec::walk_functions`).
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

/// `(c)` → `c`.
fn unparen(n: Node) -> Node {
    if n.kind() == "parenthesized_expression"
        && let Some(x) = n.named_child(0)
    {
        return x;
    }
    n
}

/// The guard of a use (the Go rules in Java's syntax): the innermost `if` / `while` /
/// `for` condition, `switch` case, `? :` or `&&` / `||` left side around it, the early
/// exits before it in each enclosing block (`if (C) return;` → `unless C`), and up to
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
    // A method reference runs only when the value is called.
    if let Some(r) = n.parent().filter(|p| p.kind() == "method_reference") {
        let mut up = r.parent();
        while let Some(u) = up {
            match u.kind() {
                "argument_list" => {
                    let call = u.parent().unwrap_or(u);
                    cond = Some((
                        u.start_position().row + 1,
                        format!("passed as a value: {}", flat(call, src)),
                    ));
                    break;
                }
                "variable_declarator" | "assignment_expression" | "return_statement" => {
                    cond = Some((
                        u.start_position().row + 1,
                        format!("as a value: {}", flat(u, src)),
                    ));
                    break;
                }
                "block" | "method_declaration" | "constructor_declaration" => break,
                _ => up = u.parent(),
            }
        }
    }
    let mut prev = n;
    let mut cur = n.parent();
    while let Some(c) = cur {
        let full = cond.is_some() && outer.len() >= OUTER_GUARDS;
        match c.kind() {
            "method_declaration" | "constructor_declaration" | "static_initializer" => break,
            _ if is_class(c) => break,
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
                        (
                            cn.start_position().row + 1,
                            format!("{els}if {}", flat(unparen(cn), src)),
                        ),
                        &mut cond,
                        &mut outer,
                    );
                }
            }
            "while_statement" | "for_statement" if !full => {
                if c.child_by_field_name("body") == Some(prev)
                    && let Some(cn) = c.child_by_field_name("condition")
                {
                    let kw = if c.kind() == "while_statement" {
                        "while"
                    } else {
                        "for"
                    };
                    push(
                        (
                            cn.start_position().row + 1,
                            format!("{kw} {}", flat(unparen(cn), src)),
                        ),
                        &mut cond,
                        &mut outer,
                    );
                }
            }
            "enhanced_for_statement" if !full => {
                if c.child_by_field_name("body") == Some(prev)
                    && let Some(v) = c.child_by_field_name("value")
                {
                    push(
                        (v.start_position().row + 1, format!("for {}", flat(v, src))),
                        &mut cond,
                        &mut outer,
                    );
                }
            }
            "ternary_expression" if !full => {
                if let Some(cn) = c.child_by_field_name("condition")
                    && cn != prev
                {
                    let els = if c.child_by_field_name("alternative") == Some(prev) {
                        "else of "
                    } else {
                        ""
                    };
                    push(
                        (
                            cn.start_position().row + 1,
                            format!("{els}if {}", flat(unparen(cn), src)),
                        ),
                        &mut cond,
                        &mut outer,
                    );
                }
            }
            "switch_block_statement_group" | "switch_rule" if cond.is_none() => {
                let mut k = c.walk();
                let labels: Vec<Node> = c
                    .named_children(&mut k)
                    .filter(|x| x.kind() == "switch_label")
                    .collect();
                if labels.contains(&prev) {
                    prev = c;
                    cur = c.parent();
                    continue;
                }
                let value = c
                    .parent()
                    .and_then(|b| b.parent())
                    .and_then(|s| s.child_by_field_name("condition"))
                    .map(|v| flat(unparen(v), src))
                    .unwrap_or_default();
                let pat = labels
                    .iter()
                    .map(|l| flat(*l, src).trim_start_matches("case ").to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                cond = Some((
                    c.start_position().row + 1,
                    format!("switch {value} => case {pat}"),
                ));
            }
            "binary_expression" if cond.is_none() => {
                let op = c.child_by_field_name("operator").map(|o| text(o, src));
                if let Some(op @ ("&&" | "||")) = op
                    && c.child_by_field_name("right") == Some(prev)
                    && let Some(left) = c.child_by_field_name("left")
                {
                    cond = Some((
                        left.start_position().row + 1,
                        format!("{} {op}", flat(left, src)),
                    ));
                }
            }
            "block" | "constructor_body" => {
                let mut s = prev.prev_named_sibling();
                while let Some(x) = s
                    && exits.len() < EXIT_GUARDS
                {
                    if let Some(g) = exit_guard(x, src) {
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

/// The guard an early exit before a line sets: `if (C) return;` → `unless C`
/// (`if (!C)` → `if C`). `return`, `continue`, `break`, `throw` and JUnit's `fail(…)` /
/// `assume…(…)` exit.
fn exit_guard(x: Node, src: &str) -> Option<Guard> {
    if x.kind() != "if_statement" || x.child_by_field_name("alternative").is_some() {
        return None;
    }
    let body = x.child_by_field_name("consequence")?;
    let last = if body.kind() == "block" {
        let mut k = body.walk();
        body.named_children(&mut k)
            .filter(|c| !matches!(c.kind(), "line_comment" | "block_comment"))
            .last()?
    } else {
        body
    };
    let exits = match last.kind() {
        "return_statement" | "continue_statement" | "break_statement" | "throw_statement" => true,
        "expression_statement" => last
            .named_child(0)
            .filter(|e| e.kind() == "method_invocation")
            .and_then(|e| e.child_by_field_name("name"))
            .is_some_and(|f| {
                let t = text(f, src);
                t == "fail" || t.starts_with("assume")
            }),
        _ => false,
    };
    if !exits {
        return None;
    }
    let c = unparen(x.child_by_field_name("condition")?);
    let g = match (
        c.kind(),
        c.child_by_field_name("operator").map(|o| text(o, src)),
    ) {
        ("unary_expression", Some("!")) => {
            format!(
                "if {}",
                flat(unparen(c.child_by_field_name("operand")?), src)
            )
        }
        _ => format!("unless {}", flat(c, src)),
    };
    Some((c.start_position().row + 1, g))
}

/// The names the method at 1-based `line` binds: parameters, locals, `for` variables,
/// `catch` parameters, resources, lambda parameters and `instanceof` names. A guard
/// word that is one is not a setting a test makes.
fn bound_names(f: &JFile, line: usize) -> HashSet<String> {
    let mut out = HashSet::new();
    let Some(m) = decl_at(f, line) else {
        return out;
    };
    let src = &f.src;
    let mut stack = vec![m];
    while let Some(n) = stack.pop() {
        match n.kind() {
            "formal_parameter"
            | "catch_formal_parameter"
            | "resource"
            | "enhanced_for_statement"
            | "variable_declarator"
            | "instanceof_expression" => {
                if let Some(nm) = n.child_by_field_name("name")
                    && nm.kind() == "identifier"
                {
                    out.insert(text(nm, src).to_string());
                }
            }
            "inferred_parameters" => {
                let mut c = n.walk();
                for x in n.named_children(&mut c) {
                    out.insert(text(x, src).to_string());
                }
            }
            "lambda_expression" => {
                if let Some(p) = n.child_by_field_name("parameters")
                    && p.kind() == "identifier"
                {
                    out.insert(text(p, src).to_string());
                }
            }
            _ => {}
        }
        let mut c = n.walk();
        stack.extend(n.named_children(&mut c));
    }
    out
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
        let b = JAVA
            .bind(dir.path(), at, name, &lines, &|_| Vec::new())
            .unwrap();
        b.lines
            .into_iter()
            .map(|l| (l.path, l.line, l.verdict, l.dispatch))
            .collect()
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

    const NODE: &str = "package a;\n\
public abstract class Node {\n\
  public String html() { return \"\"; }\n\
  public abstract int size();\n\
}\n";
    const ELEMENT: &str = "package a;\n\
import java.util.List;\n\
public class Element extends Node {\n\
  public int size() { return 1; }\n\
  public Element first() { return this; }\n\
  void own() { size(); }\n\
}\n";
    const TEXT: &str = "package a;\n\
public class Text extends Node {\n\
  public int size() { return 2; }\n\
}\n";
    const USE: &str = "package b;\n\
import a.Element;\n\
import a.Node;\n\
import a.Text;\n\
import java.util.List;\n\
class Use {\n\
  private Element field;\n\
  void run(Element e, Node n, Text t, List<Element> els, String s) {\n\
    e.size();\n\
    n.size();\n\
    t.size();\n\
    els.get(0).size();\n\
    field.first().size();\n\
    new Element().size();\n\
    var v = new Element();\n\
    v.size();\n\
    for (Element x : els) { x.size(); }\n\
    els.forEach(y -> y.size());\n\
    els.forEach(Element::size);\n\
    s.length();\n\
    unknown().size();\n\
  }\n\
}\n";

    #[test]
    fn a_method_is_used_through_typed_receivers() {
        let files = [
            ("src/main/java/a/Node.java", NODE),
            ("src/main/java/a/Element.java", ELEMENT),
            ("src/main/java/a/Text.java", TEXT),
            ("src/test/java/b/Use.java", USE),
        ];
        let v = bind_in(&files, "src/main/java/a/Element.java:4", "size");
        let u = "src/test/java/b/Use.java";
        assert_eq!(
            of(&v, Verdict::This),
            vec![
                at("src/main/java/a/Element.java", 6),
                at(u, 9),
                at(u, 12),
                at(u, 13),
                at(u, 14),
                at(u, 16),
                at(u, 17),
                at(u, 18),
                at(u, 19),
            ]
        );
        // `n.size()` on the base type: a dispatch; `unknown().size()`: possible.
        let poss: Vec<_> = v
            .iter()
            .filter(|x| x.2 == Verdict::Possible)
            .map(|x| (x.1, x.3))
            .collect();
        assert_eq!(poss, vec![(10, true), (21, false)]);
        // `t.size()` is Text's; the base declaration is not a use.
        assert!(of(&v, Verdict::Other).contains(&at(u, 11)));
    }

    #[test]
    fn a_constructor_is_used_by_new_and_by_subclasses() {
        let base = "package a;\npublic class Base {\n  public Base() {}\n}\n";
        let sub =
            "package a;\npublic class Sub extends Base {\n  void f() { Base b = new Base(); }\n}\n";
        let v = bind_in(
            &[
                ("src/main/java/a/Base.java", base),
                ("src/main/java/a/Sub.java", sub),
            ],
            "src/main/java/a/Base.java:3",
            "Base",
        );
        assert_eq!(
            of(&v, Verdict::This),
            vec![
                at("src/main/java/a/Sub.java", 2),
                at("src/main/java/a/Sub.java", 3)
            ]
        );
    }

    #[test]
    fn an_unqualified_call_finds_the_innermost_class_with_the_method() {
        let a = "package a;\n\
public class A {\n\
  static void go() {}\n\
  void f() { go(); }\n\
  class Inner { void go() {} void g() { go(); } }\n\
}\n";
        let b = "package b;\nimport static a.A.go;\nclass B { void h() { go(); } }\n";
        let v = bind_in(
            &[("src/main/java/a/A.java", a), ("src/main/java/b/B.java", b)],
            "src/main/java/a/A.java:3",
            "go",
        );
        assert_eq!(
            of(&v, Verdict::This),
            vec![
                at("src/main/java/a/A.java", 4),
                at("src/main/java/b/B.java", 3)
            ]
        );
    }

    #[test]
    fn a_before_each_hook_runs_for_each_test_of_its_class() {
        let dir = tempfile::tempdir().unwrap();
        let t = "package a;\n\
class ATest {\n\
  @BeforeEach\n\
  void setUp() { build(); }\n\
  @Test\n\
  void one() {}\n\
  @Test void two() {}\n\
  @BeforeAll static void all() {}\n\
}\n";
        std::fs::create_dir_all(dir.path().join("src/test/java/a")).unwrap();
        std::fs::write(dir.path().join("src/test/java/a/ATest.java"), t).unwrap();
        let p = "src/test/java/a/ATest.java";
        assert_eq!(
            JAVA.hook_tests(dir.path(), p, 4),
            Some(vec![("one".to_string(), 6), ("two".to_string(), 7)])
        );
        assert_eq!(JAVA.hook_tests(dir.path(), p, 8), Some(vec![]));
        assert_eq!(JAVA.hook_tests(dir.path(), p, 6), None);
    }
}
