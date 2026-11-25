//! The Go spec: L1 from the Go table, L2 (`--at`: the uses of one function or method)
//! from Go's own name rules, L3 (the tests walk) with Go guards, calls through an
//! interface the type satisfies, and package `var`s as callers
//! (`.context/MULTI_LANGUAGE_PLAN.md`, step 3).
//!
//! A use is the one the Go type checker would resolve:
//! - A function `F` of package `p` (directory `d`): a bare `F` in a file of `p` (same
//!   directory, same package clause; `p_test` is another package), unless a local
//!   (parameter, `:=`, `var`, `range`) of that name is in scope; `q.F` where `q` is an
//!   import of `d`; a bare `F` in a file with `import . "d"`.
//! - A method `T.M`: `x.M` where `x`'s type is `T` or `*T`, or a struct that embeds `T`
//!   and has no `M` of its own; `T.M` / `(*T).M` (method expressions). `x`'s type comes
//!   from what is written: a receiver or parameter type, `var x T`, `x := T{…}`,
//!   `&T{…}`, `new(T)`, a function's or method's result type, a struct field's type, an
//!   element of a slice, map or channel, a type assertion.
//! - `x.M` where `x` is an interface that declares `M`, or where `x`'s type is unknown:
//!   `possible` (the checker resolves an interface call to the interface method, not to
//!   `T.M`).
//! - Never: a definition, a struct field, an interface method, a composite literal key
//!   (`M: v`), a local's declaration.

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

pub(crate) struct GoSpec;
pub(crate) static GO: GoSpec = GoSpec;

/// The package "directory" of a builtin type (the root package's directory is "").
const BUILTIN: &str = "builtin:";

/// Interfaces of the standard library that Go code calls through, with their methods:
/// a call through one of them may run a method of the module ([`Cx::dispatches`]).
/// The spec reads no source outside the module, so these are listed.
const STD_INTERFACES: &[(&str, &str, &[&str])] = &[
    ("net/http", "Handler", &["ServeHTTP"]),
    (
        "net/http",
        "ResponseWriter",
        &["Header", "Write", "WriteHeader"],
    ),
    ("net/http", "Flusher", &["Flush"]),
    ("net/http", "Hijacker", &["Hijack"]),
    ("net/http", "CloseNotifier", &["CloseNotify"]),
    ("net/http", "Pusher", &["Push"]),
    ("net/http", "FileSystem", &["Open"]),
    (
        "net/http",
        "File",
        &["Close", "Read", "Seek", "Readdir", "Stat"],
    ),
    ("net/http", "RoundTripper", &["RoundTrip"]),
    ("io", "Reader", &["Read"]),
    ("io", "Writer", &["Write"]),
    ("io", "Closer", &["Close"]),
    ("io", "Seeker", &["Seek"]),
    ("io", "ReadCloser", &["Read", "Close"]),
    ("io", "WriteCloser", &["Write", "Close"]),
    ("io", "ReadWriter", &["Read", "Write"]),
    ("io", "ReadWriteCloser", &["Read", "Write", "Close"]),
    ("io", "ReaderAt", &["ReadAt"]),
    ("io", "WriterTo", &["WriteTo"]),
    ("io", "ReaderFrom", &["ReadFrom"]),
    ("io", "ByteReader", &["ReadByte"]),
    ("io", "ByteWriter", &["WriteByte"]),
    ("io", "RuneReader", &["ReadRune"]),
    ("io", "StringWriter", &["WriteString"]),
    ("io/fs", "FS", &["Open"]),
    ("io/fs", "File", &["Stat", "Read", "Close"]),
    ("fmt", "Stringer", &["String"]),
    ("fmt", "GoStringer", &["GoString"]),
    ("fmt", "Formatter", &["Format"]),
    ("sort", "Interface", &["Len", "Less", "Swap"]),
    (
        "container/heap",
        "Interface",
        &["Len", "Less", "Swap", "Push", "Pop"],
    ),
    ("encoding", "TextMarshaler", &["MarshalText"]),
    ("encoding", "TextUnmarshaler", &["UnmarshalText"]),
    ("encoding", "BinaryMarshaler", &["MarshalBinary"]),
    ("encoding", "BinaryUnmarshaler", &["UnmarshalBinary"]),
    ("encoding/json", "Marshaler", &["MarshalJSON"]),
    ("encoding/json", "Unmarshaler", &["UnmarshalJSON"]),
    ("encoding/xml", "Marshaler", &["MarshalXML"]),
    ("encoding/xml", "Unmarshaler", &["UnmarshalXML"]),
    ("context", "Context", &["Deadline", "Done", "Err", "Value"]),
    ("flag", "Value", &["String", "Set"]),
    ("database/sql", "Scanner", &["Scan"]),
    ("database/sql/driver", "Valuer", &["Value"]),
    (
        "net",
        "Conn",
        &[
            "Read",
            "Write",
            "Close",
            "LocalAddr",
            "RemoteAddr",
            "SetDeadline",
            "SetReadDeadline",
            "SetWriteDeadline",
        ],
    ),
    ("net", "Listener", &["Accept", "Close", "Addr"]),
    ("net", "Addr", &["Network", "String"]),
    (
        "hash",
        "Hash",
        &["Write", "Sum", "Reset", "Size", "BlockSize"],
    ),
];

/// The methods of a listed interface ([`STD_INTERFACES`], and the builtin `error`).
fn std_interface(dir: &str, name: &str) -> Option<&'static [&'static str]> {
    if dir == BUILTIN && name == "error" {
        return Some(&["Error"]);
    }
    let path = dir.strip_prefix("ext:")?;
    STD_INTERFACES
        .iter()
        .find(|(p, n, _)| *p == path && *n == name)
        .map(|(_, _, m)| *m)
}

/// The deepest chain of types the resolver follows (`a.b.c()`, embedded structs).
const DEPTH: usize = 12;

const BUILTIN_TYPES: &[&str] = &[
    "bool",
    "string",
    "int",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "uintptr",
    "float32",
    "float64",
    "complex64",
    "complex128",
    "byte",
    "rune",
    "error",
    "any",
];

/// A type, as far as the resolver needs it.
#[derive(Clone, Debug, PartialEq)]
enum Ty {
    /// A named type: its package directory (relative to the root, "" at the root;
    /// `ext:<import path>` outside the module, [`BUILTIN`] for a builtin) and its name.
    Named(String, String),
    /// An anonymous struct type (`[]struct{ name string; v *T }`): its `struct_type`.
    Anon(Loc),
    /// A slice, array, map or channel of the type (`true`: a channel).
    Elem(Box<Ty>, bool),
    /// A function value and its result types.
    Func(Vec<Ty>),
    Unknown,
}

struct GoFile {
    path: String,
    /// Its package directory, relative to the root ("" at the root).
    dir: String,
    src: String,
    tree: Tree,
    pkg: String,
    /// Import name → package directory (or `ext:<path>`).
    imports: HashMap<String, String>,
    /// Directories imported with `.`.
    dot: Vec<String>,
}

/// A declaration in a package: (file path, start byte, end byte).
type Loc = (String, usize, usize);

#[derive(Default)]
struct Pkg {
    name: String,
    funcs: HashMap<String, Loc>,
    /// (receiver type, method name) → the method declaration.
    methods: HashMap<(String, String), Loc>,
    /// Type name → its `type_spec`.
    types: HashMap<String, Loc>,
    /// Package-level `var` name → its `var_spec`.
    vars: HashMap<String, Loc>,
}

struct Cx {
    root: PathBuf,
    /// Directory → its [`dir_stamp`] when the cache first read it: a change to any of
    /// them discards the cache ([`shared_cx`]).
    stamps: RefCell<HashMap<String, Vec<(String, u64, u128)>>>,
    parser: RefCell<Parser>,
    files: RefCell<HashMap<String, Option<Rc<GoFile>>>>,
    pkgs: RefCell<HashMap<String, Rc<Pkg>>>,
    /// Directory → (module directory, module path) of the nearest `go.mod`.
    mods: RefCell<HashMap<String, Option<(String, String)>>>,
    /// Directory → its package name (the `package` line of a non-test file).
    names: RefCell<HashMap<String, String>>,
}

fn text<'s>(n: Node, src: &'s str) -> &'s str {
    n.utf8_text(src.as_bytes()).unwrap_or("")
}

fn parent_dir(p: &str) -> String {
    p.rsplit_once('/')
        .map(|(d, _)| d.to_string())
        .unwrap_or_default()
}

fn join(dir: &str, rest: &str) -> String {
    match (dir.is_empty(), rest.is_empty()) {
        (true, _) => rest.to_string(),
        (_, true) => dir.to_string(),
        _ => format!("{dir}/{rest}"),
    }
}

/// The node of kind `kind` that spans exactly `start..end`.
fn node_at<'t>(tree: &'t Tree, start: usize, end: usize, kind: &str) -> Option<Node<'t>> {
    let mut n = tree.root_node().descendant_for_byte_range(start, end)?;
    loop {
        if n.kind() == kind && n.start_byte() == start && n.end_byte() == end {
            return Some(n);
        }
        n = n.parent()?;
    }
}

fn loc(path: &str, n: Node) -> Loc {
    (path.to_string(), n.start_byte(), n.end_byte())
}

/// The named type of a receiver or embedded field type: `*T`, `T[K]`, `p.T` → `T`
/// (`p.T` keeps its package alias).
fn base_type(n: Node) -> Option<Node> {
    match n.kind() {
        "pointer_type" | "parenthesized_type" => base_type(n.named_child(0)?),
        "generic_type" => base_type(n.child_by_field_name("type")?),
        "type_identifier" | "qualified_type" => Some(n),
        _ => None,
    }
}

/// The last element of an import path that names its package (`.../v2` → the one
/// before, `yaml.v3` → `yaml`, `go-colorable` → `colorable`).
fn default_import_name(path: &str) -> String {
    let mut parts: Vec<&str> = path.split('/').collect();
    if parts.len() > 1
        && parts.last().is_some_and(|l| {
            l.len() > 1 && l.starts_with('v') && l[1..].chars().all(|c| c.is_ascii_digit())
        })
    {
        parts.pop();
    }
    let last = parts.last().copied().unwrap_or(path);
    let last = last.split('.').next().unwrap_or(last);
    last.strip_prefix("go-").unwrap_or(last).replace('-', "_")
}

/// The `.go` files and the `go.mod` of `dir`, with their sizes and mtimes, and the
/// directory's own mtime (a file added or removed).
fn dir_stamp(root: &Path, dir: &str) -> Vec<(String, u64, u128)> {
    let stamp = |m: &std::fs::Metadata| {
        let t = m
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok());
        (m.len(), t.map_or(0, |d| d.as_nanos()))
    };
    let full = root.join(dir);
    let mut out = Vec::new();
    if let Ok(m) = std::fs::metadata(&full) {
        let (l, t) = stamp(&m);
        out.push((String::new(), l, t));
    }
    for e in std::fs::read_dir(&full).into_iter().flatten().flatten() {
        let n = e.file_name().to_string_lossy().into_owned();
        if (n.ends_with(".go") || n == "go.mod")
            && let Ok(m) = e.metadata()
        {
            let (l, t) = stamp(&m);
            out.push((n, l, t));
        }
    }
    out.sort();
    out
}

/// Most files a cached [`Cx`] keeps before the next call starts a new one.
const CX_FILES: usize = 4000;

thread_local! {
    /// The last [`Cx`]: a tests walk binds dozens of functions of the same packages, and
    /// each `bind` loaded them again (fzf's `is24`: 78 functions, 18.6 s; 2026-11-24).
    static GO_CX: RefCell<Option<Rc<Cx>>> = const { RefCell::new(None) };
}

/// A [`Cx`] for `root`: the cached one when no directory it read has changed.
fn shared_cx(root: &Path) -> Result<Rc<Cx>> {
    let kept = GO_CX.with(|c| c.borrow().clone()).filter(|cx| {
        cx.root == root
            && cx.files.borrow().len() <= CX_FILES
            && cx
                .stamps
                .borrow()
                .iter()
                .all(|(d, st)| dir_stamp(root, d) == *st)
    });
    if let Some(cx) = kept {
        return Ok(cx);
    }
    let cx = Rc::new(Cx::new(root)?);
    GO_CX.with(|c| *c.borrow_mut() = Some(cx.clone()));
    Ok(cx)
}

impl Cx {
    /// Records `dir`'s stamp the first time the cache reads it.
    fn touch(&self, dir: &str) {
        if dir.starts_with("ext:") || dir == BUILTIN || self.stamps.borrow().contains_key(dir) {
            return;
        }
        let st = dir_stamp(&self.root, dir);
        self.stamps.borrow_mut().insert(dir.to_string(), st);
    }

    fn new(root: &Path) -> Result<Self> {
        let mut parser = Parser::new();
        parser.set_language(&tree_sitter_go::LANGUAGE.into())?;
        Ok(Cx {
            root: root.to_path_buf(),
            stamps: RefCell::new(HashMap::new()),
            parser: RefCell::new(parser),
            files: RefCell::new(HashMap::new()),
            pkgs: RefCell::new(HashMap::new()),
            mods: RefCell::new(HashMap::new()),
            names: RefCell::new(HashMap::new()),
        })
    }

    /// The nearest `go.mod` at or above `dir`, inside the root.
    fn module(&self, dir: &str) -> Option<(String, String)> {
        if let Some(m) = self.mods.borrow().get(dir) {
            return m.clone();
        }
        self.touch(dir);
        let found = std::fs::read_to_string(self.root.join(dir).join("go.mod"))
            .ok()
            .and_then(|s| {
                s.lines().find_map(|l| {
                    let m = l.trim().strip_prefix("module")?.trim();
                    Some((dir.to_string(), m.trim_matches('"').to_string()))
                })
            })
            .or_else(|| {
                (!dir.is_empty())
                    .then(|| self.module(&parent_dir(dir)))
                    .flatten()
            });
        self.mods
            .borrow_mut()
            .insert(dir.to_string(), found.clone());
        found
    }

    /// The directory an import path names: inside the module, relative to the root;
    /// else `ext:<path>`.
    fn import_dir(&self, from_dir: &str, path: &str) -> String {
        if let Some((mdir, mpath)) = self.module(from_dir) {
            if path == mpath {
                return mdir;
            }
            if let Some(rest) = path.strip_prefix(&format!("{mpath}/")) {
                return join(&mdir, rest);
            }
        }
        format!("ext:{path}")
    }

    fn file(&self, path: &str) -> Option<Rc<GoFile>> {
        if let Some(f) = self.files.borrow().get(path) {
            return f.clone();
        }
        let f = self.load(path).map(Rc::new);
        self.files.borrow_mut().insert(path.to_string(), f.clone());
        f
    }

    fn load(&self, path: &str) -> Option<GoFile> {
        self.touch(&parent_dir(path));
        let src = std::fs::read_to_string(self.root.join(path)).ok()?;
        let tree = self.parser.borrow_mut().parse(&src, None)?;
        let dir = parent_dir(path);
        let mut pkg = String::new();
        let mut raw_imports: Vec<(Option<String>, String)> = Vec::new();
        let root = tree.root_node();
        let mut cur = root.walk();
        let tops: Vec<Node> = root.named_children(&mut cur).collect();
        for top in tops {
            match top.kind() {
                "package_clause" => {
                    if let Some(id) = top.named_child(0) {
                        pkg = text(id, &src).to_string();
                    }
                }
                "import_declaration" => {
                    let mut stack = vec![top];
                    while let Some(n) = stack.pop() {
                        if n.kind() == "import_spec" {
                            let Some(p) = n.child_by_field_name("path") else {
                                continue;
                            };
                            let p = text(p, &src)
                                .trim_matches(|c| c == '"' || c == '`')
                                .to_string();
                            let alias = n
                                .child_by_field_name("name")
                                .map(|a| text(a, &src).to_string());
                            raw_imports.push((alias, p));
                        } else {
                            let mut c = n.walk();
                            stack.extend(n.named_children(&mut c));
                        }
                    }
                }
                _ => {}
            }
        }
        drop(cur);
        let mut imports = HashMap::new();
        let mut dot = Vec::new();
        for (alias, p) in raw_imports {
            let d = self.import_dir(&dir, &p);
            match alias.as_deref() {
                Some(".") => dot.push(d),
                Some("_") => {}
                Some(a) => {
                    imports.insert(a.to_string(), d);
                }
                None => {
                    let name = match self.pkg_name(&d) {
                        Some(n) => n,
                        None => default_import_name(&p),
                    };
                    imports.insert(name, d);
                }
            }
        }
        Some(GoFile {
            path: path.to_string(),
            dir,
            src,
            tree,
            pkg,
            imports,
            dot,
        })
    }

    /// The package name of `dir` (inside the module), from the `package` line of its
    /// first non-test file: a text read, so that loading a file does not load the
    /// packages it imports.
    fn pkg_name(&self, dir: &str) -> Option<String> {
        if dir.starts_with("ext:") {
            return None;
        }
        if let Some(n) = self.names.borrow().get(dir) {
            return (!n.is_empty()).then(|| n.clone());
        }
        self.touch(dir);
        let mut names: Vec<String> = go_files(&self.root, dir)
            .into_iter()
            .filter(|n| !n.ends_with("_test.go"))
            .collect();
        names.sort();
        let found = names.iter().find_map(|n| {
            let src = std::fs::read_to_string(self.root.join(join(dir, n))).ok()?;
            src.lines().find_map(|l| {
                Some(
                    l.strip_prefix("package ")?
                        .split_whitespace()
                        .next()?
                        .to_string(),
                )
            })
        });
        self.names
            .borrow_mut()
            .insert(dir.to_string(), found.clone().unwrap_or_default());
        found
    }

    /// The package in `dir`: its non-test files' declarations (test files of the same
    /// package too: their helpers are used by its tests).
    fn pkg(&self, dir: &str) -> Rc<Pkg> {
        if let Some(p) = self.pkgs.borrow().get(dir) {
            return p.clone();
        }
        let mut pkg = Pkg::default();
        if !dir.starts_with("ext:") {
            pkg.name = self.pkg_name(dir).unwrap_or_default();
            let mut names = go_files(&self.root, dir);
            names.sort();
            for n in names {
                let Some(f) = self.file(&join(dir, &n)) else {
                    continue;
                };
                // `package p_test` is another package.
                if f.pkg != pkg.name {
                    continue;
                }
                let root = f.tree.root_node();
                let mut cur = root.walk();
                for top in root.named_children(&mut cur) {
                    collect_decls(top, &f.src, &f.path, &mut pkg);
                }
            }
        }
        let pkg = Rc::new(pkg);
        self.pkgs.borrow_mut().insert(dir.to_string(), pkg.clone());
        pkg
    }

    /// The type a type node names, in file `f`.
    fn type_node(&self, f: &GoFile, n: Node) -> Ty {
        match n.kind() {
            "type_identifier" => {
                let name = text(n, &f.src);
                if self.pkg(&f.dir).types.contains_key(name) {
                    Ty::Named(f.dir.clone(), name.to_string())
                } else if BUILTIN_TYPES.contains(&name) {
                    Ty::Named(BUILTIN.into(), name.to_string())
                } else if let Some(d) = f.dot.iter().find(|d| self.pkg(d).types.contains_key(name))
                {
                    Ty::Named(d.clone(), name.to_string())
                } else {
                    // A type parameter, or a type this reader cannot see.
                    Ty::Unknown
                }
            }
            "qualified_type" => {
                let (Some(p), Some(t)) = (
                    n.child_by_field_name("package"),
                    n.child_by_field_name("name"),
                ) else {
                    return Ty::Unknown;
                };
                match f.imports.get(text(p, &f.src)) {
                    Some(d) => Ty::Named(d.clone(), text(t, &f.src).to_string()),
                    None => Ty::Unknown,
                }
            }
            "pointer_type" | "parenthesized_type" => n
                .named_child(0)
                .map_or(Ty::Unknown, |c| self.type_node(f, c)),
            "generic_type" => n
                .child_by_field_name("type")
                .map_or(Ty::Unknown, |c| self.type_node(f, c)),
            "slice_type" | "array_type" | "implicit_length_array_type" => {
                n.child_by_field_name("element").map_or(Ty::Unknown, |c| {
                    Ty::Elem(Box::new(self.type_node(f, c)), false)
                })
            }
            "map_type" => n.child_by_field_name("value").map_or(Ty::Unknown, |c| {
                Ty::Elem(Box::new(self.type_node(f, c)), false)
            }),
            "channel_type" => n.child_by_field_name("value").map_or(Ty::Unknown, |c| {
                Ty::Elem(Box::new(self.type_node(f, c)), true)
            }),
            "function_type" => Ty::Func(self.results(f, n)),
            "struct_type" => Ty::Anon(loc(&f.path, n)),
            _ => Ty::Unknown,
        }
    }

    /// The result types of a function, method, function literal or function type.
    fn results(&self, f: &GoFile, n: Node) -> Vec<Ty> {
        let Some(r) = n.child_by_field_name("result") else {
            return Vec::new();
        };
        if r.kind() != "parameter_list" {
            return vec![self.type_node(f, r)];
        }
        let mut out = Vec::new();
        let mut c = r.walk();
        for p in r.named_children(&mut c) {
            let Some(t) = p.child_by_field_name("type") else {
                continue;
            };
            let ty = self.type_node(f, t);
            let mut c2 = p.walk();
            let names = p.children_by_field_name("name", &mut c2).count().max(1);
            out.extend(std::iter::repeat_n(ty, names));
        }
        out
    }

    /// The declaration at a package location, with its file.
    fn decl<T>(&self, l: &Loc, kind: &str, then: impl FnOnce(&GoFile, Node) -> T) -> Option<T> {
        let f = self.file(&l.0)?;
        let n = node_at(&f.tree, l.1, l.2, kind)?;
        Some(then(&f, n))
    }

    fn func_results(&self, dir: &str, name: &str) -> Option<Vec<Ty>> {
        let l = self.pkg(dir).funcs.get(name)?.clone();
        self.decl(&l, "function_declaration", |f, n| self.results(f, n))
    }

    fn method_results(&self, t: &Ty, name: &str, depth: usize) -> Option<Vec<Ty>> {
        let Ty::Named(dir, tn) = t else { return None };
        if depth > DEPTH {
            return None;
        }
        let pkg = self.pkg(dir);
        if let Some(l) = pkg.methods.get(&(tn.clone(), name.to_string())).cloned() {
            return self.decl(&l, "method_declaration", |f, n| self.results(f, n));
        }
        // An interface method, or a method of an embedded type.
        let l = pkg.types.get(tn)?.clone();
        let (elems, embedded) = self.decl(&l, "type_spec", |f, n| self.members(f, n))?;
        if let Some(r) = elems
            .into_iter()
            .find_map(|(n, r)| (n == name).then_some(r))
        {
            return Some(r);
        }
        embedded
            .iter()
            .find_map(|e| self.method_results(e, name, depth + 1))
    }

    /// Of a `type_spec`: its interface methods with their results, and its embedded
    /// types (struct fields with no name, embedded interfaces).
    fn members(&self, f: &GoFile, spec: Node) -> (Vec<(String, Vec<Ty>)>, Vec<Ty>) {
        let mut elems = Vec::new();
        let mut embedded = Vec::new();
        let Some(t) = spec.child_by_field_name("type") else {
            return (elems, embedded);
        };
        match t.kind() {
            "struct_type" => {
                for fd in descendants(t, "field_declaration") {
                    if fd.child_by_field_name("name").is_none()
                        && let Some(ty) = fd.child_by_field_name("type")
                    {
                        embedded.push(self.type_node(f, ty));
                    }
                }
            }
            "interface_type" => {
                let mut c = t.walk();
                for e in t.named_children(&mut c) {
                    match e.kind() {
                        "method_elem" => {
                            if let Some(n) = e.child_by_field_name("name") {
                                elems.push((text(n, &f.src).to_string(), self.results(f, e)));
                            }
                        }
                        "type_elem" => {
                            if let Some(ty) = e.named_child(0) {
                                embedded.push(self.type_node(f, ty));
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
        (elems, embedded)
    }

    /// The type of field `name` of type `t` (through embedded structs).
    fn field_ty(&self, t: &Ty, name: &str, depth: usize) -> Ty {
        if depth > DEPTH {
            return Ty::Unknown;
        }
        let in_struct = |f: &GoFile, st: Node| {
            let mut embedded = Vec::new();
            for fd in descendants(st, "field_declaration") {
                let ty = fd.child_by_field_name("type")?;
                let mut c = fd.walk();
                let names: Vec<&str> = fd
                    .children_by_field_name("name", &mut c)
                    .map(|n| text(n, &f.src))
                    .collect();
                if names.contains(&name) {
                    return Some(self.type_node(f, ty));
                }
                if names.is_empty() {
                    embedded.push(self.type_node(f, ty));
                }
            }
            embedded
                .iter()
                .map(|e| self.field_ty(e, name, depth + 1))
                .find(|t| *t != Ty::Unknown)
        };
        let found = match t {
            Ty::Anon(l) => self.decl(l, "struct_type", in_struct),
            Ty::Named(dir, tn) => {
                let Some(l) = self.pkg(dir).types.get(tn).cloned() else {
                    return Ty::Unknown;
                };
                self.decl(&l, "type_spec", |f, spec| {
                    in_struct(
                        f,
                        spec.child_by_field_name("type")
                            .filter(|t| t.kind() == "struct_type")?,
                    )
                })
            }
            _ => return Ty::Unknown,
        };
        match found.flatten() {
            Some(t) => t,
            // A method value: its result types.
            None => self
                .method_results(t, name, depth + 1)
                .map_or(Ty::Unknown, Ty::Func),
        }
    }

    /// The element type of `t` (indexing or ranging over it), through a named type
    /// whose underlying type is a slice, map or channel.
    fn elem(&self, t: &Ty, chan_only: bool, depth: usize) -> Ty {
        match t {
            Ty::Elem(e, chan) if !chan_only || *chan => (**e).clone(),
            Ty::Named(dir, tn) if depth <= DEPTH => {
                let Some(l) = self.pkg(dir).types.get(tn).cloned() else {
                    return Ty::Unknown;
                };
                let under = self
                    .decl(&l, "type_spec", |f, spec| {
                        spec.child_by_field_name("type")
                            .map(|t| self.type_node(f, t))
                    })
                    .flatten()
                    .unwrap_or(Ty::Unknown);
                if matches!(under, Ty::Named(..)) {
                    return Ty::Unknown;
                }
                self.elem(&under, chan_only, depth + 1)
            }
            _ => Ty::Unknown,
        }
    }

    /// A name used as a package: an import of `f` with no local of that name in scope.
    fn package_of(&self, f: &GoFile, id: Node) -> Option<String> {
        if id.kind() != "identifier" {
            return None;
        }
        let d = f.imports.get(text(id, &f.src))?;
        local_decl(f, id, text(id, &f.src))
            .is_none()
            .then(|| d.clone())
    }

    /// The type of expression `e` in file `f`.
    fn expr(&self, f: &GoFile, e: Node, depth: usize) -> Ty {
        self.exprs(f, e, depth)
            .into_iter()
            .next()
            .unwrap_or(Ty::Unknown)
    }

    /// The types of expression `e` (a call returns several).
    fn exprs(&self, f: &GoFile, e: Node, depth: usize) -> Vec<Ty> {
        if depth > DEPTH {
            return vec![Ty::Unknown];
        }
        let d = depth + 1;
        let one = |t: Ty| vec![t];
        match e.kind() {
            "identifier" => one(self.ident(f, e, d)),
            "selector_expression" => {
                let (Some(op), Some(field)) = (
                    e.child_by_field_name("operand"),
                    e.child_by_field_name("field"),
                ) else {
                    return one(Ty::Unknown);
                };
                let field = text(field, &f.src);
                if let Some(dir) = self.package_of(f, op) {
                    let pkg = self.pkg(&dir);
                    if let Some(l) = pkg.vars.get(field).cloned() {
                        return one(self.var_ty(&l, field, d));
                    }
                    return one(self.func_results(&dir, field).map_or(Ty::Unknown, Ty::Func));
                }
                let t = self.expr(f, op, d);
                one(self.field_ty(&t, field, d))
            }
            "call_expression" => self.call(f, e, d),
            "composite_literal" => one(e
                .child_by_field_name("type")
                .map_or(Ty::Unknown, |t| self.type_node(f, t))),
            "unary_expression" => {
                let Some(op) = e.child_by_field_name("operand") else {
                    return one(Ty::Unknown);
                };
                let t = self.expr(f, op, d);
                match e.child_by_field_name("operator").map(|o| text(o, &f.src)) {
                    Some("<-") => one(self.elem(&t, true, d)),
                    Some("&") | Some("*") => one(t),
                    _ => one(Ty::Unknown),
                }
            }
            "parenthesized_expression" => e
                .named_child(0)
                .map_or(one(Ty::Unknown), |c| self.exprs(f, c, d)),
            "index_expression" => {
                let Some(op) = e.child_by_field_name("operand") else {
                    return one(Ty::Unknown);
                };
                one(self.elem(&self.expr(f, op, d), false, d))
            }
            "slice_expression" => e
                .child_by_field_name("operand")
                .map_or(one(Ty::Unknown), |op| one(self.expr(f, op, d))),
            "type_assertion_expression" | "type_conversion_expression" => one(e
                .child_by_field_name("type")
                .map_or(Ty::Unknown, |t| self.type_node(f, t))),
            "func_literal" => one(Ty::Func(self.results(f, e))),
            _ => one(Ty::Unknown),
        }
    }

    fn call(&self, f: &GoFile, e: Node, d: usize) -> Vec<Ty> {
        let unknown = vec![Ty::Unknown];
        let Some(func) = e.child_by_field_name("function") else {
            return unknown;
        };
        let args: Vec<Node> = e
            .child_by_field_name("arguments")
            .map(|a| {
                let mut c = a.walk();
                a.named_children(&mut c).collect()
            })
            .unwrap_or_default();
        match func.kind() {
            "identifier" => {
                let name = text(func, &f.src);
                if local_decl(f, func, name).is_some() {
                    return match self.ident(f, func, d) {
                        Ty::Func(r) => r,
                        _ => unknown,
                    };
                }
                match name {
                    // `new(T)`, `make(T, n)`: the argument is a type.
                    "new" | "make" => {
                        return vec![args.first().map_or(Ty::Unknown, |a| self.type_arg(f, *a))];
                    }
                    "append" => {
                        return vec![args.first().map_or(Ty::Unknown, |a| self.expr(f, *a, d))];
                    }
                    "len" | "cap" | "copy" => return vec![Ty::Named(BUILTIN.into(), "int".into())],
                    _ => {}
                }
                if let Some(r) = self.func_results(&f.dir, name) {
                    return r;
                }
                if self.pkg(&f.dir).types.contains_key(name) {
                    return vec![Ty::Named(f.dir.clone(), name.to_string())];
                }
                for dd in &f.dot {
                    if let Some(r) = self.func_results(dd, name) {
                        return r;
                    }
                }
                if BUILTIN_TYPES.contains(&name) {
                    return vec![Ty::Named(BUILTIN.into(), name.to_string())];
                }
                unknown
            }
            "selector_expression" => {
                let (Some(op), Some(field)) = (
                    func.child_by_field_name("operand"),
                    func.child_by_field_name("field"),
                ) else {
                    return unknown;
                };
                let field = text(field, &f.src);
                if let Some(dir) = self.package_of(f, op) {
                    if let Some(r) = self.func_results(&dir, field) {
                        return r;
                    }
                    if dir.starts_with("ext:") || self.pkg(&dir).types.contains_key(field) {
                        // A conversion `p.T(x)`, or a function outside the module.
                        return vec![if self.pkg(&dir).types.contains_key(field) {
                            Ty::Named(dir, field.to_string())
                        } else {
                            Ty::Unknown
                        }];
                    }
                    return unknown;
                }
                let t = self.expr(f, op, d);
                if let Some(r) = self.method_results(&t, field, d) {
                    return r;
                }
                match self.field_ty(&t, field, d) {
                    Ty::Func(r) => r,
                    _ => unknown,
                }
            }
            "parenthesized_expression" | "func_literal" => match self.expr(f, func, d) {
                Ty::Func(r) => r,
                _ => unknown,
            },
            _ => unknown,
        }
    }

    /// A call argument that is a type (`new(T)`, `make([]T, n)`): tree-sitter parses
    /// a bare type name as an expression.
    fn type_arg(&self, f: &GoFile, a: Node) -> Ty {
        match a.kind() {
            "identifier" => {
                let name = text(a, &f.src);
                if self.pkg(&f.dir).types.contains_key(name) {
                    Ty::Named(f.dir.clone(), name.to_string())
                } else {
                    Ty::Unknown
                }
            }
            "selector_expression" => {
                let (Some(op), Some(field)) = (
                    a.child_by_field_name("operand"),
                    a.child_by_field_name("field"),
                ) else {
                    return Ty::Unknown;
                };
                self.package_of(f, op).map_or(Ty::Unknown, |d| {
                    Ty::Named(d, text(field, &f.src).to_string())
                })
            }
            _ => self.type_node(f, a),
        }
    }

    /// The type of identifier `id`: a local in scope, else a package-level `var`.
    fn ident(&self, f: &GoFile, id: Node, d: usize) -> Ty {
        let name = text(id, &f.src);
        match local_decl(f, id, name) {
            Some(Decl::Typed(t)) => self.type_node(f, t),
            Some(Decl::Value(v, i)) => self
                .exprs(f, v, d)
                .into_iter()
                .nth(i)
                .unwrap_or(Ty::Unknown),
            Some(Decl::Range(v, i)) => {
                let t = self.expr(f, v, d);
                match (i, &t) {
                    (0, Ty::Elem(e, true)) => (**e).clone(),
                    (1, _) => self.elem(&t, false, d),
                    _ => Ty::Unknown,
                }
            }
            Some(Decl::Unknown) => Ty::Unknown,
            None => match self.pkg(&f.dir).vars.get(name).cloned() {
                Some(l) => self.var_ty(&l, name, d),
                None => Ty::Unknown,
            },
        }
    }

    /// The type of package-level variable or constant `name` declared at `l` (a
    /// `var_spec` or `const_spec`).
    fn var_ty(&self, l: &Loc, name: &str, d: usize) -> Ty {
        let kind = if self.decl(l, "var_spec", |_, _| ()).is_some() {
            "var_spec"
        } else {
            "const_spec"
        };
        self.decl(l, kind, |f, spec| {
            if let Some(t) = spec.child_by_field_name("type") {
                return self.type_node(f, t);
            }
            let mut c = spec.walk();
            // An `iota` repeat names no variable of this spec: take its first value.
            let i = spec
                .children_by_field_name("name", &mut c)
                .position(|n| text(n, &f.src) == name)
                .or(Some(0));
            let Some(vals) = spec.child_by_field_name("value") else {
                return Ty::Unknown;
            };
            let mut c = vals.walk();
            let vals: Vec<Node> = vals.named_children(&mut c).collect();
            match (i, vals.len()) {
                (Some(i), n) if n > 1 => vals.get(i).map_or(Ty::Unknown, |v| self.expr(f, *v, d)),
                (Some(i), 1) => self
                    .exprs(f, vals[0], d)
                    .into_iter()
                    .nth(i)
                    .unwrap_or(Ty::Unknown),
                _ => Ty::Unknown,
            }
        })
        .unwrap_or(Ty::Unknown)
    }

    /// How type `t` reaches method `name` of the target type `(tdir, tname)`.
    fn reaches(&self, t: &Ty, tdir: &str, tname: &str, name: &str, depth: usize) -> Verdict {
        if let Ty::Anon(l) = t {
            // Only an embedded field gives an anonymous struct methods.
            let embedded = self
                .decl(l, "struct_type", |f, st| {
                    descendants(st, "field_declaration")
                        .into_iter()
                        .filter(|fd| fd.child_by_field_name("name").is_none())
                        .filter_map(|fd| fd.child_by_field_name("type"))
                        .map(|ty| self.type_node(f, ty))
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default();
            return embedded
                .iter()
                .map(|e| self.reaches(e, tdir, tname, name, depth + 1))
                .max()
                .unwrap_or(Verdict::Other);
        }
        let Ty::Named(dir, tn) = t else {
            return Verdict::Possible;
        };
        if dir == tdir && tn == tname {
            return Verdict::This;
        }
        if let Some(ms) = std_interface(dir, tn) {
            return if ms.contains(&name) {
                Verdict::Possible
            } else {
                Verdict::Other
            };
        }
        if depth > DEPTH || dir == BUILTIN || dir.starts_with("ext:") {
            return Verdict::Other;
        }
        let pkg = self.pkg(dir);
        if pkg.methods.contains_key(&(tn.clone(), name.to_string())) {
            return Verdict::Other;
        }
        let Some(l) = pkg.types.get(tn).cloned() else {
            return Verdict::Other;
        };
        let Some((elems, embedded)) = self.decl(&l, "type_spec", |f, n| {
            let iface = n
                .child_by_field_name("type")
                .is_some_and(|t| t.kind() == "interface_type");
            let (e, emb) = self.members(f, n);
            (if iface { Some(e) } else { None }, emb)
        }) else {
            return Verdict::Other;
        };
        if let Some(elems) = elems {
            // An interface: its call runs whatever implements it.
            let declares = elems.iter().any(|(n, _)| n == name)
                || embedded
                    .iter()
                    .any(|e| self.reaches(e, tdir, tname, name, depth + 1) != Verdict::Other);
            return if declares {
                Verdict::Possible
            } else {
                Verdict::Other
            };
        }
        embedded
            .iter()
            .map(|e| self.reaches(e, tdir, tname, name, depth + 1))
            .max()
            .unwrap_or(Verdict::Other)
    }

    /// The methods of interface `t` (with the ones it embeds), or None when `t` is not
    /// an interface the spec can read.
    fn interface_methods(&self, t: &Ty, depth: usize) -> Option<Vec<String>> {
        let Ty::Named(dir, tn) = t else { return None };
        if let Some(ms) = std_interface(dir, tn) {
            return Some(ms.iter().map(|m| m.to_string()).collect());
        }
        if depth > DEPTH || dir == BUILTIN || dir.starts_with("ext:") {
            return None;
        }
        let l = self.pkg(dir).types.get(tn).cloned()?;
        let (elems, embedded) = self.decl(&l, "type_spec", |f, n| {
            let iface = n
                .child_by_field_name("type")
                .is_some_and(|t| t.kind() == "interface_type");
            iface.then(|| self.members(f, n))
        })??;
        let mut out: Vec<String> = elems.into_iter().map(|(n, _)| n).collect();
        for e in &embedded {
            out.extend(self.interface_methods(e, depth + 1)?);
        }
        Some(out)
    }

    /// The method names of type `tn` in `dir`, with those of the types it embeds; the
    /// flag says an embedded type outside the module may add more.
    fn method_set(&self, dir: &str, tn: &str, depth: usize) -> (Vec<String>, bool) {
        if depth > DEPTH {
            return (Vec::new(), true);
        }
        if dir == BUILTIN || dir.starts_with("ext:") {
            return match std_interface(dir, tn) {
                Some(ms) => (ms.iter().map(|m| m.to_string()).collect(), false),
                None => (Vec::new(), true),
            };
        }
        let pkg = self.pkg(dir);
        let mut out: Vec<String> = pkg
            .methods
            .keys()
            .filter(|(r, _)| r == tn)
            .map(|(_, m)| m.clone())
            .collect();
        let mut open = false;
        let embedded = pkg
            .types
            .get(tn)
            .cloned()
            .and_then(|l| self.decl(&l, "type_spec", |f, n| self.members(f, n)))
            .map(|(elems, emb)| {
                out.extend(elems.into_iter().map(|(n, _)| n));
                emb
            })
            .unwrap_or_default();
        for e in embedded {
            match e {
                Ty::Named(d, n) => {
                    let (ms, o) = self.method_set(&d, &n, depth + 1);
                    out.extend(ms);
                    open |= o;
                }
                _ => open = true,
            }
        }
        (out, open)
    }

    /// A call of `name` through a value of type `recv` may run `tname.name` of `tdir`:
    /// `recv` is an interface that declares `name`, and `tname` has every method of it.
    fn dispatches(&self, recv: &Ty, tdir: &str, tname: &str, name: &str) -> bool {
        let Some(need) = self.interface_methods(recv, 0) else {
            return false;
        };
        if !need.iter().any(|m| m == name) {
            return false;
        }
        let (have, open) = self.method_set(tdir, tname, 0);
        open || need.iter().all(|m| have.contains(m))
    }
}

/// The `.go` file names in `dir`.
fn go_files(root: &Path, dir: &str) -> Vec<String> {
    std::fs::read_dir(root.join(dir))
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|n| n.ends_with(".go"))
        .collect()
}

/// Collect a top-level declaration's names into `pkg`.
fn collect_decls(top: Node, src: &str, path: &str, pkg: &mut Pkg) {
    match top.kind() {
        "function_declaration" => {
            if let Some(n) = top.child_by_field_name("name") {
                pkg.funcs.insert(text(n, src).to_string(), loc(path, top));
            }
        }
        "method_declaration" => {
            let recv = top
                .child_by_field_name("receiver")
                .and_then(|r| descendants(r, "parameter_declaration").into_iter().next())
                .and_then(|p| p.child_by_field_name("type"))
                .and_then(base_type);
            if let (Some(r), Some(n)) = (recv, top.child_by_field_name("name")) {
                let r = if r.kind() == "qualified_type" {
                    r.child_by_field_name("name").unwrap_or(r)
                } else {
                    r
                };
                pkg.methods.insert(
                    (text(r, src).to_string(), text(n, src).to_string()),
                    loc(path, top),
                );
            }
        }
        "type_declaration" => {
            for spec in descendants(top, "type_spec")
                .into_iter()
                .chain(descendants(top, "type_alias"))
            {
                if let Some(n) = spec.child_by_field_name("name") {
                    pkg.types.insert(text(n, src).to_string(), loc(path, spec));
                }
            }
        }
        "var_declaration" => {
            for spec in descendants(top, "var_spec") {
                let mut c = spec.walk();
                for n in spec.children_by_field_name("name", &mut c) {
                    pkg.vars.insert(text(n, src).to_string(), loc(path, spec));
                }
            }
        }
        "const_declaration" => {
            // In an `iota` block a constant with no type and no value repeats the
            // spec above it: it points at the last spec with a type or a value.
            let mut last: Option<Node> = None;
            for spec in descendants(top, "const_spec") {
                if spec.child_by_field_name("type").is_some()
                    || spec.child_by_field_name("value").is_some()
                {
                    last = Some(spec);
                }
                let at = last.unwrap_or(spec);
                let mut c = spec.walk();
                for n in spec.children_by_field_name("name", &mut c) {
                    pkg.vars.insert(text(n, src).to_string(), loc(path, at));
                }
            }
        }
        _ => {}
    }
}

/// Every descendant of `n` (and `n`) of kind `kind`, not inside a nested one of the
/// same kind's function bodies (struct and interface members, specs).
fn descendants<'t>(n: Node<'t>, kind: &str) -> Vec<Node<'t>> {
    let mut out = Vec::new();
    let mut stack = vec![n];
    while let Some(x) = stack.pop() {
        if x.kind() == kind {
            out.push(x);
            continue;
        }
        let mut c = x.walk();
        let kids: Vec<Node> = x.named_children(&mut c).collect();
        stack.extend(kids.into_iter().rev());
    }
    out
}

/// What a local declaration says about its variable.
enum Decl<'t> {
    /// A written type.
    Typed(Node<'t>),
    /// The `i`-th value of an expression (`a, b := f()` → `f()`, 1).
    Value(Node<'t>, usize),
    /// The `i`-th variable of a `range` over the expression.
    Range(Node<'t>, usize),
    Unknown,
}

/// The local declaration of `name` in scope at `at`: a parameter, receiver or named
/// result of an enclosing function, or a `:=`, `var`, `const` or `range` variable
/// declared before `at` in a block around it. The nearest one wins.
fn local_decl<'t>(f: &'t GoFile, at: Node<'t>, name: &str) -> Option<Decl<'t>> {
    let mut top = at;
    while let Some(p) = top.parent() {
        if p.kind() == "source_file" {
            break;
        }
        top = p;
    }
    // A top-level function, or a `var` whose value is a function literal.
    if top.kind() == "source_file" {
        return None;
    }
    let pos = at.start_byte();
    let contains = |s: Node| s.start_byte() <= pos && pos < s.end_byte();
    let mut best: Option<(usize, Decl<'t>)> = None;
    let keep = |start: usize, d: Decl<'t>, best: &mut Option<(usize, Decl<'t>)>| {
        if best.as_ref().is_none_or(|(s, _)| start >= *s) {
            *best = Some((start, d));
        }
    };
    let mut stack = vec![top];
    while let Some(n) = stack.pop() {
        if n.start_byte() > pos {
            continue;
        }
        match n.kind() {
            "parameter_declaration" | "variadic_parameter_declaration" => {
                let mut c = n.walk();
                let named = n
                    .children_by_field_name("name", &mut c)
                    .any(|x| text(x, &f.src) == name);
                let scope = n.parent().and_then(|l| l.parent());
                if named && scope.is_some_and(contains) {
                    let d = n
                        .child_by_field_name("type")
                        .map_or(Decl::Unknown, Decl::Typed);
                    keep(n.start_byte(), d, &mut best);
                }
            }
            "short_var_declaration" | "range_clause" | "receive_statement" => {
                let left = n.child_by_field_name("left");
                let i = left.and_then(|l| {
                    let mut c = l.walk();
                    l.named_children(&mut c)
                        .position(|x| x.kind() == "identifier" && text(x, &f.src) == name)
                });
                // `x := …` inside an `if` / `for` / `switch` header is scoped to that
                // statement; else to its block.
                let scope = n.parent().map(|p| {
                    if p.kind() == "for_clause" {
                        p.parent().unwrap_or(p)
                    } else {
                        p
                    }
                });
                let is_def = n.kind() != "receive_statement"
                    || n.child(1).is_some_and(|op| op.kind() == ":=");
                if let (Some(i), true, Some(s)) = (i, is_def, scope)
                    && contains(s)
                    && n.end_byte() <= pos
                {
                    let right = n.child_by_field_name("right");
                    let d = match (n.kind(), right) {
                        ("range_clause", Some(r)) => Decl::Range(r, i),
                        (_, Some(r)) if r.kind() == "expression_list" => {
                            let mut c = r.walk();
                            let vals: Vec<Node> = r.named_children(&mut c).collect();
                            if vals.len() > 1 {
                                vals.get(i).map_or(Decl::Unknown, |v| Decl::Value(*v, 0))
                            } else {
                                vals.first().map_or(Decl::Unknown, |v| Decl::Value(*v, i))
                            }
                        }
                        (_, Some(r)) => Decl::Value(r, i),
                        _ => Decl::Unknown,
                    };
                    keep(n.start_byte(), d, &mut best);
                }
            }
            "var_spec" | "const_spec" => {
                let mut c = n.walk();
                let i = n
                    .children_by_field_name("name", &mut c)
                    .position(|x| text(x, &f.src) == name);
                let scope = {
                    let mut s = n.parent();
                    while let Some(p) = s {
                        if !matches!(
                            p.kind(),
                            "var_declaration" | "const_declaration" | "var_spec_list"
                        ) {
                            break;
                        }
                        s = p.parent();
                    }
                    s
                };
                if let (Some(i), Some(s)) = (i, scope)
                    && contains(s)
                    && n.end_byte() <= pos
                {
                    let d = if let Some(t) = n.child_by_field_name("type") {
                        Decl::Typed(t)
                    } else if let Some(v) = n.child_by_field_name("value") {
                        let mut c = v.walk();
                        let vals: Vec<Node> = v.named_children(&mut c).collect();
                        if vals.len() > 1 {
                            vals.get(i).map_or(Decl::Unknown, |x| Decl::Value(*x, 0))
                        } else {
                            vals.first().map_or(Decl::Unknown, |x| Decl::Value(*x, i))
                        }
                    } else {
                        Decl::Unknown
                    };
                    keep(n.start_byte(), d, &mut best);
                }
            }
            "type_switch_statement" => {
                if n.child_by_field_name("alias").is_some_and(|a| {
                    let mut c = a.walk();
                    a.named_children(&mut c).any(|x| text(x, &f.src) == name)
                }) && contains(n)
                {
                    // In a `case T:` with one type, the variable has that type.
                    let mut c = n.walk();
                    let case = n
                        .named_children(&mut c)
                        .find(|k| k.kind() == "type_case" && contains(*k));
                    let one = case.and_then(|k| {
                        let mut c = k.walk();
                        let ts: Vec<Node> = k.children_by_field_name("type", &mut c).collect();
                        (ts.len() == 1).then(|| ts[0])
                    });
                    keep(
                        n.start_byte(),
                        one.map_or(Decl::Unknown, Decl::Typed),
                        &mut best,
                    );
                }
            }
            "func_literal"
            | "function_declaration"
            | "method_declaration"
            | "block"
            | "statement_list"
                if !contains(n) =>
            {
                // A scope that ends before `at`: nothing in it is visible.
                continue;
            }
            _ => {}
        }
        let mut c = n.walk();
        stack.extend(n.named_children(&mut c));
    }
    best.map(|(_, d)| d)
}

/// The target: the function or method named `name` defined at (or around) `at_line`.
struct Target {
    def: Def,
    /// The receiver's type name, for a method.
    recv: Option<String>,
    dir: String,
    pkg: String,
}

fn find_target(f: &GoFile, name: &str, at_line: usize) -> Option<Target> {
    let mut hits = Vec::new();
    let root = f.tree.root_node();
    let mut c = root.walk();
    for top in root.named_children(&mut c) {
        if top.kind() == "var_declaration" {
            // A package-level `var`: the walk reaches it through a use in its value
            // (gin's `var engine = sync.OnceValue(func() *gin.Engine { … })`).
            for spec in descendants(top, "var_spec") {
                let mut k = spec.walk();
                let Some(n) = spec
                    .children_by_field_name("name", &mut k)
                    .find(|n| text(*n, &f.src) == name)
                else {
                    continue;
                };
                let line = n.start_position().row + 1;
                let def = Def {
                    path: f.path.clone(),
                    line,
                    impl_type: None,
                    in_trait: false,
                    trait_impl: None,
                    has_self: false,
                    free: true,
                    krate: String::new(),
                    module: vec![f.dir.clone()],
                    first_row: spec.start_position().row,
                    last_row: spec.end_position().row,
                };
                hits.push(Target {
                    def,
                    recv: None,
                    dir: f.dir.clone(),
                    pkg: f.pkg.clone(),
                });
            }
            continue;
        }
        if !matches!(top.kind(), "function_declaration" | "method_declaration") {
            continue;
        }
        let Some(n) = top.child_by_field_name("name") else {
            continue;
        };
        if text(n, &f.src) != name {
            continue;
        }
        let recv = (top.kind() == "method_declaration")
            .then(|| {
                top.child_by_field_name("receiver")
                    .and_then(|r| descendants(r, "parameter_declaration").into_iter().next())
                    .and_then(|p| p.child_by_field_name("type"))
                    .and_then(base_type)
                    .map(|t| text(t, &f.src).to_string())
            })
            .flatten();
        let line = n.start_position().row + 1;
        let def = Def {
            path: f.path.clone(),
            line,
            impl_type: recv.clone(),
            in_trait: false,
            trait_impl: None,
            has_self: recv.is_some(),
            free: recv.is_none(),
            krate: String::new(),
            module: vec![f.dir.clone()],
            first_row: top.start_position().row,
            last_row: top.end_position().row,
        };
        hits.push(Target {
            def,
            recv,
            dir: f.dir.clone(),
            pkg: f.pkg.clone(),
        });
    }
    let exact = hits.iter().position(|t| t.def.line == at_line);
    let around = hits
        .iter()
        .position(|t| t.def.first_row < at_line && at_line <= t.def.last_row + 1);
    exact.or(around).map(|i| hits.swap_remove(i))
}

/// The verdict on one occurrence `id` of the target's name in file `f`.
/// `dispatch` is set when the verdict is `Possible` through an interface the target's
/// type satisfies ([`Cx::dispatches`]).
fn occurrence(
    cx: &Cx,
    f: &GoFile,
    id: Node,
    t: &Target,
    name: &str,
    dispatch: &mut bool,
) -> Verdict {
    let Some(parent) = id.parent() else {
        return Verdict::Other;
    };
    match parent.kind() {
        "function_declaration" | "method_declaration" | "method_elem"
            if parent.child_by_field_name("name") == Some(id) =>
        {
            return Verdict::Other;
        }
        "field_declaration" if id.kind() == "field_identifier" => return Verdict::Other,
        "parameter_declaration" | "variadic_parameter_declaration" | "var_spec" | "const_spec" => {
            return Verdict::Other;
        }
        "literal_element" => {
            // `M: v` in a composite literal: a field key.
            if let Some(ke) = parent.parent()
                && ke.kind() == "keyed_element"
                && ke.child_by_field_name("key") == Some(parent)
            {
                return Verdict::Other;
            }
        }
        "expression_list" => {
            // The left side of `x := …` declares a local.
            if let Some(d) = parent.parent()
                && matches!(d.kind(), "short_var_declaration" | "range_clause")
                && d.child_by_field_name("left") == Some(parent)
            {
                return Verdict::Other;
            }
        }
        _ => {}
    }
    if parent.kind() == "selector_expression" && parent.child_by_field_name("field") == Some(id) {
        let Some(op) = parent.child_by_field_name("operand") else {
            return Verdict::Other;
        };
        if let Some(dir) = cx.package_of(f, op) {
            return if t.recv.is_none() && dir == t.dir {
                Verdict::This
            } else {
                Verdict::Other
            };
        }
        let Some(recv) = &t.recv else {
            return Verdict::Other;
        };
        // A method expression: `T.M`, `(*T).M`.
        let ty_expr = match op.kind() {
            "identifier" if local_decl(f, op, text(op, &f.src)).is_none() => {
                let n = text(op, &f.src);
                (cx.pkg(&f.dir).types.contains_key(n) && cx.pkg(&f.dir).vars.get(n).is_none())
                    .then(|| Ty::Named(f.dir.clone(), n.to_string()))
            }
            "parenthesized_expression" => op
                .named_child(0)
                .filter(|u| u.kind() == "unary_expression")
                .and_then(|u| u.child_by_field_name("operand"))
                .map(|x| cx.type_arg(f, x))
                .filter(|t| *t != Ty::Unknown),
            _ => None,
        };
        let ty = ty_expr.unwrap_or_else(|| cx.expr(f, op, 0));
        let v = cx.reaches(&ty, &t.dir, recv, name, 0);
        *dispatch = v == Verdict::Possible && cx.dispatches(&ty, &t.dir, recv, name);
        return v;
    }
    if !matches!(id.kind(), "identifier") || t.recv.is_some() {
        return Verdict::Other;
    }
    let same_pkg = f.dir == t.dir && f.pkg == t.pkg;
    if !(same_pkg || f.dot.contains(&t.dir)) {
        return Verdict::Other;
    }
    if local_decl(f, id, name).is_some() {
        return Verdict::Other;
    }
    Verdict::This
}

impl Spec for GoSpec {
    fn language(&self) -> Language {
        Language::Go
    }

    fn enclosing_fns(&self, root: &Path, name: &str, lines: &[(String, usize)]) -> Vec<LineFn> {
        table::GO.enclosing_fns(root, name, lines)
    }

    fn in_test_code(&self, root: &Path, lines: &[(String, usize)]) -> Vec<bool> {
        table::GO.in_test_code(root, lines)
    }

    fn bodies_name(&self, root: &Path, lines: &[(String, usize)], words: &[String]) -> Vec<bool> {
        table::GO.bodies_name(root, lines, words)
    }

    fn binds(&self) -> bool {
        true
    }

    fn walks(&self) -> bool {
        true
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
                let f = p.ends_with(".go").then(|| cx.file(p)).flatten();
                f.and_then(|f| {
                    ids_on_line(&f, *line, name)
                        .first()
                        .map(|n| guard_of(*n, &f.src))
                })
                .unwrap_or_default()
            })
            .collect()
    }

    fn bound_names(&self, root: &Path, path: &str, line: usize) -> HashSet<String> {
        let Ok(cx) = shared_cx(root) else {
            return HashSet::new();
        };
        cx.file(path)
            .map(|f| bound_names(&f, line))
            .unwrap_or_default()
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
        let Some(target) = find_target(&tf, name, at_line) else {
            bail!("at: no function `{name}` is defined at {at}");
        };
        let go: Vec<(String, usize)> = lines
            .iter()
            .filter(|(p, _)| p.ends_with(".go"))
            .cloned()
            .collect();
        let fns = table::GO.enclosing_fns(root, name, &go);
        let fn_of: HashMap<&(String, usize), &LineFn> = go.iter().zip(fns.iter()).collect();
        let mut out = Vec::new();
        for l in lines {
            let (p, line) = l;
            if *p == target.def.path && *line == target.def.line {
                continue;
            }
            let mut dispatch = false;
            // Every `This` occurrence on the line is a store (none is a call).
            let mut stores = (0usize, 0usize);
            let verdict = if p.ends_with(".go") {
                cx.file(p).map_or(Verdict::Other, |f| {
                    ids_on_line(&f, *line, name)
                        .into_iter()
                        .map(|id| {
                            let mut d = false;
                            let v = occurrence(&cx, &f, id, &target, name, &mut d);
                            dispatch |= d;
                            if v == Verdict::This {
                                stores.0 += 1;
                                stores.1 += usize::from(stored_value(id));
                            }
                            v
                        })
                        .max()
                        .unwrap_or(Verdict::Other)
                })
            } else {
                Verdict::Other
            };
            let mut lf = fn_of.get(l).copied().cloned().unwrap_or_default();
            if lf.caller.is_none()
                && p.ends_with(".go")
                && let Some((v, vl)) = cx.file(p).and_then(|f| package_var_at(&f, *line))
            {
                lf.caller = Some(v);
                lf.caller_line = Some(vl);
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
                stored: verdict == Verdict::This && stores.0 > 0 && stores.0 == stores.1,
            });
        }
        Ok(Binding {
            target: target.def,
            lines: out,
        })
    }
}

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

/// The guard of a use (the Rust rules, `rust::guard_of`, in Go's syntax): the innermost
/// `if` / `for` condition, `switch` case or `&&` / `||` left side around it, the early
/// exits before it in each enclosing block (`if C { return }` → `unless C`), and up to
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
    // Not a call: the function is stored or passed as a value, and runs only when that
    // value is called (fzf's `ptr.procFun[termEqual] = algo.EqualMatch` in
    // `BuildPattern`: every test that builds a pattern looked like a caller; live
    // round 1, 2026-11-24).
    let expr = n
        .parent()
        .filter(|p| p.kind() == "selector_expression" && p.child_by_field_name("field") == Some(n))
        .unwrap_or(n);
    let called = expr.parent().is_some_and(|p| {
        p.kind() == "call_expression" && p.child_by_field_name("function") == Some(expr)
    });
    if !called {
        let mut up = expr.parent();
        while let Some(u) = up {
            match u.kind() {
                "assignment_statement"
                | "short_var_declaration"
                | "var_spec"
                | "keyed_element"
                | "return_statement" => {
                    cond = Some((
                        u.start_position().row + 1,
                        format!("as a value: {}", flat(u, src)),
                    ));
                    break;
                }
                "argument_list" => {
                    let call = u.parent().unwrap_or(u);
                    cond = Some((
                        u.start_position().row + 1,
                        format!("passed as a value: {}", flat(call, src)),
                    ));
                    break;
                }
                "block" | "function_declaration" | "method_declaration" | "func_literal" => break,
                _ => up = u.parent(),
            }
        }
    }
    let mut prev = n;
    let mut cur = n.parent();
    while let Some(c) = cur {
        let full = cond.is_some() && outer.len() >= OUTER_GUARDS;
        match c.kind() {
            "function_declaration" | "method_declaration" => break,
            "if_statement" if !full => {
                if let Some(cn) = c.child_by_field_name("condition")
                    && cn != prev
                    && c.child_by_field_name("initializer") != Some(prev)
                {
                    let els = if c.child_by_field_name("alternative") == Some(prev) {
                        "else of "
                    } else {
                        ""
                    };
                    push(
                        (
                            cn.start_position().row + 1,
                            format!("{els}if {}", flat(cn, src)),
                        ),
                        &mut cond,
                        &mut outer,
                    );
                }
            }
            "for_statement" if !full => {
                let body = c.child_by_field_name("body");
                if body == Some(prev) {
                    let mut k = c.walk();
                    let head = c.named_children(&mut k).find(|x| Some(*x) != body);
                    if let Some(h) = head {
                        let kw = if h.kind() == "range_clause" {
                            "for range"
                        } else {
                            "for"
                        };
                        let h = if h.kind() == "range_clause" {
                            h.child_by_field_name("right").unwrap_or(h)
                        } else {
                            h
                        };
                        push(
                            (h.start_position().row + 1, format!("{kw} {}", flat(h, src))),
                            &mut cond,
                            &mut outer,
                        );
                    }
                }
            }
            "expression_case" | "type_case" | "default_case" if cond.is_none() => {
                let sw = c.parent();
                let value = sw
                    .and_then(|s| s.child_by_field_name("value"))
                    .map(|v| flat(v, src))
                    .unwrap_or_default();
                let pat = match c.kind() {
                    "default_case" => "default".to_string(),
                    _ => {
                        let field = if c.kind() == "type_case" {
                            "type"
                        } else {
                            "value"
                        };
                        let mut k = c.walk();
                        let ps: Vec<Node> = c
                            .children_by_field_name(field, &mut k)
                            .filter(|x| x.is_named())
                            .collect();
                        // The use is in the case itself (`case F():`), not under it.
                        if ps.contains(&prev) {
                            prev = c;
                            cur = c.parent();
                            continue;
                        }
                        ps.iter()
                            .map(|x| flat(*x, src))
                            .collect::<Vec<_>>()
                            .join(", ")
                    }
                };
                let sw_kw = if value.is_empty() {
                    "switch".to_string()
                } else {
                    format!("switch {value}")
                };
                cond = Some((c.start_position().row + 1, format!("{sw_kw} => case {pat}")));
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
            "block" | "statement_list" => {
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

/// The guard an early exit before a line sets: `if C { …; return }` → `unless C`
/// (`if !C` → `if C`). `return`, `continue`, `break`, `goto`, `panic(…)`, `os.Exit(…)`,
/// `log.Fatal…(…)` and `t.Fatal…(…)` / `t.Skip…(…)` exit.
fn exit_guard(x: Node, src: &str) -> Option<Guard> {
    if x.kind() != "if_statement" || x.child_by_field_name("alternative").is_some() {
        return None;
    }
    let body = x.child_by_field_name("consequence")?;
    let list = body
        .named_child(0)
        .filter(|l| l.kind() == "statement_list")
        .unwrap_or(body);
    let mut k = list.walk();
    let last = list
        .named_children(&mut k)
        .filter(|c| c.kind() != "comment")
        .last()?;
    let exits = match last.kind() {
        "return_statement" | "continue_statement" | "break_statement" | "goto_statement" => true,
        "expression_statement" => last
            .named_child(0)
            .filter(|e| e.kind() == "call_expression")
            .and_then(|e| e.child_by_field_name("function"))
            .is_some_and(|f| {
                let t = text(f, src);
                let last = t.rsplit('.').next().unwrap_or(t);
                t == "panic"
                    || t == "os.Exit"
                    || (t.contains('.') && (last.starts_with("Fatal") || last.starts_with("Skip")))
            }),
        _ => false,
    };
    if !exits {
        return None;
    }
    let c = x.child_by_field_name("condition")?;
    let g = match (
        c.kind(),
        c.child_by_field_name("operator").map(|o| text(o, src)),
    ) {
        ("unary_expression", Some("!")) => {
            format!("if {}", flat(c.child_by_field_name("operand")?, src))
        }
        _ => format!("unless {}", flat(c, src)),
    };
    Some((c.start_position().row + 1, g))
}

/// The names the function at 1-based `line` binds: receiver, parameters, results,
/// `:=`, `var`, `range` and type-switch names. A guard word that is one is not a
/// setting a test makes.
fn bound_names(f: &GoFile, line: usize) -> HashSet<String> {
    let mut out = HashSet::new();
    let Some(row) = f.src.split('\n').nth(line.saturating_sub(1)) else {
        return out;
    };
    let start: usize = f
        .src
        .split('\n')
        .take(line.saturating_sub(1))
        .map(|l| l.len() + 1)
        .sum();
    let col = row.len() - row.trim_start().len();
    let mut cur = f
        .tree
        .root_node()
        .descendant_for_byte_range(start + col, start + col);
    let func = loop {
        match cur {
            Some(n) if matches!(n.kind(), "function_declaration" | "method_declaration") => {
                break n;
            }
            Some(n) => cur = n.parent(),
            None => return out,
        }
    };
    let ids = |n: Node, out: &mut HashSet<String>| {
        let mut stack = vec![n];
        while let Some(x) = stack.pop() {
            if x.kind() == "identifier" {
                out.insert(text(x, &f.src).to_string());
            } else if x.kind() == "expression_list" || x.kind() == "identifier_list" {
                let mut c = x.walk();
                stack.extend(x.named_children(&mut c));
            }
        }
    };
    let mut stack = vec![func];
    while let Some(n) = stack.pop() {
        match n.kind() {
            "parameter_declaration"
            | "variadic_parameter_declaration"
            | "var_spec"
            | "const_spec" => {
                let mut c = n.walk();
                for nm in n.children_by_field_name("name", &mut c) {
                    out.insert(text(nm, &f.src).to_string());
                }
            }
            "short_var_declaration" => {
                if let Some(l) = n.child_by_field_name("left") {
                    ids(l, &mut out);
                }
            }
            "range_clause" => {
                if let Some(l) = n.child_by_field_name("left") {
                    ids(l, &mut out);
                }
            }
            "type_switch_statement" => {
                if let Some(a) = n.child_by_field_name("alias") {
                    ids(a, &mut out);
                }
            }
            _ => {}
        }
        let mut c = n.walk();
        stack.extend(n.named_children(&mut c));
    }
    out
}

/// `id` names the function as a value stored in a field or a map entry:
/// `x.f = F`, `m[k] = F`, `x.f, y = F, 0`. Not a call, an argument, a return, a local.
fn stored_value(id: Node) -> bool {
    let expr = id
        .parent()
        .filter(|p| p.kind() == "selector_expression" && p.child_by_field_name("field") == Some(id))
        .unwrap_or(id);
    let Some(list) = expr.parent().filter(|p| p.kind() == "expression_list") else {
        return false;
    };
    let Some(asg) = list.parent().filter(|a| a.kind() == "assignment_statement") else {
        return false;
    };
    if asg.child_by_field_name("right") != Some(list) {
        return false;
    }
    let Some(left) = asg.child_by_field_name("left") else {
        return false;
    };
    let mut c = left.walk();
    let all_stores = left
        .named_children(&mut c)
        .all(|l| matches!(l.kind(), "selector_expression" | "index_expression"));
    all_stores
}

/// The package-level `var` whose value holds 1-based `line`: (its name, its line).
/// A use there runs when the package loads or when the var's function value is called,
/// so the var is its caller (gin's `ginS.engine`).
fn package_var_at(f: &GoFile, line: usize) -> Option<(String, usize)> {
    let root = f.tree.root_node();
    let mut c = root.walk();
    let top = root
        .named_children(&mut c)
        .find(|t| t.start_position().row < line && line <= t.end_position().row + 1)?;
    if top.kind() != "var_declaration" {
        return None;
    }
    let spec = descendants(top, "var_spec")
        .into_iter()
        .find(|s| s.start_position().row < line && line <= s.end_position().row + 1)?;
    let value = spec.child_by_field_name("value")?;
    if line < value.start_position().row + 1 {
        return None;
    }
    let n = spec.child_by_field_name("name")?;
    Some((text(n, &f.src).to_string(), n.start_position().row + 1))
}

/// The identifier-like nodes on 1-based `line` whose text is `name`.
fn ids_on_line<'t>(f: &'t GoFile, line: usize, name: &str) -> Vec<Node<'t>> {
    if line == 0 {
        return Vec::new();
    }
    let start: usize = f
        .src
        .split_inclusive('\n')
        .take(line - 1)
        .map(str::len)
        .sum();
    if start >= f.src.len() {
        return Vec::new();
    }
    let text_line = f.src[start..].split('\n').next().unwrap_or("");
    let mut out = Vec::new();
    let bytes = text_line.as_bytes();
    let is_word = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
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
            && matches!(
                n.kind(),
                "identifier" | "field_identifier" | "type_identifier"
            )
            && n.start_byte() == start + s
            && n.end_byte() == start + e
        {
            out.push(n);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bind_in(files: &[(&str, &str)], at: &str, name: &str) -> Vec<(String, usize, Verdict)> {
        let dir = tempfile::tempdir().unwrap();
        let mut lines = Vec::new();
        for (p, src) in files {
            let full = dir.path().join(p);
            std::fs::create_dir_all(full.parent().unwrap()).unwrap();
            std::fs::write(&full, src).unwrap();
            for (i, l) in src.lines().enumerate() {
                if l.contains(name) {
                    lines.push((p.to_string(), i + 1));
                }
            }
        }
        let b = GO
            .bind(dir.path(), at, name, &lines, &|_| Vec::new())
            .unwrap();
        b.lines
            .into_iter()
            .map(|l| (l.path, l.line, l.verdict))
            .collect()
    }

    fn of(v: &[(String, usize, Verdict)], verdict: Verdict) -> Vec<(String, usize)> {
        v.iter()
            .filter(|x| x.2 == verdict)
            .map(|x| (x.0.clone(), x.1))
            .collect()
    }

    fn at(p: &str, l: usize) -> (String, usize) {
        (p.to_string(), l)
    }

    const GOMOD: &str = "module example.com/m\n\ngo 1.22\n";

    #[test]
    fn a_function_is_used_by_its_package_and_its_importers() {
        let a = "package a\n\nfunc Run() int { return 1 }\n\nfunc use1() {\n\tRun()\n\tRun := 3\n\t_ = Run\n}\n";
        let a2 = "package a\n\ntype S struct{ Run int }\n\nfunc use2(s S) {\n\t_ = s.Run\n\t_ = S{Run: 1}\n\tRun()\n}\n";
        let b = "package b\n\nimport (\n\tx \"example.com/m/a\"\n\t\"strings\"\n)\n\nfunc f() {\n\tx.Run()\n\tstrings.Run()\n\tRun()\n}\n";
        let v = bind_in(
            &[
                ("go.mod", GOMOD),
                ("a/a.go", a),
                ("a/a2.go", a2),
                ("b/b.go", b),
            ],
            "a/a.go:3",
            "Run",
        );
        assert_eq!(
            of(&v, Verdict::This),
            [at("a/a.go", 6), at("a/a2.go", 8), at("b/b.go", 9)]
        );
        assert_eq!(of(&v, Verdict::Possible), Vec::<(String, usize)>::new());
    }

    #[test]
    fn a_method_is_used_through_receivers_of_its_type() {
        let src = "package a\n\n\
type T struct{}\n\
func (t *T) Stop() {}\n\
type U struct{}\n\
const (\n\tKNone U = iota\n\tKStop\n)\n\
func (u U) Stop() {}\n\
type E struct{ *T }\n\
type I interface{ Stop() }\n\
type H struct{ t *T; ts []*T }\n\
func NewT() *T { return &T{} }\n\
func (t *T) run(u U, i I, h H, e E, any interface{}) {\n\
\tt.Stop()\n\
\tu.Stop()\n\
\ti.Stop()\n\
\th.t.Stop()\n\
\te.Stop()\n\
\tNewT().Stop()\n\
\tx := &T{}\n\
\tx.Stop()\n\
\tfor _, y := range h.ts {\n\
\t\ty.Stop()\n\
\t}\n\
\tf := (*T).Stop\n\
\t_ = f\n\
\tmystery().Stop()\n\
\tKStop.Stop()\n\
\tvar v interface{} = x\n\
\tswitch w := v.(type) {\n\
\tcase *T:\n\
\t\tw.Stop()\n\
\tcase U, I:\n\
\t\tw.Stop()\n\
\t}\n\
}\n";
        let v = bind_in(&[("go.mod", GOMOD), ("a/a.go", src)], "a/a.go:4", "Stop");
        assert_eq!(
            of(&v, Verdict::This),
            [16, 19, 20, 21, 23, 25, 27, 34].map(|l| at("a/a.go", l))
        );
        assert_eq!(
            of(&v, Verdict::Possible),
            [18, 29, 36].map(|l| at("a/a.go", l))
        );
    }

    #[test]
    fn a_root_package_embedding_a_table_and_a_var_function() {
        let src = "package gin\n\n\
type Group struct{}\n\
func (g *Group) combine() {}\n\
type Engine struct {\n\tGroup\n\tname string\n}\n\
func New() *Engine { return &Engine{} }\n\
func (e *Engine) rebuild() {\n\te.combine()\n}\n\
var format = func(g Group) {\n\tg.combine()\n}\n\
func table() {\n\
\ttests := []struct {\n\t\tname string\n\t\tv    *Group\n\t}{}\n\
\tfor _, tt := range tests {\n\t\ttt.v.combine()\n\t}\n\
\tNew().combine()\n\
}\n";
        let v = bind_in(&[("go.mod", GOMOD), ("gin.go", src)], "gin.go:4", "combine");
        assert_eq!(
            of(&v, Verdict::This),
            [11, 14, 22, 24].map(|l| at("gin.go", l))
        );
        assert_eq!(of(&v, Verdict::Possible), Vec::<(String, usize)>::new());
    }

    #[test]
    fn a_call_through_a_satisfied_interface_is_a_dispatch() {
        let src = "package p\n\n\
import \"net/http\"\n\n\
type Engine struct{}\n\
func (e *Engine) ServeHTTP(w http.ResponseWriter, r *http.Request) {}\n\
type Half interface {\n\tServeHTTP(w http.ResponseWriter, r *http.Request)\n\tOther()\n}\n\
func perform(h http.Handler) {\n\th.ServeHTTP(nil, nil)\n}\n\
func half(h Half) {\n\th.ServeHTTP(nil, nil)\n}\n\
var engine = func() *Engine { return &Engine{} }\n\
func use() {\n\tengine().ServeHTTP(nil, nil)\n}\n";
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("go.mod"), GOMOD).unwrap();
        std::fs::write(dir.path().join("p.go"), src).unwrap();
        let lines: Vec<(String, usize)> = [12, 15, 19].map(|l| ("p.go".to_string(), l)).to_vec();
        let b = GO
            .bind(dir.path(), "p.go:6", "ServeHTTP", &lines, &|_| Vec::new())
            .unwrap();
        let got: Vec<(usize, Verdict, bool)> = b
            .lines
            .iter()
            .map(|l| (l.line, l.verdict, l.dispatch))
            .collect();
        // `Half` also needs `Other`, which `Engine` lacks; `engine()` has no written type.
        assert_eq!(
            got,
            [
                (12, Verdict::Possible, true),
                (15, Verdict::Possible, false),
                (19, Verdict::Possible, false)
            ]
        );
        // A use in a package `var`'s value has the var as its caller.
        let b = GO.bind(
            dir.path(),
            "p.go:6",
            "Engine",
            &[("p.go".to_string(), 17)],
            &|_| Vec::new(),
        );
        assert!(b.is_err(), "Engine is a type, not a function");
        let w = package_var_at(&Cx::new(dir.path()).unwrap().file("p.go").unwrap(), 17);
        assert_eq!(w, Some(("engine".to_string(), 17)));
    }

    #[test]
    fn a_function_used_as_a_value_says_so() {
        let src = "package p\n\n\
func leaf() {}\n\
type T struct{ fns map[int]func() }\n\
func build(t *T, on bool) {\n\
\tif on {\n\t\tt.fns[1] = leaf\n\t}\n\
\trun(leaf)\n\
}\n\
func run(f func()) { f() }\n";
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("go.mod"), GOMOD).unwrap();
        std::fs::write(dir.path().join("p.go"), src).unwrap();
        let lines: Vec<(String, usize)> = [7, 9].map(|l| ("p.go".to_string(), l)).to_vec();
        let g = GO.guard_parts_outer(dir.path(), "leaf", &lines);
        assert_eq!(
            g[0].0.0,
            Some((7, "as a value: t.fns[1] = leaf".to_string()))
        );
        assert_eq!(g[0].1, vec![(6, "if on".to_string())]);
        assert_eq!(
            g[1].0.0,
            Some((9, "passed as a value: run(leaf)".to_string()))
        );
        let b = GO
            .bind(dir.path(), "p.go:3", "leaf", &lines, &|_| Vec::new())
            .unwrap();
        let stored: Vec<(usize, bool)> = b.lines.iter().map(|l| (l.line, l.stored)).collect();
        assert_eq!(stored, [(7, true), (9, false)]);
    }

    #[test]
    fn the_cached_context_sees_an_edit() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("go.mod"), GOMOD).unwrap();
        let a = "package p\n\nfunc F() {}\nfunc g() {\n\tF()\n}\n";
        std::fs::write(dir.path().join("p.go"), a).unwrap();
        let lines = vec![("p.go".to_string(), 5)];
        let v = |at: &str| {
            GO.bind(dir.path(), at, "F", &lines, &|_| Vec::new())
                .map(|b| b.lines[0].verdict)
        };
        assert_eq!(v("p.go:3").unwrap(), Verdict::This);
        // A local `F` now shadows the function (same size: the mtime alone changes).
        std::thread::sleep(std::time::Duration::from_millis(20));
        let b = "package p\n\nfunc F() {}\nfunc g(F func()) {\n\tF()\n}\n";
        std::fs::write(dir.path().join("p.go"), b).unwrap();
        assert_eq!(v("p.go:3").unwrap(), Verdict::Other);
    }

    #[test]
    fn a_use_carries_its_guard() {
        let src = "package p\n\n\
func leaf() {}\n\
func a(on bool, n int) {\n\
\tif !on {\n\t\treturn\n\t}\n\
\tif n > 2 && ready() {\n\t\tleaf()\n\t} else {\n\t\tleaf()\n\t}\n\
\tswitch n {\n\tcase 1, 2:\n\t\tleaf()\n\t}\n\
\tfor _, x := range items {\n\t\t_ = x\n\t\tleaf()\n\t}\n\
}\n\
func ready() bool { return true }\n";
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("go.mod"), GOMOD).unwrap();
        std::fs::write(dir.path().join("p.go"), src).unwrap();
        let lines: Vec<(String, usize)> = [9, 11, 15, 19].map(|l| ("p.go".to_string(), l)).to_vec();
        let g = GO.guard_parts_outer(dir.path(), "leaf", &lines);
        let cond: Vec<String> = g
            .iter()
            .map(|((c, _), _)| c.clone().map(|c| c.1).unwrap_or_default())
            .collect();
        assert_eq!(
            cond,
            [
                "if n > 2 && ready()",
                "else of if n > 2 && ready()",
                "switch n => case 1, 2",
                "for range items"
            ]
        );
        assert_eq!(g[0].0.1, vec![(5, "if on".to_string())]);
        let b = GO.bound_names(dir.path(), "p.go", 4);
        for w in ["on", "n", "x"] {
            assert!(b.contains(w), "{w} in {b:?}");
        }
        assert!(!b.contains("items"));
    }

    #[test]
    fn an_external_test_package_imports_it() {
        let a = "package a\n\nfunc Run() {}\n";
        let t = "package a_test\n\nimport \"example.com/m/a\"\n\nfunc TestRun(t *testing.T) {\n\ta.Run()\n\tRun()\n}\n";
        let v = bind_in(
            &[("go.mod", GOMOD), ("a/a.go", a), ("a/a_test.go", t)],
            "a/a.go:3",
            "Run",
        );
        assert_eq!(of(&v, Verdict::This), [at("a/a_test.go", 6)]);
    }
}
