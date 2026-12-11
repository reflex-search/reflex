//! The Python spec: L1 from the table, L2 (`--at`: the uses of one function or method)
//! from scope, import and class rules and the written types, L3 (the tests walk) with
//! Python guards and pytest fixtures (`.context/MULTI_LANGUAGE_PLAN.md`, step 5).
//!
//! A use is the one Python would run:
//! - A module-level function `f` of `a.py`: a bare `f` in `a.py` that no enclosing
//!   function binds (parameters, assignments, `for`, `with … as`, `except … as`,
//!   imports, nested `def`; `global` / `nonlocal` names are not local); in another
//!   module, a name bound by `from m import f [as g]` (through `__init__.py`
//!   re-exports, `from m import *` and `g = f` aliases), or `m.f` with `import m`.
//!   Absolute imports resolve from the package root of the importing file, the tree
//!   root and `src/`; relative ones from the file's package.
//! - A nested function: its bare name in the function that defines it.
//! - A method `C.m`: `x.m` where `x` is an instance of `C` or of a subclass that does
//!   not override `m` (`self` / `cls`, `C(…)`, a written annotation, a function's or
//!   method's return annotation, a field set in the class, `isinstance` narrowing,
//!   a pytest fixture's value), `C.m` on the class, `super().m` where `C` is next in
//!   the order of bases. An instance of a base class of `C` may run `C.m` (the class
//!   of the object decides), so it is a use too. No known class: `possible`.
//! - A pytest fixture: a parameter of that name in a function its file can see (the
//!   same file, a `conftest.py` above it).
//! - Never: a definition, a parameter of another name, a keyword argument's name,
//!   an attribute of an object of another class.

use crate::bind::cut::Cut;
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

pub(crate) struct PySpec;
pub(crate) static PYTHON: PySpec = PySpec;

/// Import chains, class chains and type steps followed before giving up.
const DEPTH: usize = 16;
const COMPREHENSIONS: &[&str] = &[
    "list_comprehension",
    "set_comprehension",
    "dictionary_comprehension",
    "generator_expression",
];

fn is_py(p: &str) -> bool {
    p.ends_with(".py") || p.ends_with(".pyi")
}

fn text<'s>(n: Node, src: &'s str) -> &'s str {
    src.cut(n.byte_range())
}

struct PyFile {
    path: String,
    src: String,
    tree: Tree,
}

/// Parsed files by path, with the (size, mtime) they were read at.
type FileCache<F> = HashMap<PathBuf, (u64, u128, Rc<F>)>;

thread_local! {
    static PARSER: RefCell<Parser> = RefCell::new(Parser::new());
    /// Parsed files, by full path, with the (size, mtime) they were read at.
    static FILES: RefCell<FileCache<PyFile>> = RefCell::new(HashMap::new());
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

fn load(root: &Path, path: &str) -> Option<Rc<PyFile>> {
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
        p.set_language(&tree_sitter_python::LANGUAGE.into()).ok()?;
        p.parse(&src, None)
    })?;
    let f = Rc::new(PyFile {
        path: path.to_string(),
        src,
        tree,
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

/// What a name refers to across modules: a module-level binding `(file, name)` that
/// is not an import, or a module (`import m`, a package's submodule).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Sym {
    Top(String, String),
    Ns(String),
    /// A class defined in a function: (path, start byte of its `class`).
    Nested(String, usize),
}

/// What a name refers to at one place.
#[derive(Clone, Debug, PartialEq)]
enum Res {
    /// Bound in an enclosing function, lambda, comprehension or class body: the start
    /// byte of that scope's node.
    Local(usize),
    Sym(Sym),
    /// From a module that is not in the tree (a package, the standard library).
    External,
    /// Bound nowhere in the module: a builtin.
    Global,
}

/// The class of a value.
#[derive(Clone, Debug, PartialEq)]
enum Ty {
    /// An instance of the class.
    Class(Sym),
    /// The class object itself (`type[C]`): calling it makes a `Class`.
    Meta(Sym),
    /// A builtin or a class from outside the tree (`str`, `io.StringIO`).
    Foreign,
    Unknown,
}

/// How a method takes its first parameter.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Instance,
    Class,
    Static,
}

fn parent_dir(p: &str) -> &str {
    p.rsplit_once('/').map_or("", |(d, _)| d)
}

fn join(dir: &str, rest: &str) -> String {
    if dir.is_empty() {
        rest.to_string()
    } else {
        format!("{dir}/{rest}")
    }
}

/// A `def` or `class` through its decorators.
fn unwrap_def(n: Node) -> Node {
    if n.kind() == "decorated_definition" {
        n.child_by_field_name("definition").unwrap_or(n)
    } else {
        n
    }
}

/// The node that holds a `def` / `class` with its decorators.
fn whole_def(d: Node) -> Node {
    d.parent()
        .filter(|p| p.kind() == "decorated_definition")
        .unwrap_or(d)
}

/// The last dotted part of each decorator, before its arguments (`@pytest.fixture(…)`
/// → `fixture`).
fn decorator_names(d: Node, src: &str) -> Vec<String> {
    let w = whole_def(d);
    if w == d {
        return Vec::new();
    }
    let mut c = w.walk();
    w.named_children(&mut c)
        .filter(|x| x.kind() == "decorator")
        .map(|x| {
            let t = text(x, src).trim_start_matches('@');
            let t = t.split('(').next().unwrap_or(t).trim();
            t.rsplit('.').next().unwrap_or(t).to_string()
        })
        .collect()
}

fn method_kind(d: Node, src: &str) -> Kind {
    let ds = decorator_names(d, src);
    if ds.iter().any(|x| x == "staticmethod") {
        Kind::Static
    } else if ds.iter().any(|x| x == "classmethod") {
        Kind::Class
    } else {
        Kind::Instance
    }
}

fn is_overload(d: Node, src: &str) -> bool {
    decorator_names(d, src).iter().any(|x| x == "overload")
}

fn is_fixture(d: Node, src: &str) -> bool {
    decorator_names(d, src).iter().any(|x| x == "fixture")
}

/// The statements of a module or a block, through `if` / `try` / `with` blocks (not
/// into functions or classes).
fn flat_stmts<'t>(block: Node<'t>, out: &mut Vec<Node<'t>>) {
    let mut c = block.walk();
    for s in block.named_children(&mut c) {
        match s.kind() {
            "if_statement" => {
                if let Some(b) = s.child_by_field_name("consequence") {
                    flat_stmts(b, out);
                }
                let mut k = s.walk();
                for a in s.children_by_field_name("alternative", &mut k) {
                    if let Some(b) = a
                        .child_by_field_name("consequence")
                        .or_else(|| a.child_by_field_name("body"))
                    {
                        flat_stmts(b, out);
                    }
                }
            }
            "try_statement" | "with_statement" => {
                let mut k = s.walk();
                for ch in s.named_children(&mut k) {
                    match ch.kind() {
                        "block" => flat_stmts(ch, out),
                        "except_clause" | "except_group_clause" | "finally_clause" => {
                            let mut j = ch.walk();
                            for b in ch.named_children(&mut j).filter(|b| b.kind() == "block") {
                                flat_stmts(b, out);
                            }
                        }
                        "else_clause" => {
                            if let Some(b) = ch.child_by_field_name("body") {
                                flat_stmts(b, out);
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => out.push(s),
        }
    }
}

/// The identifiers an assignment target binds (not attributes or subscripts).
fn target_ids<'t>(n: Node<'t>, out: &mut Vec<Node<'t>>) {
    match n.kind() {
        "identifier" => out.push(n),
        "pattern_list"
        | "tuple_pattern"
        | "list_pattern"
        | "list_splat_pattern"
        | "parenthesized_expression"
        | "tuple"
        | "list"
        | "expression_list"
        | "as_pattern_target" => {
            let mut c = n.walk();
            for x in n.named_children(&mut c) {
                target_ids(x, out);
            }
        }
        _ => {}
    }
}

/// (identifier, annotation) of each parameter of a `parameters` / `lambda_parameters`.
fn params<'t>(ps: Node<'t>) -> Vec<(Node<'t>, Option<Node<'t>>)> {
    let mut out = Vec::new();
    let mut c = ps.walk();
    for p in ps.named_children(&mut c) {
        let splat_id = |s: Node<'t>| {
            let mut k = s.walk();
            s.named_children(&mut k).find(|x| x.kind() == "identifier")
        };
        match p.kind() {
            "identifier" => out.push((p, None)),
            "typed_parameter" => {
                let mut k = p.walk();
                let id = p.named_children(&mut k).find_map(|x| match x.kind() {
                    "identifier" => Some(x),
                    "list_splat_pattern" | "dictionary_splat_pattern" => splat_id(x),
                    _ => None,
                });
                if let Some(id) = id {
                    out.push((id, p.child_by_field_name("type")));
                }
            }
            "default_parameter" | "typed_default_parameter" => {
                if let Some(n) = p
                    .child_by_field_name("name")
                    .filter(|n| n.kind() == "identifier")
                {
                    out.push((n, p.child_by_field_name("type")));
                }
            }
            "list_splat_pattern" | "dictionary_splat_pattern" => {
                if let Some(id) = splat_id(p) {
                    out.push((id, None));
                }
            }
            _ => {}
        }
    }
    out
}

/// The identifiers that bind a name in `body` (a function or class body), not in
/// nested functions, classes, lambdas or comprehensions; `globals` gets the names
/// declared `global` / `nonlocal`.
fn binds_in<'t>(body: Node<'t>, out: &mut Vec<Node<'t>>, globals: &mut HashSet<String>, src: &str) {
    let mut stack = vec![body];
    while let Some(n) = stack.pop() {
        match n.kind() {
            "function_definition" | "class_definition" if n != body => {
                if let Some(nm) = n.child_by_field_name("name") {
                    out.push(nm);
                }
                continue;
            }
            "lambda" => continue,
            k if COMPREHENSIONS.contains(&k) => continue,
            "assignment" | "augmented_assignment" | "for_statement" => {
                if let Some(l) = n.child_by_field_name("left") {
                    target_ids(l, out);
                }
            }
            "named_expression" => {
                if let Some(l) = n.child_by_field_name("name") {
                    out.push(l);
                }
            }
            "as_pattern_target" => target_ids(n, out),
            "except_clause" => {
                if let Some(a) = n.child_by_field_name("alias") {
                    target_ids(a, out);
                }
            }
            "import_statement" | "import_from_statement" => {
                let mut c = n.walk();
                for nm in n.children_by_field_name("name", &mut c) {
                    let id = match nm.kind() {
                        "aliased_import" => nm.child_by_field_name("alias"),
                        _ if n.kind() == "import_statement" => nm.named_child(0),
                        _ => nm.named_child(nm.named_child_count().saturating_sub(1) as u32),
                    };
                    if let Some(id) = id {
                        out.push(id);
                    }
                }
                continue;
            }
            "global_statement" | "nonlocal_statement" => {
                let mut c = n.walk();
                for id in n.named_children(&mut c) {
                    globals.insert(text(id, src).to_string());
                }
                continue;
            }
            _ => {}
        }
        let mut c = n.walk();
        stack.extend(n.named_children(&mut c));
    }
}

/// The identifiers that bind `name` in the scope `s` (a function, lambda,
/// comprehension or class), in source order; empty when `s` does not bind it.
fn scope_binds<'t>(s: Node<'t>, name: &str, src: &str) -> Vec<Node<'t>> {
    let mut ids = Vec::new();
    let mut globals = HashSet::new();
    match s.kind() {
        "function_definition" => {
            if let Some(ps) = s.child_by_field_name("parameters") {
                ids.extend(params(ps).into_iter().map(|x| x.0));
            }
            if let Some(b) = s.child_by_field_name("body") {
                binds_in(b, &mut ids, &mut globals, src);
            }
        }
        "lambda" => {
            if let Some(ps) = s.child_by_field_name("parameters") {
                ids.extend(params(ps).into_iter().map(|x| x.0));
            }
        }
        "class_definition" => {
            if let Some(b) = s.child_by_field_name("body") {
                binds_in(b, &mut ids, &mut globals, src);
            }
        }
        k if COMPREHENSIONS.contains(&k) => {
            let mut c = s.walk();
            for f in s
                .named_children(&mut c)
                .filter(|x| x.kind() == "for_in_clause")
            {
                if let Some(l) = f.child_by_field_name("left") {
                    target_ids(l, &mut ids);
                }
            }
        }
        _ => {}
    }
    if globals.contains(name) {
        return Vec::new();
    }
    let mut v: Vec<Node> = ids.into_iter().filter(|i| text(*i, src) == name).collect();
    v.sort_by_key(|n| n.start_byte());
    v
}

fn ancestor<'t>(n: Node<'t>, kinds: &[&str]) -> Option<Node<'t>> {
    let mut c = n.parent();
    while let Some(p) = c {
        if kinds.contains(&p.kind()) {
            return Some(p);
        }
        c = p.parent();
    }
    None
}

fn contains(outer: Node, inner: Node) -> bool {
    outer.start_byte() <= inner.start_byte() && inner.end_byte() <= outer.end_byte()
}

/// The text of a string literal, without its prefix and quotes.
fn string_text(s: &str) -> &str {
    let body = s.trim_start_matches(|c: char| c.is_ascii_alphabetic());
    if body.starts_with(['"', '\'']) {
        body.trim_matches(|c| c == '"' || c == '\'')
    } else {
        s
    }
}

/// Split `s` on `sep` outside brackets.
fn split_top(s: &str, sep: char) -> Vec<&str> {
    let (mut depth, mut start, mut out) = (0i32, 0usize, Vec::new());
    for (i, c) in s.char_indices() {
        match c {
            '[' | '(' => depth += 1,
            ']' | ')' => depth -= 1,
            c if c == sep && depth == 0 => {
                out.push(s.cut(start..i));
                start = i + c.len_utf8();
            }
            _ => {}
        }
    }
    out.push(s.cut(start..));
    out
}

/// Generic names whose value is not an instance of their argument.
const CONTAINERS: &[&str] = &[
    "list",
    "List",
    "dict",
    "Dict",
    "set",
    "Set",
    "frozenset",
    "FrozenSet",
    "tuple",
    "Tuple",
    "Sequence",
    "MutableSequence",
    "Iterable",
    "Iterator",
    "Mapping",
    "MutableMapping",
    "Collection",
    "Callable",
    "Generator",
    "Awaitable",
    "Coroutine",
    "AsyncIterator",
    "AsyncIterable",
    "IO",
    "TextIO",
    "BinaryIO",
    "Deque",
    "deque",
    "DefaultDict",
    "defaultdict",
    "OrderedDict",
    "Counter",
    "ChainMap",
    "AbstractSet",
    "MutableSet",
    "ContextManager",
    "AbstractContextManager",
    "Pattern",
    "Match",
];
/// Wrappers whose value is an instance of their (first) argument.
const WRAPPERS: &[&str] = &[
    "Optional",
    "Final",
    "ClassVar",
    "Annotated",
    "Required",
    "NotRequired",
];
/// Generic names whose elements a `for` loop gets: the first argument (a mapping's
/// keys).
const ITERABLES: &[&str] = &[
    "list",
    "List",
    "set",
    "Set",
    "frozenset",
    "FrozenSet",
    "tuple",
    "Tuple",
    "Sequence",
    "MutableSequence",
    "Iterable",
    "Iterator",
    "Collection",
    "Generator",
    "AsyncIterator",
    "AsyncIterable",
    "AsyncGenerator",
    "Deque",
    "deque",
    "AbstractSet",
    "MutableSet",
    "KeysView",
    "ValuesView",
    "Reversible",
    "dict",
    "Dict",
    "Mapping",
    "MutableMapping",
    "DefaultDict",
    "defaultdict",
    "OrderedDict",
    "Counter",
    "ChainMap",
];
const MAPPINGS: &[&str] = &[
    "dict",
    "Dict",
    "Mapping",
    "MutableMapping",
    "DefaultDict",
    "defaultdict",
    "OrderedDict",
    "Counter",
    "ChainMap",
];

/// `G[args]` → (G's last dotted part, the arguments), quotes and `None` unions off.
fn generic(s: &str) -> Option<(&str, Vec<&str>)> {
    let s = string_text(s.trim()).trim();
    let parts: Vec<&str> = split_top(s, '|')
        .into_iter()
        .map(|x| string_text(x.trim()).trim())
        .filter(|x| *x != "None" && !x.is_empty())
        .collect();
    let [one] = parts[..] else { return None };
    let open = one.find('[')?;
    let base = one.cut(..open).trim();
    let last = base.rsplit('.').next().unwrap_or(base);
    let inner = one.cut(open + 1..).trim_end().strip_suffix(']')?;
    let args: Vec<&str> = split_top(inner, ',').into_iter().map(str::trim).collect();
    if WRAPPERS.contains(&last) {
        return generic(args.first()?);
    }
    Some((last, args))
}

/// The element type text a `for` over a value of type text `s` gets.
fn elem_text(s: &str) -> Option<String> {
    let (g, args) = generic(s)?;
    ITERABLES
        .contains(&g)
        .then(|| args.first().map(|a| a.to_string()))
        .flatten()
}

/// Item `i` of a tuple type text (`tuple[str, Command]`).
fn tuple_item(s: &str, i: usize) -> Option<String> {
    let (g, args) = generic(s)?;
    matches!(g, "tuple" | "Tuple")
        .then(|| args.get(i).filter(|a| **a != "...").map(|a| a.to_string()))
        .flatten()
}

/// Where a fixture is named: (file path, start byte).
type Site = (String, usize);

/// One `bind` (or guard) call's view of the tree: files stat'ed once, module, export,
/// class and field answers memoised.
struct Cx {
    root: PathBuf,
    files: RefCell<HashMap<String, Option<Rc<PyFile>>>>,
    exists: RefCell<HashMap<String, bool>>,
    exports: RefCell<HashMap<(String, String), Option<Sym>>>,
    bases: RefCell<HashMap<Sym, Vec<Sym>>>,
    fields: RefCell<HashMap<(Sym, String), Ty>>,
    fixtures: RefCell<HashMap<(String, String), Option<Site>>>,
    /// The class an unannotated function returns, by (path, `def` byte).
    rets: RefCell<HashMap<(String, usize), Ty>>,
}

impl Cx {
    fn new(root: &Path) -> Self {
        Cx {
            root: root.to_path_buf(),
            files: RefCell::default(),
            exists: RefCell::default(),
            exports: RefCell::default(),
            bases: RefCell::default(),
            fields: RefCell::default(),
            fixtures: RefCell::default(),
            rets: RefCell::default(),
        }
    }

    fn file(&self, path: &str) -> Option<Rc<PyFile>> {
        if let Some(f) = self.files.borrow().get(path) {
            return f.clone();
        }
        let f = load(&self.root, path);
        self.files.borrow_mut().insert(path.to_string(), f.clone());
        f
    }

    fn is_file(&self, p: &str) -> bool {
        if let Some(b) = self.exists.borrow().get(p) {
            return *b;
        }
        let b = self.root.join(p).is_file();
        self.exists.borrow_mut().insert(p.to_string(), b);
        b
    }

    /// The file of module `dotted` under `base` (`a.b` → `base/a/b.py` or
    /// `base/a/b/__init__.py`).
    fn module_file(&self, base: &str, dotted: &str) -> Option<String> {
        let rel = dotted.replace('.', "/");
        [
            format!("{rel}.py"),
            format!("{rel}/__init__.py"),
            format!("{rel}.pyi"),
            format!("{rel}/__init__.pyi"),
        ]
        .into_iter()
        .map(|c| join(base, &c))
        .find(|c| self.is_file(c))
    }

    /// The directory above the outermost package that holds `path`.
    fn pkg_root(&self, path: &str) -> String {
        let mut d = parent_dir(path);
        while !d.is_empty() && self.is_file(&join(d, "__init__.py")) {
            d = parent_dir(d);
        }
        d.to_string()
    }

    fn abs_module(&self, from: &str, dotted: &str) -> Option<String> {
        let mut roots = vec![
            self.pkg_root(from),
            String::new(),
            "src".to_string(),
            "lib".to_string(),
        ];
        roots.dedup();
        roots.iter().find_map(|r| self.module_file(r, dotted))
    }

    /// The module an `import_from_statement`'s `module_name` names.
    fn import_module(&self, f: &PyFile, m: Node) -> Option<String> {
        match m.kind() {
            "dotted_name" => self.abs_module(&f.path, text(m, &f.src)),
            "relative_import" => {
                let mut c = m.walk();
                let kids: Vec<Node> = m.named_children(&mut c).collect();
                let dots = kids
                    .iter()
                    .find(|k| k.kind() == "import_prefix")
                    .map_or(1, |k| text(*k, &f.src).matches('.').count());
                let rest = kids.iter().find(|k| k.kind() == "dotted_name");
                let mut base = parent_dir(&f.path).to_string();
                for _ in 1..dots {
                    base = parent_dir(&base).to_string();
                }
                match rest {
                    Some(r) => self.module_file(&base, text(*r, &f.src)),
                    None => Some(join(&base, "__init__.py")).filter(|p| self.is_file(p)),
                }
            }
            _ => None,
        }
    }

    /// What `name` is bound to at module level in `f` (the last `def` / `class` wins
    /// over imports and assignments; otherwise the first binding).
    fn top_res(&self, f: &PyFile, name: &str, depth: usize) -> Res {
        if depth > DEPTH {
            return Res::External;
        }
        let src = &f.src;
        let mut stmts = Vec::new();
        flat_stmts(f.tree.root_node(), &mut stmts);
        let mut found: Option<Res> = None;
        for s in stmts {
            let d = unwrap_def(s);
            match d.kind() {
                "function_definition" | "class_definition" => {
                    if d.child_by_field_name("name")
                        .is_some_and(|n| text(n, src) == name)
                    {
                        return Res::Sym(Sym::Top(f.path.clone(), name.to_string()));
                    }
                }
                "expression_statement" if found.is_none() => {
                    let mut a = d.named_child(0);
                    while let Some(x) = a.filter(|x| x.kind() == "assignment") {
                        let mut ids = Vec::new();
                        if let Some(l) = x.child_by_field_name("left") {
                            target_ids(l, &mut ids);
                        }
                        if ids.iter().any(|i| text(*i, src) == name) {
                            found = Some(self.assigned(f, x, name, depth));
                            break;
                        }
                        a = x.child_by_field_name("right");
                    }
                }
                "import_from_statement" if found.is_none() => {
                    found = self.import_from(f, d, name, depth);
                }
                "import_statement" if found.is_none() => {
                    found = self.import_res(f, d, name, depth);
                }
                _ => {}
            }
        }
        found.unwrap_or(Res::Global)
    }

    /// What `import a.b` / `import a.b as n` / `from m import x` binds `name` to.
    fn import_res(&self, f: &PyFile, d: Node, name: &str, depth: usize) -> Option<Res> {
        if d.kind() == "import_from_statement" {
            return self.import_from(f, d, name, depth);
        }
        let src = &f.src;
        let mut c = d.walk();
        for nm in d.children_by_field_name("name", &mut c) {
            let (dotted, local) = match nm.kind() {
                "aliased_import" => (
                    nm.child_by_field_name("name").map(|x| text(x, src)),
                    nm.child_by_field_name("alias").map(|x| text(x, src)),
                ),
                _ => {
                    let t = text(nm, src);
                    let first = t.split('.').next().unwrap_or(t);
                    (Some(first), Some(first))
                }
            };
            if local == Some(name)
                && let Some(dotted) = dotted
            {
                return Some(match self.abs_module(&f.path, dotted) {
                    Some(p) => Res::Sym(Sym::Ns(p)),
                    None => Res::External,
                });
            }
        }
        None
    }

    /// `name = value` at module level: an alias of a function or class (`echo = _echo`)
    /// is that function or class; anything else is the variable itself.
    fn assigned(&self, f: &PyFile, a: Node, name: &str, depth: usize) -> Res {
        if let Some(r) = a.child_by_field_name("right")
            && matches!(r.kind(), "identifier" | "attribute")
            && let Some(s @ Sym::Top(..)) = self.expr_sym_at(f, r, depth + 1)
            && s != Sym::Top(f.path.clone(), name.to_string())
        {
            return Res::Sym(s);
        }
        Res::Sym(Sym::Top(f.path.clone(), name.to_string()))
    }

    fn import_from(&self, f: &PyFile, stmt: Node, name: &str, depth: usize) -> Option<Res> {
        let src = &f.src;
        let module = stmt.child_by_field_name("module_name")?;
        let mut c = stmt.walk();
        for nm in stmt.children_by_field_name("name", &mut c) {
            let (orig, local) = match nm.kind() {
                "aliased_import" => (
                    nm.child_by_field_name("name").map(|x| text(x, src))?,
                    nm.child_by_field_name("alias").map(|x| text(x, src))?,
                ),
                _ => (text(nm, src), text(nm, src)),
            };
            if local != name {
                continue;
            }
            return Some(match self.import_module(f, module) {
                Some(mp) => match self.export_of(&mp, orig, depth + 1) {
                    Some(s) => Res::Sym(s),
                    None => Res::External,
                },
                None => Res::External,
            });
        }
        let mut k = stmt.walk();
        let wild = stmt
            .named_children(&mut k)
            .any(|x| x.kind() == "wildcard_import");
        if wild
            && !name.starts_with('_')
            && let Some(mp) = self.import_module(f, module)
            && let Some(s) = self.export_of(&mp, name, depth + 1)
        {
            return Some(Res::Sym(s));
        }
        None
    }

    /// What `name` is in module `path` seen from outside; a package's submodule when
    /// its `__init__` does not bind the name.
    fn export_of(&self, path: &str, name: &str, depth: usize) -> Option<Sym> {
        let key = (path.to_string(), name.to_string());
        if let Some(v) = self.exports.borrow().get(&key) {
            return v.clone();
        }
        self.exports.borrow_mut().insert(key.clone(), None);
        let v = (|| {
            let f = self.file(path)?;
            match self.top_res(&f, name, depth) {
                Res::Sym(s) => Some(s),
                _ if path.ends_with("__init__.py") || path.ends_with("__init__.pyi") => {
                    self.module_file(parent_dir(path), name).map(Sym::Ns)
                }
                _ => None,
            }
        })();
        self.exports.borrow_mut().insert(key, v.clone());
        v
    }

    /// What a name or dotted name refers to at `at`.
    fn resolve(&self, f: &PyFile, at: Node, name: &str) -> Res {
        let src = &f.src;
        let mut in_fn = false;
        let mut n = at;
        while let Some(p) = n.parent() {
            let own = match p.kind() {
                "function_definition" | "lambda" => p.child_by_field_name("body") == Some(n),
                "class_definition" => !in_fn && p.child_by_field_name("body") == Some(n),
                k if COMPREHENSIONS.contains(&k) => true,
                _ => false,
            };
            if own {
                let ids = scope_binds(p, name, src);
                if let Some(first) = ids.first() {
                    // `from m import x` inside a function: what it imports.
                    if ids.len() == 1
                        && let Some(st) =
                            ancestor(*first, &["import_from_statement", "import_statement"])
                        && let Some(r) = self.import_res(f, st, name, 0)
                    {
                        return r;
                    }
                    return Res::Local(p.start_byte());
                }
            }
            if own && matches!(p.kind(), "function_definition" | "lambda") {
                in_fn = true;
            }
            n = p;
        }
        self.top_res(f, name, 0)
    }

    fn expr_sym_at(&self, f: &PyFile, e: Node, depth: usize) -> Option<Sym> {
        if depth > DEPTH {
            return None;
        }
        match e.kind() {
            "identifier" => match self.resolve(f, e, text(e, &f.src)) {
                Res::Sym(s) => Some(s),
                _ => None,
            },
            "attribute" => {
                let o = self.expr_sym_at(f, e.child_by_field_name("object")?, depth + 1)?;
                let a = text(e.child_by_field_name("attribute")?, &f.src);
                match o {
                    Sym::Ns(p) => self.export_of(&p, a, depth + 1),
                    Sym::Top(..) | Sym::Nested(..) => None,
                }
            }
            _ => None,
        }
    }

    fn expr_sym(&self, f: &PyFile, e: Node) -> Option<Sym> {
        self.expr_sym_at(f, e, 0)
    }

    /// The module-level `class` a symbol names.
    fn class_def(&self, s: &Sym) -> Option<(Rc<PyFile>, usize)> {
        if let Sym::Nested(p, b) = s {
            let f = self.file(p)?;
            node_at(&f, *b, "class_definition")?;
            return Some((f, *b));
        }
        let Sym::Top(p, n) = s else { return None };
        let f = self.file(p)?;
        let mut stmts = Vec::new();
        flat_stmts(f.tree.root_node(), &mut stmts);
        let b = stmts.into_iter().map(unwrap_def).rfind(|d| {
            d.kind() == "class_definition"
                && d.child_by_field_name("name")
                    .is_some_and(|x| text(x, &f.src) == n)
        })?;
        let byte = b.start_byte();
        Some((f, byte))
    }

    fn is_class(&self, s: &Sym) -> bool {
        self.class_def(s).is_some()
    }

    /// The module-level `def` a symbol names: (file, start byte of the `def`).
    fn fn_def(&self, s: &Sym) -> Option<(Rc<PyFile>, usize)> {
        let Sym::Top(p, n) = s else { return None };
        let f = self.file(p)?;
        let mut stmts = Vec::new();
        flat_stmts(f.tree.root_node(), &mut stmts);
        let b = stmts.into_iter().map(unwrap_def).rfind(|d| {
            d.kind() == "function_definition"
                && d.child_by_field_name("name")
                    .is_some_and(|x| text(x, &f.src) == n)
                && !is_overload(*d, &f.src)
        })?;
        let byte = b.start_byte();
        Some((f, byte))
    }

    /// The class bases of a class that resolve to classes of the tree, in order.
    fn bases(&self, s: &Sym) -> Vec<Sym> {
        if let Some(v) = self.bases.borrow().get(s) {
            return v.clone();
        }
        self.bases.borrow_mut().insert(s.clone(), Vec::new());
        let v = (|| -> Option<Vec<Sym>> {
            let (f, byte) = self.class_def(s)?;
            let c = node_at(&f, byte, "class_definition")?;
            let args = c.child_by_field_name("superclasses")?;
            let mut k = args.walk();
            let exprs: Vec<Node> = args
                .named_children(&mut k)
                .filter(|x| x.kind() != "keyword_argument")
                .collect();
            Some(
                exprs
                    .into_iter()
                    .filter_map(|e| {
                        let e = if e.kind() == "subscript" {
                            e.child_by_field_name("value").unwrap_or(e)
                        } else {
                            e
                        };
                        self.expr_sym(&f, e).filter(|b| b != s && self.is_class(b))
                    })
                    .collect(),
            )
        })()
        .unwrap_or_default();
        self.bases.borrow_mut().insert(s.clone(), v.clone());
        v
    }

    /// The class body's statements of a class symbol.
    fn class_body<'t>(f: &'t PyFile, byte: usize) -> Vec<Node<'t>> {
        let mut out = Vec::new();
        if let Some(b) =
            node_at(f, byte, "class_definition").and_then(|c| c.child_by_field_name("body"))
        {
            flat_stmts(b, &mut out);
        }
        out
    }

    /// The class defines `m` in its body (a `def`, an assignment).
    fn defines(&self, s: &Sym, m: &str) -> bool {
        let Some((f, byte)) = self.class_def(s) else {
            return false;
        };
        Self::class_body(&f, byte).into_iter().any(|st| {
            let d = unwrap_def(st);
            match d.kind() {
                "function_definition" | "class_definition" => d
                    .child_by_field_name("name")
                    .is_some_and(|n| text(n, &f.src) == m),
                "expression_statement" => d.named_child(0).is_some_and(|a| {
                    a.kind() == "assignment"
                        && a.child_by_field_name("left").is_some_and(|l| {
                            let mut ids = Vec::new();
                            target_ids(l, &mut ids);
                            ids.iter().any(|i| text(*i, &f.src) == m)
                        })
                }),
                _ => false,
            }
        })
    }

    /// The first class in `d`'s order of bases (depth first, left to right) that
    /// defines `m`.
    fn owner(&self, d: &Sym, m: &str, depth: usize) -> Option<Sym> {
        if depth > DEPTH {
            return None;
        }
        if self.defines(d, m) {
            return Some(d.clone());
        }
        self.bases(d)
            .iter()
            .find_map(|b| self.owner(b, m, depth + 1))
    }

    /// `c` is `d` or a subclass of it.
    fn is_sub(&self, c: &Sym, d: &Sym, depth: usize) -> bool {
        c == d || (depth < DEPTH && self.bases(c).iter().any(|b| self.is_sub(b, d, depth + 1)))
    }

    /// The verdict for `x.m` where `x` is an instance (or the class object) of `d`.
    fn reaches(&self, d: &Sym, t: &Target) -> Verdict {
        let Some(c) = &t.class else {
            return Verdict::Possible;
        };
        match self.owner(d, &t.name, 0) {
            Some(o) if o == *c => Verdict::This,
            // A call on a base runs a subclass's override only where that subclass
            // exists: one in the base's own tree or in a test file. One in `examples/`
            // is a separate program, so the call is the base's own method (click's
            // `AliasedGroup.get_command` took every group test into the walk of
            // `find_object`: 369 tests for a key of 5, live round 2026-11-25).
            _ if self.is_sub(c, d, 0) && built_with(sym_path(c), sym_path(d)) => Verdict::This,
            _ => Verdict::Other,
        }
    }

    /// The class a dotted name in an annotation names, seen from `at`.
    fn name_ty(&self, f: &PyFile, at: Node, dotted: &str, slf: Option<&Sym>) -> Ty {
        let dotted = dotted.trim();
        let last = dotted.rsplit('.').next().unwrap_or(dotted);
        if matches!(last, "Self") {
            return slf.map_or(Ty::Unknown, |s| Ty::Class(s.clone()));
        }
        if matches!(last, "Any" | "object" | "TypeVar") {
            return Ty::Unknown;
        }
        if dotted == "None" {
            return Ty::Foreign;
        }
        let mut parts = dotted.split('.');
        let first = parts.next().unwrap_or_default();
        let mut sym = match self.resolve(f, at, first) {
            Res::Sym(s) => s,
            Res::Global | Res::External => return Ty::Foreign,
            Res::Local(_) => return Ty::Unknown,
        };
        for p in parts {
            sym = match sym {
                Sym::Ns(m) => match self.export_of(&m, p, 0) {
                    Some(s) => s,
                    None => return Ty::Foreign,
                },
                Sym::Top(..) | Sym::Nested(..) => return Ty::Unknown,
            };
        }
        if self.is_class(&sym) {
            Ty::Class(sym)
        } else {
            Ty::Unknown
        }
    }

    /// The class a type annotation (its text) names: `C`, `"C"`, `C | None`,
    /// `Optional[C]`, `t.Optional["C"]`, `type[C]`. A container (`list[C]`) is foreign.
    fn type_text_ty(&self, f: &PyFile, at: Node, s: &str, slf: Option<&Sym>, depth: usize) -> Ty {
        if depth > DEPTH {
            return Ty::Unknown;
        }
        let s = string_text(s.trim()).trim();
        let mut classes: Vec<Ty> = Vec::new();
        let mut foreign = false;
        let mut unknown = false;
        for part in split_top(s, '|') {
            let part = string_text(part.trim()).trim();
            if part.is_empty() || part == "None" {
                foreign = true;
                continue;
            }
            let ty = if let Some(open) = part.find('[') {
                let base = part.cut(..open).trim();
                let last = base.rsplit('.').next().unwrap_or(base);
                let inner = part.cut(open + 1..).trim_end().trim_end_matches(']');
                if WRAPPERS.contains(&last) {
                    let first = split_top(inner, ',').into_iter().next().unwrap_or("");
                    self.type_text_ty(f, at, first, slf, depth + 1)
                } else if matches!(last, "type" | "Type") {
                    match self.type_text_ty(f, at, inner, slf, depth + 1) {
                        Ty::Class(c) => Ty::Meta(c),
                        Ty::Meta(_) => Ty::Unknown,
                        t => t,
                    }
                } else if last == "Union" {
                    self.type_text_ty(f, at, &split_top(inner, ',').join("|"), slf, depth + 1)
                } else if CONTAINERS.contains(&last) {
                    Ty::Foreign
                } else {
                    self.name_ty(f, at, base, slf)
                }
            } else {
                self.name_ty(f, at, part, slf)
            };
            match ty {
                Ty::Class(_) | Ty::Meta(_) => {
                    if !classes.contains(&ty) {
                        classes.push(ty);
                    }
                }
                Ty::Foreign => foreign = true,
                Ty::Unknown => unknown = true,
            }
        }
        match (classes.len(), foreign, unknown) {
            (1, _, false) => classes.remove(0),
            (0, true, false) => Ty::Foreign,
            _ => Ty::Unknown,
        }
    }

    fn type_ty(&self, f: &PyFile, ty: Node, slf: Option<&Sym>) -> Ty {
        self.type_text_ty(f, ty, text(ty, &f.src), slf, 0)
    }

    /// The return type of the `def` at `byte` of `ff`, `Self` being `slf`; with no
    /// annotation, the one class its `return` values have.
    fn ret_ty(&self, ff: &PyFile, byte: usize, slf: Option<&Sym>) -> Ty {
        let Some(d) = node_at(ff, byte, "function_definition") else {
            return Ty::Unknown;
        };
        if let Some(r) = d.child_by_field_name("return_type") {
            return self.type_ty(ff, r, slf);
        }
        let key = (ff.path.clone(), byte);
        if let Some(t) = self.rets.borrow().get(&key) {
            return t.clone();
        }
        self.rets.borrow_mut().insert(key.clone(), Ty::Unknown);
        let mut found: Option<Ty> = None;
        let mut stack: Vec<Node> = d.child_by_field_name("body").into_iter().collect();
        while let Some(n) = stack.pop() {
            if matches!(
                n.kind(),
                "function_definition" | "class_definition" | "lambda"
            ) {
                continue;
            }
            if n.kind() == "return_statement"
                && let Some(v) = n.named_child(0)
                && v.kind() != "none"
            {
                let t = self.value_ty(ff, v, 1);
                match (&found, t) {
                    (_, Ty::Unknown | Ty::Foreign) => {
                        found = Some(Ty::Unknown);
                        break;
                    }
                    (None, t) => found = Some(t),
                    (Some(a), t) if *a == t => {}
                    _ => {
                        found = Some(Ty::Unknown);
                        break;
                    }
                }
            }
            let mut w = n.walk();
            stack.extend(n.named_children(&mut w));
        }
        let t = found.unwrap_or(Ty::Unknown);
        self.rets.borrow_mut().insert(key, t.clone());
        t
    }

    /// The `def` a call's function names: (file, `def` byte, the class of `self`).
    fn callee(
        &self,
        f: &PyFile,
        func: Node,
        depth: usize,
    ) -> Option<(Rc<PyFile>, usize, Option<Sym>)> {
        if let Some(s) = self.expr_sym(f, func) {
            let (ff, b) = self.fn_def(&s)?;
            return Some((ff, b, None));
        }
        if func.kind() != "attribute" {
            return None;
        }
        let obj = func.child_by_field_name("object")?;
        let a = text(func.child_by_field_name("attribute")?, &f.src);
        let c = match self.expr_sym(f, obj).filter(|s| self.is_class(s)) {
            Some(c) => c,
            None => match self.expr_ty(f, obj, depth + 1) {
                Ty::Class(c) | Ty::Meta(c) => c,
                _ => return None,
            },
        };
        let (ff, b) = self.method_def(&c, a)?;
        Some((ff, b, Some(c)))
    }

    /// The `def` of method `m` that an instance of `c` runs.
    fn method_def(&self, c: &Sym, m: &str) -> Option<(Rc<PyFile>, usize)> {
        let o = self.owner(c, m, 0)?;
        let (f, byte) = self.class_def(&o)?;
        let b = Self::class_body(&f, byte)
            .into_iter()
            .map(unwrap_def)
            .rfind(|d| {
                d.kind() == "function_definition"
                    && d.child_by_field_name("name")
                        .is_some_and(|n| text(n, &f.src) == m)
                    && !is_overload(*d, &f.src)
            })?
            .start_byte();
        Some((f, b))
    }

    /// The class a decorated function's name holds: what its outermost decorator
    /// returns (`@click.command()` → `Command`: the result of the `Callable` it
    /// returns; `cls=X` picks `X`). None when that is not one known class.
    fn deco_ty(&self, f: &PyFile, d: Node, depth: usize) -> Option<Ty> {
        let w = whole_def(d);
        if w == d || depth > DEPTH {
            return None;
        }
        let mut c = w.walk();
        let deco = w.named_children(&mut c).find(|x| x.kind() == "decorator")?;
        let e = deco.named_child(0)?;
        let (func, called) = if e.kind() == "call" {
            (e.child_by_field_name("function")?, true)
        } else {
            (e, false)
        };
        if called && let Some(args) = e.child_by_field_name("arguments") {
            let mut k = args.walk();
            let mut pos = 0;
            for a in args.named_children(&mut k) {
                let v = if a.kind() == "keyword_argument" {
                    if a.child_by_field_name("name")
                        .is_none_or(|n| text(n, &f.src) != "cls")
                    {
                        continue;
                    }
                    a.child_by_field_name("value")
                } else {
                    pos += 1;
                    (pos == 2).then_some(a)
                };
                if let Some(v) = v
                    && let Some(s) = self.expr_sym(f, v).filter(|s| self.is_class(s))
                {
                    return Some(Ty::Class(s));
                }
            }
        }
        let (ff, byte, slf) = self.callee(f, func, depth + 1)?;
        let def = node_at(&ff, byte, "function_definition")?;
        let r = def.child_by_field_name("return_type")?;
        let at = r;
        let mut found: Vec<Sym> = Vec::new();
        for part in split_top(string_text(text(r, &ff.src).trim()), '|') {
            let part = part.trim();
            let call_result = generic(part)
                .filter(|(g, _)| *g == "Callable")
                .and_then(|(_, args)| args.last().map(|x| x.to_string()));
            let texts: Vec<String> = match (&call_result, called) {
                (Some(r), true) => split_top(r, '|').into_iter().map(str::to_string).collect(),
                (None, false) => vec![part.to_string()],
                _ => continue,
            };
            for t in texts {
                if let Ty::Class(c) = self.type_text_ty(&ff, at, &t, slf.as_ref(), depth + 1)
                    && !found.contains(&c)
                {
                    found.push(c);
                }
            }
        }
        match &found[..] {
            [one] => Some(Ty::Class(one.clone())),
            _ => None,
        }
    }

    /// The class of what calling a value of class `t` gives: a `type[C]` makes a `C`.
    fn called(&self, t: Ty) -> Ty {
        match t {
            Ty::Meta(c) => Ty::Class(c),
            Ty::Class(c) => self.method_ret(&c, "__call__"),
            t => t,
        }
    }

    /// The type text of what `e` holds, where it is written: (file, a node there to
    /// resolve names from, text, the class of `Self`).
    fn ann_text(
        &self,
        f: &PyFile,
        e: Node,
        depth: usize,
    ) -> Option<(Rc<PyFile>, usize, String, Option<Sym>)> {
        if depth > DEPTH {
            return None;
        }
        let src = &f.src;
        let here = self.file(&f.path)?;
        match e.kind() {
            "parenthesized_expression" | "await" => self.ann_text(f, e.named_child(0)?, depth + 1),
            "call" => {
                let func = e.child_by_field_name("function")?;
                let ft = text(func, src);
                // `enumerate(xs)`, `sorted(xs)`, `d.items()` and the like.
                let arg0 = e
                    .child_by_field_name("arguments")
                    .and_then(|a| a.named_child(0));
                if let Some(a0) = arg0
                    && matches!(
                        ft,
                        "sorted" | "reversed" | "list" | "tuple" | "set" | "iter" | "enumerate"
                    )
                {
                    let (ff, b, t, slf) = self.ann_text(f, a0, depth + 1)?;
                    let el = elem_text(&t)?;
                    let t = match ft {
                        "enumerate" => format!("tuple[int, {el}]"),
                        "list" | "sorted" | "reversed" | "iter" => format!("list[{el}]"),
                        _ => format!("tuple[{el}, ...]"),
                    };
                    return Some((ff, b, t, slf));
                }
                if func.kind() == "attribute"
                    && let Some(m) = func.child_by_field_name("attribute").map(|a| text(a, src))
                    && matches!(m, "items" | "values" | "keys")
                {
                    let (ff, b, t, slf) =
                        self.ann_text(f, func.child_by_field_name("object")?, depth + 1)?;
                    let (g, args) = generic(&t)?;
                    if !MAPPINGS.contains(&g) || args.len() < 2 {
                        return None;
                    }
                    let t = match m {
                        "items" => format!("list[tuple[{}, {}]]", args[0], args[1]),
                        "values" => format!("list[{}]", args[1]),
                        _ => format!("list[{}]", args[0]),
                    };
                    return Some((ff, b, t, slf));
                }
                let (ff, byte, slf) = self.callee(f, func, depth + 1)?;
                let r = node_at(&ff, byte, "function_definition")?
                    .child_by_field_name("return_type")?;
                let (b, t) = (r.start_byte(), text(r, &ff.src).to_string());
                Some((ff, b, t, slf))
            }
            "attribute" => {
                let obj = e.child_by_field_name("object")?;
                let a = text(e.child_by_field_name("attribute")?, src);
                let c = match self.expr_sym(f, obj).filter(|s| self.is_class(s)) {
                    Some(c) => c,
                    None => match self.expr_ty(f, obj, depth + 1) {
                        Ty::Class(c) | Ty::Meta(c) => c,
                        _ => return None,
                    },
                };
                self.field_ann(&c, a)
            }
            "identifier" => {
                let nm = text(e, src);
                match self.resolve(f, e, nm) {
                    Res::Local(byte) => {
                        let scope = scope_at(e, byte)?;
                        if let Some(ps) = scope.child_by_field_name("parameters")
                            && let Some((_, ann)) =
                                params(ps).into_iter().find(|(i, _)| text(*i, src) == nm)
                        {
                            let a = ann?;
                            return Some((here, a.start_byte(), text(a, src).to_string(), None));
                        }
                        let mut ids = scope_binds(scope, nm, src);
                        ids.sort_by_key(|i| (i.start_byte() > e.start_byte(), i.start_byte()));
                        ids.into_iter().find_map(|id| {
                            let p = id.parent()?;
                            if p.kind() != "assignment" || p.child_by_field_name("left") != Some(id)
                            {
                                return None;
                            }
                            match p.child_by_field_name("type") {
                                Some(t) => Some((
                                    here.clone(),
                                    t.start_byte(),
                                    text(t, src).to_string(),
                                    None,
                                )),
                                None => {
                                    self.ann_text(f, p.child_by_field_name("right")?, depth + 1)
                                }
                            }
                        })
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// The written type of attribute `a` of class `c` (through its bases): a class
    /// level `a: T`, a `self.a: T = …` in a method, a property's return type.
    fn field_ann(&self, c: &Sym, a: &str) -> Option<(Rc<PyFile>, usize, String, Option<Sym>)> {
        let mut order = vec![c.clone()];
        let mut i = 0;
        while i < order.len() && order.len() < 32 {
            for b in self.bases(&order[i]) {
                if !order.contains(&b) {
                    order.push(b);
                }
            }
            i += 1;
        }
        for k in &order {
            let (f, byte) = self.class_def(k)?;
            let src = &f.src;
            let mut hit: Option<(usize, String)> = None;
            let cls = node_at(&f, byte, "class_definition")?;
            let mut stack: Vec<Node> = cls.child_by_field_name("body").into_iter().collect();
            while let Some(n) = stack.pop() {
                if hit.is_some() {
                    break;
                }
                match n.kind() {
                    "class_definition" | "lambda" => continue,
                    "function_definition"
                        if n.child_by_field_name("name")
                            .is_some_and(|x| text(x, src) == a)
                            && decorator_names(n, src)
                                .iter()
                                .any(|x| x == "property" || x == "cached_property") =>
                    {
                        if let Some(r) = n.child_by_field_name("return_type") {
                            hit = Some((r.start_byte(), text(r, src).to_string()));
                        }
                        continue;
                    }
                    "assignment" => {
                        if let (Some(l), Some(t)) =
                            (n.child_by_field_name("left"), n.child_by_field_name("type"))
                        {
                            let named = match l.kind() {
                                "identifier" => text(l, src) == a,
                                "attribute" => {
                                    l.child_by_field_name("attribute")
                                        .is_some_and(|x| text(x, src) == a)
                                        && l.child_by_field_name("object")
                                            .is_some_and(|o| text(o, src) == "self")
                                }
                                _ => false,
                            };
                            if named {
                                hit = Some((t.start_byte(), text(t, src).to_string()));
                            }
                        }
                    }
                    _ => {}
                }
                let mut w = n.walk();
                stack.extend(n.named_children(&mut w));
            }
            if let Some((b, t)) = hit {
                return Some((f.clone(), b, t, Some(c.clone())));
            }
        }
        None
    }

    /// The class the target of a `for` (or a comprehension's `for`) gets: the element
    /// type of what it walks, item `i` of it when the target is a tuple.
    fn loop_ty(&self, f: &PyFile, iter: Node, item: Option<usize>, depth: usize) -> Ty {
        let Some((ff, b, t, slf)) = self.ann_text(f, iter, depth + 1) else {
            return Ty::Unknown;
        };
        let Some(mut el) = elem_text(&t) else {
            return Ty::Unknown;
        };
        let Some(at) = ff.tree.root_node().descendant_for_byte_range(b, b) else {
            return Ty::Unknown;
        };
        if let Some(i) = item {
            match tuple_item(&el, i) {
                Some(x) => el = x,
                // `for text, style, control in segments`: field `i` of a NamedTuple.
                None => {
                    return match self.type_text_ty(&ff, at, &el, slf.as_ref(), depth + 1) {
                        Ty::Class(c) => self.namedtuple_item(&c, i),
                        _ => Ty::Unknown,
                    };
                }
            }
        }
        self.type_text_ty(&ff, at, &el, slf.as_ref(), depth + 1)
    }

    /// Field `i` of NamedTuple class `c`, by its annotation: what item `i` of an unpacked
    /// `c` is. rich's `Segment(NamedTuple)` has `text: str`, `style: Optional[Style]`,
    /// `control: …`; `Console._render_buffer` calls `style.render(…)` on item 1
    /// (2026-12-08).
    fn namedtuple_item(&self, c: &Sym, i: usize) -> Ty {
        let Some((f, byte)) = self.class_def(c) else {
            return Ty::Unknown;
        };
        let named = node_at(&f, byte, "class_definition")
            .and_then(|cd| cd.child_by_field_name("superclasses"))
            .is_some_and(|s| text(s, &f.src).contains("NamedTuple"));
        if !named {
            return Ty::Unknown;
        }
        let mut fields = Vec::new();
        for st in Self::class_body(&f, byte) {
            if st.kind() != "expression_statement" {
                continue;
            }
            let Some(a) = st.named_child(0).filter(|a| a.kind() == "assignment") else {
                continue;
            };
            if let Some(ty) = a.child_by_field_name("type") {
                fields.push(ty);
            }
        }
        match fields.get(i) {
            Some(ty) => self.type_ty(&f, *ty, Some(c)),
            None => Ty::Unknown,
        }
    }

    /// The class of method `m` of class `c` (through its bases): its return type.
    fn method_ret(&self, c: &Sym, m: &str) -> Ty {
        let Some(o) = self.owner(c, m, 0) else {
            return Ty::Unknown;
        };
        let Some((f, byte)) = self.class_def(&o) else {
            return Ty::Unknown;
        };
        let d = Self::class_body(&f, byte)
            .into_iter()
            .map(unwrap_def)
            .find(|d| {
                d.kind() == "function_definition"
                    && d.child_by_field_name("name")
                        .is_some_and(|n| text(n, &f.src) == m)
            });
        match d {
            Some(d) => self.ret_ty(&f, d.start_byte(), Some(c)),
            None => Ty::Unknown,
        }
    }

    /// The class of the value of expression `v`.
    fn value_ty(&self, f: &PyFile, v: Node, depth: usize) -> Ty {
        if depth > DEPTH {
            return Ty::Unknown;
        }
        let src = &f.src;
        match v.kind() {
            "string"
            | "concatenated_string"
            | "integer"
            | "float"
            | "list"
            | "dictionary"
            | "set"
            | "tuple"
            | "true"
            | "false"
            | "none"
            | "comparison_operator"
            | "not_operator"
            | "list_comprehension"
            | "set_comprehension"
            | "dictionary_comprehension"
            | "generator_expression"
            | "lambda" => Ty::Foreign,
            "parenthesized_expression" | "await" => v
                .named_child(0)
                .map_or(Ty::Unknown, |x| self.value_ty(f, x, depth + 1)),
            "conditional_expression" => v
                .named_child(0)
                .map_or(Ty::Unknown, |x| self.value_ty(f, x, depth + 1)),
            "identifier" | "attribute" => self.expr_ty(f, v, depth + 1),
            "call" => {
                let Some(func) = v.child_by_field_name("function") else {
                    return Ty::Unknown;
                };
                let ft = text(func, src);
                if (ft == "cast" || ft.ends_with(".cast"))
                    && let Some(a) = v
                        .child_by_field_name("arguments")
                        .and_then(|a| a.named_child(0))
                {
                    return self.type_ty(f, a, None);
                }
                if let Some(s) = self.expr_sym(f, func) {
                    if self.is_class(&s) {
                        return Ty::Class(s);
                    }
                    if let Some((ff, byte)) = self.fn_def(&s) {
                        return self.ret_ty(&ff, byte, None);
                    }
                    return Ty::Unknown;
                }
                match func.kind() {
                    "identifier" => {
                        if let Some((first, cls, Kind::Class)) = self.method_self(f, func)
                            && first == ft
                        {
                            return Ty::Class(cls);
                        }
                        match self.resolve(f, func, ft) {
                            Res::Global | Res::External => Ty::Foreign,
                            Res::Local(_) => self.called(self.expr_ty(f, func, depth + 1)),
                            _ => Ty::Unknown,
                        }
                    }
                    "attribute" => {
                        let (Some(obj), Some(a)) = (
                            func.child_by_field_name("object"),
                            func.child_by_field_name("attribute"),
                        ) else {
                            return Ty::Unknown;
                        };
                        let a = text(a, src);
                        // A class method on the class itself (`Context.from_x()`).
                        if let Some(s) = self.expr_sym(f, obj).filter(|s| self.is_class(s)) {
                            return self.method_ret(&s, a);
                        }
                        match self.expr_ty(f, obj, depth + 1) {
                            Ty::Class(c) | Ty::Meta(c) => {
                                if self.method_def(&c, a).is_some() {
                                    self.method_ret(&c, a)
                                } else {
                                    // A field that holds a class (`self.context_class(…)`).
                                    self.called(self.field_ty(&c, a, depth + 1))
                                }
                            }
                            Ty::Foreign => Ty::Foreign,
                            Ty::Unknown => Ty::Unknown,
                        }
                    }
                    _ => Ty::Unknown,
                }
            }
            _ => Ty::Unknown,
        }
    }

    /// The symbol of the `class` node `c`: module level by name, else by place.
    fn class_sym(&self, f: &PyFile, c: Node) -> Option<Sym> {
        let name = text(c.child_by_field_name("name")?, &f.src);
        let top = Sym::Top(f.path.clone(), name.to_string());
        if ancestor(c, &["function_definition", "class_definition"]).is_none()
            && self
                .class_def(&top)
                .is_some_and(|(_, b)| b == c.start_byte())
        {
            return Some(top);
        }
        Some(Sym::Nested(f.path.clone(), c.start_byte()))
    }

    /// The enclosing method of `n` (also through nested functions and lambdas, which
    /// see its first parameter): (first parameter, class, kind).
    fn method_self(&self, f: &PyFile, n: Node) -> Option<(String, Sym, Kind)> {
        let src = &f.src;
        let mut cur = n.parent();
        while let Some(p) = cur {
            if p.kind() == "function_definition"
                && let Some(c) = whole_def(p)
                    .parent()
                    .filter(|b| b.kind() == "block")
                    .and_then(|b| b.parent())
                    .filter(|c| c.kind() == "class_definition")
            {
                let sym = self.class_sym(f, c)?;
                let first = params(p.child_by_field_name("parameters")?)
                    .first()
                    .map(|x| text(x.0, src).to_string())?;
                return Some((first, sym, method_kind(p, src)));
            }
            cur = p.parent();
        }
        None
    }

    /// The class of an instance expression.
    fn expr_ty(&self, f: &PyFile, e: Node, depth: usize) -> Ty {
        if depth > DEPTH {
            return Ty::Unknown;
        }
        let src = &f.src;
        match e.kind() {
            "identifier" => {
                let nm = text(e, src);
                if let Some(t) = narrowed(self, f, e) {
                    return t;
                }
                match self.resolve(f, e, nm) {
                    Res::Local(byte) => {
                        let Some(scope) = scope_at(e, byte) else {
                            return Ty::Unknown;
                        };
                        if scope.kind() == "function_definition"
                            && let Some((first, cls, kind)) = self.method_self(f, e)
                            && first == nm
                            && self.first_param_of(f, scope, nm)
                        {
                            return match kind {
                                Kind::Static => Ty::Unknown,
                                Kind::Class => Ty::Meta(cls),
                                Kind::Instance => Ty::Class(cls),
                            };
                        }
                        self.local_ty(f, scope, nm, e, depth)
                    }
                    Res::Sym(s @ Sym::Top(..)) => {
                        if self.is_class(&s) {
                            Ty::Meta(s)
                        } else if let Some((ff, byte)) = self.fn_def(&s) {
                            node_at(&ff, byte, "function_definition")
                                .and_then(|d| self.deco_ty(&ff, d, depth + 1))
                                .unwrap_or(Ty::Unknown)
                        } else {
                            self.module_var_ty(&s, depth)
                        }
                    }
                    Res::Sym(Sym::Ns(_) | Sym::Nested(..)) => Ty::Unknown,
                    Res::External => Ty::Foreign,
                    Res::Global => Ty::Unknown,
                }
            }
            "attribute" => {
                let (Some(obj), Some(a)) = (
                    e.child_by_field_name("object"),
                    e.child_by_field_name("attribute"),
                ) else {
                    return Ty::Unknown;
                };
                let a = text(a, src);
                if let Some(s) = self.expr_sym(f, obj) {
                    return match s {
                        Sym::Ns(p) => match self.export_of(&p, a, 0) {
                            Some(v @ Sym::Top(..)) if !self.is_class(&v) => {
                                self.module_var_ty(&v, depth)
                            }
                            _ => Ty::Unknown,
                        },
                        // A class attribute (`Context.formatter_class`).
                        c if self.is_class(&c) => self.field_ty(&c, a, depth + 1),
                        _ => Ty::Unknown,
                    };
                }
                match self.expr_ty(f, obj, depth + 1) {
                    Ty::Class(c) | Ty::Meta(c) => self.field_ty(&c, a, depth + 1),
                    Ty::Foreign => Ty::Foreign,
                    Ty::Unknown => Ty::Unknown,
                }
            }
            _ => self.value_ty(f, e, depth + 1),
        }
    }

    /// `nm` is the first parameter of the function `scope`.
    fn first_param_of(&self, f: &PyFile, scope: Node, nm: &str) -> bool {
        scope
            .child_by_field_name("parameters")
            .and_then(|ps| params(ps).first().map(|x| text(x.0, &f.src) == nm))
            .unwrap_or(false)
    }

    /// The class of local `nm` of `scope` at `at`: its annotation, or the value of its
    /// first binding that has a known class (bindings before `at` first).
    fn local_ty(&self, f: &PyFile, scope: Node, nm: &str, at: Node, depth: usize) -> Ty {
        let src = &f.src;
        if let Some(ps) = scope.child_by_field_name("parameters")
            && let Some((_, ann)) = params(ps).into_iter().find(|(i, _)| text(*i, src) == nm)
        {
            if let Some(a) = ann {
                return self.type_ty(f, a, None);
            }
            if scope.kind() == "function_definition" {
                let i = params(scope.child_by_field_name("parameters").unwrap_or(scope))
                    .iter()
                    .position(|(x, _)| text(*x, src) == nm);
                if let Some(t) = i.and_then(|i| self.passed_ty(f, scope, i, depth)) {
                    return t;
                }
                if let Some(t) = i.and_then(|i| self.inherited_param_ty(f, scope, i)) {
                    return t;
                }
                return self.fixture_ty(&f.path, nm, depth);
            }
            return Ty::Unknown;
        }
        let mut ids = scope_binds(scope, nm, src);
        ids.sort_by_key(|i| (i.start_byte() > at.start_byte(), i.start_byte()));
        let mut foreign = false;
        for id in ids {
            match self.decl_ty(f, id, depth) {
                t @ (Ty::Class(_) | Ty::Meta(_)) => return t,
                Ty::Foreign => foreign = true,
                Ty::Unknown => {}
            }
        }
        if foreign { Ty::Foreign } else { Ty::Unknown }
    }

    /// The class a decorator passes as parameter `i` of the function `d`: a decorator
    /// whose parameter is written `Callable[Concatenate[C, P], R]` (`@pass_context`)
    /// or `Callable[[C, …], R]` calls it with a `C` first.
    fn passed_ty(&self, f: &PyFile, d: Node, i: usize, depth: usize) -> Option<Ty> {
        let w = whole_def(d);
        if w == d || depth > DEPTH {
            return None;
        }
        let mut c = w.walk();
        let decos: Vec<Node> = w
            .named_children(&mut c)
            .filter(|x| x.kind() == "decorator")
            .collect();
        for deco in decos {
            let Some(e) = deco
                .named_child(0)
                .filter(|e| matches!(e.kind(), "identifier" | "attribute"))
            else {
                continue;
            };
            let Some((ff, byte, slf)) = self.callee(f, e, depth + 1) else {
                continue;
            };
            let Some(ann) = node_at(&ff, byte, "function_definition")
                .and_then(|x| x.child_by_field_name("parameters"))
                .and_then(|ps| params(ps).first().and_then(|p| p.1))
            else {
                continue;
            };
            let Some((g, args)) = generic(text(ann, &ff.src)) else {
                continue;
            };
            if g != "Callable" {
                continue;
            }
            let Some(first) = args.first() else { continue };
            let items: Vec<String> = if let Some(inner) = first.strip_prefix('[') {
                split_top(inner.trim_end_matches(']'), ',')
                    .into_iter()
                    .map(|x| x.trim().to_string())
                    .collect()
            } else if let Some(("Concatenate", xs)) = generic(first) {
                xs[..xs.len().saturating_sub(1)]
                    .iter()
                    .map(|x| x.to_string())
                    .collect()
            } else {
                continue;
            };
            let Some(t) = items.get(i) else { continue };
            if let ty @ Ty::Class(_) = self.type_text_ty(&ff, ann, t, slf.as_ref(), depth + 1) {
                return Some(ty);
            }
        }
        None
    }

    /// The class parameter `i` of method `d` has in the method it overrides (an
    /// unannotated override takes its base's annotation).
    fn inherited_param_ty(&self, f: &PyFile, d: Node, i: usize) -> Option<Ty> {
        let name = d.child_by_field_name("name")?;
        let (_, c, _) = self.method_self(f, name)?;
        let m = text(name, &f.src);
        for b in self.bases(&c) {
            let Some((ff, byte)) = self.method_def(&b, m) else {
                continue;
            };
            let ann = node_at(&ff, byte, "function_definition")
                .and_then(|x| x.child_by_field_name("parameters"))
                .and_then(|ps| params(ps).get(i).and_then(|p| p.1))?;
            return match self.type_ty(&ff, ann, Some(&b)) {
                t @ (Ty::Class(_) | Ty::Meta(_)) => Some(t),
                _ => None,
            };
        }
        None
    }

    /// The class of the value a binding identifier gets.
    fn decl_ty(&self, f: &PyFile, id: Node, depth: usize) -> Ty {
        let Some(p) = id.parent() else {
            return Ty::Unknown;
        };
        match p.kind() {
            "assignment" if p.child_by_field_name("left") == Some(id) => {
                if let Some(t) = p.child_by_field_name("type") {
                    return self.type_ty(f, t, None);
                }
                p.child_by_field_name("right")
                    .map_or(Ty::Unknown, |r| self.value_ty(f, r, depth + 1))
            }
            "named_expression" => p
                .child_by_field_name("value")
                .map_or(Ty::Unknown, |v| self.value_ty(f, v, depth + 1)),
            "as_pattern_target" => {
                // `with x as y`: what `x.__enter__()` returns, else `x` itself.
                let v = p
                    .parent()
                    .and_then(|a| a.named_child(0))
                    .map_or(Ty::Unknown, |v| self.value_ty(f, v, depth + 1));
                match &v {
                    Ty::Class(c) if self.method_def(c, "__enter__").is_some() => {
                        match self.method_ret(c, "__enter__") {
                            Ty::Unknown => v,
                            t => t,
                        }
                    }
                    _ => v,
                }
            }
            "function_definition" => {
                self.deco_ty(f, p, depth + 1)
                    .unwrap_or(if whole_def(p) == p {
                        Ty::Foreign
                    } else {
                        Ty::Unknown
                    })
            }
            "lambda" => Ty::Foreign,
            "class_definition" => self.class_sym(f, p).map_or(Ty::Unknown, Ty::Meta),
            "for_statement" | "for_in_clause" if p.child_by_field_name("left") == Some(id) => p
                .child_by_field_name("right")
                .map_or(Ty::Unknown, |r| self.loop_ty(f, r, None, depth + 1)),
            "pattern_list" | "tuple_pattern" => {
                let Some(l) = p.parent().filter(|l| {
                    matches!(l.kind(), "for_statement" | "for_in_clause" | "assignment")
                        && l.child_by_field_name("left") == Some(p)
                }) else {
                    return Ty::Unknown;
                };
                let mut k = p.walk();
                let Some(i) = p.named_children(&mut k).position(|x| x == id) else {
                    return Ty::Unknown;
                };
                let Some(r) = l.child_by_field_name("right") else {
                    return Ty::Unknown;
                };
                if l.kind() == "assignment" {
                    // `name, cmd, args = self.resolve_command(…)`: item `i` of the tuple.
                    let Some((ff, b, t, slf)) = self.ann_text(f, r, depth + 1) else {
                        return Ty::Unknown;
                    };
                    let Some(at) = ff.tree.root_node().descendant_for_byte_range(b, b) else {
                        return Ty::Unknown;
                    };
                    return match tuple_item(&t, i) {
                        Some(el) => self.type_text_ty(&ff, at, &el, slf.as_ref(), depth + 1),
                        // `text, style, control = segment`: field `i` of a NamedTuple.
                        None => match self.type_text_ty(&ff, at, &t, slf.as_ref(), depth + 1) {
                            Ty::Class(c) => self.namedtuple_item(&c, i),
                            _ => Ty::Unknown,
                        },
                    };
                }
                self.loop_ty(f, r, Some(i), depth + 1)
            }
            _ => Ty::Unknown,
        }
    }

    /// The class of module variable `s` (its annotation, else its value).
    fn module_var_ty(&self, s: &Sym, depth: usize) -> Ty {
        let Sym::Top(p, n) = s else {
            return Ty::Unknown;
        };
        let Some(f) = self.file(p) else {
            return Ty::Unknown;
        };
        let mut stmts = Vec::new();
        flat_stmts(f.tree.root_node(), &mut stmts);
        for st in stmts {
            if st.kind() != "expression_statement" {
                continue;
            }
            let Some(a) = st.named_child(0).filter(|a| a.kind() == "assignment") else {
                continue;
            };
            let Some(l) = a
                .child_by_field_name("left")
                .filter(|l| text(*l, &f.src) == n)
            else {
                continue;
            };
            let _ = l;
            if let Some(t) = a.child_by_field_name("type") {
                return self.type_ty(&f, t, None);
            }
            if let Some(r) = a.child_by_field_name("right") {
                return self.value_ty(&f, r, depth + 1);
            }
        }
        Ty::Unknown
    }

    /// The class of attribute `a` of an instance of `c`: a class-level annotation or
    /// value, a `self.a` assignment in a method, a `@property` return type; through
    /// the bases.
    fn field_ty(&self, c: &Sym, a: &str, depth: usize) -> Ty {
        let key = (c.clone(), a.to_string());
        if let Some(t) = self.fields.borrow().get(&key) {
            return t.clone();
        }
        self.fields.borrow_mut().insert(key.clone(), Ty::Unknown);
        let t = self.field_ty_of(c, a, depth);
        self.fields.borrow_mut().insert(key, t.clone());
        t
    }

    fn field_ty_of(&self, c: &Sym, a: &str, depth: usize) -> Ty {
        if depth > DEPTH {
            return Ty::Unknown;
        }
        let mut order = vec![c.clone()];
        let mut i = 0;
        while i < order.len() && order.len() < 32 {
            for b in self.bases(&order[i]) {
                if !order.contains(&b) {
                    order.push(b);
                }
            }
            i += 1;
        }
        for k in &order {
            let Some((f, byte)) = self.class_def(k) else {
                continue;
            };
            let src = &f.src;
            let body = Self::class_body(&f, byte);
            let mut found = Ty::Unknown;
            // Class level, then properties, then `self.a = …` in the methods.
            for st in &body {
                let d = unwrap_def(*st);
                match d.kind() {
                    "expression_statement" => {
                        if let Some(asg) = d.named_child(0).filter(|x| x.kind() == "assignment")
                            && asg
                                .child_by_field_name("left")
                                .is_some_and(|l| text(l, src) == a)
                        {
                            let t = match asg.child_by_field_name("type") {
                                Some(t) => self.type_ty(&f, t, Some(c)),
                                None => asg
                                    .child_by_field_name("right")
                                    .map_or(Ty::Unknown, |r| self.value_ty(&f, r, depth + 1)),
                            };
                            if t != Ty::Unknown {
                                return t;
                            }
                        }
                    }
                    "function_definition"
                        if d.child_by_field_name("name")
                            .is_some_and(|n| text(n, src) == a)
                            && decorator_names(d, src)
                                .iter()
                                .any(|x| x == "property" || x == "cached_property") =>
                    {
                        let t = self.ret_ty(&f, d.start_byte(), Some(c));
                        if t != Ty::Unknown {
                            return t;
                        }
                    }
                    _ => {}
                }
            }
            for st in &body {
                let d = unwrap_def(*st);
                if d.kind() != "function_definition" {
                    continue;
                }
                let Some(slf) = d
                    .child_by_field_name("parameters")
                    .and_then(|ps| params(ps).first().map(|x| text(x.0, src).to_string()))
                else {
                    continue;
                };
                let mut stack: Vec<Node> = d.child_by_field_name("body").into_iter().collect();
                while let Some(n) = stack.pop() {
                    if matches!(
                        n.kind(),
                        "function_definition" | "class_definition" | "lambda"
                    ) {
                        continue;
                    }
                    if n.kind() == "assignment"
                        && let Some(l) = n.child_by_field_name("left")
                        && l.kind() == "attribute"
                        && l.child_by_field_name("object")
                            .is_some_and(|o| text(o, src) == slf)
                        && l.child_by_field_name("attribute")
                            .is_some_and(|x| text(x, src) == a)
                    {
                        let t = match n.child_by_field_name("type") {
                            Some(t) => self.type_ty(&f, t, Some(c)),
                            None => n
                                .child_by_field_name("right")
                                .map_or(Ty::Unknown, |r| self.value_ty(&f, r, depth + 1)),
                        };
                        match t {
                            Ty::Class(_) | Ty::Meta(_) => return t,
                            Ty::Foreign => found = Ty::Foreign,
                            Ty::Unknown => {}
                        }
                    }
                    let mut w = n.walk();
                    stack.extend(n.named_children(&mut w));
                }
            }
            if found != Ty::Unknown {
                return found;
            }
        }
        Ty::Unknown
    }

    /// The pytest fixture `name` a function in `from` gets: a fixture `def` in the same
    /// file, else in a `conftest.py` of its directory or one above. (path, start byte
    /// of its name).
    fn fixture_def(&self, from: &str, name: &str) -> Option<(String, usize)> {
        let key = (from.to_string(), name.to_string());
        if let Some(v) = self.fixtures.borrow().get(&key) {
            return v.clone();
        }
        let mut files = vec![from.to_string()];
        let mut d = parent_dir(from).to_string();
        loop {
            files.push(join(&d, "conftest.py"));
            if d.is_empty() {
                break;
            }
            d = parent_dir(&d).to_string();
        }
        let v = files.into_iter().find_map(|p| {
            let f = self.file(&p)?;
            let mut stmts = Vec::new();
            flat_stmts(f.tree.root_node(), &mut stmts);
            stmts.into_iter().map(unwrap_def).find_map(|d| {
                let n = d.child_by_field_name("name")?;
                (d.kind() == "function_definition"
                    && text(n, &f.src) == name
                    && is_fixture(d, &f.src))
                .then(|| (p.clone(), n.start_byte()))
            })
        });
        self.fixtures.borrow_mut().insert(key, v.clone());
        v
    }

    /// The class of fixture `name`'s value: its return type, else what it returns or
    /// yields.
    fn fixture_ty(&self, from: &str, name: &str, depth: usize) -> Ty {
        let Some((p, byte)) = self.fixture_def(from, name) else {
            return Ty::Unknown;
        };
        let Some(f) = self.file(&p) else {
            return Ty::Unknown;
        };
        let Some(d) = f
            .tree
            .root_node()
            .descendant_for_byte_range(byte, byte)
            .and_then(|n| n.parent())
            .filter(|d| d.kind() == "function_definition")
        else {
            return Ty::Unknown;
        };
        if let Some(r) = d.child_by_field_name("return_type") {
            return self.type_ty(&f, r, None);
        }
        let mut stack: Vec<Node> = d.child_by_field_name("body").into_iter().collect();
        while let Some(n) = stack.pop() {
            if matches!(
                n.kind(),
                "function_definition" | "class_definition" | "lambda"
            ) {
                continue;
            }
            if matches!(n.kind(), "return_statement" | "yield")
                && let Some(v) = n.named_child(0)
            {
                let t = self.value_ty(&f, v, depth + 1);
                if t != Ty::Unknown {
                    return t;
                }
            }
            let mut w = n.walk();
            stack.extend(n.named_children(&mut w));
        }
        Ty::Unknown
    }

    /// The verdict for `obj.m` with `t` a method.
    fn receiver(&self, f: &PyFile, obj: Node, t: &Target) -> Verdict {
        let src = &f.src;
        // `super().m`: the next class after the enclosing one that defines `m`.
        if obj.kind() == "call"
            && obj
                .child_by_field_name("function")
                .is_some_and(|x| text(x, src) == "super")
        {
            let Some((_, d, _)) = self.method_self(f, obj) else {
                return Verdict::Possible;
            };
            let next = self
                .bases(&d)
                .iter()
                .find_map(|b| self.owner(b, &t.name, 0));
            return match (next, &t.class) {
                (Some(o), Some(c)) if o == *c => Verdict::This,
                _ => Verdict::Other,
            };
        }
        // The class object itself (`Context.m`, `cls.m` is an instance below).
        if let Some(s) = self.expr_sym(f, obj) {
            return if self.is_class(&s) {
                self.reaches(&s, t)
            } else if let Sym::Top(..) = s {
                match self.module_var_ty(&s, 0) {
                    Ty::Class(c) | Ty::Meta(c) => self.reaches(&c, t),
                    Ty::Foreign => Verdict::Other,
                    Ty::Unknown => Verdict::Possible,
                }
            } else {
                Verdict::Other
            };
        }
        match self.expr_ty(f, obj, 0) {
            Ty::Class(c) | Ty::Meta(c) => self.reaches(&c, t),
            Ty::Foreign => Verdict::Other,
            Ty::Unknown => Verdict::Possible,
        }
    }
}

/// The node of `kind` that starts at `byte` in `f`.
fn node_at<'t>(f: &'t PyFile, byte: usize, kind: &str) -> Option<Node<'t>> {
    let mut n = f.tree.root_node().descendant_for_byte_range(byte, byte)?;
    loop {
        if n.kind() == kind && n.start_byte() == byte {
            return Some(n);
        }
        n = n.parent()?;
    }
}

/// The scope ancestor of `n` that starts at `byte`.
fn scope_at(n: Node, byte: usize) -> Option<Node> {
    let mut c = n.parent();
    while let Some(p) = c {
        if p.start_byte() == byte
            && (matches!(
                p.kind(),
                "function_definition" | "lambda" | "class_definition"
            ) || COMPREHENSIONS.contains(&p.kind()))
        {
            return Some(p);
        }
        c = p.parent();
    }
    None
}

/// `isinstance(x, C)` in the condition of an `if` / `elif` / `and` around `obj`, or
/// `if not isinstance(x, C): raise` / `return` before it in an enclosing block.
fn narrowed(cx: &Cx, f: &PyFile, obj: Node) -> Option<Ty> {
    let src = &f.src;
    let name = text(obj, src);
    let check = |cond: Node, negated: bool| -> Option<Ty> {
        let mut stack = vec![cond];
        while let Some(c) = stack.pop() {
            match c.kind() {
                "parenthesized_expression" => stack.extend(c.named_child(0)),
                "boolean_operator"
                    if c.child_by_field_name("operator")
                        .is_some_and(|o| text(o, src) == "and")
                        && !negated =>
                {
                    stack.extend(c.child_by_field_name("left"));
                    stack.extend(c.child_by_field_name("right"));
                }
                "not_operator" if negated => stack.extend(c.child_by_field_name("argument")),
                "call" if !negated || c.parent().is_some_and(|p| p.kind() == "not_operator") => {
                    let func = c.child_by_field_name("function")?;
                    let args = c.child_by_field_name("arguments")?;
                    if text(func, src) == "isinstance"
                        && args.named_child(0).is_some_and(|a| text(a, src) == name)
                        && let Some(cls) = args.named_child(1)
                        && matches!(cls.kind(), "identifier" | "attribute")
                        && let Some(s) = cx.expr_sym(f, cls).filter(|s| cx.is_class(s))
                    {
                        return Some(Ty::Class(s));
                    }
                }
                _ => {}
            }
        }
        None
    };
    let mut prev = obj;
    let mut cur = obj.parent();
    while let Some(p) = cur {
        match p.kind() {
            "function_definition" | "class_definition" => break,
            "if_statement" | "elif_clause"
                if p.child_by_field_name("consequence") == Some(prev) =>
            {
                if let Some(t) = p
                    .child_by_field_name("condition")
                    .and_then(|c| check(c, false))
                {
                    return Some(t);
                }
            }
            "boolean_operator" if p.child_by_field_name("right") == Some(prev) => {
                if let Some(t) = p.child_by_field_name("left").and_then(|c| check(c, false)) {
                    return Some(t);
                }
            }
            "block" | "module" => {
                let mut s = prev.prev_named_sibling();
                while let Some(x) = s {
                    if x.kind() == "if_statement"
                        && x.child_by_field_name("alternative").is_none()
                        && exits(x)
                        && let Some(t) = x
                            .child_by_field_name("condition")
                            .and_then(|c| check(c, true))
                    {
                        return Some(t);
                    }
                    s = x.prev_named_sibling();
                }
            }
            _ => {}
        }
        prev = p;
        cur = p.parent();
    }
    None
}

/// An `if` whose body ends in `return`, `raise`, `continue` or `break`.
fn exits(x: Node) -> bool {
    let Some(body) = x.child_by_field_name("consequence") else {
        return false;
    };
    let mut k = body.walk();
    body.named_children(&mut k)
        .filter(|c| c.kind() != "comment")
        .last()
        .is_some_and(|l| {
            matches!(
                l.kind(),
                "return_statement" | "raise_statement" | "continue_statement" | "break_statement"
            )
        })
}

/// The function at `--at`.
struct Target {
    def: Def,
    name: String,
    /// Start byte of the `def`'s name.
    name_byte: usize,
    /// A module-level function.
    sym: Option<Sym>,
    /// A nested function: the start byte of the function that defines it.
    local: Option<usize>,
    /// A method of a module-level class.
    class: Option<Sym>,
    member: bool,
    fixture: bool,
    /// A `@property`: reading the attribute runs it, so it is never a held value.
    property: bool,
}

fn find_target(f: &PyFile, name: &str, at_line: usize) -> Option<Target> {
    let src = &f.src;
    let mut defs = Vec::new();
    let mut stack = vec![f.tree.root_node()];
    while let Some(n) = stack.pop() {
        if n.kind() == "function_definition"
            && n.child_by_field_name("name")
                .is_some_and(|x| text(x, src) == name)
        {
            defs.push(n);
        }
        let mut c = n.walk();
        stack.extend(n.named_children(&mut c));
    }
    let row = at_line.checked_sub(1)?;
    let d = defs
        .iter()
        .copied()
        .find(|d| {
            let w = whole_def(*d);
            let nr = d
                .child_by_field_name("name")
                .map_or(0, |x| x.start_position().row);
            w.start_position().row <= row && row <= nr
        })
        .or_else(|| {
            defs.iter()
                .copied()
                .filter(|d| d.start_position().row <= row && row <= d.end_position().row)
                .min_by_key(|d| d.byte_range().len())
        })?;
    let nm = d.child_by_field_name("name")?;
    let whole = whole_def(d);
    let (mut sym, mut local, mut class, mut member, mut owner) = (None, None, None, false, None);
    let mut cur = whole.parent();
    while let Some(p) = cur {
        match p.kind() {
            "class_definition" => {
                member = cur != whole.parent() || true;
                let cname = p
                    .child_by_field_name("name")
                    .map(|x| text(x, src).to_string());
                owner = cname.clone();
                // A module-level class only (no function or class around it).
                let mut up = p.parent();
                let mut top = true;
                while let Some(u) = up {
                    if matches!(u.kind(), "function_definition" | "class_definition") {
                        top = false;
                        break;
                    }
                    up = u.parent();
                }
                if top {
                    class = cname.map(|c| Sym::Top(f.path.clone(), c));
                }
                break;
            }
            "function_definition" => {
                local = Some(p.start_byte());
                break;
            }
            "module" => {
                sym = Some(Sym::Top(f.path.clone(), name.to_string()));
                break;
            }
            _ => cur = p.parent(),
        }
    }
    let kind = method_kind(d, src);
    let def = Def {
        path: f.path.clone(),
        line: nm.start_position().row + 1,
        impl_type: owner,
        in_trait: false,
        trait_impl: None,
        has_self: member && kind != Kind::Static,
        free: !member,
        krate: String::new(),
        module: Vec::new(),
        first_row: whole.start_position().row,
        last_row: whole.end_position().row,
    };
    Some(Target {
        def,
        name: name.to_string(),
        name_byte: nm.start_byte(),
        sym,
        local,
        class,
        member,
        fixture: !member && is_fixture(d, src),
        property: decorator_names(d, src)
            .iter()
            .any(|x| x == "property" || x == "cached_property"),
    })
}

/// `id` (named `as_name`) is the name of a parameter (not its default value).
fn is_param(id: Node) -> bool {
    let Some(p) = id.parent() else { return false };
    match p.kind() {
        "parameters" | "lambda_parameters" | "typed_parameter" => true,
        "default_parameter" | "typed_default_parameter" => {
            p.child_by_field_name("name") == Some(id)
        }
        "list_splat_pattern" | "dictionary_splat_pattern" => p.parent().is_some_and(|g| {
            matches!(
                g.kind(),
                "parameters" | "lambda_parameters" | "typed_parameter"
            )
        }),
        _ => false,
    }
}

/// The verdict for one identifier named `as_name` (the target's name or an alias of
/// it), and whether it is an import.
fn occurrence(cx: &Cx, f: &PyFile, id: Node, t: &Target, as_name: &str) -> (Verdict, bool) {
    let src = &f.src;
    let Some(p) = id.parent() else {
        return (Verdict::Other, false);
    };
    if matches!(p.kind(), "function_definition" | "class_definition")
        && p.child_by_field_name("name") == Some(id)
    {
        return (Verdict::Other, false);
    }
    if p.kind() == "keyword_argument" && p.child_by_field_name("name") == Some(id) {
        return (Verdict::Other, false);
    }
    if is_param(id) {
        let this = t.fixture
            && cx.fixture_def(&f.path, as_name) == Some((t.def.path.clone(), t.name_byte));
        return (if this { Verdict::This } else { Verdict::Other }, false);
    }
    if p.kind() == "attribute" && p.child_by_field_name("attribute") == Some(id) {
        let Some(obj) = p.child_by_field_name("object") else {
            return (Verdict::Other, false);
        };
        if t.member {
            return (cx.receiver(f, obj, t), false);
        }
        if let Some(Sym::Ns(m)) = cx.expr_sym(f, obj)
            && cx.export_of(&m, as_name, 0) == t.sym
            && t.sym.is_some()
        {
            return (Verdict::This, false);
        }
        return (Verdict::Other, false);
    }
    if let Some(stmt) = ancestor(id, &["import_from_statement", "import_statement"]) {
        if stmt.kind() == "import_statement" || t.sym.is_none() {
            return (Verdict::Other, false);
        }
        let Some(module) = stmt.child_by_field_name("module_name") else {
            return (Verdict::Other, false);
        };
        if contains(module, id) {
            return (Verdict::Other, false);
        }
        let mut c = stmt.walk();
        for nm in stmt.children_by_field_name("name", &mut c) {
            if !contains(nm, id) {
                continue;
            }
            let orig = match nm.kind() {
                "aliased_import" => nm.child_by_field_name("name").map_or("", |x| text(x, src)),
                _ => text(nm, src),
            };
            if let Some(mp) = cx.import_module(f, module)
                && cx.export_of(&mp, orig, 0) == t.sym
            {
                return (Verdict::This, true);
            }
        }
        return (Verdict::Other, false);
    }
    if t.member {
        return (Verdict::Other, false);
    }
    match cx.resolve(f, id, as_name) {
        Res::Sym(s) if t.sym.as_ref() == Some(&s) => (Verdict::This, false),
        Res::Local(b) if t.local == Some(b) && as_name == t.name => (Verdict::This, false),
        _ => (Verdict::Other, false),
    }
}

/// The identifiers on 1-based `line` whose text is `name`.
fn ids_on_line<'t>(f: &'t PyFile, line: usize, name: &str) -> Vec<Node<'t>> {
    if line == 0 || name.is_empty() {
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
    let text_line = f.src.cut(start..).split('\n').next().unwrap_or("");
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
        if let Some(n) = f
            .tree
            .root_node()
            .descendant_for_byte_range(start + s, start + e)
            && n.start_byte() == start + s
            && n.end_byte() == start + e
            && n.kind() == "identifier"
        {
            out.push(n);
        }
    }
    out
}

/// `id` names the function as a value the line does not run: stored in an attribute
/// or a map entry (`self.callback = f`, `m[k] = f`), a class attribute (`f = g`), also
/// through `… if … else …`, `or` and `and`; or only compared (`x is f`, `x == f`).
fn stored_value(id: Node) -> bool {
    let mut expr = id
        .parent()
        .filter(|p| p.kind() == "attribute" && p.child_by_field_name("attribute") == Some(id))
        .unwrap_or(id);
    while let Some(p) = expr.parent() {
        match p.kind() {
            "parenthesized_expression" | "boolean_operator" => expr = p,
            "conditional_expression" if p.named_child(1) != Some(expr) => expr = p,
            "comparison_operator" => return true,
            _ => break,
        }
    }
    match expr.parent() {
        Some(a) if a.kind() == "assignment" && a.child_by_field_name("right") == Some(expr) => {
            a.child_by_field_name("left").is_some_and(|l| {
                matches!(l.kind(), "attribute" | "subscript")
                    || (l.kind() == "identifier"
                        && a.parent()
                            .and_then(|s| s.parent())
                            .and_then(|b| b.parent())
                            .is_some_and(|c| c.kind() == "class_definition"))
            })
        }
        _ => false,
    }
}

/// The file a class is defined in.
fn sym_path(s: &Sym) -> &str {
    match s {
        Sym::Top(p, _) | Sym::Ns(p) | Sym::Nested(p, _) => p,
    }
}

/// A subclass defined in `sub` can be an instance where code of `base` runs: the same
/// top folder, or a test file (`test_*.py`, `*_test.py`, `conftest.py`).
fn built_with(sub: &str, base: &str) -> bool {
    let name = sub.rsplit('/').next().unwrap_or(sub);
    sub.split('/').next() == base.split('/').next()
        || name.starts_with("test_")
        || name.ends_with("_test.py")
        || name == "conftest.py"
}

/// The words of the lines that run dunder method `name` without naming it.
fn implicit_words(name: &str) -> &'static [&'static str] {
    match name {
        "__iter__" => &["for", "list", "tuple", "sorted"],
        "__enter__" | "__exit__" => &["with"],
        _ => &[],
    }
}

/// The expressions on 1-based `line` that run dunder method `name` without naming it:
/// what a `for` walks (also in a comprehension, `list(x)`), what a `with` enters.
/// Each with the word that marks it.
fn implicit_sites<'t>(f: &'t PyFile, line: usize, name: &str) -> Vec<(Node<'t>, &'static str)> {
    let words = implicit_words(name);
    if words.is_empty() || line == 0 {
        return Vec::new();
    }
    let r = line - 1;
    let mut out = Vec::new();
    let mut stack = vec![f.tree.root_node()];
    while let Some(n) = stack.pop() {
        if n.start_position().row > r || n.end_position().row < r {
            continue;
        }
        if n.start_position().row == r {
            match n.kind() {
                "for_statement" | "for_in_clause" if words.contains(&"for") => {
                    out.extend(n.child_by_field_name("right").map(|x| (x, "for")));
                }
                "call" if words.contains(&"list") => {
                    let func = n.child_by_field_name("function").map(|x| text(x, &f.src));
                    if let Some(w @ ("list" | "tuple" | "sorted")) = func
                        && let Some(a) = n
                            .child_by_field_name("arguments")
                            .and_then(|a| a.named_child(0))
                    {
                        let w: &'static str = match w {
                            "list" => "list",
                            "tuple" => "tuple",
                            _ => "sorted",
                        };
                        out.push((a, w));
                    }
                }
                "with_item" if words.contains(&"with") => {
                    if let Some(v) = n.child_by_field_name("value") {
                        let v = if v.kind() == "as_pattern" {
                            v.named_child(0).unwrap_or(v)
                        } else {
                            v
                        };
                        out.push((v, "with"));
                    }
                }
                _ => {}
            }
        }
        let mut c = n.walk();
        stack.extend(n.named_children(&mut c));
    }
    out
}

/// The local names of `from m import name as alias` that reach the target.
fn aliases(cx: &Cx, f: &PyFile, t: &Target) -> Vec<String> {
    let Some(sym) = &t.sym else { return Vec::new() };
    let src = &f.src;
    let mut out = Vec::new();
    let mut stack = vec![f.tree.root_node()];
    while let Some(n) = stack.pop() {
        if n.kind() == "import_from_statement"
            && let Some(module) = n.child_by_field_name("module_name")
        {
            let mut c = n.walk();
            for nm in n.children_by_field_name("name", &mut c) {
                if nm.kind() != "aliased_import" {
                    continue;
                }
                let (Some(o), Some(a)) = (
                    nm.child_by_field_name("name"),
                    nm.child_by_field_name("alias"),
                ) else {
                    continue;
                };
                let (o, a) = (text(o, src), text(a, src));
                if a != t.name
                    && let Some(mp) = cx.import_module(f, module)
                    && cx.export_of(&mp, o, 0).as_ref() == Some(sym)
                    && !out.iter().any(|x| x == a)
                {
                    out.push(a.to_string());
                }
            }
            continue;
        }
        let mut c = n.walk();
        stack.extend(n.named_children(&mut c));
    }
    out
}

impl Spec for PySpec {
    fn language(&self) -> Language {
        Language::Python
    }

    fn enclosing_fns(&self, root: &Path, name: &str, lines: &[(String, usize)]) -> Vec<LineFn> {
        table::PYTHON.enclosing_fns(root, name, lines)
    }

    fn in_test_code(&self, root: &Path, lines: &[(String, usize)]) -> Vec<bool> {
        table::PYTHON.in_test_code(root, lines)
    }

    fn bodies_name(&self, root: &Path, lines: &[(String, usize)], words: &[String]) -> Vec<bool> {
        table::PYTHON.bodies_name(root, lines, words)
    }

    fn implicit_words(&self, name: &str) -> &'static [&'static str] {
        implicit_words(name)
    }

    /// A test reaches library code through the framework's own layers (`runner.invoke`
    /// → `main` → `make_context` → … → a parameter callback): about twice Rust's depth.
    fn walk_depth(&self) -> usize {
        WALK_DEPTH
    }

    /// Python's keywords and common builtins: `and`, `not` made a likely word of every
    /// rich guard (`if a and not b`), marking tests that name neither (2026-12-08).
    fn guard_stop_words(&self) -> &'static [&'static str] {
        &[
            "and",
            "or",
            "not",
            "is",
            "in",
            "if",
            "elif",
            "else",
            "None",
            "True",
            "False",
            "self",
            "cls",
            "lambda",
            "for",
            "with",
            "as",
            "await",
            "async",
            "return",
            "unless",
            "isinstance",
            "hasattr",
            "getattr",
            "callable",
            "len",
            "type",
            "super",
            "str",
            "int",
            "float",
            "bool",
            "bytes",
            "list",
            "dict",
            "tuple",
            "set",
            "object",
            "any",
            "all",
        ]
    }

    /// rich (2026-12-08): `Progress()` runs `Progress.__init__`, `rich_cast` fetches
    /// `__rich__` by `getattr`, and Console calls `renderable.__rich_console__(…)` on
    /// any object: the class's makers say which tests run the method.
    fn hops_by_class(&self) -> bool {
        true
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
            bail!("at: no function `{name}` is defined at {at}");
        };
        // A module that imports the target under another name calls it on lines that
        // never name it: they are added.
        let mut all: Vec<(String, usize)> = lines.to_vec();
        let mut have: HashSet<(String, usize)> = lines.iter().cloned().collect();
        let mut files: Vec<&String> = lines.iter().map(|(p, _)| p).filter(|p| is_py(p)).collect();
        files.dedup();
        let mut alias_memo: HashMap<String, Vec<String>> = HashMap::new();
        for p in files {
            let Some(f) = cx.file(p) else { continue };
            let al = aliases(&cx, &f, &target);
            for a in &al {
                for (i, row) in f.src.split('\n').enumerate() {
                    if crate::bind::rust::names_word(row, a) && have.insert((p.clone(), i + 1)) {
                        all.push((p.clone(), i + 1));
                    }
                }
            }
            alias_memo.insert(p.clone(), al);
        }
        if all.len() > lines.len() {
            all.sort();
        }
        let lines = &all;
        let scripts: Vec<(String, usize)> =
            lines.iter().filter(|(p, _)| is_py(p)).cloned().collect();
        let fns = super::enclosing_fns(root, name, &scripts);
        let fn_of: HashMap<&(String, usize), &LineFn> = scripts.iter().zip(fns.iter()).collect();
        let mut implicit_word: std::collections::BTreeMap<(String, usize), &'static str> =
            std::collections::BTreeMap::new();
        let mut out = Vec::new();
        for l in lines {
            let (p, line) = l;
            if *p == target.def.path && *line == target.def.line {
                continue;
            }
            let f = is_py(p).then(|| cx.file(p)).flatten();
            let (mut verdict, mut imports, mut uses) = (Verdict::Other, 0usize, 0usize);
            let mut stores = (0usize, 0usize);
            if let Some(f) = &f {
                let mut ids: Vec<(Node, String)> = ids_on_line(f, *line, name)
                    .into_iter()
                    .map(|id| (id, name.to_string()))
                    .collect();
                for a in alias_memo.get(p).into_iter().flatten() {
                    ids.extend(
                        ids_on_line(f, *line, a)
                            .into_iter()
                            .map(|id| (id, a.clone())),
                    );
                }
                if target.member {
                    for (e, w) in implicit_sites(f, *line, name) {
                        if let Ty::Class(c) = cx.expr_ty(f, e, 0)
                            && cx.reaches(&c, &target) == Verdict::This
                        {
                            verdict = Verdict::This;
                            uses += 1;
                            stores.0 += 1;
                            implicit_word.insert(l.clone(), w);
                        }
                    }
                }
                for (id, as_name) in ids {
                    let (v, imp) = occurrence(&cx, f, id, &target, &as_name);
                    if v == Verdict::This {
                        uses += 1;
                        imports += usize::from(imp);
                        stores.0 += 1;
                        stores.1 += usize::from(!target.property && stored_value(id));
                    }
                    verdict = verdict.max(v);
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
                import: verdict == Verdict::This && uses > 0 && imports == uses,
                dispatch: false,
                stored: verdict == Verdict::This && stores.0 > 0 && stores.0 == stores.1,
            });
        }
        // A line that runs the target only through `for` / `with` does not name it: its
        // function is the one around that word.
        let mut by_word: std::collections::BTreeMap<&str, Vec<(String, usize)>> =
            std::collections::BTreeMap::new();
        for (l, w) in &implicit_word {
            by_word.entry(w).or_default().push(l.clone());
        }
        for (w, ls) in by_word {
            let fns = super::enclosing_fns(root, w, &ls);
            let found: HashMap<&(String, usize), &LineFn> = ls.iter().zip(fns.iter()).collect();
            for b in out.iter_mut().filter(|b| b.caller.is_none()) {
                if let Some(lf) = found.get(&(b.path.clone(), b.line)) {
                    b.caller = lf.caller.clone();
                    b.caller_line = lf.caller_line;
                    b.caller_test = lf.caller_test;
                }
            }
        }
        Ok(Binding {
            target: target.def,
            lines: out,
        })
    }
}

/// The tests walk's depth for Python (`Spec::walk_depth`).
const WALK_DEPTH: usize = 14;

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

fn bare(c: Node) -> Node {
    if c.kind() == "parenthesized_expression" {
        c.named_child(0).unwrap_or(c)
    } else {
        c
    }
}

/// The guard of a use (the Go rules in Python's syntax): the innermost `if` / `elif` /
/// conditional expression / loop condition, `match` case or `and` / `or` left side
/// around it, the early exits before it in each enclosing block (`if C: return` →
/// `unless C`), and up to [`OUTER_GUARDS`] conditions around the innermost one. A use
/// that is not a call says how the value is used (`as a value: …`, `passed as a
/// value: …`).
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
    let expr = n
        .parent()
        .filter(|p| p.kind() == "attribute" && p.child_by_field_name("attribute") == Some(n))
        .unwrap_or(n);
    let called = expr.parent().is_some_and(|p| {
        (p.kind() == "call" && p.child_by_field_name("function") == Some(expr))
            || p.kind() == "decorator"
    });
    let in_import = ancestor(n, &["import_from_statement", "import_statement"]).is_some();
    let param = is_param(n);
    if !called && !in_import && !param {
        let mut up = expr.parent();
        while let Some(u) = up {
            match u.kind() {
                "assignment" | "return_statement" | "pair" | "dictionary" => {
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
                "block" | "module" | "function_definition" | "lambda" | "expression_statement" => {
                    break;
                }
                _ => up = u.parent(),
            }
        }
    }
    let mut prev = n;
    let mut cur = n.parent();
    while let Some(c) = cur {
        let full = cond.is_some() && outer.len() >= OUTER_GUARDS;
        match c.kind() {
            "function_definition" | "class_definition" => break,
            "if_statement" | "elif_clause" if !full => {
                if let Some(cn) = c.child_by_field_name("condition")
                    && cn != prev
                {
                    let els = if c.child_by_field_name("consequence") == Some(prev) {
                        ""
                    } else {
                        "else of "
                    };
                    push(
                        (
                            cn.start_position().row + 1,
                            format!("{els}if {}", flat(bare(cn), src)),
                        ),
                        &mut cond,
                        &mut outer,
                    );
                }
            }
            "conditional_expression" if !full => {
                if let Some(cn) = c.named_child(1)
                    && cn != prev
                {
                    let els = if c.named_child(0) == Some(prev) {
                        ""
                    } else {
                        "else of "
                    };
                    push(
                        (
                            cn.start_position().row + 1,
                            format!("{els}if {}", flat(bare(cn), src)),
                        ),
                        &mut cond,
                        &mut outer,
                    );
                }
            }
            "for_statement" if !full && c.child_by_field_name("body") == Some(prev) => {
                if let (Some(l), Some(r)) = (
                    c.child_by_field_name("left"),
                    c.child_by_field_name("right"),
                ) {
                    push(
                        (
                            r.start_position().row + 1,
                            format!("for {} in {}", flat(l, src), flat(r, src)),
                        ),
                        &mut cond,
                        &mut outer,
                    );
                }
            }
            "while_statement" if !full && c.child_by_field_name("body") == Some(prev) => {
                if let Some(h) = c.child_by_field_name("condition") {
                    push(
                        (
                            h.start_position().row + 1,
                            format!("while {}", flat(bare(h), src)),
                        ),
                        &mut cond,
                        &mut outer,
                    );
                }
            }
            "case_clause" if cond.is_none() => {
                let subject = c
                    .parent()
                    .and_then(|b| b.parent())
                    .and_then(|m| m.child_by_field_name("subject"))
                    .map(|s| flat(s, src))
                    .unwrap_or_default();
                let pat = c
                    .named_child(0)
                    .filter(|x| x.kind() == "case_pattern")
                    .map_or_else(|| "_".to_string(), |x| flat(x, src));
                cond = Some((
                    c.start_position().row + 1,
                    format!("match {subject} => case {pat}"),
                ));
            }
            "boolean_operator" if cond.is_none() => {
                let op = c.child_by_field_name("operator").map(|o| text(o, src));
                if let Some(op @ ("and" | "or")) = op
                    && c.child_by_field_name("right") == Some(prev)
                    && let Some(left) = c.child_by_field_name("left")
                {
                    cond = Some((
                        left.start_position().row + 1,
                        format!("{} {op}", flat(left, src)),
                    ));
                }
            }
            "block" => {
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

/// The guard an early exit before a line sets: `if C: …; return` → `unless C`
/// (`if not C` → `if C`).
fn exit_guard(x: Node, src: &str) -> Option<Guard> {
    if x.kind() != "if_statement" || x.child_by_field_name("alternative").is_some() || !exits(x) {
        return None;
    }
    let c = bare(x.child_by_field_name("condition")?);
    let g = match c.kind() {
        "not_operator" => format!("if {}", flat(bare(c.child_by_field_name("argument")?), src)),
        _ => format!("unless {}", flat(c, src)),
    };
    Some((c.start_position().row + 1, g))
}

/// The names the function at 1-based `line` binds: parameters, assignments, loop and
/// `with` targets, nested functions. A guard word that is one is not a setting a test
/// makes.
fn bound_names(f: &PyFile, line: usize) -> HashSet<String> {
    let mut out = HashSet::new();
    let r = line.saturating_sub(1);
    let mut best: Option<Node> = None;
    let mut stack = vec![f.tree.root_node()];
    while let Some(n) = stack.pop() {
        if n.start_position().row > r || n.end_position().row < r {
            continue;
        }
        if matches!(n.kind(), "function_definition" | "lambda")
            && best.is_none_or(|b| n.byte_range().len() < b.byte_range().len())
        {
            best = Some(n);
        }
        let mut c = n.walk();
        stack.extend(n.named_children(&mut c));
    }
    let Some(func) = best else { return out };
    let mut ids = Vec::new();
    let mut globals = HashSet::new();
    if let Some(ps) = func.child_by_field_name("parameters") {
        ids.extend(params(ps).into_iter().map(|x| x.0));
    }
    if let Some(b) = func.child_by_field_name("body") {
        binds_in(b, &mut ids, &mut globals, &f.src);
    }
    out.extend(ids.into_iter().map(|n| text(n, &f.src).to_string()));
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
                if l.contains(name) {
                    lines.push((p.to_string(), i + 1));
                }
            }
        }
        let b = PYTHON
            .bind(dir.path(), at, name, &lines, &|_| Vec::new())
            .unwrap();
        b.lines
            .into_iter()
            .map(|l| (l.path, l.line, l.verdict, l.import))
            .collect()
    }

    fn of(v: &[(String, usize, Verdict, bool)], verdict: Verdict) -> Vec<(String, usize)> {
        v.iter()
            .filter(|x| x.2 == verdict && !x.3)
            .map(|x| (x.0.clone(), x.1))
            .collect()
    }

    fn imports(v: &[(String, usize, Verdict, bool)]) -> Vec<(String, usize)> {
        v.iter()
            .filter(|x| x.3)
            .map(|x| (x.0.clone(), x.1))
            .collect()
    }

    fn at(p: &str, l: usize) -> (String, usize) {
        (p.to_string(), l)
    }

    #[test]
    fn a_function_is_used_through_imports_and_re_exports() {
        let core = "def run(x):\n    return x\n\
def other():\n    return run(1)\n\
def shadow(run):\n    return run\n\
def local():\n    run = 3\n    return run\n";
        let init = "from .core import run as run\n";
        let user = "import pkg\nfrom pkg.core import run as go\nfrom pkg import run\n\
pkg.run(1)\ngo(2)\nrun(3)\nobj.run(4)\n";
        let v = bind_in(
            &[
                ("src/pkg/__init__.py", init),
                ("src/pkg/core.py", core),
                ("tests/test_a.py", user),
            ],
            "src/pkg/core.py:1",
            "run",
        );
        assert_eq!(
            of(&v, Verdict::This),
            vec![
                at("src/pkg/core.py", 4),
                at("tests/test_a.py", 4),
                at("tests/test_a.py", 5),
                at("tests/test_a.py", 6)
            ]
        );
        assert_eq!(
            imports(&v),
            vec![
                at("src/pkg/__init__.py", 1),
                at("tests/test_a.py", 2),
                at("tests/test_a.py", 3)
            ]
        );
    }

    #[test]
    fn a_method_is_used_through_typed_receivers() {
        let a = [
            "class Base:",
            "    def go(self):",
            "        pass",
            "    def call(self):",
            "        self.go()",
            "class Sub(Base):",
            "    def go(self):",
            "        super().go()",
            "class Other:",
            "    def go(self):",
            "        pass",
            "def make() -> Sub:",
            "    return Sub()",
        ]
        .join("\n");
        let b = [
            "from a import Base, Sub, Other, make",
            "def f(x: Base, y: Other, z: 'Sub | None'):",
            "    x.go()",
            "    y.go()",
            "    z.go()",
            "    s = Sub()",
            "    s.go()",
            "    make().go()",
            "    q.go()",
            "    if isinstance(q, Sub):",
            "        q.go()",
            "    Sub.go(s)",
            "class Holder:",
            "    def __init__(self):",
            "        self.s = Sub()",
            "    def h(self):",
            "        self.s.go()",
        ]
        .join("\n");
        let v = bind_in(&[("a.py", &a), ("b.py", &b)], "a.py:7", "go");
        assert_eq!(
            of(&v, Verdict::This),
            vec![
                at("a.py", 5),
                at("b.py", 3),
                at("b.py", 5),
                at("b.py", 7),
                at("b.py", 8),
                at("b.py", 11),
                at("b.py", 12),
                at("b.py", 17),
            ]
        );
        assert_eq!(of(&v, Verdict::Possible), vec![at("b.py", 9)]);
        // `super().go()` in Sub reaches Base.go, not Sub.go.
        assert!(of(&v, Verdict::Other).contains(&at("a.py", 8)));
        assert!(of(&v, Verdict::Other).contains(&at("b.py", 4)));
    }

    #[test]
    fn a_receiver_is_typed_by_decorators_loops_and_overrides() {
        let core = [
            "import typing as t",
            "class Context:",
            "    def go(self):",
            "        pass",
            "class Command:",
            "    context_class: type[Context] = Context",
            "    def make(self) -> Context:",
            "        return self.context_class()",
            "    def pair(self) -> tuple[str, Context]:",
            "        return ('', Context())",
            "    def all(self) -> list[Context]:",
            "        return []",
            "class ParamType:",
            "    def convert(self, value, ctx: Context | None):",
            "        pass",
            "def command(name: str | None = None) -> t.Callable[[t.Callable], Command]:",
            "    pass",
            "def pass_context(f: t.Callable[t.Concatenate[Context, P], R]) -> t.Callable[P, R]:",
            "    return f",
            "def get_class() -> type[Context]:",
            "    return Context",
            "def helper():",
            "    return Context()",
        ]
        .join("\n");
        let user = [
            "import core",
            "@core.command()",
            "def cli():",
            "    pass",
            "@core.pass_context",
            "def cb(ctx):",
            "    ctx.go()",
            "def f():",
            "    from core import helper",
            "    cli.make().go()",
            "    name, c = cli.pair()",
            "    c.go()",
            "    for x in cli.all():",
            "        x.go()",
            "    [y.go() for y in cli.all()]",
            "    k = core.get_class()",
            "    k().go()",
            "    helper().go()",
            "    class Mine(core.Context):",
            "        pass",
            "    Mine().go()",
            "class P(core.ParamType):",
            "    def convert(self, value, ctx):",
            "        ctx.go()",
        ]
        .join("\n");
        let v = bind_in(&[("core.py", &core), ("user.py", &user)], "core.py:3", "go");
        assert_eq!(
            of(&v, Verdict::This),
            [7, 10, 12, 14, 15, 17, 18, 21, 24]
                .iter()
                .map(|l| at("user.py", *l))
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn a_fixture_is_used_by_the_tests_that_take_it() {
        let conf = "import pytest\nfrom app import Runner\n\
@pytest.fixture\ndef runner():\n    return Runner()\n";
        let app = "class Runner:\n    def invoke(self):\n        pass\n";
        let t = "def test_a(runner):\n    runner.invoke()\n\ndef test_b(other):\n    pass\n";
        let v = bind_in(
            &[
                ("conftest.py", conf),
                ("app.py", app),
                ("tests/test_x.py", t),
            ],
            "conftest.py:4",
            "runner",
        );
        assert_eq!(of(&v, Verdict::This), vec![at("tests/test_x.py", 1)]);
        let v = bind_in(
            &[
                ("conftest.py", conf),
                ("app.py", app),
                ("tests/test_x.py", t),
            ],
            "app.py:2",
            "invoke",
        );
        assert_eq!(of(&v, Verdict::This), vec![at("tests/test_x.py", 2)]);
    }

    #[test]
    fn a_held_value_is_not_run() {
        let src = [
            "def cb():",
            "    pass",
            "class C:",
            "    handler = cb",
            "    def __init__(self):",
            "        self.f = cb",
            "        self.g = cb if x else None",
            "        cb()",
        ]
        .join("\n");
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.py"), &src).unwrap();
        let lines: Vec<(String, usize)> = (4..=8).map(|l| ("a.py".to_string(), l)).collect();
        let b = PYTHON
            .bind(dir.path(), "a.py:1", "cb", &lines, &|_| Vec::new())
            .unwrap();
        let got: Vec<(usize, bool)> = b
            .lines
            .iter()
            .filter(|l| l.verdict == Verdict::This)
            .map(|l| (l.line, l.stored))
            .collect();
        assert_eq!(got, vec![(4, true), (6, true), (7, true), (8, false)]);
    }

    #[test]
    fn a_call_on_a_base_runs_overrides_tests_can_build() {
        let core = [
            "class Group:",
            "    def get_command(self, name):",
            "        pass",
            "    def resolve(self, name):",
            "        return self.get_command(name)",
        ]
        .join("\n");
        let sub = |cls: &str| {
            [
                "from pkg.core import Group".to_string(),
                format!("class {cls}(Group):"),
                "    def get_command(self, name):".to_string(),
                "        pass".to_string(),
            ]
            .join("\n")
        };
        let files = [
            ("pkg/core.py", core.as_str()),
            ("tests/test_x.py", &sub("TestGroup")),
            ("examples/app.py", &sub("AppGroup")),
        ];
        // The test file's subclass can be the `self` of `resolve`.
        let v = bind_in(&files, "tests/test_x.py:3", "get_command");
        assert_eq!(of(&v, Verdict::This), vec![at("pkg/core.py", 5)]);
        // An example program's subclass never is.
        let v = bind_in(&files, "examples/app.py:3", "get_command");
        assert_eq!(of(&v, Verdict::This), Vec::<(String, usize)>::new());
        assert!(
            !v.iter()
                .any(|x| x.0 == "pkg/core.py" && x.2 == Verdict::Possible)
        );
    }

    #[test]
    fn a_use_carries_its_guard() {
        let src = "def f(ctx):\n    if ctx.resilient:\n        return\n    for x in xs:\n        run(x)\n";
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.py"), src).unwrap();
        let g = PYTHON.guard_parts_outer(dir.path(), "run", &[("a.py".to_string(), 5)]);
        let ((cond, exits), _) = &g[0];
        assert_eq!(cond.as_ref().map(|c| c.1.as_str()), Some("for x in xs"));
        assert_eq!(
            exits.first().map(|c| c.1.as_str()),
            Some("unless ctx.resilient")
        );
        let names = PYTHON.bound_names(dir.path(), "a.py", 5);
        assert!(names.contains("ctx") && names.contains("x"));
    }
}
