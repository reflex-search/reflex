//! The Ruby spec: L1 from its table, L2 (`--at`) and L3 (the tests walk)
//! (`.context/MULTI_LANGUAGE_PLAN.md`, step 6e).
//!
//! Ruby writes no types, and its constants are global. A scan of every `.rb` file finds
//! the files that declare each class or module name; a lookup parses them when it needs
//! them. A class is every body of its name (Ruby reopens classes): its superclass, its
//! `include` / `prepend` / `extend` modules and its methods (`def`, `def self.`,
//! `class << self`, `attr_*`, `alias_method`, `define_method`, `module_function`). A
//! constant set to `Class.new(Base)` is a class too.
//!
//! A receiver is typed from what the code assigns: `Foo.new`, literals, `self`,
//! constants (the lexical scopes, then the ancestors of the class around), instance
//! variables (every `@x = …` of the class and its ancestors), locals (the last
//! assignment before the use), `attr_reader`s and what a method returns (its last
//! expression and its `return`s). Where nothing types a name, the name is a hint: an
//! untyped `parse_context` is a `ParseContext` when that constant resolves there.
//!
//! Duck typing: a call whose receiver has no type, or whose type's ancestors in the
//! project define no method of that name (a module mixed in at run time), is `This` when
//! every project definition of the name is the target or an override of it and no core
//! class has the name (`ruby_core.rs`); else `Possible`.
//!
//! The tests walk: tests are `def test_*` in minitest files and `it` / `test` blocks;
//! `setup` and a use in the class body run for each test of the class, a `before` block
//! or a use in a `describe` body for each test of the `describe`. A string in a test file that names the
//! method is a use the walk follows (a filter named in a template, `parity::Walk::string_uses`);
//! `--at` leaves strings out. `X.instance_methods(false).each { |m| send(m) }` calls each
//! public method of `X`; `X.new` calls `initialize`. A call that is the target's only
//! through a base class, or an untyped call of a name no core class has, runs it only for
//! some classes (`dispatch`): the test, or a function above the call, must name one of
//! them in code, or (on the test side) in a string the key a registry keeps it under
//! (`'cycle' => Cycle`, `{% cycle %}`).

use crate::bind::cut::Cut;
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::LazyLock;

use anyhow::{Result, bail};
use tree_sitter::{Node, Parser, Tree};

use super::Spec;
use super::model::*;
use super::ruby_core::{CORE_METHODS, MODULE_METHODS, OBJECT_METHODS};
use super::table;
use crate::models::Language;

pub(crate) struct RubySpec;
pub(crate) static RUBY: RubySpec = RubySpec;

/// The deepest expression the resolver follows.
const DEPTH: usize = 16;
/// Most ancestors kept per class.
const ANCESTORS: usize = 64;
/// Files kept parsed per thread.
const CACHE_FILES: usize = 6000;
/// How long a kept `Cx` is used without checking its stamps again.
const RECHECK: std::time::Duration = std::time::Duration::from_secs(1);

/// Calls that run the method their first argument names.
const SENDS: &[&str] = &["send", "public_send", "__send__", "try", "try!"];
/// Calls that take the method their first argument names, without running it.
const METHOD_REFS: &[&str] = &[
    "method",
    "public_method",
    "instance_method",
    "public_instance_method",
];
/// Literal node kinds: a core object.
const LITERALS: &[&str] = &[
    "string",
    "chained_string",
    "heredoc_beginning",
    "integer",
    "float",
    "rational",
    "complex",
    "character",
    "array",
    "hash",
    "simple_symbol",
    "delimited_symbol",
    "regex",
    "range",
    "string_array",
    "symbol_array",
    "true",
    "false",
    "subshell",
    "lambda",
];
/// Methods that give a core object whatever their receiver is.
const CORE_RESULTS: &[&str] = &[
    "bytes",
    "chars",
    "collect",
    "count",
    "downcase",
    "each_with_object",
    "filter",
    "filter_map",
    "flat_map",
    "flatten",
    "group_by",
    "gsub",
    "inspect",
    "join",
    "keys",
    "length",
    "lines",
    "map",
    "partition",
    "reject",
    "select",
    "size",
    "sort",
    "sort_by",
    "split",
    "strip",
    "sub",
    "to_a",
    "to_ary",
    "to_f",
    "to_h",
    "to_hash",
    "to_i",
    "to_proc",
    "to_s",
    "to_str",
    "to_sym",
    "uniq",
    "upcase",
    "values",
    "zip",
];
/// Methods that give an element of a collection: a project object may come out of a
/// core `Array` or `Hash`.
const ELEMENTS: &[&str] = &[
    "at", "detect", "dig", "fetch", "find", "first", "last", "max", "max_by", "min", "min_by",
    "pop", "sample", "shift",
];
/// Methods that give their receiver back.
const SELF_RESULTS: &[&str] = &["dup", "clone", "freeze", "itself", "tap"];
/// Core classes and modules: a project body of one of these names reopens it, so it
/// keeps its core methods.
const CORE_CLASSES: &[&str] = &[
    "Array",
    "BasicObject",
    "Class",
    "Comparable",
    "Complex",
    "Dir",
    "Enumerable",
    "Exception",
    "FalseClass",
    "File",
    "Float",
    "Hash",
    "IO",
    "Integer",
    "Kernel",
    "Method",
    "Module",
    "NilClass",
    "Numeric",
    "Object",
    "Proc",
    "Range",
    "Rational",
    "Regexp",
    "Set",
    "StandardError",
    "String",
    "Struct",
    "Symbol",
    "Time",
    "TrueClass",
];
/// The tests walk's depth for Ruby (`Spec::walk_depth`): Python's, the other language
/// with no written types.
const WALK_DEPTH: usize = 14;
/// minitest hooks: the runner calls them around each test of their class.
const HOOKS: &[&str] = &["setup", "teardown", "before_setup", "after_teardown"];

fn is_rb(p: &str) -> bool {
    Language::from_path(Path::new(p)) == Language::Ruby
}

/// A minitest file (`test_*.rb`, `*_test.rb`): the files `table::RUBY` takes tests from.
fn is_test_file(p: &str) -> bool {
    let name = p.rsplit('/').next().unwrap_or(p);
    is_rb(p) && (name.starts_with("test_") || name.ends_with("_test.rb"))
}

/// The `def test_*` methods of the class body `cls`, as (name, line of the name).
fn class_tests(cls: Node, src: &str) -> Vec<(String, usize)> {
    let mut out = Vec::new();
    let mut stack: Vec<Node> = cls.child_by_field_name("body").into_iter().collect();
    while let Some(n) = stack.pop() {
        match n.kind() {
            "method" => {
                if let Some(nm) = n.child_by_field_name("name")
                    && text(nm, src).starts_with("test_")
                {
                    out.push((text(nm, src).to_string(), nm.start_position().row + 1));
                }
            }
            "class" | "module" | "singleton_method" | "singleton_class" => {}
            _ => {
                let mut c = n.walk();
                stack.extend(n.named_children(&mut c));
            }
        }
    }
    out.sort_by_key(|t| t.1);
    out
}

/// [`Spec::setup_tests`] for minitest: a use in a test class's body, outside every
/// method, runs when the class loads (`Filters.add_filter(Liquid::StandardFilters)`):
/// for each of its tests.
fn class_setup_tests(root: &Path, path: &str, line: usize) -> Vec<(String, usize)> {
    if !is_test_file(path) {
        return Vec::new();
    }
    let Some(f) = Cx::shared(root).file(path) else {
        return Vec::new();
    };
    let Some((start, row)) = f.line_text(line) else {
        return Vec::new();
    };
    let col = row.len() - row.trim_start().len();
    let Some(mut n) = f
        .tree
        .root_node()
        .descendant_for_byte_range(start + col, start + col)
    else {
        return Vec::new();
    };
    loop {
        match n.kind() {
            "method" | "singleton_method" | "lambda" => return Vec::new(),
            "class" => return class_tests(n, &f.src),
            _ => {}
        }
        let Some(p) = n.parent() else {
            return Vec::new();
        };
        n = p;
    }
}

fn text<'s>(n: Node, src: &'s str) -> &'s str {
    src.cut(n.byte_range())
}

struct RFile {
    path: String,
    src: String,
    tree: Tree,
    line_starts: Vec<usize>,
}

impl RFile {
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
type Kept = (u64, u128, Rc<RFile>);
/// A file or directory and its (size, mtime) when it was read.
type Stamp = (PathBuf, Option<(u64, u128)>);
/// A place in a file: (path, start byte of a node).
type Site = (String, usize);
/// A method table entry: the class or module, and whether it is the singleton side.
type Side = (String, bool);

thread_local! {
    static PARSER: RefCell<Option<Parser>> = const { RefCell::new(None) };
    static FILES: RefCell<HashMap<PathBuf, Kept>> = RefCell::new(HashMap::new());
    /// The last `Cx`, kept for the next call on the same root: a tests walk binds
    /// hundreds of methods over the same files.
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
            np.set_language(&tree_sitter_ruby::LANGUAGE.into()).ok()?;
            *p = Some(np);
        }
        p.as_mut()?.parse(src, None)
    })
}

fn load(root: &Path, path: &str) -> Option<Rc<RFile>> {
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
    let f = Rc::new(RFile {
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

/// The node of one of `kinds` that starts at byte `b`.
fn node_at<'t>(f: &'t RFile, b: usize, kinds: &[&str]) -> Option<Node<'t>> {
    let mut n = f.tree.root_node().descendant_for_byte_range(b, b)?;
    loop {
        if n.start_byte() == b && n.is_named() && kinds.contains(&n.kind()) {
            return Some(n);
        }
        n = n.parent()?;
        if n.start_byte() != b {
            return None;
        }
    }
}

/// Every declaration line of a class or module name: `class A::B < C`, `module M`,
/// `Name = Class.new(…)` (also `Module.new`, `Struct.new`, `Data.define`).
static DECL: LazyLock<regex::Regex> = LazyLock::new(|| {
    regex::Regex::new(
        r"(?m)^[ \t]*(?:(?:class|module)[ \t]+(?:::)?(?:[A-Z]\w*::)*([A-Z]\w*)|([A-Z]\w*)[ \t]*(?:\|\|)?=[ \t]*(?:::)?(?:Class|Module|Struct)\.new\b|([A-Z]\w*)[ \t]*=[ \t]*Data\.define\b)",
    )
    .unwrap()
});

/// `Context.prepend(Hook)`, `Foo.include(Bar)`, `Foo.send(:include, Bar)`: a mixin
/// written outside the class body.
static REMOTE: LazyLock<regex::Regex> = LazyLock::new(|| {
    regex::Regex::new(
        r"(?m)^[ \t]*(?:::)?(?:[A-Z]\w*::)*([A-Z]\w*)\.(?:(?:prepend|include|extend)\b|(?:public_)?send\(\s*:(?:prepend|include|extend)\b)",
    )
    .unwrap()
});

/// `StandardFilters.public_instance_methods(false)`: a list of a class's methods,
/// which a block may run each of by name (`obj.send(m, *args)`).
static REFLECT: LazyLock<regex::Regex> = LazyLock::new(|| {
    regex::Regex::new(r"(?:[A-Z]\w*::)*[A-Z]\w*\.(?:public_)?instance_methods\b").unwrap()
});

/// The methods that run a method named by their first argument.
const SENDERS: &[&str] = &["__send__", "public_send", "send"];

/// `'cycle' => Cycle`, `register_tag("render", Render)`, `{ json: JsonFormat }`: a
/// class kept under a literal key. A registry hands it out by that key, so a test that
/// reaches it through the registry passes the key as data.
static REGISTRY: LazyLock<regex::Regex> = LazyLock::new(|| {
    regex::Regex::new(
        r#"(?m)(?:(?:'(\w+)'|"(\w+)"|:(\w+))\s*(?:=>|,)|\b(\w+):)[ \t]*((?:::)?(?:[A-Z]\w*::)*[A-Z]\w*)[ \t]*(?:[,)}\]]|$)"#,
    )
    .unwrap()
});

/// L3: past this many classes that may run a method called through a base class or
/// an untyped receiver, the call needs nothing (`Spec::dispatch_needs`).
const DISPATCH_TYPES: usize = 32;

struct Scan {
    files: Vec<String>,
    /// The files that list a class's methods ([`REFLECT`]).
    reflect: Vec<usize>,
    /// Simple name → the files that declare a class or module of that name.
    decls: HashMap<String, Vec<usize>>,
    /// Simple name → the files that mix a module into a class of that name from
    /// outside its body ([`REMOTE`]).
    remote: HashMap<String, Vec<usize>>,
}

/// What every body of one class or module says.
#[derive(Default)]
struct ClsData {
    module: bool,
    /// Each body: a `class` / `module` node, or a `Class.new` call.
    bodies: Vec<Site>,
    /// The superclass expressions written (each body may name one).
    supers: Vec<Site>,
    includes: Vec<Site>,
    prepends: Vec<Site>,
    extends: Vec<Site>,
    extend_self: bool,
    /// Built on a class outside the project (`Struct.new`, `Data.define`).
    foreign_base: bool,
    /// Instance methods: name → each `def` (or `attr_*` call) node.
    imethods: HashMap<String, Vec<Site>>,
    /// Singleton methods (`def self.x`, `class << self`, `module_function`).
    smethods: HashMap<String, Vec<Site>>,
    /// The instance methods an `attr_reader` / `attr_accessor` defines.
    attrs: HashSet<String>,
    /// The singleton side's.
    sattrs: HashSet<String>,
}

/// What an expression holds.
#[derive(Clone, Debug, PartialEq)]
enum Ty {
    /// An instance of this project class (or a class that includes this module).
    Inst(String),
    /// The class or module object itself.
    Meta(String),
    /// A core or library object: a literal, a constant outside the project.
    Foreign,
    Nil,
    /// Not known; the name it was reached by (a hint).
    Unknown(Option<String>),
}

/// Combine the types an expression may have: one project class wins over untyped and
/// core values (`@x = nil` first, `@x = Foo.new` later); two classes are untyped.
fn combine(tys: impl IntoIterator<Item = Ty>) -> Ty {
    let (mut cls, mut many, mut foreign, mut unknown, mut hint) = (None, false, false, false, None);
    for t in tys {
        match t {
            Ty::Nil => {}
            Ty::Inst(_) | Ty::Meta(_) => {
                if cls.as_ref().is_some_and(|c| *c != t) {
                    many = true;
                } else {
                    cls = Some(t);
                }
            }
            Ty::Foreign => foreign = true,
            Ty::Unknown(h) => {
                unknown = true;
                hint = hint.or(h);
            }
        }
    }
    match cls {
        Some(_) if many => Ty::Unknown(hint),
        Some(c) => c,
        None if unknown => Ty::Unknown(hint),
        None if foreign => Ty::Foreign,
        None => Ty::Nil,
    }
}

/// `parse_context` → `ParseContext`.
fn camel(s: &str) -> String {
    s.split('_')
        .filter(|p| !p.is_empty())
        .map(|p| {
            let mut c = p.chars();
            c.next()
                .map(|h| h.to_uppercase().chain(c).collect::<String>())
                .unwrap_or_default()
        })
        .collect()
}

/// An instance variable → the values assigned to it.
type IvarSites = Rc<HashMap<String, Vec<Site>>>;

/// A class → the literal keys a registry keeps it under ([`REGISTRY`]).
type Registry = Rc<HashMap<String, Vec<String>>>;

/// One `bind` call's view of the tree, kept across calls ([`Cx::shared`]).
struct Cx {
    root: PathBuf,
    files: RefCell<HashMap<String, Option<Rc<RFile>>>>,
    scan: RefCell<Option<Rc<Scan>>>,
    /// Simple name → the keys (full names) of the classes and modules of that name.
    named: RefCell<HashMap<String, Rc<Vec<String>>>>,
    classes: RefCell<HashMap<String, Rc<ClsData>>>,
    ancestors: RefCell<HashMap<Side, Rc<Vec<Side>>>>,
    /// (class, singleton side) → instance variable → the values assigned to it.
    ivar_sites: RefCell<HashMap<Side, IvarSites>>,
    ivars: RefCell<HashMap<(String, bool, String), Ty>>,
    /// A `def` node → what it returns.
    rets: RefCell<HashMap<Site, Ty>>,
    /// A class → the modules mixed into it from outside its body: (prepends,
    /// includes, extends).
    remote: RefCell<HashMap<String, Rc<[Vec<Site>; 3]>>>,
    /// A class → the literal keys a registry keeps it under ([`REGISTRY`]).
    registry: RefCell<Option<Registry>>,
    stamps: RefCell<Vec<Stamp>>,
    checked: Cell<std::time::Instant>,
}

impl Cx {
    fn new(root: &Path) -> Self {
        Cx {
            root: root.to_path_buf(),
            files: RefCell::new(HashMap::new()),
            scan: RefCell::new(None),
            named: RefCell::new(HashMap::new()),
            classes: RefCell::new(HashMap::new()),
            ancestors: RefCell::new(HashMap::new()),
            ivar_sites: RefCell::new(HashMap::new()),
            ivars: RefCell::new(HashMap::new()),
            rets: RefCell::new(HashMap::new()),
            remote: RefCell::new(HashMap::new()),
            registry: RefCell::new(None),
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

    fn file(&self, path: &str) -> Option<Rc<RFile>> {
        if let Some(f) = self.files.borrow().get(path) {
            return f.clone();
        }
        let f = is_rb(path).then(|| load(&self.root, path)).flatten();
        let full = self.root.join(path);
        self.stamps.borrow_mut().push((full.clone(), stamp(&full)));
        self.files.borrow_mut().insert(path.to_string(), f.clone());
        f
    }

    /// Every class a registry keeps under a literal key, with its keys.
    fn registry(&self) -> Registry {
        if let Some(r) = self.registry.borrow().clone() {
            return r;
        }
        let scan = self.scan();
        let mut out: HashMap<String, Vec<String>> = HashMap::new();
        for p in &scan.files {
            let Some(f) = self.file(p) else {
                continue;
            };
            let found: Vec<(String, usize)> = REGISTRY
                .captures_iter(&f.src)
                .filter_map(|c| {
                    let key = c.get(1).or(c.get(2)).or(c.get(3)).or(c.get(4))?;
                    Some((key.as_str().to_string(), c.get(5)?.start()))
                })
                .collect();
            for (key, at) in found {
                if let Some(k) = self.resolve_site(&(p.clone(), at))
                    && !self.class_data(&k).module
                {
                    let v = out.entry(k).or_default();
                    if !v.contains(&key) {
                        v.push(key);
                    }
                }
            }
        }
        let r = Rc::new(out);
        *self.registry.borrow_mut() = Some(r.clone());
        r
    }

    /// The classes whose objects run `name` from `owner` (its `single` side): each class
    /// whose lookup of `name` finds it there. None past [`DISPATCH_TYPES`].
    fn runtime_classes(&self, owner: &str, single: bool, name: &str) -> Option<Vec<String>> {
        let scan = self.scan();
        let me: Side = (owner.to_string(), single);
        let mut simple: Vec<&String> = scan.decls.keys().collect();
        simple.sort();
        let mut out = Vec::new();
        for n in simple {
            for k in self.named(n).iter() {
                if self.class_data(k).module || out.contains(k) {
                    continue;
                }
                if self.lookup(k, single, name).as_ref() == Some(&me) {
                    out.push(k.clone());
                    if out.len() > DISPATCH_TYPES {
                        return None;
                    }
                }
            }
        }
        Some(out)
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
            if let Some(r) = crate::index_path::IndexPath::under(&self.root, p) {
                let r = r.into_string();
                if is_rb(&r) {
                    files.push(r);
                }
            }
        }
        files.sort();
        let mut decls: HashMap<String, Vec<usize>> = HashMap::new();
        let mut remote: HashMap<String, Vec<usize>> = HashMap::new();
        let mut reflect = Vec::new();
        for (i, p) in files.iter().enumerate() {
            let full = self.root.join(p);
            self.stamps.borrow_mut().push((full.clone(), stamp(&full)));
            let Ok(b) = std::fs::read(&full) else {
                continue;
            };
            let src = String::from_utf8_lossy(&b);
            let mut names: Vec<&str> = DECL
                .captures_iter(&src)
                .filter_map(|c| c.get(1).or(c.get(2)).or(c.get(3)).map(|m| m.as_str()))
                .collect();
            names.sort_unstable();
            names.dedup();
            for n in names {
                decls.entry(n.to_string()).or_default().push(i);
            }
            let mut mixed: Vec<&str> = REMOTE
                .captures_iter(&src)
                .filter_map(|c| c.get(1).map(|m| m.as_str()))
                .collect();
            mixed.sort_unstable();
            mixed.dedup();
            for n in mixed {
                remote.entry(n.to_string()).or_default().push(i);
            }
            if REFLECT.is_match(&src) {
                reflect.push(i);
            }
        }
        let s = Rc::new(Scan {
            files,
            reflect,
            decls,
            remote,
        });
        *self.scan.borrow_mut() = Some(s.clone());
        s
    }

    /// The key of the class-like scope `n` (a `class` / `module` node or a `Class.new`
    /// call): its full name, or `#path:byte` for a class no constant holds.
    fn scope_key(&self, f: &RFile, n: Node) -> String {
        let src = &f.src;
        let name = match n.kind() {
            "class" | "module" => n.child_by_field_name("name").map(|x| text(x, src)),
            _ => const_holding(n).map(|c| text(c, src)),
        };
        let Some(name) = name else {
            return format!("#{}:{}", f.path, n.start_byte());
        };
        if let Some(abs) = name.strip_prefix("::") {
            return abs.to_string();
        }
        match n.parent().and_then(enclosing_scope) {
            Some(o) => {
                let ok = self.scope_key(f, o);
                if ok.starts_with('#') {
                    name.to_string()
                } else {
                    format!("{ok}::{name}")
                }
            }
            None => name.to_string(),
        }
    }

    /// The keys of the class-like scopes around `n`, innermost first (anonymous ones
    /// left out: they do not change constant lookup).
    fn nesting(&self, f: &RFile, n: Node) -> Vec<String> {
        let mut out = Vec::new();
        let mut cur = enclosing_scope(n);
        while let Some(s) = cur {
            let k = self.scope_key(f, s);
            if !k.starts_with('#') {
                out.push(k);
            }
            cur = s.parent().and_then(enclosing_scope);
        }
        out
    }

    /// The keys of every class and module named `name` (the last part of its key).
    fn named(&self, name: &str) -> Rc<Vec<String>> {
        if let Some(v) = self.named.borrow().get(name) {
            return v.clone();
        }
        self.named
            .borrow_mut()
            .insert(name.to_string(), Rc::new(Vec::new()));
        let scan = self.scan();
        let mut found: Vec<(String, ClsData)> = Vec::new();
        let idx = scan.decls.get(name).cloned().unwrap_or_default();
        for i in idx {
            let Some(f) = self.file(&scan.files[i]) else {
                continue;
            };
            let src = &f.src;
            let mut stack = vec![f.tree.root_node()];
            while let Some(n) = stack.pop() {
                let mut c = n.walk();
                stack.extend(n.named_children(&mut c));
                let is_decl = match n.kind() {
                    "class" | "module" => n
                        .child_by_field_name("name")
                        .is_some_and(|x| text(x, src).rsplit("::").next() == Some(name)),
                    "call" => {
                        class_new(n, src).is_some()
                            && const_holding(n).is_some_and(|c| text(c, src) == name)
                    }
                    _ => false,
                };
                if !is_decl {
                    continue;
                }
                let key = self.scope_key(&f, n);
                let at = found
                    .iter()
                    .position(|(k, _)| *k == key)
                    .unwrap_or_else(|| {
                        found.push((key.clone(), ClsData::default()));
                        found.len() - 1
                    });
                collect(&f, n, &mut found[at].1);
            }
        }
        let keys: Vec<String> = found.iter().map(|(k, _)| k.clone()).collect();
        {
            let mut cl = self.classes.borrow_mut();
            for (k, d) in found {
                cl.insert(k, Rc::new(d));
            }
        }
        let keys = Rc::new(keys);
        self.named
            .borrow_mut()
            .insert(name.to_string(), keys.clone());
        keys
    }

    fn class_data(&self, key: &str) -> Rc<ClsData> {
        if let Some(d) = self.classes.borrow().get(key) {
            return d.clone();
        }
        if let Some((path, byte)) = key
            .strip_prefix('#')
            .and_then(|k| k.rsplit_once(':'))
            .and_then(|(p, b)| Some((p.to_string(), b.parse::<usize>().ok()?)))
        {
            let mut d = ClsData::default();
            if let Some(f) = self.file(&path)
                && let Some(n) = node_at(&f, byte, &["call"])
            {
                collect(&f, n, &mut d);
            }
            let d = Rc::new(d);
            self.classes.borrow_mut().insert(key.to_string(), d.clone());
            return d;
        }
        let last = key.rsplit("::").next().unwrap_or(key);
        self.named(last);
        self.classes
            .borrow()
            .get(key)
            .cloned()
            .unwrap_or_else(|| Rc::new(ClsData::default()))
    }

    fn exists(&self, key: &str) -> bool {
        let last = key.rsplit("::").next().unwrap_or(key);
        self.named(last).iter().any(|k| k == key)
    }

    /// The project class or module a constant written at `n` names (None: outside the
    /// project). Lexical scopes first, then (unless `lexical`) the ancestors of the
    /// class around, then the top level, then the one class whose key ends with it.
    fn resolve(&self, f: &RFile, n: Node, written: &str, lexical: bool) -> Option<String> {
        let w: String = written.chars().filter(|c| !c.is_whitespace()).collect();
        if w.is_empty()
            || !w
                .trim_start_matches("::")
                .starts_with(|c: char| c.is_ascii_uppercase())
        {
            return None;
        }
        if let Some(abs) = w.strip_prefix("::") {
            return self.exists(abs).then(|| abs.to_string());
        }
        let last = w.rsplit("::").next().unwrap_or(&w);
        let cands = self.named(last);
        if cands.is_empty() {
            return None;
        }
        let nest = self.nesting(f, n);
        for p in &nest {
            let k = format!("{p}::{w}");
            if cands.contains(&k) {
                return Some(k);
            }
        }
        if cands.contains(&w) {
            return Some(w);
        }
        if !lexical && let Some(c) = nest.first() {
            for (a, _) in self.ancestors(c, false).iter() {
                let k = format!("{a}::{w}");
                if cands.contains(&k) {
                    return Some(k);
                }
            }
        }
        // Reached through an ancestor the project does not show (a gem's module that
        // includes `Liquid`): the shortest key that ends with the name, when only one is
        // that short. A nested `If::ParseTreeVisitor` is reached only through its scope.
        let tail = format!("::{w}");
        let depth = |k: &str| k.matches("::").count();
        let ends: Vec<&String> = cands.iter().filter(|k| k.ends_with(&tail)).collect();
        let min = ends.iter().map(|k| depth(k)).min()?;
        let mut short = ends.into_iter().filter(|k| depth(k) == min);
        match (short.next(), short.next()) {
            (Some(k), None) => Some(k.clone()),
            _ => None,
        }
    }

    /// Resolve the class expression at `site`: a constant, or any expression that holds
    /// a class (`Class.new(@strainer_template)`).
    fn resolve_site(&self, site: &Site) -> Option<String> {
        let f = self.file(&site.0)?;
        // The outermost expression that starts there (`Liquid::Drop`, not `Liquid`).
        let mut n = f
            .tree
            .root_node()
            .descendant_for_byte_range(site.1, site.1)?;
        while let Some(p) = n.parent() {
            if p.start_byte() != site.1 || matches!(p.kind(), "argument_list" | "superclass") {
                break;
            }
            n = p;
        }
        if matches!(n.kind(), "constant" | "scope_resolution") {
            return self.resolve(&f, n, text(n, &f.src), true);
        }
        match self.expr_ty(&f, n, DEPTH / 2) {
            Ty::Meta(k) => Some(k),
            _ => None,
        }
    }

    /// Instances of `key` may answer to core methods the project does not see: it
    /// reopens a core class, or a class it descends from is outside the project.
    fn core_based(&self, key: &str) -> bool {
        self.ancestors(key, false).iter().any(|(a, _)| {
            if CORE_CLASSES.contains(&a.as_str()) {
                return true;
            }
            let d = self.class_data(a);
            d.foreign_base
                || (!d.module
                    && !d.supers.is_empty()
                    && d.supers.iter().all(|s| self.resolve_site(s).is_none()))
        })
    }

    /// Combine the types an expression may have ([`combine`]); two related classes
    /// combine to their nearest common project class.
    fn unify(&self, tys: impl IntoIterator<Item = Ty>) -> Ty {
        let tys: Vec<Ty> = tys.into_iter().collect();
        let mut classes: Vec<(&str, bool)> = Vec::new();
        for t in &tys {
            let c = match t {
                Ty::Inst(k) => (k.as_str(), false),
                Ty::Meta(k) => (k.as_str(), true),
                _ => continue,
            };
            if !classes.contains(&c) {
                classes.push(c);
            }
        }
        if classes.len() < 2 || classes.iter().any(|c| c.1 != classes[0].1) {
            return combine(tys);
        }
        let single = classes[0].1;
        let base = self
            .ancestors(classes[0].0, single)
            .iter()
            .find(|(a, s)| {
                *s == single
                    && !CORE_CLASSES.contains(&a.as_str())
                    && !self.class_data(a).module
                    && classes
                        .iter()
                        .all(|c| self.descends(c.0, single, a, single))
            })
            .map(|(a, _)| a.clone());
        match base {
            Some(b) => {
                let bt = if single { Ty::Meta(b) } else { Ty::Inst(b) };
                combine(tys.into_iter().map(|t| match t {
                    Ty::Inst(_) | Ty::Meta(_) => bt.clone(),
                    t => t,
                }))
            }
            None => combine(tys),
        }
    }

    /// The modules mixed into `key` by calls outside its body (`Context.prepend(Hook)`),
    /// as (prepends, includes, extends).
    fn remote_mixins(&self, key: &str) -> Rc<[Vec<Site>; 3]> {
        if let Some(r) = self.remote.borrow().get(key) {
            return r.clone();
        }
        self.remote
            .borrow_mut()
            .insert(key.to_string(), Rc::new(Default::default()));
        let last = key.rsplit("::").next().unwrap_or(key);
        let scan = self.scan();
        let mut out: [Vec<Site>; 3] = Default::default();
        for &i in scan.remote.get(last).into_iter().flatten() {
            let Some(f) = self.file(&scan.files[i]) else {
                continue;
            };
            let src = &f.src;
            let mut stack = vec![f.tree.root_node()];
            while let Some(n) = stack.pop() {
                let mut c = n.walk();
                stack.extend(n.named_children(&mut c));
                if n.kind() != "call" {
                    continue;
                }
                let (Some(r), Some(m), Some(a)) = (
                    n.child_by_field_name("receiver"),
                    n.child_by_field_name("method"),
                    n.child_by_field_name("arguments"),
                ) else {
                    continue;
                };
                if !matches!(r.kind(), "constant" | "scope_resolution")
                    || text(r, src).rsplit("::").next() != Some(last)
                {
                    continue;
                }
                let mut c = a.walk();
                let mut args: Vec<Node> = a.named_children(&mut c).collect();
                let mut how = text(m, src);
                if matches!(how, "send" | "public_send" | "__send__") && !args.is_empty() {
                    how = text(args.remove(0), src).trim_start_matches(':');
                }
                let at = match how {
                    "prepend" => 0,
                    "include" => 1,
                    "extend" => 2,
                    _ => continue,
                };
                if self.resolve(&f, r, text(r, src), true).as_deref() != Some(key) {
                    continue;
                }
                for x in args {
                    if matches!(x.kind(), "constant" | "scope_resolution") {
                        out[at].push((f.path.clone(), x.start_byte()));
                    }
                }
            }
        }
        let out = Rc::new(out);
        self.remote
            .borrow_mut()
            .insert(key.to_string(), out.clone());
        out
    }

    /// The method lookup order of `key` (`single`: of its singleton class), as
    /// (class or module, singleton side) pairs.
    fn ancestors(&self, key: &str, single: bool) -> Rc<Vec<Side>> {
        let k = (key.to_string(), single);
        if let Some(a) = self.ancestors.borrow().get(&k) {
            return a.clone();
        }
        self.ancestors
            .borrow_mut()
            .insert(k.clone(), Rc::new(vec![k.clone()]));
        let d = self.class_data(key);
        let remote = self.remote_mixins(key);
        let mut out: Vec<Side> = Vec::new();
        let resolved = |sites: &[Site], more: &[Site]| -> Vec<String> {
            sites
                .iter()
                .chain(more)
                .filter_map(|s| self.resolve_site(s))
                .collect()
        };
        if single {
            out.push(k.clone());
            for e in resolved(&d.extends, &remote[2]).iter().rev() {
                out.extend(self.ancestors(e, false).iter().cloned());
            }
            if d.extend_self {
                out.extend(self.ancestors(key, false).iter().cloned());
            }
            if !d.module
                && let Some(s) = resolved(&d.supers, &[]).first()
            {
                out.extend(self.ancestors(s, true).iter().cloned());
            }
        } else {
            for p in resolved(&d.prepends, &remote[0]).iter().rev() {
                out.extend(self.ancestors(p, false).iter().cloned());
            }
            out.push(k.clone());
            for i in resolved(&d.includes, &remote[1]).iter().rev() {
                out.extend(self.ancestors(i, false).iter().cloned());
            }
            if !d.module
                && let Some(s) = resolved(&d.supers, &[]).first()
            {
                out.extend(self.ancestors(s, false).iter().cloned());
            }
        }
        let mut seen = HashSet::new();
        out.retain(|x| seen.insert(x.clone()));
        out.truncate(ANCESTORS);
        let out = Rc::new(out);
        self.ancestors.borrow_mut().insert(k, out.clone());
        out
    }

    /// Where a call of `m` on an instance of `key` (`single`: on the class object)
    /// finds its method in the project.
    fn lookup(&self, key: &str, single: bool, m: &str) -> Option<Side> {
        self.ancestors(key, single)
            .iter()
            .find(|(a, s)| {
                let d = self.class_data(a);
                if *s {
                    d.smethods.contains_key(m)
                } else {
                    d.imethods.contains_key(m)
                }
            })
            .cloned()
    }

    /// `sub` (its `sub_single` side) has `base` (its `base_single` side) among its
    /// ancestors.
    fn descends(&self, sub: &str, sub_single: bool, base: &str, base_single: bool) -> bool {
        self.ancestors(sub, sub_single)
            .iter()
            .any(|(a, s)| a == base && *s == base_single)
    }

    /// The class-like scope a `def` (or any node) belongs to, and whether it is the
    /// singleton side (`def self.x`, `class << self`). None: the top level.
    fn class_scope(&self, f: &RFile, n: Node) -> (Option<String>, bool) {
        let src = &f.src;
        let mut single = false;
        if n.kind() == "singleton_method" {
            match n.child_by_field_name("object") {
                Some(o) if o.kind() == "self" => single = true,
                Some(o) => {
                    return (self.resolve(f, o, text(o, src), false), true);
                }
                None => {}
            }
        }
        let mut cur = n.parent();
        while let Some(p) = cur {
            match p.kind() {
                "singleton_class" => {
                    if p.child_by_field_name("value")
                        .is_some_and(|v| v.kind() == "self")
                    {
                        single = true;
                    }
                }
                "class" | "module" => return (Some(self.scope_key(f, p)), single),
                "call" if class_new(p, src).is_some() && in_block_of(p, n) => {
                    return (Some(self.scope_key(f, p)), single);
                }
                _ => {}
            }
            cur = p.parent();
        }
        (None, single)
    }

    /// What `self` is at `n`.
    fn self_ty(&self, f: &RFile, n: Node) -> Ty {
        let src = &f.src;
        let mut in_method = false;
        let mut cur = Some(n);
        while let Some(p) = cur {
            match p.kind() {
                "method" => in_method = true,
                "singleton_method" => {
                    return match self.class_scope(f, p) {
                        (Some(k), _) => Ty::Meta(k),
                        (None, _) => Ty::Unknown(None),
                    };
                }
                "singleton_class" => {
                    return match self.class_scope(f, p).0 {
                        Some(k) => Ty::Meta(k),
                        None => Ty::Unknown(None),
                    };
                }
                "class" | "module" => {
                    let k = self.scope_key(f, p);
                    return if in_method { Ty::Inst(k) } else { Ty::Meta(k) };
                }
                "call" if class_new(p, src).is_some() && in_block_of(p, n) => {
                    let k = self.scope_key(f, p);
                    return if in_method { Ty::Inst(k) } else { Ty::Meta(k) };
                }
                _ => {}
            }
            cur = p.parent();
        }
        Ty::Unknown(None)
    }

    /// An untyped name's class: `parse_context` → `ParseContext`, also the longest
    /// `_`-suffix (`strict2_parse_context`). Modules are left out (no instance).
    fn hint_class(&self, f: &RFile, at: Node, hint: &str) -> Option<String> {
        let h = hint.trim_start_matches(['@', '$', '_']);
        let parts: Vec<&str> = h.split('_').filter(|p| !p.is_empty()).collect();
        for i in 0..parts.len() {
            let c = camel(&parts[i..].join("_"));
            if c.len() < 3 || !c.starts_with(|x: char| x.is_ascii_uppercase()) {
                continue;
            }
            if let Some(k) = self.resolve(f, at, &c, false)
                && !self.class_data(&k).module
            {
                return Some(k);
            }
        }
        None
    }

    /// An untyped value with a hint that names a class is an instance of it.
    fn firm(&self, f: &RFile, at: Node, t: Ty) -> Ty {
        match t {
            Ty::Unknown(Some(h)) => match self.hint_class(f, at, &h) {
                Some(k) => Ty::Inst(k),
                None => Ty::Unknown(Some(h)),
            },
            t => t,
        }
    }

    fn expr_ty(&self, f: &RFile, e: Node, depth: usize) -> Ty {
        if depth > DEPTH {
            return Ty::Unknown(None);
        }
        let src = &f.src;
        match e.kind() {
            "self" => self.self_ty(f, e),
            "nil" => Ty::Nil,
            "constant" | "scope_resolution" => match self.resolve(f, e, text(e, src), false) {
                Some(k) => Ty::Meta(k),
                None => Ty::Foreign,
            },
            k if LITERALS.contains(&k) => Ty::Foreign,
            "parenthesized_statements"
            | "begin_block"
            | "begin"
            | "then"
            | "else"
            | "body_statement"
            | "block_body" => {
                let mut c = e.walk();
                let last = e
                    .named_children(&mut c)
                    .filter(|x| !matches!(x.kind(), "comment" | "rescue" | "ensure" | "else"))
                    .last();
                last.map_or(Ty::Nil, |x| self.expr_ty(f, x, depth + 1))
            }
            "if" | "unless" | "elsif" => self.unify(
                [
                    e.child_by_field_name("consequence"),
                    e.child_by_field_name("alternative"),
                ]
                .into_iter()
                .flatten()
                .map(|x| self.expr_ty(f, x, depth + 1)),
            ),
            "if_modifier" | "unless_modifier" => e
                .child_by_field_name("body")
                .map_or(Ty::Nil, |x| self.expr_ty(f, x, depth + 1)),
            "case" => {
                let mut c = e.walk();
                let arms: Vec<Node> = e
                    .named_children(&mut c)
                    .filter_map(|x| match x.kind() {
                        "when" => x.child_by_field_name("body"),
                        "else" => Some(x),
                        _ => None,
                    })
                    .collect();
                self.unify(arms.into_iter().map(|x| self.expr_ty(f, x, depth + 1)))
            }
            "identifier" => {
                let name = text(e, src);
                if let Some(t) = self.local_ty(f, e, name, depth) {
                    return t;
                }
                let st = self.self_ty(f, e);
                self.send_ty(f, e, st, name, depth)
            }
            "instance_variable" => {
                let name = text(e, src);
                match self.self_ty(f, e) {
                    Ty::Inst(k) => self.ivar_ty(&k, false, name, depth),
                    Ty::Meta(k) => self.ivar_ty(&k, true, name, depth),
                    _ => Ty::Unknown(Some(name.trim_start_matches('@').to_string())),
                }
            }
            "class_variable" | "global_variable" => Ty::Unknown(Some(
                text(e, src).trim_start_matches(['@', '$']).to_string(),
            )),
            "call" => self.call_ty(f, e, depth),
            "element_reference" => {
                let mut c = e.walk();
                let key = e
                    .named_children(&mut c)
                    .skip(1)
                    .find(|x| x.kind() != "comment");
                let hint = key.and_then(|k| match k.kind() {
                    "simple_symbol" => Some(text(k, src).trim_start_matches(':').to_string()),
                    "string" => Some(text(k, src).trim_matches(['"', '\'']).to_string()),
                    _ => None,
                });
                Ty::Unknown(hint.filter(|h| h.chars().all(|c| c.is_alphanumeric() || c == '_')))
            }
            "binary" => {
                let op = e
                    .child_by_field_name("operator")
                    .map_or("", |o| text(o, src));
                let l = e.child_by_field_name("left");
                let r = e.child_by_field_name("right");
                match op {
                    "||" | "or" => self.unify(
                        [l, r]
                            .into_iter()
                            .flatten()
                            .map(|x| self.expr_ty(f, x, depth + 1)),
                    ),
                    "&&" | "and" => r.map_or(Ty::Unknown(None), |x| self.expr_ty(f, x, depth + 1)),
                    _ => match l.map(|x| self.expr_ty(f, x, depth + 1)) {
                        Some(Ty::Foreign) => Ty::Foreign,
                        _ => Ty::Unknown(None),
                    },
                }
            }
            "conditional" => self.unify(
                [
                    e.child_by_field_name("consequence"),
                    e.child_by_field_name("alternative"),
                ]
                .into_iter()
                .flatten()
                .map(|x| self.expr_ty(f, x, depth + 1)),
            ),
            "assignment" | "operator_assignment" => e
                .child_by_field_name("right")
                .map_or(Ty::Unknown(None), |x| self.expr_ty(f, x, depth + 1)),
            _ => Ty::Unknown(None),
        }
    }

    fn call_ty(&self, f: &RFile, call: Node, depth: usize) -> Ty {
        let src = &f.src;
        let Some(m) = call.child_by_field_name("method").map(|x| text(x, src)) else {
            return Ty::Unknown(None);
        };
        let rt = match call.child_by_field_name("receiver") {
            None => self.self_ty(f, call),
            Some(r) => {
                let t = self.expr_ty(f, r, depth + 1);
                self.firm(f, r, t)
            }
        };
        if class_new(call, src).is_some() {
            return Ty::Meta(self.scope_key(f, call));
        }
        self.send_ty(f, call, rt, m, depth)
    }

    /// What a call of `m` on a value of type `rt` gives.
    fn send_ty(&self, f: &RFile, at: Node, rt: Ty, m: &str, depth: usize) -> Ty {
        if m == "new" {
            return match rt {
                Ty::Meta(k) => Ty::Inst(k),
                Ty::Foreign => Ty::Foreign,
                _ => Ty::Unknown(None),
            };
        }
        if m == "class" {
            return match rt {
                Ty::Inst(k) => Ty::Meta(k),
                Ty::Foreign | Ty::Nil => Ty::Foreign,
                _ => Ty::Unknown(None),
            };
        }
        if SELF_RESULTS.contains(&m) && matches!(rt, Ty::Inst(_) | Ty::Meta(_)) {
            return rt;
        }
        match &rt {
            Ty::Inst(_) | Ty::Meta(_) => self
                .method_ret(f, at, &rt, m, depth)
                .unwrap_or_else(|| Ty::Unknown(Some(m.to_string()))),
            _ if ELEMENTS.contains(&m) => Ty::Unknown(None),
            Ty::Foreign | Ty::Nil => Ty::Foreign,
            Ty::Unknown(_) if CORE_RESULTS.contains(&m) => Ty::Foreign,
            Ty::Unknown(_) => Ty::Unknown(Some(m.to_string())),
        }
    }

    /// What a call of `m` on a value of type `rt` returns; None when the project has no
    /// such method there.
    fn method_ret(&self, _f: &RFile, _at: Node, rt: &Ty, m: &str, depth: usize) -> Option<Ty> {
        if depth > DEPTH {
            return None;
        }
        let (k, single) = match rt {
            Ty::Inst(k) => (k, false),
            Ty::Meta(k) => (k, true),
            _ => return None,
        };
        let (owner, side) = self.lookup(k, single, m)?;
        let d = self.class_data(&owner);
        if (side && d.sattrs.contains(m)) || (!side && d.attrs.contains(m)) {
            return Some(self.ivar_ty(&owner, side, &format!("@{m}"), depth + 1));
        }
        let defs = if side {
            d.smethods.get(m)
        } else {
            d.imethods.get(m)
        };
        let tys: Vec<Ty> = defs
            .into_iter()
            .flatten()
            .map(|s| self.ret_of(s, depth + 1))
            .collect();
        Some(match self.unify(tys) {
            Ty::Nil => Ty::Unknown(Some(m.to_string())),
            t => t,
        })
    }

    /// What the `def` at `site` returns: its last expression and its `return`s.
    fn ret_of(&self, site: &Site, depth: usize) -> Ty {
        if let Some(t) = self.rets.borrow().get(site) {
            return t.clone();
        }
        self.rets
            .borrow_mut()
            .insert(site.clone(), Ty::Unknown(None));
        let Some(f) = self.file(&site.0) else {
            return Ty::Unknown(None);
        };
        let Some(d) = node_at(&f, site.1, &["method", "singleton_method"]) else {
            return Ty::Unknown(None);
        };
        let mut tys = Vec::new();
        if let Some(b) = d.child_by_field_name("body") {
            let last = if b.kind() == "body_statement" {
                let mut c = b.walk();
                b.named_children(&mut c)
                    .filter(|x| !matches!(x.kind(), "comment" | "rescue" | "else" | "ensure"))
                    .last()
            } else {
                Some(b)
            };
            if let Some(l) = last
                && l.kind() != "return"
            {
                tys.push(self.expr_ty(&f, l, depth + 1));
            }
            let mut stack = vec![b];
            while let Some(n) = stack.pop() {
                if n.kind() == "return" {
                    let mut c = n.walk();
                    let v = n.named_children(&mut c).next().and_then(|a| {
                        if a.kind() == "argument_list" {
                            a.named_child(0)
                        } else {
                            Some(a)
                        }
                    });
                    tys.push(v.map_or(Ty::Nil, |v| self.expr_ty(&f, v, depth + 1)));
                    continue;
                }
                if matches!(
                    n.kind(),
                    "method" | "singleton_method" | "class" | "module" | "lambda"
                ) {
                    continue;
                }
                let mut c = n.walk();
                stack.extend(n.named_children(&mut c));
            }
        }
        let t = match self.unify(tys) {
            Ty::Nil => Ty::Unknown(None),
            t => t,
        };
        self.rets.borrow_mut().insert(site.clone(), t.clone());
        t
    }

    /// The values assigned to each instance variable in the bodies of `key`: in its
    /// instance methods (`single` false) or on its class object (`single`).
    fn ivar_sites(&self, key: &str, single: bool) -> IvarSites {
        let k = (key.to_string(), single);
        if let Some(v) = self.ivar_sites.borrow().get(&k) {
            return v.clone();
        }
        let d = self.class_data(key);
        let mut out: HashMap<String, Vec<Site>> = HashMap::new();
        for (path, byte) in &d.bodies {
            let Some(f) = self.file(path) else { continue };
            let Some(body) = node_at(&f, *byte, &["class", "module", "call"]) else {
                continue;
            };
            let mut stack = vec![body];
            while let Some(n) = stack.pop() {
                if n.id() != body.id()
                    && (matches!(n.kind(), "class" | "module")
                        || (n.kind() == "call" && class_new(n, &f.src).is_some()))
                {
                    continue;
                }
                if matches!(n.kind(), "assignment" | "operator_assignment")
                    && let (Some(l), Some(r)) = (
                        n.child_by_field_name("left"),
                        n.child_by_field_name("right"),
                    )
                    && l.kind() == "instance_variable"
                {
                    let side = matches!(self.self_ty(&f, n), Ty::Meta(_));
                    if side == single {
                        out.entry(text(l, &f.src).to_string())
                            .or_default()
                            .push((path.clone(), r.start_byte()));
                    }
                }
                let mut c = n.walk();
                stack.extend(n.named_children(&mut c));
            }
        }
        let out = Rc::new(out);
        self.ivar_sites.borrow_mut().insert(k, out.clone());
        out
    }

    /// What instance variable `name` of an object of `key` holds: every value assigned
    /// to it in `key` and its ancestors.
    fn ivar_ty(&self, key: &str, single: bool, name: &str, depth: usize) -> Ty {
        let k = (key.to_string(), single, name.to_string());
        if let Some(t) = self.ivars.borrow().get(&k) {
            return t.clone();
        }
        let bare = name.trim_start_matches('@').to_string();
        self.ivars
            .borrow_mut()
            .insert(k.clone(), Ty::Unknown(Some(bare.clone())));
        let mut tys = Vec::new();
        for (a, s) in self.ancestors(key, single).iter() {
            let sites = self.ivar_sites(a, *s);
            for (path, byte) in sites.get(name).into_iter().flatten() {
                let Some(f) = self.file(path) else { continue };
                let Some(r) = f.tree.root_node().descendant_for_byte_range(*byte, *byte) else {
                    continue;
                };
                // The outermost node that starts there: the whole right side.
                let mut r = r;
                while let Some(p) = r.parent() {
                    if p.start_byte() != *byte
                        || matches!(p.kind(), "assignment" | "operator_assignment")
                    {
                        break;
                    }
                    r = p;
                }
                tys.push(self.expr_ty(&f, r, depth + 1));
            }
        }
        let t = match self.unify(tys) {
            Ty::Nil | Ty::Unknown(None) => Ty::Unknown(Some(bare)),
            t => t,
        };
        self.ivars.borrow_mut().insert(k, t.clone());
        t
    }

    /// The type of local variable `name` at `id` (the last assignment before it in the
    /// scopes around); None when `name` is not a local there (it is a method call).
    fn local_ty(&self, f: &RFile, id: Node, name: &str, depth: usize) -> Option<Ty> {
        let at = id.start_byte();
        let mut cur = id.parent();
        while let Some(s) = cur {
            match s.kind() {
                "block" | "do_block" | "lambda" => {
                    if let Some(t) = self.scope_local(f, s, name, at, depth) {
                        return Some(t);
                    }
                }
                "method" | "singleton_method" | "class" | "module" | "singleton_class"
                | "program" => return self.scope_local(f, s, name, at, depth),
                _ => {}
            }
            cur = s.parent();
        }
        None
    }

    /// The type of block parameter `i` of block `blk`: the matching `yield` argument of
    /// the method the block is given to (`Environment.build do |env|`), or the receiver
    /// for `tap` / `then`.
    fn block_param_ty(&self, f: &RFile, blk: Node, i: usize, depth: usize) -> Option<Ty> {
        if depth > DEPTH {
            return None;
        }
        let src = &f.src;
        let call = blk.parent().filter(|c| c.kind() == "call")?;
        let m = text(call.child_by_field_name("method")?, src);
        let rt = match call.child_by_field_name("receiver") {
            None => self.self_ty(f, call),
            Some(r) => {
                let t = self.expr_ty(f, r, depth + 1);
                self.firm(f, r, t)
            }
        };
        if matches!(m, "tap" | "then" | "yield_self") {
            return (i == 0 && matches!(rt, Ty::Inst(_) | Ty::Meta(_))).then_some(rt);
        }
        let (k, single) = match &rt {
            Ty::Inst(k) => (k.as_str(), false),
            Ty::Meta(k) => (k.as_str(), true),
            _ => return None,
        };
        let (owner, side) = self.lookup(k, single, m)?;
        let d = self.class_data(&owner);
        let defs = if side {
            d.smethods.get(m)
        } else {
            d.imethods.get(m)
        };
        let mut tys = Vec::new();
        for (path, byte) in defs.into_iter().flatten() {
            let Some(df) = self.file(path) else { continue };
            let Some(dn) = node_at(&df, *byte, &["method", "singleton_method"]) else {
                continue;
            };
            let mut stack: Vec<Node> = dn.child_by_field_name("body").into_iter().collect();
            while let Some(n) = stack.pop() {
                if matches!(n.kind(), "method" | "singleton_method" | "class" | "module") {
                    continue;
                }
                if n.kind() == "yield" {
                    let arg = n
                        .named_child(0)
                        .filter(|a| a.kind() == "argument_list")
                        .and_then(|a| a.named_child(u32::try_from(i).ok()?));
                    if let Some(a) = arg {
                        tys.push(self.expr_ty(&df, a, depth + 1));
                    }
                    continue;
                }
                let mut c = n.walk();
                stack.extend(n.named_children(&mut c));
            }
        }
        match self.unify(tys) {
            Ty::Nil | Ty::Unknown(None) => None,
            t => Some(t),
        }
    }

    fn scope_local(
        &self,
        f: &RFile,
        scope: Node,
        name: &str,
        at: usize,
        depth: usize,
    ) -> Option<Ty> {
        let src = &f.src;
        if let Some(ps) = scope.child_by_field_name("parameters") {
            for (i, p) in param_names(ps).into_iter().enumerate() {
                if text(p, src) == name && p.start_byte() < at {
                    if matches!(scope.kind(), "block" | "do_block")
                        && let Some(t) = self.block_param_ty(f, scope, i, depth)
                    {
                        return Some(t);
                    }
                    return Some(Ty::Unknown(Some(name.to_string())));
                }
            }
        }
        // The last assignment that ends before the use.
        let mut best: Option<(usize, Option<Node>)> = None;
        let body = match scope.kind() {
            "method" | "singleton_method" | "block" | "do_block" | "lambda" => {
                scope.child_by_field_name("body")
            }
            "class" | "module" | "singleton_class" => scope.child_by_field_name("body"),
            _ => Some(scope),
        };
        let body = body?;
        let mut stack = vec![body];
        while let Some(n) = stack.pop() {
            if n.start_byte() >= at {
                continue;
            }
            if n.id() != body.id()
                && matches!(
                    n.kind(),
                    "method"
                        | "singleton_method"
                        | "class"
                        | "module"
                        | "singleton_class"
                        | "block"
                        | "do_block"
                        | "lambda"
                )
            {
                continue;
            }
            match n.kind() {
                "assignment" | "operator_assignment" => {
                    if let Some(l) = n.child_by_field_name("left") {
                        if l.kind() == "identifier" && text(l, src) == name {
                            if n.end_byte() <= at && best.is_none_or(|b| b.0 < n.start_byte()) {
                                best = Some((n.start_byte(), n.child_by_field_name("right")));
                            } else if n.end_byte() > at && best.is_none() {
                                best = Some((n.start_byte(), None));
                            }
                        } else if l.kind() == "left_assignment_list" {
                            let mut c = l.walk();
                            if l.named_children(&mut c)
                                .any(|x| x.kind() == "identifier" && text(x, src) == name)
                                && best.is_none_or(|b| b.0 < n.start_byte())
                            {
                                best = Some((n.start_byte(), None));
                            }
                        }
                    }
                }
                "for" => {
                    if let Some(p) = n.child_by_field_name("pattern")
                        && text(p, src) == name
                        && best.is_none_or(|b| b.0 < n.start_byte())
                    {
                        best = Some((n.start_byte(), None));
                    }
                }
                "exception_variable" => {
                    let mut c = n.walk();
                    if n.named_children(&mut c).any(|x| text(x, src) == name)
                        && best.is_none_or(|b| b.0 < n.start_byte())
                    {
                        best = Some((n.start_byte(), None));
                    }
                }
                _ => {}
            }
            let mut c = n.walk();
            stack.extend(n.named_children(&mut c));
        }
        let (_, right) = best?;
        Some(match right {
            Some(r) => match self.expr_ty(f, r, depth + 1) {
                Ty::Nil | Ty::Unknown(None) => Ty::Unknown(Some(name.to_string())),
                Ty::Unknown(Some(h)) => match self.hint_class(f, r, &h) {
                    Some(k) => Ty::Inst(k),
                    None => Ty::Unknown(Some(name.to_string())),
                },
                t => t,
            },
            None => Ty::Unknown(Some(name.to_string())),
        })
    }

    /// The definitions of `name` on the given lines: (class or module, singleton side,
    /// `module_function`); None for a top-level `def`.
    fn defs_on(&self, name: &str, lines: &[(String, usize)]) -> Vec<(Option<String>, bool)> {
        let mut out = Vec::new();
        for (p, line) in lines {
            let Some(f) = is_rb(p).then(|| self.file(p)).flatten() else {
                continue;
            };
            for n in uses_on_line(&f, *line, name) {
                if def_name_of(n, &f.src, name).is_some() {
                    let d = n.parent().unwrap_or(n);
                    let d = if d.kind() == "argument_list" {
                        d.parent().unwrap_or(d)
                    } else {
                        d
                    };
                    let (o, s) = self.class_scope(&f, d);
                    out.push((o, s));
                }
            }
        }
        out
    }
}

/// The class-like scope `n` is in: the nearest `class`, `module` or `Class.new` block
/// (`n` itself when it is one).
fn enclosing_scope(n: Node) -> Option<Node> {
    let mut prev = n;
    let mut cur = Some(n);
    while let Some(p) = cur {
        match p.kind() {
            "class" | "module" => return Some(p),
            "call"
                if p.child_by_field_name("block")
                    .is_some_and(|b| b.id() == prev.id() || p.id() == n.id())
                    && p.child_by_field_name("receiver")
                        .is_some_and(|r| matches!(r.kind(), "constant" | "scope_resolution")) =>
            {
                // `Class.new(Base) do … end`: checked by the caller with the source.
                if p.child_by_field_name("method")
                    .is_some_and(|m| m.end_byte() - m.start_byte() == 3)
                {
                    return Some(p);
                }
            }
            _ => {}
        }
        prev = p;
        cur = p.parent();
    }
    None
}

/// `Class.new(Base)`, `Module.new`, `Struct.new(…)`, `Data.define(…)`: the call's
/// superclass argument (None for `Module.new`, a `Struct`).
fn class_new<'t>(n: Node<'t>, src: &str) -> Option<Option<Node<'t>>> {
    if n.kind() != "call" {
        return None;
    }
    let r = n.child_by_field_name("receiver")?;
    let m = text(n.child_by_field_name("method")?, src);
    let base = text(r, src).trim_start_matches("::");
    let first = || {
        n.child_by_field_name("arguments")
            .and_then(|a| a.named_child(0))
    };
    match (base, m) {
        ("Class", "new") => Some(first().filter(|a| {
            !matches!(
                a.kind(),
                "pair" | "block_argument" | "splat_argument" | "hash_splat_argument"
            )
        })),
        ("Module", "new") | ("Struct", "new") | ("Data", "define") => Some(None),
        _ => None,
    }
}

/// The constant a `Class.new` call is assigned to (`Filters = Class.new(…)`).
fn const_holding(n: Node) -> Option<Node> {
    let p = n.parent()?;
    if matches!(p.kind(), "assignment" | "operator_assignment")
        && p.child_by_field_name("right")
            .is_some_and(|r| r.id() == n.id())
    {
        return p
            .child_by_field_name("left")
            .filter(|l| l.kind() == "constant");
    }
    None
}

/// `n` is inside the block of call `c`.
fn in_block_of(c: Node, n: Node) -> bool {
    c.child_by_field_name("block")
        .is_some_and(|b| b.start_byte() <= n.start_byte() && n.end_byte() <= b.end_byte())
}

/// The parameter names in a parameter list.
fn param_names(ps: Node) -> Vec<Node> {
    let mut out = Vec::new();
    let mut c = ps.walk();
    for p in ps.named_children(&mut c) {
        match p.kind() {
            "identifier" => out.push(p),
            "optional_parameter"
            | "keyword_parameter"
            | "splat_parameter"
            | "hash_splat_parameter"
            | "block_parameter" => {
                out.extend(p.child_by_field_name("name"));
            }
            "destructured_parameter" => out.extend(param_names(p)),
            _ => {}
        }
    }
    if let Some(l) = ps.child_by_field_name("locals") {
        out.push(l);
    }
    out
}

/// The symbol names among a call's arguments (`:a`, `"a"`).
fn symbol_args<'t>(call: Node<'t>, src: &str) -> Vec<(Node<'t>, String)> {
    let Some(a) = call.child_by_field_name("arguments") else {
        return Vec::new();
    };
    let mut c = a.walk();
    a.named_children(&mut c)
        .filter_map(|x| match x.kind() {
            "simple_symbol" => Some((x, text(x, src).trim_start_matches(':').to_string())),
            "string" if x.named_child_count() <= 1 => {
                Some((x, text(x, src).trim_matches(['"', '\'']).to_string()))
            }
            _ => None,
        })
        .collect()
}

/// Record what the class-like node `n` (a `class` / `module` node or a `Class.new` call)
/// says in `d`.
fn collect(f: &RFile, n: Node, d: &mut ClsData) {
    let src = &f.src;
    d.bodies.push((f.path.clone(), n.start_byte()));
    let body = match n.kind() {
        "class" => {
            if let Some(s) = n
                .child_by_field_name("superclass")
                .and_then(|s| s.named_child(0))
            {
                d.supers.push((f.path.clone(), s.start_byte()));
            }
            n.child_by_field_name("body")
        }
        "module" => {
            d.module = true;
            n.child_by_field_name("body")
        }
        _ => {
            match class_new(n, src) {
                Some(Some(base)) => d.supers.push((f.path.clone(), base.start_byte())),
                Some(None) => {
                    let base = n
                        .child_by_field_name("receiver")
                        .map_or("", |r| text(r, src));
                    if base.ends_with("Module") {
                        d.module = true;
                    } else {
                        d.foreign_base = true;
                    }
                    // `Struct.new(:a, :b)`: readers and writers of each member.
                    for (_, s) in symbol_args(n, src) {
                        d.attrs.insert(s.clone());
                        d.imethods
                            .entry(s)
                            .or_default()
                            .push((f.path.clone(), n.start_byte()));
                    }
                }
                None => {}
            }
            n.child_by_field_name("block")
                .and_then(|b| b.child_by_field_name("body"))
        }
    };
    if let Some(b) = body {
        let mut mf = false;
        members(f, b, d, false, &mut mf);
    }
}

/// The members a class body declares (`single`: inside `class << self`).
fn members(f: &RFile, body: Node, d: &mut ClsData, single: bool, mf: &mut bool) {
    let src = &f.src;
    let mut c = body.walk();
    let kids: Vec<Node> = body.named_children(&mut c).collect();
    for k in kids {
        let site = (f.path.clone(), k.start_byte());
        match k.kind() {
            "method" => {
                let Some(name) = k
                    .child_by_field_name("name")
                    .map(|x| text(x, src).to_string())
                else {
                    continue;
                };
                if single || *mf {
                    d.smethods
                        .entry(name.clone())
                        .or_default()
                        .push(site.clone());
                }
                if !single {
                    d.imethods.entry(name).or_default().push(site);
                }
            }
            "singleton_method" => {
                if k.child_by_field_name("object")
                    .is_some_and(|o| o.kind() == "self")
                    && let Some(name) = k.child_by_field_name("name")
                {
                    d.smethods
                        .entry(text(name, src).to_string())
                        .or_default()
                        .push(site);
                }
            }
            "singleton_class" => {
                if k.child_by_field_name("value")
                    .is_some_and(|v| v.kind() == "self")
                    && let Some(b) = k.child_by_field_name("body")
                {
                    members(f, b, d, true, &mut false);
                }
            }
            "alias" => {
                if let Some(a) = k.child_by_field_name("name") {
                    let t = if single {
                        &mut d.smethods
                    } else {
                        &mut d.imethods
                    };
                    t.entry(text(a, src).trim_start_matches(':').to_string())
                        .or_default()
                        .push(site);
                }
            }
            "call" if k.child_by_field_name("receiver").is_none() => {
                let m = k.child_by_field_name("method").map_or("", |x| text(x, src));
                let args = || {
                    k.child_by_field_name("arguments").map(|a| {
                        let mut c = a.walk();
                        a.named_children(&mut c).collect::<Vec<_>>()
                    })
                };
                match m {
                    "include" | "prepend" | "extend" => {
                        for a in args().unwrap_or_default() {
                            if a.kind() == "self" && m == "extend" {
                                d.extend_self = true;
                            } else if matches!(a.kind(), "constant" | "scope_resolution") {
                                let s = (f.path.clone(), a.start_byte());
                                match (m, single) {
                                    ("extend", _) | ("include", true) => d.extends.push(s),
                                    ("prepend", false) => d.prepends.push(s),
                                    _ => d.includes.push(s),
                                }
                            }
                        }
                    }
                    "attr_reader" | "attr_accessor" | "attr_writer" | "attr" => {
                        for (_, s) in symbol_args(k, src) {
                            let (t, at) = if single {
                                (&mut d.smethods, &mut d.sattrs)
                            } else {
                                (&mut d.imethods, &mut d.attrs)
                            };
                            if m != "attr_writer" {
                                at.insert(s.clone());
                                t.entry(s.clone()).or_default().push(site.clone());
                            }
                            if m != "attr_reader" && m != "attr" {
                                t.entry(format!("{s}=")).or_default().push(site.clone());
                            }
                        }
                    }
                    "module_function" => {
                        let syms = symbol_args(k, src);
                        if syms.is_empty() {
                            *mf = true;
                        }
                        for (_, s) in syms {
                            d.smethods.entry(s).or_default().push(site.clone());
                        }
                    }
                    "alias_method" | "define_method" => {
                        if let Some((_, s)) = symbol_args(k, src).into_iter().next() {
                            let t = if single {
                                &mut d.smethods
                            } else {
                                &mut d.imethods
                            };
                            t.entry(s).or_default().push(site);
                        }
                    }
                    "delegate" | "def_delegators" | "def_instance_delegators" => {
                        let skip = usize::from(m != "delegate");
                        for (_, s) in symbol_args(k, src).into_iter().skip(skip) {
                            d.imethods.entry(s).or_default().push(site.clone());
                        }
                    }
                    "def_delegator" | "def_instance_delegator" => {
                        let syms = symbol_args(k, src);
                        if let Some((_, s)) = syms.get(2).or(syms.get(1)) {
                            d.imethods.entry(s.clone()).or_default().push(site);
                        }
                    }
                    // `private def x`, `protected def x`, `private_class_method def self.x`.
                    _ => {
                        if let Some(a) = k.child_by_field_name("arguments") {
                            members(f, a, d, single, mf);
                        }
                    }
                }
            }
            // Methods defined under a condition (`if RUBY_VERSION …`).
            "if" | "unless" | "then" | "else" | "elsif" | "begin" | "body_statement" => {
                members(f, k, d, single, mf);
            }
            _ => {}
        }
    }
}

/// The nodes on 1-based `line` that spell `name`: identifiers (a call's method, a
/// variable, a `def` name, a parameter), constants, and symbols (`:name`, `name:`).
fn uses_on_line<'t>(f: &'t RFile, line: usize, name: &str) -> Vec<Node<'t>> {
    let Some((start, row)) = f.line_text(line) else {
        return Vec::new();
    };
    if name.is_empty() {
        return Vec::new();
    }
    let bytes = row.as_bytes();
    let is_word = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b >= 0x80;
    let last_word = name.as_bytes().last().is_some_and(|&b| is_word(b));
    let mut out = Vec::new();
    let mut i = 0;
    while let Some(k) = row.cut(i..).find(name) {
        let s = i + k;
        let e = s + name.len();
        i = s + 1;
        if (s > 0 && (is_word(bytes[s - 1]) || matches!(bytes[s - 1], b'@' | b'$')))
            || (last_word
                && e < bytes.len()
                && (is_word(bytes[e]) || matches!(bytes[e], b'?' | b'!')))
        {
            continue;
        }
        let Some(n) = f
            .tree
            .root_node()
            .descendant_for_byte_range(start + s, start + e)
        else {
            continue;
        };
        let t = text(n, &f.src);
        let ok = match n.kind() {
            "identifier" | "constant" | "hash_key_symbol" => t == name,
            "simple_symbol" => t.strip_prefix(':') == Some(name),
            "string_content" | "heredoc_content" => true,
            _ => false,
        };
        if ok && !out.iter().any(|x: &Node| x.id() == n.id()) {
            out.push(n);
        }
    }
    out
}

/// `n` (a use of `name`) defines a method of that name: a `def` name, or a symbol of an
/// `attr_*` / `alias_method` / `define_method` call. Returns the defining node.
fn def_name_of<'t>(n: Node<'t>, src: &str, name: &str) -> Option<Node<'t>> {
    let p = n.parent()?;
    match p.kind() {
        "method" | "singleton_method"
            if p.child_by_field_name("name")
                .is_some_and(|x| x.id() == n.id()) =>
        {
            Some(p)
        }
        "argument_list" if n.kind() == "simple_symbol" => {
            let c = p.parent().filter(|c| c.kind() == "call")?;
            if c.child_by_field_name("receiver").is_some() {
                return None;
            }
            let m = text(c.child_by_field_name("method")?, src);
            let first = p.named_child(0).is_some_and(|x| x.id() == n.id());
            let defines = match m {
                "attr_reader" | "attr_accessor" | "attr" | "delegate" => true,
                "alias_method" | "define_method" => first,
                _ => false,
            };
            (defines && text(n, src).trim_start_matches(':') == name).then_some(c)
        }
        _ => None,
    }
}

/// The method at `--at`.
struct Target {
    def: Def,
    name: String,
    /// The class or module that defines it; None for a top-level `def` (a private
    /// method of every object).
    owner: Option<String>,
    single: bool,
    /// `module_function`: also an instance method.
    both: bool,
}

fn find_target(cx: &Cx, f: &RFile, name: &str, at_line: usize) -> Option<Target> {
    let src = &f.src;
    let row = at_line.checked_sub(1)?;
    let mut defs = Vec::new();
    let mut stack = vec![f.tree.root_node()];
    while let Some(n) = stack.pop() {
        if matches!(n.kind(), "method" | "singleton_method")
            && n.child_by_field_name("name")
                .is_some_and(|x| text(x, src) == name)
        {
            defs.push(n);
        }
        let mut c = n.walk();
        stack.extend(n.named_children(&mut c));
    }
    let d = defs
        .iter()
        .copied()
        .find(|d| {
            let nr = d
                .child_by_field_name("name")
                .map_or(0, |x| x.start_position().row);
            d.start_position().row <= row && row <= nr
        })
        .or_else(|| {
            defs.iter()
                .copied()
                .filter(|d| d.start_position().row <= row && row <= d.end_position().row)
                .min_by_key(|d| d.byte_range().len())
        });
    // `attr_reader :name` on that line.
    let (node, name_row) = match d {
        Some(d) => (d, d.child_by_field_name("name")?.start_position().row),
        None => {
            let a = uses_on_line(f, at_line, name)
                .into_iter()
                .find_map(|n| def_name_of(n, src, name))?;
            (a, a.start_position().row)
        }
    };
    let (owner, mut single) = cx.class_scope(f, node);
    let mut both = false;
    if let Some(o) = &owner
        && node.kind() == "method"
        && !single
    {
        let cd = cx.class_data(o);
        let here = (f.path.clone(), node.start_byte());
        if cd.smethods.get(name).is_some_and(|v| v.contains(&here)) {
            both = true;
        }
    }
    if node.kind() == "singleton_method" {
        single = true;
    }
    let impl_type = owner
        .as_ref()
        .map(|o| o.rsplit("::").next().unwrap_or(o).to_string());
    let def = Def {
        path: f.path.clone(),
        line: name_row + 1,
        impl_type,
        in_trait: false,
        trait_impl: None,
        has_self: owner.is_some(),
        free: owner.is_none(),
        krate: String::new(),
        module: owner
            .as_ref()
            .map(|o| o.split("::").map(str::to_string).collect())
            .unwrap_or_default(),
        first_row: node.start_position().row,
        last_row: node.end_position().row,
    };
    Some(Target {
        def,
        name: name.to_string(),
        owner,
        single,
        both,
    })
}

/// How a use reaches its method: through `self`, or a receiver expression.
#[derive(Clone, Copy)]
enum Recv<'t> {
    Implicit,
    Expr(Node<'t>),
}

/// Everything one `bind` call knows of the target.
struct Bound<'a> {
    cx: &'a Cx,
    t: &'a Target,
    /// Every project definition of the name: (class or module, singleton side).
    defs: Vec<(Option<String>, bool)>,
    /// Set when a call is the target's only through the subclass rule of [`Bound::on`]:
    /// the receiver's class is an ancestor of the target's.
    hop: Cell<bool>,
    /// Set when a call has a receiver of no known type that may be the target's.
    ducked: Cell<bool>,
}

impl Bound<'_> {
    fn mine(&self, o: &Side) -> bool {
        self.t.owner.as_ref() == Some(&o.0) && (o.1 == self.t.single || self.t.both)
    }

    /// The definition `(owner, single)` is the target or overrides it.
    fn family(&self, d: &(Option<String>, bool)) -> bool {
        let t = self.t;
        if d.0 == t.owner && (d.1 == t.single || t.both) {
            return true;
        }
        match (&d.0, &t.owner) {
            (Some(o), Some(to)) => self.cx.descends(o, d.1, to, t.single),
            _ => false,
        }
    }

    /// Duck typing: no type says which method runs.
    fn duck(&self, core: &[&str]) -> Verdict {
        if core.binary_search(&self.t.name.as_str()).is_ok() {
            return Verdict::Possible;
        }
        if self.defs.iter().all(|d| self.family(d)) {
            Verdict::This
        } else {
            Verdict::Possible
        }
    }

    /// A call on an object of `key` (`single`: on the class object itself).
    fn on(&self, key: &str, single: bool, implicit: bool) -> Verdict {
        let t = self.t;
        let found = self.cx.lookup(key, single, &t.name);
        if found.as_ref().is_some_and(|o| self.mine(o)) {
            return Verdict::This;
        }
        // The object may be an instance of a subclass that has the target.
        if let Some(o) = &t.owner
            && self.cx.descends(o, t.single, key, single)
        {
            self.hop.set(true);
            return Verdict::This;
        }
        if found.is_some() {
            return Verdict::Other;
        }
        if t.owner.is_none() && implicit {
            return Verdict::This;
        }
        let core = if single {
            MODULE_METHODS
        } else {
            OBJECT_METHODS
        };
        if core.binary_search(&t.name.as_str()).is_ok()
            || (self.cx.core_based(key) && CORE_METHODS.binary_search(&t.name.as_str()).is_ok())
        {
            return Verdict::Other;
        }
        self.mixin(key, single)
    }

    /// No ancestor in the project has the name: the method comes from a module mixed in
    /// at run time (`add_filter`, `extend`), or the object is of a subclass. Only module
    /// instance methods and the subclasses' methods can answer.
    fn mixin(&self, key: &str, single: bool) -> Verdict {
        let reach = |d: &(Option<String>, bool)| match &d.0 {
            Some(o) => {
                (!d.1 && self.cx.class_data(o).module) || self.cx.descends(o, d.1, key, single)
            }
            None => false,
        };
        let mut can = self.defs.iter().filter(|d| reach(d));
        if can.clone().next().is_some() && can.all(|d| self.family(d)) {
            Verdict::This
        } else {
            Verdict::Possible
        }
    }

    fn of_ty(&self, f: &RFile, at: Node, ty: Ty, implicit: bool) -> Verdict {
        match self.cx.firm(f, at, ty) {
            Ty::Inst(k) => self.on(&k, false, implicit),
            Ty::Meta(k) => self.on(&k, true, implicit),
            Ty::Foreign | Ty::Nil => Verdict::Other,
            Ty::Unknown(_) if implicit => {
                if self.t.owner.is_none() {
                    Verdict::This
                } else {
                    self.duck(OBJECT_METHODS)
                }
            }
            Ty::Unknown(_) => {
                let v = self.duck(CORE_METHODS);
                if v == Verdict::Possible {
                    self.ducked.set(true);
                }
                v
            }
        }
    }

    /// A `new` call when the target is an `initialize`: `X.new` runs `initialize` on a
    /// new `X`; a bare `new` in a class method, on a new object of `self`'s class.
    fn new_call(&self, f: &RFile, n: Node) -> Verdict {
        let recv = match n.parent() {
            Some(p) if p.kind() == "call" => {
                if p.child_by_field_name("method")
                    .is_none_or(|m| m.id() != n.id())
                {
                    return Verdict::Other;
                }
                p.child_by_field_name("receiver")
                    .map_or(Recv::Implicit, Recv::Expr)
            }
            _ => Recv::Implicit,
        };
        let ty = match recv {
            Recv::Implicit => self.cx.self_ty(f, n),
            Recv::Expr(r) if r.kind() == "self" => self.cx.self_ty(f, r),
            Recv::Expr(r) => self.cx.expr_ty(f, r, 0),
        };
        match self.cx.firm(f, n, ty) {
            Ty::Meta(k) => self.on(&k, false, false),
            Ty::Unknown(_) => {
                let v = self.duck(&[]);
                if v == Verdict::Possible {
                    self.ducked.set(true);
                }
                v
            }
            _ => Verdict::Other,
        }
    }

    fn call(&self, f: &RFile, at: Node, recv: Recv) -> Verdict {
        match recv {
            Recv::Implicit => {
                let st = self.cx.self_ty(f, at);
                self.of_ty(f, at, st, true)
            }
            Recv::Expr(r) if r.kind() == "self" => {
                let st = self.cx.self_ty(f, r);
                self.of_ty(f, at, st, true)
            }
            Recv::Expr(r) => {
                let t = self.cx.expr_ty(f, r, 0);
                self.of_ty(f, r, t, false)
            }
        }
    }

    /// The verdict on one node that spells the name, and whether it only takes the
    /// method as a value (`method(:x)`).
    fn occurrence(&self, f: &RFile, n: Node) -> (Verdict, bool) {
        let src = &f.src;
        let Some(p) = n.parent() else {
            return (Verdict::Other, false);
        };
        match n.kind() {
            "identifier" | "constant" => {
                if def_name_of(n, src, &self.t.name).is_some() {
                    return (Verdict::Other, false);
                }
                match p.kind() {
                    "method_parameters"
                    | "block_parameters"
                    | "lambda_parameters"
                    | "optional_parameter"
                    | "keyword_parameter"
                    | "splat_parameter"
                    | "hash_splat_parameter"
                    | "block_parameter"
                    | "destructured_parameter"
                    | "alias"
                    | "left_assignment_list"
                    | "exception_variable" => {
                        return (Verdict::Other, false);
                    }
                    "call"
                        if p.child_by_field_name("method")
                            .is_some_and(|m| m.id() == n.id()) =>
                    {
                        let recv = p
                            .child_by_field_name("receiver")
                            .map_or(Recv::Implicit, Recv::Expr);
                        return (self.call(f, n, recv), false);
                    }
                    "assignment" | "operator_assignment"
                        if p.child_by_field_name("left")
                            .is_some_and(|l| l.id() == n.id()) =>
                    {
                        return (Verdict::Other, false);
                    }
                    _ => {}
                }
                if n.kind() == "constant" {
                    return (Verdict::Other, false);
                }
                // A bare name: a local variable, else a call with no arguments.
                if self.cx.local_ty(f, n, &self.t.name, 0).is_some() {
                    return (Verdict::Other, false);
                }
                (self.call(f, n, Recv::Implicit), false)
            }
            // A template or a name in a test's string (`"{{ x | rstrip }}"`): the tests
            // walk follows it (`parity::Walk::string_uses`); `--at` reads no string lines.
            "string_content" | "heredoc_content" => {
                if is_test_file(&f.path) {
                    (self.duck(&[]), false)
                } else {
                    (Verdict::Other, false)
                }
            }
            "simple_symbol" => {
                if p.kind() == "block_argument" {
                    // `map(&:name)`: called on each element.
                    return (self.duck(CORE_METHODS), false);
                }
                if p.kind() != "argument_list" || p.named_child(0).is_none_or(|x| x.id() != n.id())
                {
                    return (Verdict::Other, false);
                }
                let Some(c) = p.parent().filter(|c| c.kind() == "call") else {
                    return (Verdict::Other, false);
                };
                let m = c.child_by_field_name("method").map_or("", |x| text(x, src));
                let recv = c
                    .child_by_field_name("receiver")
                    .map_or(Recv::Implicit, Recv::Expr);
                if SENDS.contains(&m) {
                    return (self.call(f, n, recv), false);
                }
                if METHOD_REFS.contains(&m) {
                    // `Foo.instance_method(:x)` takes an instance method of `Foo`.
                    if m.contains("instance")
                        && let Recv::Expr(r) = recv
                    {
                        let t = match self.cx.expr_ty(f, r, 0) {
                            Ty::Meta(k) => Ty::Inst(k),
                            _ => Ty::Unknown(None),
                        };
                        return (self.of_ty(f, r, t, false), true);
                    }
                    return (self.call(f, n, recv), true);
                }
                (Verdict::Other, false)
            }
            _ => (Verdict::Other, false),
        }
    }
}

/// The `super` calls in the body of `def` node `d` (an override of the name).
fn supers_in(d: Node) -> Vec<Node> {
    let mut out = Vec::new();
    let Some(b) = d.child_by_field_name("body") else {
        return out;
    };
    let mut stack = vec![b];
    while let Some(n) = stack.pop() {
        if matches!(n.kind(), "method" | "singleton_method" | "class" | "module") {
            continue;
        }
        if n.kind() == "super" {
            out.push(n);
        }
        let mut c = n.walk();
        stack.extend(n.named_children(&mut c));
    }
    out
}

/// Whether the method that `d` defines (a `def`, or an `attr_*` call) is public:
/// no `private` / `protected` / `module_function` above it in its body, no
/// `private def`, no `private :name`.
fn is_public(d: Node, src: &str, name: &str) -> bool {
    let hides = |t: &str| matches!(t, "private" | "protected" | "module_function");
    let mut n = d;
    if let Some(c) = n
        .parent()
        .and_then(|a| a.parent())
        .filter(|c| n.parent().is_some_and(|a| a.kind() == "argument_list") && c.kind() == "call")
    {
        if c.child_by_field_name("method")
            .is_some_and(|m| hides(text(m, src)))
        {
            return false;
        }
        n = c;
    }
    let Some(body) = n.parent() else {
        return true;
    };
    let mut public = true;
    let mut c = body.walk();
    for k in body.named_children(&mut c) {
        let before = k.start_byte() < n.start_byte();
        match k.kind() {
            "identifier" if before => match text(k, src) {
                "public" => public = true,
                t if hides(t) => public = false,
                _ => {}
            },
            "call" if k.child_by_field_name("receiver").is_none() => {
                let m = k.child_by_field_name("method").map_or("", |m| text(m, src));
                if hides(m) && symbol_args(k, src).iter().any(|(_, s)| s == name) {
                    return false;
                }
            }
            _ => {}
        }
    }
    public
}

/// The lines of file `f` that run each method of a class `X` listed by name: `send`,
/// `public_send` or `__send__` of the parameter of a block over
/// `X.public_instance_methods(…)` or `X.instance_methods(…)`. `of(X, own)` says
/// whether that list holds the target (`own`: the call passed `false`, so only the
/// methods `X` itself defines).
fn reflective_sends(cx: &Cx, f: &RFile, of: &dyn Fn(&str, bool) -> bool) -> Vec<usize> {
    let src = &f.src;
    let mut out = Vec::new();
    let mut stack = vec![f.tree.root_node()];
    while let Some(n) = stack.pop() {
        let mut c = n.walk();
        stack.extend(n.named_children(&mut c));
        if n.kind() != "call"
            || !n.child_by_field_name("method").is_some_and(|m| {
                matches!(text(m, src), "public_instance_methods" | "instance_methods")
            })
        {
            continue;
        }
        let Some(recv) = n
            .child_by_field_name("receiver")
            .filter(|r| matches!(r.kind(), "constant" | "scope_resolution"))
        else {
            continue;
        };
        let own = n
            .child_by_field_name("arguments")
            .and_then(|a| a.named_child(0))
            .is_some_and(|a| a.kind() == "false");
        if !cx
            .resolve(f, recv, text(recv, src), true)
            .is_some_and(|k| of(&k, own))
        {
            continue;
        }
        // The chain on the list (`.sort.each do |m|`): each block's first parameter.
        let mut cur = n;
        while let Some(p) = cur.parent().filter(|p| {
            p.kind() == "call"
                && p.child_by_field_name("receiver")
                    .is_some_and(|r| r.id() == cur.id())
        }) {
            cur = p;
            let Some(block) = p.child_by_field_name("block") else {
                continue;
            };
            let Some(param) = block
                .child_by_field_name("parameters")
                .and_then(|ps| ps.named_child(0))
                .filter(|x| x.kind() == "identifier")
            else {
                continue;
            };
            let m = text(param, src);
            let mut inner = vec![block];
            while let Some(k) = inner.pop() {
                let mut c = k.walk();
                inner.extend(k.named_children(&mut c));
                if k.kind() == "call"
                    && k.child_by_field_name("method")
                        .is_some_and(|x| SENDERS.contains(&text(x, src)))
                    && k.child_by_field_name("arguments")
                        .and_then(|a| a.named_child(0))
                        .is_some_and(|a| a.kind() == "identifier" && text(a, src) == m)
                {
                    out.push(k.start_position().row + 1);
                }
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// The `def` whose name is on 1-based `line`.
fn def_on_line<'t>(f: &'t RFile, line: usize) -> Option<Node<'t>> {
    let row = line.checked_sub(1)?;
    let mut stack = vec![f.tree.root_node()];
    while let Some(n) = stack.pop() {
        if n.start_position().row > row || n.end_position().row < row {
            continue;
        }
        if matches!(n.kind(), "method" | "singleton_method")
            && n.child_by_field_name("name")
                .is_some_and(|x| x.start_position().row == row)
        {
            return Some(n);
        }
        let mut c = n.walk();
        stack.extend(n.named_children(&mut c));
    }
    None
}

/// The function that starts on 1-based `line`: a `def`, or a block call
/// (`test "x" do`, `it "y" do`).
fn fn_on_line<'t>(f: &'t RFile, line: usize) -> Option<Node<'t>> {
    let (start, row) = f.line_text(line)?;
    let col = row.len() - row.trim_start().len();
    let mut n = f
        .tree
        .root_node()
        .descendant_for_byte_range(start + col, start + col)?;
    loop {
        let starts_here = n.start_position().row + 1 == line;
        if starts_here && matches!(n.kind(), "method" | "singleton_method") {
            return Some(n);
        }
        if starts_here && n.kind() == "call" && n.child_by_field_name("block").is_some() {
            return Some(n);
        }
        n = n.parent()?;
    }
}

/// A file of the test side (`test/`, `spec/`, a minitest file): its strings are a
/// test's input, where a registry key reaches the class it names.
fn in_test_tree(p: &str) -> bool {
    is_test_file(p) || p.split('/').any(|c| matches!(c, "test" | "tests" | "spec"))
}

/// Bit `g`: the code of `n` names a word of `groups[g]`. A class word (`Cycle`) counts
/// as a constant or identifier, never in a comment or a string. A `'key'` word counts
/// in a string or symbol (`{% cycle %}`), only on the test side (`data`): a library
/// string names keys by accident (`"errors.argument.include"`).
fn names_groups(n: Node, src: &str, data: bool, groups: &[Vec<String>]) -> u64 {
    let (mut code, mut strs) = (Vec::new(), Vec::new());
    let mut stack = vec![n];
    while let Some(k) = stack.pop() {
        match k.kind() {
            "constant" | "identifier" => code.push(text(k, src)),
            "string_content" | "heredoc_content" => strs.push(text(k, src)),
            "simple_symbol" => strs.push(text(k, src).trim_start_matches(':')),
            "comment" => {}
            _ => {
                let mut c = k.walk();
                stack.extend(k.named_children(&mut c));
            }
        }
    }
    let mut m = 0u64;
    for (g, words) in groups.iter().enumerate() {
        let named =
            words.iter().any(
                |w| match w.strip_prefix('\'').and_then(|x| x.strip_suffix('\'')) {
                    Some(key) => data && strs.iter().any(|d| names_word(d, key)),
                    None => code.contains(&w.as_str()),
                },
            );
        if named {
            m |= 1 << g;
        }
    }
    m
}

/// `w` is in `s` as a whole word.
fn names_word(s: &str, w: &str) -> bool {
    let is_word = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let b = s.as_bytes();
    s.match_indices(w).any(|(i, _)| {
        (i == 0 || !is_word(b[i - 1])) && b.get(i + w.len()).is_none_or(|&c| !is_word(c))
    })
}

impl Spec for RubySpec {
    fn language(&self) -> Language {
        Language::Ruby
    }

    fn enclosing_fns(&self, root: &Path, name: &str, lines: &[(String, usize)]) -> Vec<LineFn> {
        table::RUBY.enclosing_fns(root, name, lines)
    }

    fn in_test_code(&self, root: &Path, lines: &[(String, usize)]) -> Vec<bool> {
        table::RUBY.in_test_code(root, lines)
    }

    fn bodies_name(&self, root: &Path, lines: &[(String, usize)], words: &[String]) -> Vec<bool> {
        table::RUBY.bodies_name(root, lines, words)
    }

    fn walk_depth(&self) -> usize {
        WALK_DEPTH
    }

    fn implicit_words(&self, name: &str) -> &'static [&'static str] {
        if name == "initialize" { &["new"] } else { &[] }
    }

    fn dispatch_needs(&self, root: &Path, callee_at: &str) -> Option<Vec<String>> {
        let cx = Cx::shared(root);
        let (path, line) = parse_at(callee_at).ok()?;
        let f = cx.file(&path)?;
        let d = def_on_line(&f, line)?;
        let name = text(d.child_by_field_name("name")?, &f.src);
        let (Some(owner), single) = cx.class_scope(&f, d) else {
            return None;
        };
        let runtime = cx.runtime_classes(&owner, single, name)?;
        if runtime.is_empty() {
            return None;
        }
        let registry = cx.registry();
        let mut words = Vec::new();
        for k in &runtime {
            words.push(k.rsplit("::").next().unwrap_or(k).to_string());
            for key in registry.get(k).into_iter().flatten() {
                words.push(format!("'{key}'"));
            }
        }
        words.sort();
        words.dedup();
        Some(words)
    }

    fn bodies_name_groups(
        &self,
        root: &Path,
        lines: &[(String, usize)],
        groups: &[Vec<String>],
    ) -> Vec<u64> {
        let cx = Cx::shared(root);
        lines
            .iter()
            .map(|(p, line)| {
                let Some(f) = is_rb(p).then(|| cx.file(p)).flatten() else {
                    return 0;
                };
                fn_on_line(&f, *line).map_or(0, |body| {
                    names_groups(body, &f.src, in_test_tree(p), groups)
                })
            })
            .collect()
    }

    fn setup_groups(
        &self,
        root: &Path,
        tests: &[(String, usize)],
        groups: &[Vec<String>],
    ) -> Vec<u64> {
        // A test class's `setup` runs before each of its tests.
        let cx = Cx::shared(root);
        tests
            .iter()
            .map(|(p, line)| {
                let Some(f) = is_test_file(p).then(|| cx.file(p)).flatten() else {
                    return 0;
                };
                let Some(mut n) = def_on_line(&f, *line) else {
                    return 0;
                };
                while n.kind() != "class" {
                    let Some(up) = n.parent() else {
                        return 0;
                    };
                    n = up;
                }
                let mut m = 0;
                let mut stack: Vec<Node> = n.child_by_field_name("body").into_iter().collect();
                while let Some(k) = stack.pop() {
                    match k.kind() {
                        "method" => {
                            if k.child_by_field_name("name").is_some_and(|x| {
                                matches!(text(x, &f.src), "setup" | "before_setup")
                            }) {
                                m |= names_groups(k, &f.src, true, groups);
                            }
                        }
                        "class" | "module" | "singleton_method" => {}
                        _ => {
                            let mut c = k.walk();
                            stack.extend(k.named_children(&mut c));
                        }
                    }
                }
                m
            })
            .collect()
    }

    fn hook_tests(&self, root: &Path, path: &str, line: usize) -> Option<Vec<(String, usize)>> {
        if !is_test_file(path) {
            return None;
        }
        let f = Cx::shared(root).file(path)?;
        let (start, row) = f.line_text(line)?;
        let col = row.len() - row.trim_start().len();
        let mut n = f
            .tree
            .root_node()
            .descendant_for_byte_range(start + col, start + col)?;
        while n.kind() != "method" {
            n = n.parent()?;
        }
        let name = text(n.child_by_field_name("name")?, &f.src);
        if !HOOKS.contains(&name) {
            return None;
        }
        let cls = enclosing_scope(n.parent()?).filter(|c| c.kind() == "class")?;
        let tests = class_tests(cls, &f.src);
        (!tests.is_empty()).then_some(tests)
    }

    fn setup_tests(
        &self,
        root: &Path,
        name: &str,
        path: &str,
        line: usize,
    ) -> Vec<(String, usize)> {
        let class = class_setup_tests(root, path, line);
        if !class.is_empty() {
            return class;
        }
        // RSpec and minitest/spec: a `before do … end` block (or a `describe` body)
        // serves each test of its `describe`.
        table::RUBY.setup_tests(root, name, path, line)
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
            bail!("at: no method `{name}` is defined at {at}");
        };
        let mut defs = cx.defs_on(name, lines);
        defs.push((target.owner.clone(), target.single));
        let b = Bound {
            cx: &cx,
            t: &target,
            defs,
            hop: Cell::new(false),
            ducked: Cell::new(false),
        };
        // An override that calls `super` runs the target from a line that does not
        // name it: its `super` lines are added.
        let mut all: Vec<(String, usize)> = lines.to_vec();
        let mut have: HashSet<(String, usize)> = lines.iter().cloned().collect();
        let mut super_lines: HashSet<(String, usize)> = HashSet::new();
        for (p, line) in lines {
            let Some(f) = is_rb(p).then(|| cx.file(p)).flatten() else {
                continue;
            };
            for n in uses_on_line(&f, *line, name) {
                let Some(d) = def_name_of(n, &f.src, name)
                    .filter(|d| matches!(d.kind(), "method" | "singleton_method"))
                else {
                    continue;
                };
                let (Some(o), s) = cx.class_scope(&f, d) else {
                    continue;
                };
                // The next definition above the override: in its own lookup order (a
                // subclass), or in the target class's (a module prepended or included
                // there: `Context.prepend(ContextProfilingHook)`).
                let defines = |(a, side): &&Side| {
                    let cd = cx.class_data(a);
                    if *side {
                        cd.smethods.contains_key(name)
                    } else {
                        cd.imethods.contains_key(name)
                    }
                };
                let me: Side = (o.clone(), s);
                let next_in = |list: &[Side]| {
                    list.iter()
                        .skip_while(|x| **x != me)
                        .skip(1)
                        .find(defines)
                        .is_some_and(|x| b.mine(x))
                };
                let in_target = target
                    .owner
                    .as_ref()
                    .is_some_and(|to| next_in(&cx.ancestors(to, target.single)));
                if !next_in(&cx.ancestors(&o, s)) && !in_target {
                    continue;
                }
                for sn in supers_in(d) {
                    let l = (p.clone(), sn.start_position().row + 1);
                    super_lines.insert(l.clone());
                    if have.insert(l.clone()) {
                        all.push(l);
                    }
                }
            }
        }
        // A block that runs each listed method by name runs the target when the list
        // holds it: `StandardFilters.public_instance_methods(false).each { |m| f.send(m) }`.
        let mut reflect_lines: HashSet<(String, usize)> = HashSet::new();
        let public = uses_on_line(&tf, target.def.line, name)
            .into_iter()
            .find_map(|n| def_name_of(n, &tf.src, name))
            .is_some_and(|d| is_public(d, &tf.src, name));
        if let Some(owner) = target
            .owner
            .as_ref()
            .filter(|_| public && (!target.single || target.both))
        {
            let of = |k: &str, own: bool| k == owner || !own && cx.descends(k, false, owner, false);
            let scan = cx.scan();
            for &i in &scan.reflect {
                let p = &scan.files[i];
                let Some(f) = cx.file(p) else {
                    continue;
                };
                for line in reflective_sends(&cx, &f, &of) {
                    let l = (p.clone(), line);
                    reflect_lines.insert(l.clone());
                    if have.insert(l.clone()) {
                        all.push(l);
                    }
                }
            }
        }
        if all.len() > lines.len() {
            all.sort();
        }
        let lines = &all;
        let scripts: Vec<(String, usize)> =
            lines.iter().filter(|(p, _)| is_rb(p)).cloned().collect();
        let fns = super::enclosing_fns(root, name, &scripts);
        let mut fn_of: HashMap<&(String, usize), LineFn> = scripts.iter().zip(fns).collect();
        // A `super` line does not name the method: its function is the one around `super`.
        for (set, word) in [(&super_lines, "super"), (&reflect_lines, "send")] {
            let extra: Vec<(String, usize)> = set.iter().cloned().collect();
            if extra.is_empty() {
                continue;
            }
            for (l, lf) in extra.iter().zip(super::enclosing_fns(root, word, &extra)) {
                if let Some(k) = scripts.iter().find(|x| *x == l) {
                    fn_of.insert(k, lf);
                }
            }
        }
        let mut out = Vec::new();
        for l in lines {
            let (p, line) = l;
            if *p == target.def.path && *line == target.def.line {
                continue;
            }
            let f = is_rb(p).then(|| cx.file(p)).flatten();
            let (mut verdict, mut uses, mut stored) = (Verdict::Other, 0usize, 0usize);
            // The tests walk needs the runtime class for a call that is the target's
            // only through a base class (`hop`), or that may be (`ducked`).
            let (mut direct, mut ducked) = (false, false);
            if let Some(f) = &f {
                if super_lines.contains(l) || reflect_lines.contains(l) {
                    verdict = Verdict::This;
                    uses += 1;
                    direct = true;
                }
                let news = if name == "initialize" {
                    uses_on_line(f, *line, "new")
                        .into_iter()
                        .filter(|n| n.kind() == "identifier")
                        .collect()
                } else {
                    Vec::new()
                };
                let found = uses_on_line(f, *line, name)
                    .into_iter()
                    .map(|n| (n, false))
                    .chain(news.into_iter().map(|n| (n, true)));
                for (n, new) in found {
                    b.hop.set(false);
                    b.ducked.set(false);
                    let (v, s) = if new {
                        (b.new_call(f, n), false)
                    } else {
                        b.occurrence(f, n)
                    };
                    if v == Verdict::This {
                        uses += 1;
                        stored += usize::from(s);
                        direct |= !b.hop.get();
                    }
                    ducked |= v == Verdict::Possible && b.ducked.get();
                    verdict = verdict.max(v);
                }
            }
            let dispatch = match verdict {
                Verdict::This => !direct,
                // A core name (`key?`, `split`) may run on any Hash or String: the
                // runtime class is not a class of the project.
                Verdict::Possible => ducked && CORE_METHODS.binary_search(&name).is_err(),
                Verdict::Other => false,
            };
            let lf = fn_of.get(l).cloned().unwrap_or_default();
            out.push(BoundLine {
                path: p.clone(),
                line: *line,
                verdict,
                caller: lf.caller,
                caller_line: lf.caller_line,
                caller_test: lf.caller_test,
                import: false,
                dispatch,
                stored: verdict == Verdict::This && uses > 0 && stored == uses,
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

    fn bind_in(files: &[(&str, &str)], at: &str, name: &str) -> Vec<(String, usize, Verdict)> {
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
        let b = RUBY
            .bind(dir.path(), at, name, &lines, &|_| Vec::new())
            .unwrap();
        b.lines
            .into_iter()
            .map(|l| (l.path, l.line, l.verdict))
            .collect()
    }

    /// Each line's (line, verdict, dispatch).
    fn dispatch_in(files: &[(&str, &str)], at: &str, name: &str) -> Vec<(usize, Verdict, bool)> {
        let dir = tempfile::tempdir().unwrap();
        let mut lines = Vec::new();
        for (p, src) in files {
            let full = dir.path().join(p);
            std::fs::create_dir_all(full.parent().unwrap()).unwrap();
            std::fs::write(&full, src).unwrap();
            for (i, l) in src.lines().enumerate() {
                if crate::bind::rust::names_word(l, name)
                    || name == "initialize" && crate::bind::rust::names_word(l, "new")
                {
                    lines.push((p.to_string(), i + 1));
                }
            }
        }
        let b = RUBY
            .bind(dir.path(), at, name, &lines, &|_| Vec::new())
            .unwrap();
        b.lines
            .into_iter()
            .map(|l| (l.line, l.verdict, l.dispatch))
            .collect()
    }

    #[test]
    fn a_call_through_a_base_class_needs_the_runtime_class() {
        let lib = "module Switching
  def go(m)
    tick(m)
  end
end

class Tag
  include Switching

  def self.parse(m)
    new(m)
  end

  def initialize(m)
  end
end

class Cycle < Tag
  def initialize(m)
    super
    tick(m)
  end

  def tick(m)
  end
end

class Other
  include Switching

  def tick(m)
  end
end

def build(m)
  Cycle.new(m)
  thing.tick(m)
end
";
        let got = dispatch_in(&[("lib/a.rb", lib)], "lib/a.rb:24", "tick");
        assert!(got.contains(&(3, Verdict::This, true)), "{got:?}");
        assert!(got.contains(&(21, Verdict::This, false)), "{got:?}");
        assert!(got.contains(&(37, Verdict::Possible, true)), "{got:?}");
        let got = dispatch_in(&[("lib/a.rb", lib)], "lib/a.rb:19", "initialize");
        assert!(got.contains(&(11, Verdict::This, true)), "{got:?}");
        assert!(got.contains(&(36, Verdict::This, false)), "{got:?}");
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("lib")).unwrap();
        std::fs::write(
            dir.path().join("lib/a.rb"),
            format!("{lib}\nTAGS = {{ 'cycle' => Cycle, 'other' => Other }}\n"),
        )
        .unwrap();
        assert_eq!(
            RUBY.dispatch_needs(dir.path(), "lib/a.rb:24"),
            Some(vec!["'cycle'".to_string(), "Cycle".to_string()])
        );
    }

    #[test]
    fn a_need_is_named_in_code_or_by_a_key_in_a_test_string() {
        let lib = "class Include
  def render(context)
    # an Include may stop the loop
    raise ArgumentError, \"errors.argument.include\"
  end

  def build
    Include.new
  end
end
";
        let test = "class IncludeTest
  def setup
    @t = Template.parse(\"{% include 'a' %}\")
  end

  def test_plain
    assert true
  end

  def test_key
    render(\"{% include 'a' %}\")
  end
end
";
        let dir = tempfile::tempdir().unwrap();
        for (p, src) in [("lib/include.rb", lib), ("test/include_test.rb", test)] {
            let full = dir.path().join(p);
            std::fs::create_dir_all(full.parent().unwrap()).unwrap();
            std::fs::write(full, src).unwrap();
        }
        let groups = vec![vec!["'include'".to_string(), "Include".to_string()]];
        let lines: Vec<(String, usize)> = [
            ("lib/include.rb", 2),
            ("lib/include.rb", 7),
            ("test/include_test.rb", 10),
        ]
        .iter()
        .map(|(p, l)| (p.to_string(), *l))
        .collect();
        // A comment and a library string do not name it; a constant and a test's key do.
        assert_eq!(
            RUBY.bodies_name_groups(dir.path(), &lines, &groups),
            vec![0, 1, 1]
        );
        let tests = vec![("test/include_test.rb".to_string(), 6)];
        assert_eq!(RUBY.setup_groups(dir.path(), &tests, &groups), vec![1]);
    }

    #[test]
    fn an_untyped_call_of_a_core_name_needs_no_runtime_class() {
        let lib = "class Registers
  def key?(k)
  end
end

class Other
  def key?(k)
  end
end

def look(r)
  r.key?(1)
end
";
        let got = dispatch_in(&[("lib/a.rb", lib)], "lib/a.rb:2", "key?");
        assert!(got.contains(&(12, Verdict::Possible, false)), "{got:?}");
    }

    fn lines_of(v: &[(String, usize, Verdict)], verdict: Verdict) -> Vec<usize> {
        v.iter().filter(|x| x.2 == verdict).map(|x| x.1).collect()
    }

    #[test]
    fn a_method_is_used_through_typed_receivers() {
        let lib = "module Lib
  class Context
    attr_reader :limits
    def initialize(limits = nil)
      @limits = limits || Limits.new
    end
    def push(x)
      x
    end
    def run
      push(1)
    end
  end
  class Limits
    def push(x)
    end
    def self.build
      new
    end
  end
end
";
        let user = "class UserTest
  include Lib
  def setup
    @ctx = Context.new
  end
  def test_a
    @ctx.push(1)
    [1].push(2)
    Limits.new.push(3)
    l = Limits.build
    l.push(4)
    @ctx.limits.push(5)
    context.push(6)
    obj.push(7)
    push = 3
    push
  end
end
";
        let v = bind_in(
            &[("lib/a.rb", lib), ("test/a_test.rb", user)],
            "lib/a.rb:7",
            "push",
        );
        let this: Vec<(String, usize)> = v
            .iter()
            .filter(|x| x.2 == Verdict::This)
            .map(|x| (x.0.clone(), x.1))
            .collect();
        assert_eq!(
            this,
            vec![
                ("lib/a.rb".to_string(), 11),
                ("test/a_test.rb".to_string(), 7),
                ("test/a_test.rb".to_string(), 13),
            ]
        );
        let v = bind_in(
            &[("lib/a.rb", lib), ("test/a_test.rb", user)],
            "lib/a.rb:15",
            "push",
        );
        let this: Vec<usize> = v
            .iter()
            .filter(|x| x.2 == Verdict::This && x.0 == "test/a_test.rb")
            .map(|x| x.1)
            .collect();
        assert_eq!(this, vec![9, 11, 12]);
        // `obj.push` is untyped and `Array#push` exists: possible.
        assert!(
            v.iter()
                .any(|x| x.0 == "test/a_test.rb" && x.1 == 14 && x.2 == Verdict::Possible)
        );
    }

    #[test]
    fn an_untyped_receiver_runs_a_name_only_its_family_defines() {
        let lib = "class Base
  def tag_disabled?(n)
    true
  end
end
class Sub < Base
  def tag_disabled?(n)
    super
  end
end
class Other
  def render(context)
    context.tag_disabled?(1)
    context.send(:tag_disabled?, 1)
  end
end
";
        let v = bind_in(&[("a.rb", lib)], "a.rb:2", "tag_disabled?");
        assert_eq!(lines_of(&v, Verdict::This), vec![8, 13, 14]);
        assert_eq!(lines_of(&v, Verdict::Other), vec![7]);
    }

    #[test]
    fn class_methods_resolve_through_constants_and_self() {
        let lib = "module Liquid
  module Utils
    def self.to_integer(x)
      x
    end
  end
  class Drop
    def self.invokable?(m)
      true
    end
    def invoke(m)
      self.class.invokable?(m)
    end
  end
  class Strainer
    def self.invokable?(m)
      false
    end
    def invoke(m)
      self.class.invokable?(m)
      Utils.to_integer(m)
      Liquid::Utils.to_integer(m)
    end
  end
end
";
        let v = bind_in(&[("a.rb", lib)], "a.rb:8", "invokable?");
        assert_eq!(lines_of(&v, Verdict::This), vec![12]);
        let v = bind_in(&[("a.rb", lib)], "a.rb:3", "to_integer");
        assert_eq!(lines_of(&v, Verdict::This), vec![21, 22]);
    }

    #[test]
    fn a_filter_module_mixed_in_at_run_time_is_found_by_its_name() {
        let lib = "module Filters
  def replace_last(a)
    a
  end
  def reverse(a)
    a
  end
  class Iter
    def replace_last
    end
  end
end
class Strainer
  def self.add_filter(m)
    include m
  end
end
";
        let test = "class FiltersTest
  F = Class.new(Strainer)
  F.add_filter(Filters)
  def setup
    @filters = F.new
  end
  def test_a
    @filters.replace_last(1)
    @filters.reverse(1)
    [1].reverse
  end
end
";
        let v = bind_in(
            &[("lib/f.rb", lib), ("test/f_test.rb", test)],
            "lib/f.rb:2",
            "replace_last",
        );
        assert_eq!(lines_of(&v, Verdict::This), vec![8]);
        let v = bind_in(
            &[("lib/f.rb", lib), ("test/f_test.rb", test)],
            "lib/f.rb:5",
            "reverse",
        );
        assert_eq!(lines_of(&v, Verdict::This), vec![9]);
        assert_eq!(lines_of(&v, Verdict::Other), vec![10]);
    }

    #[test]
    fn a_reopened_core_class_keeps_its_core_methods() {
        let lib = "class Hash
  def to_liquid
    self
  end
end
class Registers
  def delete(k)
  end
end
";
        let user = "class T
  def test_a
    h = Hash.new { |_h, k| 1 }
    h.delete(1)
    r = Registers.new
    r.delete(2)
  end
end
";
        let v = bind_in(
            &[("lib/a.rb", lib), ("test/t_test.rb", user)],
            "lib/a.rb:7",
            "delete",
        );
        assert_eq!(lines_of(&v, Verdict::This), vec![6]);
        assert_eq!(lines_of(&v, Verdict::Other), vec![4]);
    }

    #[test]
    fn classes_built_from_expressions_and_branches_are_typed() {
        let lib = "module Lib
  class Base
    def invoke(m)
    end
  end
  class Env
    def initialize
      @tpl = Class.new(Base).tap { |k| k }
    end
    def make(filters)
      return @tpl.new if filters.empty?
      klass = Class.new(@tpl)
      klass.new
    end
  end
  class Visitor
    def self.for(node)
      if node
        node.class::Visitor
      else
        self
      end.new
    end
    def add(x)
    end
  end
  class Tag
    class Visitor < Lib::Visitor
    end
  end
  class Ctx
    def invoke(m)
    end
    def add(x)
    end
  end
end
";
        let user = "class TTest < Minitest::Test
  def test_a
    Lib::Env.new.make([]).invoke(1)
    Visitor.for(1).add(2)
  end
end
";
        let files = [("lib/a.rb", lib), ("test/t_test.rb", user)];
        let v = bind_in(&files, "lib/a.rb:3", "invoke");
        assert_eq!(lines_of(&v, Verdict::This), vec![3]);
        let v = bind_in(&files, "lib/a.rb:24", "add");
        assert_eq!(lines_of(&v, Verdict::This), vec![4]);
    }

    #[test]
    fn a_superclass_written_with_its_scope_is_an_ancestor() {
        let lib = "module Liquid
  class Drop
    def self.invokable_methods
      []
    end
  end
end
";
        let user = "class ProductDrop < Liquid::Drop
end
class DropTest
  def test_a
    ProductDrop.invokable_methods
  end
end
";
        let v = bind_in(
            &[("lib/d.rb", lib), ("test/d_test.rb", user)],
            "lib/d.rb:3",
            "invokable_methods",
        );
        assert_eq!(lines_of(&v, Verdict::This), vec![5]);
    }

    #[test]
    fn an_rspec_before_block_serves_the_tests_of_its_describe() {
        let dir = tempfile::tempdir().unwrap();
        let spec = "RSpec.describe A do\n\
\x20 before do\n\
\x20   A.register\n\
\x20 end\n\
\x20 it \"does one\" do\n\
\x20   go\n\
\x20 end\n\
\x20 context \"nested\" do\n\
\x20   before(:each) { A.reset }\n\
\x20   specify \"does two\" do\n\
\x20   end\n\
\x20 end\n\
end\n\
describe \"other\" do\n\
\x20 it \"does three\" do\n\
\x20 end\n\
end\n\
Helper.describe \"not a suite\" do\n\
\x20 before { A.skip }\n\
\x20 it \"does four\" do\n\
\x20 end\n\
end\n";
        let minitest = "class ATest < Minitest::Test\n\
\x20 A.register\n\
\x20 def test_one\n\
\x20 end\n\
end\n";
        std::fs::create_dir_all(dir.path().join("spec")).unwrap();
        std::fs::create_dir_all(dir.path().join("test")).unwrap();
        std::fs::write(dir.path().join("spec/a_spec.rb"), spec).unwrap();
        std::fs::write(dir.path().join("test/a_test.rb"), minitest).unwrap();
        let t = |name: &str, p: &str, line: usize| RUBY.setup_tests(dir.path(), name, p, line);
        let s = |v: &[(&str, usize)]| {
            v.iter()
                .map(|(n, l)| (n.to_string(), *l))
                .collect::<Vec<_>>()
        };
        // The outer `before` serves the nested group's test too, not the other group's.
        assert_eq!(
            t("register", "spec/a_spec.rb", 3),
            s(&[("does one", 5), ("does two", 10)])
        );
        assert_eq!(t("reset", "spec/a_spec.rb", 9), s(&[("does two", 10)]));
        // A use in a test is that test's own call.
        assert_eq!(t("go", "spec/a_spec.rb", 6), s(&[]));
        // `Helper.describe` is not RSpec's: its block's line serves the file's tests.
        assert_eq!(
            t("skip", "spec/a_spec.rb", 19),
            s(&[
                ("does one", 5),
                ("does two", 10),
                ("does three", 15),
                ("does four", 20)
            ])
        );
        // A minitest class body still serves its class's tests.
        assert_eq!(t("register", "test/a_test.rb", 2), s(&[("test_one", 3)]));
    }
}
