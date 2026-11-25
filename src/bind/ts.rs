//! The TypeScript / JavaScript spec: L1 from the table, L2 (`--at`: the uses of one
//! function or method) from ES module and scope rules, L3 (the tests walk) with
//! TypeScript guards (`.context/MULTI_LANGUAGE_PLAN.md`, step 4).
//!
//! A use is the one the TypeScript checker would resolve:
//! - A top-level function `f` of file `a.ts` (`function f`, `const f = () => …`): a bare
//!   `f` in `a.ts` that no inner scope (parameter, `const`/`let`/`var`, `catch`, `for`,
//!   destructuring) shadows; in another file, a name bound by an import that reaches
//!   `a.ts`'s `f`, through `export { f as g }`, `export { f } from`, `export * from`,
//!   `export default`; `ns.f` with `import * as ns`. Imports resolve relative paths
//!   (`./x`, `./x.js` → `x.ts`, `./dir` → `dir/index.ts`); a package import is not
//!   followed.
//! - A method `C.m`: `this.m` in `C` or in a class that extends `C` and does not
//!   override `m`; `super.m` there; `x.m` where `x` is `new C(…)`, or is written with
//!   type `C` (a parameter, a `const`, a class field), or a class that extends `C`;
//!   `C.m` for a static `m`. A receiver with no written type, or an interface type:
//!   `possible` (the checker resolves an interface call to the interface member).
//! - Import and export specifiers that reach the function are `import` lines.
//! - Never: a definition or an overload signature, an object key, a type member, a
//!   local's declaration, a property of another object.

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

pub(crate) struct TsSpec {
    lang: Language,
    table: &'static table::Table,
}
pub(crate) static TYPESCRIPT: TsSpec = TsSpec {
    lang: Language::TypeScript,
    table: &table::TYPESCRIPT,
};
pub(crate) static JAVASCRIPT: TsSpec = TsSpec {
    lang: Language::JavaScript,
    table: &table::JAVASCRIPT,
};

const EXTS: &[&str] = &["ts", "tsx", "mts", "cts", "js", "jsx", "mjs", "cjs"];
/// Import chains followed before giving up (`export *` cycles).
const DEPTH: usize = 16;
const FN_KINDS: &[&str] = &[
    "function_declaration",
    "generator_function_declaration",
    "function_expression",
    "generator_function",
    "arrow_function",
    "method_definition",
];
const FN_VALUES: &[&str] = &[
    "arrow_function",
    "function_expression",
    "generator_function",
];
const CLASS_KINDS: &[&str] = &["class_declaration", "class", "abstract_class_declaration"];

fn is_script(p: &str) -> bool {
    p.rsplit_once('.').is_some_and(|(_, e)| EXTS.contains(&e))
}

fn grammar(p: &str) -> tree_sitter::Language {
    if p.ends_with(".ts") || p.ends_with(".mts") || p.ends_with(".cts") {
        tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into()
    } else {
        tree_sitter_typescript::LANGUAGE_TSX.into()
    }
}

fn text<'s>(n: Node, src: &'s str) -> &'s str {
    &src[n.byte_range()]
}

struct TsFile {
    path: String,
    src: String,
    tree: Tree,
}

/// What a name refers to across files: a top-level binding `(file, name)` that is not
/// an import, or a module seen as a namespace (`import * as ns`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Sym {
    Top(String, String),
    Ns(String),
}

/// What a name refers to at one place.
#[derive(Clone, Debug, PartialEq)]
enum Res {
    /// Declared in an inner scope of this file, by the identifier at this byte.
    Local(usize),
    Sym(Sym),
    /// Imported from a module that is not followed (a package).
    External,
    Global,
}

/// A top-level declaration of a name in a file.
enum TopDecl<'t> {
    Import(Node<'t>),
    /// The declaring identifier.
    Local(Node<'t>),
}

thread_local! {
    static PARSER: RefCell<Parser> = RefCell::new(Parser::new());
    /// Parsed files, by full path, with the (size, mtime) they were read at.
    static FILES: RefCell<HashMap<PathBuf, (u64, u128, Rc<TsFile>)>> = RefCell::new(HashMap::new());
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

fn load(root: &Path, path: &str) -> Option<Rc<TsFile>> {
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
        p.set_language(&grammar(path)).ok()?;
        p.parse(&src, None)
    })?;
    let f = Rc::new(TsFile {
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

/// One `bind` (or guard) call's view of the tree: files stat'ed once, module and
/// export answers memoised.
struct Cx {
    root: PathBuf,
    files: RefCell<HashMap<String, Option<Rc<TsFile>>>>,
    modules: RefCell<HashMap<(String, String), Option<String>>>,
    exports: RefCell<HashMap<(String, String), Option<Sym>>>,
}

fn parent_dir(p: &str) -> &str {
    p.rsplit_once('/').map_or("", |(d, _)| d)
}

/// `dir` joined with a relative `rest`, `.` and `..` folded; None above the root.
fn join(dir: &str, rest: &str) -> Option<String> {
    let mut parts: Vec<&str> = dir.split('/').filter(|s| !s.is_empty()).collect();
    for s in rest.split('/') {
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

fn string_value(n: Node, src: &str) -> String {
    let t = text(n, src);
    t.trim_matches(|c| c == '"' || c == '\'' || c == '`')
        .to_string()
}

/// The identifiers a binding pattern declares.
fn pattern_ids<'t>(n: Node<'t>, out: &mut Vec<Node<'t>>) {
    match n.kind() {
        "identifier" | "shorthand_property_identifier_pattern" => out.push(n),
        "object_pattern" | "array_pattern" | "rest_pattern" => {
            let mut c = n.walk();
            for x in n.named_children(&mut c) {
                pattern_ids(x, out);
            }
        }
        "pair_pattern" => {
            if let Some(v) = n.child_by_field_name("value") {
                pattern_ids(v, out);
            }
        }
        "object_assignment_pattern" | "assignment_pattern" => {
            if let Some(v) = n.child_by_field_name("left") {
                pattern_ids(v, out);
            }
        }
        "required_parameter" | "optional_parameter" => {
            if let Some(v) = n.child_by_field_name("pattern") {
                pattern_ids(v, out);
            }
        }
        _ => {}
    }
}

/// The identifiers a statement declares in the scope it is in.
fn decl_ids<'t>(stmt: Node<'t>, out: &mut Vec<Node<'t>>) {
    match stmt.kind() {
        "lexical_declaration" | "variable_declaration" => {
            let mut c = stmt.walk();
            for d in stmt.named_children(&mut c) {
                if d.kind() == "variable_declarator"
                    && let Some(n) = d.child_by_field_name("name")
                {
                    pattern_ids(n, out);
                }
            }
        }
        "function_declaration"
        | "generator_function_declaration"
        | "class_declaration"
        | "abstract_class_declaration"
        | "enum_declaration" => {
            if let Some(n) = stmt.child_by_field_name("name") {
                out.push(n);
            }
        }
        "export_statement" => {
            if let Some(d) = stmt.child_by_field_name("declaration") {
                decl_ids(d, out);
            }
        }
        _ => {}
    }
}

/// The parameters of a function-like node.
fn param_ids<'t>(f: Node<'t>, out: &mut Vec<Node<'t>>) {
    if let Some(p) = f.child_by_field_name("parameter") {
        pattern_ids(p, out);
    }
    if let Some(ps) = f.child_by_field_name("parameters") {
        let mut c = ps.walk();
        for p in ps.named_children(&mut c) {
            pattern_ids(p, out);
        }
    }
}

/// `var` declarations anywhere in a function body (they belong to the function).
fn hoisted_ids<'t>(body: Node<'t>, out: &mut Vec<Node<'t>>) {
    let mut stack = vec![body];
    while let Some(n) = stack.pop() {
        if n.kind() == "variable_declaration" {
            decl_ids(n, out);
            continue;
        }
        if FN_KINDS.contains(&n.kind()) || n.kind() == "class_body" {
            continue;
        }
        let mut c = n.walk();
        stack.extend(n.named_children(&mut c));
    }
}

/// The identifier that declares `name` in scope `s` (not the whole file), coming up
/// from child `from`.
fn scope_decl<'t>(s: Node<'t>, from: Node<'t>, name: &str, src: &str) -> Option<Node<'t>> {
    let mut ids = Vec::new();
    match s.kind() {
        k if FN_KINDS.contains(&k) => {
            param_ids(s, &mut ids);
            if matches!(k, "function_expression" | "generator_function")
                && let Some(n) = s.child_by_field_name("name")
            {
                ids.push(n);
            }
            if let Some(b) = s.child_by_field_name("body")
                && b.kind() == "statement_block"
            {
                hoisted_ids(b, &mut ids);
            }
        }
        "statement_block" | "class_static_block" => {
            let mut c = s.walk();
            for x in s.named_children(&mut c) {
                decl_ids(x, &mut ids);
            }
        }
        "switch_body" => {
            let mut c = s.walk();
            for case in s.named_children(&mut c) {
                let mut k = case.walk();
                for x in case.named_children(&mut k) {
                    decl_ids(x, &mut ids);
                }
            }
        }
        "for_statement" => {
            if let Some(i) = s.child_by_field_name("initializer") {
                decl_ids(i, &mut ids);
            }
        }
        "for_in_statement" => {
            if s.child_by_field_name("kind").is_some()
                && let Some(l) = s.child_by_field_name("left")
            {
                pattern_ids(l, &mut ids);
            }
        }
        "catch_clause" => {
            if let Some(p) = s.child_by_field_name("parameter") {
                pattern_ids(p, &mut ids);
            }
        }
        k if CLASS_KINDS.contains(&k) && k != "class_declaration" => {
            if let Some(n) = s.child_by_field_name("name") {
                ids.push(n);
            }
        }
        _ => {}
    }
    let _ = from;
    ids.into_iter().find(|n| text(*n, src) == name)
}

/// The top-level declaration of `name` in `f`.
fn top_decl<'t>(f: &'t TsFile, name: &str) -> Option<TopDecl<'t>> {
    let root = f.tree.root_node();
    let mut c = root.walk();
    for top in root.named_children(&mut c) {
        if top.kind() == "import_statement" {
            if import_locals(top, &f.src)
                .iter()
                .any(|n| text(*n, &f.src) == name)
            {
                return Some(TopDecl::Import(top));
            }
            continue;
        }
        let mut ids = Vec::new();
        decl_ids(top, &mut ids);
        if let Some(n) = ids.into_iter().find(|n| text(*n, &f.src) == name) {
            return Some(TopDecl::Local(n));
        }
    }
    None
}

/// The local names an import statement binds.
fn import_locals<'t>(stmt: Node<'t>, src: &str) -> Vec<Node<'t>> {
    let mut out = Vec::new();
    let mut c = stmt.walk();
    for cl in stmt.named_children(&mut c) {
        if cl.kind() != "import_clause" {
            continue;
        }
        let mut k = cl.walk();
        for x in cl.named_children(&mut k) {
            match x.kind() {
                "identifier" => out.push(x),
                "namespace_import" => {
                    if let Some(i) = x.named_child(0) {
                        out.push(i);
                    }
                }
                "named_imports" => {
                    let mut s = x.walk();
                    for sp in x.named_children(&mut s) {
                        if sp.kind() != "import_specifier" {
                            continue;
                        }
                        if let Some(l) = sp
                            .child_by_field_name("alias")
                            .or_else(|| sp.child_by_field_name("name"))
                        {
                            out.push(l);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    let _ = src;
    out
}

fn ancestor<'t>(n: Node<'t>, kind: &str) -> Option<Node<'t>> {
    let mut cur = n.parent();
    while let Some(c) = cur {
        if c.kind() == kind {
            return Some(c);
        }
        cur = c.parent();
    }
    None
}

impl Cx {
    fn new(root: &Path) -> Self {
        Cx {
            root: root.to_path_buf(),
            files: RefCell::new(HashMap::new()),
            modules: RefCell::new(HashMap::new()),
            exports: RefCell::new(HashMap::new()),
        }
    }

    fn file(&self, path: &str) -> Option<Rc<TsFile>> {
        if let Some(f) = self.files.borrow().get(path) {
            return f.clone();
        }
        let f = is_script(path).then(|| load(&self.root, path)).flatten();
        self.files.borrow_mut().insert(path.to_string(), f.clone());
        f
    }

    /// The file a module specifier names, from file `from`. Relative specifiers only.
    fn module(&self, from: &str, spec: &str) -> Option<String> {
        let key = (from.to_string(), spec.to_string());
        if let Some(m) = self.modules.borrow().get(&key) {
            return m.clone();
        }
        let m = self.find_module(from, spec);
        self.modules.borrow_mut().insert(key, m.clone());
        m
    }

    fn find_module(&self, from: &str, spec: &str) -> Option<String> {
        if !spec.starts_with('.') {
            return None;
        }
        let base = join(parent_dir(from), spec)?;
        let exists = |p: &str| self.root.join(p).is_file();
        let mut cands: Vec<String> = Vec::new();
        for (js, ts) in [
            (".js", &[".ts", ".tsx"][..]),
            (".jsx", &[".tsx"][..]),
            (".mjs", &[".mts"][..]),
            (".cjs", &[".cts"][..]),
        ] {
            if let Some(stem) = base.strip_suffix(js) {
                cands.extend(ts.iter().map(|t| format!("{stem}{t}")));
            }
        }
        if is_script(&base) {
            cands.push(base.clone());
        }
        for e in [".ts", ".tsx", ".mts", ".cts", ".js", ".jsx", ".mjs", ".cjs"] {
            cands.push(format!("{base}{e}"));
        }
        for e in ["ts", "tsx", "js", "jsx", "mjs", "cjs"] {
            cands.push(format!("{base}/index.{e}"));
        }
        cands.into_iter().find(|c| exists(c))
    }

    /// What `export … name` of module `path` is.
    fn export_of(&self, path: &str, name: &str, depth: usize) -> Option<Sym> {
        let key = (path.to_string(), name.to_string());
        if let Some(s) = self.exports.borrow().get(&key) {
            return s.clone();
        }
        if depth > DEPTH {
            return None;
        }
        // A cycle reads None while it is being answered.
        self.exports.borrow_mut().insert(key.clone(), None);
        let s = self.find_export(path, name, depth);
        self.exports.borrow_mut().insert(key, s.clone());
        s
    }

    fn find_export(&self, path: &str, name: &str, depth: usize) -> Option<Sym> {
        let f = self.file(path)?;
        let src = &f.src;
        let root = f.tree.root_node();
        let mut stars = Vec::new();
        let mut c = root.walk();
        for top in root.named_children(&mut c) {
            if top.kind() != "export_statement" {
                continue;
            }
            let from = top
                .child_by_field_name("source")
                .map(|s| string_value(s, src));
            let is_default = {
                let mut k = top.walk();
                top.children(&mut k).any(|x| x.kind() == "default")
            };
            if is_default {
                if name != "default" {
                    continue;
                }
                if let Some(d) = top.child_by_field_name("declaration") {
                    let mut ids = Vec::new();
                    decl_ids(d, &mut ids);
                    return Some(match ids.first() {
                        Some(n) => Sym::Top(path.to_string(), text(*n, src).to_string()),
                        None => Sym::Top(path.to_string(), "default".to_string()),
                    });
                }
                if let Some(v) = top.child_by_field_name("value")
                    && v.kind() == "identifier"
                {
                    return self.top_binding(&f, text(v, src), depth + 1);
                }
                return Some(Sym::Top(path.to_string(), "default".to_string()));
            }
            if let Some(d) = top.child_by_field_name("declaration") {
                let mut ids = Vec::new();
                decl_ids(d, &mut ids);
                if ids.iter().any(|n| text(*n, src) == name) {
                    return Some(Sym::Top(path.to_string(), name.to_string()));
                }
                continue;
            }
            let mut k = top.walk();
            let kids: Vec<Node> = top.named_children(&mut k).collect();
            if let Some(clause) = kids.iter().find(|x| x.kind() == "export_clause") {
                let mut s = clause.walk();
                for sp in clause.named_children(&mut s) {
                    let Some(n) = sp.child_by_field_name("name") else {
                        continue;
                    };
                    let local = string_value(n, src);
                    let exported = sp
                        .child_by_field_name("alias")
                        .map_or(local.clone(), |a| string_value(a, src));
                    if exported != name {
                        continue;
                    }
                    return match &from {
                        Some(m) => {
                            let m = self.module(path, m)?;
                            self.export_of(&m, &local, depth + 1)
                        }
                        None => self.top_binding(&f, &local, depth + 1),
                    };
                }
                continue;
            }
            if let Some(m) = from {
                if let Some(ns) = kids.iter().find(|x| x.kind() == "namespace_export") {
                    if ns
                        .named_child(0)
                        .is_some_and(|i| string_value(i, src) == name)
                    {
                        return self.module(path, &m).map(Sym::Ns);
                    }
                    continue;
                }
                stars.push(m);
            }
        }
        for m in stars {
            if name == "default" {
                break;
            }
            if let Some(m) = self.module(path, &m)
                && let Some(s) = self.export_of(&m, name, depth + 1)
            {
                return Some(s);
            }
        }
        None
    }

    /// What top-level `name` of file `f` is: its own declaration, or what it imports.
    fn top_binding(&self, f: &TsFile, name: &str, depth: usize) -> Option<Sym> {
        match top_decl(f, name)? {
            TopDecl::Local(_) => Some(Sym::Top(f.path.clone(), name.to_string())),
            TopDecl::Import(stmt) => match self.import_sym(f, stmt, name, depth) {
                Res::Sym(s) => Some(s),
                _ => None,
            },
        }
    }

    /// What local `name`, bound by import statement `stmt` of `f`, is.
    fn import_sym(&self, f: &TsFile, stmt: Node, name: &str, depth: usize) -> Res {
        let src = &f.src;
        let Some(spec) = stmt
            .child_by_field_name("source")
            .map(|s| string_value(s, src))
        else {
            return Res::External;
        };
        let Some(m) = self.module(&f.path, &spec) else {
            return Res::External;
        };
        let mut c = stmt.walk();
        for cl in stmt.named_children(&mut c) {
            if cl.kind() != "import_clause" {
                continue;
            }
            let mut k = cl.walk();
            for x in cl.named_children(&mut k) {
                match x.kind() {
                    "identifier" if text(x, src) == name => {
                        return self
                            .export_of(&m, "default", depth + 1)
                            .map_or(Res::External, Res::Sym);
                    }
                    "namespace_import"
                        if x.named_child(0).is_some_and(|i| text(i, src) == name) =>
                    {
                        return Res::Sym(Sym::Ns(m));
                    }
                    "named_imports" => {
                        let mut s = x.walk();
                        for sp in x.named_children(&mut s) {
                            let Some(n) = sp.child_by_field_name("name") else {
                                continue;
                            };
                            let local = sp.child_by_field_name("alias").unwrap_or(n);
                            if text(local, src) == name {
                                return self
                                    .export_of(&m, &string_value(n, src), depth + 1)
                                    .map_or(Res::External, Res::Sym);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        Res::External
    }

    /// What identifier `at` (text `name`) of `f` refers to.
    fn resolve(&self, f: &TsFile, at: Node, name: &str) -> Res {
        let mut prev = at;
        let mut cur = at.parent();
        while let Some(s) = cur {
            if s.kind() == "program" {
                break;
            }
            if let Some(d) = scope_decl(s, prev, name, &f.src) {
                return Res::Local(d.start_byte());
            }
            prev = s;
            cur = s.parent();
        }
        match top_decl(f, name) {
            Some(TopDecl::Local(_)) => Res::Sym(Sym::Top(f.path.clone(), name.to_string())),
            Some(TopDecl::Import(stmt)) => self.import_sym(f, stmt, name, 0),
            None => Res::Global,
        }
    }

    /// The class declaration node of a top-level class symbol.
    fn class_node<'t>(&self, f: &'t TsFile, name: &str) -> Option<Node<'t>> {
        match top_decl(f, name)? {
            TopDecl::Local(n) => n.parent().filter(|p| CLASS_KINDS.contains(&p.kind())),
            TopDecl::Import(_) => None,
        }
    }

    /// The class `sym` extends: Some(None) when it extends something not followed.
    fn superclass(&self, sym: &Sym) -> Option<Option<Sym>> {
        let Sym::Top(p, n) = sym else { return None };
        let f = self.file(p)?;
        let cls = self.class_node(&f, n)?;
        let mut c = cls.walk();
        let Some(h) = cls
            .named_children(&mut c)
            .find(|x| x.kind() == "class_heritage")
        else {
            return None;
        };
        let mut k = h.walk();
        let Some(ext) = h
            .named_children(&mut k)
            .find(|x| x.kind() == "extends_clause")
        else {
            return None;
        };
        let v = ext.child_by_field_name("value")?;
        Some(self.expr_sym(&f, v))
    }

    /// The symbol an expression names (`Base`, `ns.Base`), if followed.
    fn expr_sym(&self, f: &TsFile, v: Node) -> Option<Sym> {
        match v.kind() {
            "identifier" => match self.resolve(f, v, text(v, &f.src)) {
                Res::Sym(s) => Some(s),
                _ => None,
            },
            "member_expression" => {
                let o = v.child_by_field_name("object")?;
                let p = v.child_by_field_name("property")?;
                match self.expr_sym(f, o)? {
                    Sym::Ns(m) => self.export_of(&m, text(p, &f.src), 0),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn is_class(&self, sym: &Sym) -> bool {
        let Sym::Top(p, n) = sym else { return false };
        self.file(p)
            .is_some_and(|f| self.class_node(&f, n).is_some())
    }

    /// Class `sym` declares a member named `m`.
    fn defines(&self, sym: &Sym, m: &str) -> bool {
        let Sym::Top(p, n) = sym else { return false };
        let Some(f) = self.file(p) else { return false };
        let Some(cls) = self.class_node(&f, n) else {
            return false;
        };
        let Some(body) = cls.child_by_field_name("body") else {
            return false;
        };
        let mut c = body.walk();
        body.named_children(&mut c).any(|x| {
            matches!(x.kind(), "method_definition" | "public_field_definition")
                && x.child_by_field_name("name")
                    .is_some_and(|nm| text(nm, &f.src) == m)
        })
    }

    /// Whether a receiver of class `recv` reaches method `m` of class `target`.
    fn reaches(&self, recv: &Sym, target: &Sym, m: &str) -> Verdict {
        let mut cur = recv.clone();
        for _ in 0..DEPTH {
            if cur == *target {
                return Verdict::This;
            }
            if self.defines(&cur, m) {
                return Verdict::Other;
            }
            match self.superclass(&cur) {
                None => return Verdict::Other,
                Some(None) => return Verdict::Possible,
                Some(Some(s)) => cur = s,
            }
        }
        Verdict::Possible
    }

    /// The class a type node names, when it is one; Err(()) when it names something
    /// else that is followed (an interface, a type alias), None when not followed.
    fn type_class(&self, f: &TsFile, ty: Node) -> Option<Sym> {
        let n = match ty.kind() {
            "type_annotation" => return ty.named_child(0).and_then(|t| self.type_class(f, t)),
            "type_identifier" => ty,
            "generic_type" => ty.child_by_field_name("name")?,
            _ => return None,
        };
        if n.kind() != "type_identifier" {
            return None;
        }
        // Type names live in the same scopes for classes (a class is a value too).
        let name = text(n, &f.src);
        match top_decl(f, name)? {
            TopDecl::Local(_) => Some(Sym::Top(f.path.clone(), name.to_string())),
            TopDecl::Import(stmt) => match self.import_sym(f, stmt, name, 0) {
                Res::Sym(s) => Some(s),
                _ => None,
            },
        }
    }

    /// The class of the value a declaring identifier holds: its written type, or the
    /// class it is `new`ed from.
    fn decl_class(&self, f: &TsFile, id: Node) -> Option<Sym> {
        let p = id.parent()?;
        match p.kind() {
            "variable_declarator" if p.child_by_field_name("name") == Some(id) => {
                if let Some(t) = p.child_by_field_name("type") {
                    return self.type_class(f, t);
                }
                self.value_class(f, p.child_by_field_name("value")?)
            }
            "required_parameter" | "optional_parameter" => match p.child_by_field_name("type") {
                Some(t) => self.type_class(f, t),
                None => {
                    let func = p.parent()?.parent()?;
                    self.callback_param_class(f, func, p)
                }
            },
            k if FN_VALUES.contains(&k) && p.child_by_field_name("parameter") == Some(id) => {
                self.callback_param_class(f, p, id)
            }
            _ => None,
        }
    }

    /// The class of untyped parameter `param` of function `func`, when `func` is an
    /// argument of a call to a followed function whose parameter there has a written
    /// function type: `streamSSE(c, async (stream) => …)` with `cb: (stream:
    /// SSEStreamingApi) => …`.
    fn callback_param_class(&self, f: &TsFile, func: Node, param: Node) -> Option<Sym> {
        if !FN_VALUES.contains(&func.kind()) {
            return None;
        }
        let j = match func.child_by_field_name("parameters") {
            Some(ps) => {
                let mut c = ps.walk();
                ps.named_children(&mut c).position(|x| x == param)?
            }
            None => 0,
        };
        let args = func.parent().filter(|a| a.kind() == "arguments")?;
        let call = args.parent().filter(|c| c.kind() == "call_expression")?;
        let i = {
            let mut c = args.walk();
            args.named_children(&mut c).position(|x| x == func)?
        };
        let Sym::Top(gp, gn) = self.expr_sym(f, call.child_by_field_name("function")?)? else {
            return None;
        };
        let g = self.file(&gp)?;
        let TopDecl::Local(gid) = top_decl(&g, &gn)? else {
            return None;
        };
        let gfn = match gid.parent()? {
            d if d.kind() == "variable_declarator" => d.child_by_field_name("value")?,
            d => d,
        };
        let ps = gfn.child_by_field_name("parameters")?;
        let mut c = ps.walk();
        let gp_i = ps.named_children(&mut c).nth(i)?;
        let mut ty = gp_i.child_by_field_name("type")?.named_child(0)?;
        if ty.kind() == "parenthesized_type" {
            ty = ty.named_child(0)?;
        }
        if ty.kind() != "function_type" {
            return None;
        }
        let fps = ty.child_by_field_name("parameters")?;
        let mut k = fps.walk();
        let fp = fps.named_children(&mut k).nth(j)?;
        self.type_class(&g, fp.child_by_field_name("type")?)
    }

    /// The class of an expression's value: `new C(…)`, `x as C`, a typed name.
    fn value_class(&self, f: &TsFile, v: Node) -> Option<Sym> {
        match v.kind() {
            "new_expression" => self.expr_sym(f, v.child_by_field_name("constructor")?),
            "as_expression" | "satisfies_expression" => {
                let mut c = v.walk();
                let t = v.named_children(&mut c).nth(1)?;
                self.type_class(f, t)
            }
            "parenthesized_expression" | "non_null_expression" | "await_expression" => {
                self.value_class(f, v.named_child(0)?)
            }
            _ => None,
        }
    }

    /// The class `this` is in at `n` (an arrow function keeps the outer `this`).
    fn this_class(&self, f: &TsFile, n: Node) -> Option<Sym> {
        let mut cur = n.parent();
        while let Some(c) = cur {
            match c.kind() {
                "function_declaration"
                | "generator_function_declaration"
                | "function_expression"
                | "generator_function" => return None,
                k if CLASS_KINDS.contains(&k) => {
                    let name = c.child_by_field_name("name")?;
                    let top = c.parent().is_some_and(|p| {
                        p.kind() == "program"
                            || (p.kind() == "export_statement"
                                && p.parent().is_some_and(|g| g.kind() == "program"))
                    });
                    return top.then(|| Sym::Top(f.path.clone(), text(name, &f.src).to_string()));
                }
                _ => cur = c.parent(),
            }
        }
        None
    }

    /// The class of a field `this.x` of class `cls`, from its written type.
    fn field_class(&self, cls: &Sym, field: &str) -> Option<Sym> {
        let mut cur = cls.clone();
        for _ in 0..DEPTH {
            let Sym::Top(p, n) = &cur else { return None };
            let f = self.file(p)?;
            let c = self.class_node(&f, n)?;
            let body = c.child_by_field_name("body")?;
            let mut k = body.walk();
            for m in body.named_children(&mut k) {
                if !m
                    .child_by_field_name("name")
                    .is_some_and(|x| text(x, &f.src) == field)
                {
                    continue;
                }
                match m.kind() {
                    "public_field_definition" => {
                        if let Some(t) = m.child_by_field_name("type") {
                            return self.type_class(&f, t);
                        }
                        return self.value_class(&f, m.child_by_field_name("value")?);
                    }
                    // `get req(): HonoRequest { … }`
                    "method_definition" => {
                        let mut w = m.walk();
                        if m.children(&mut w).any(|x| x.kind() == "get") {
                            return self.type_class(&f, m.child_by_field_name("return_type")?);
                        }
                        return None;
                    }
                    _ => {}
                }
            }
            cur = self.superclass(&cur)??;
        }
        None
    }

    /// The class of the value expression `e` holds, when it is written: `this`, a name
    /// with a written type or a `new`, `x.field` with a typed field or getter (`c.req`
    /// with `c: Context`), a narrowed `x`.
    fn expr_class(&self, f: &TsFile, e: Node, depth: usize) -> Option<Sym> {
        if depth > DEPTH {
            return None;
        }
        if let Some(c) = narrowed(f, e) {
            return self.expr_sym(f, c);
        }
        match e.kind() {
            "this" => self.this_class(f, e),
            "identifier" => {
                let name = text(e, &f.src);
                match self.resolve(f, e, name) {
                    Res::Local(b) => {
                        let id = f
                            .tree
                            .root_node()
                            .descendant_for_byte_range(b, b + name.len())?;
                        self.decl_class(f, id)
                    }
                    Res::Sym(Sym::Top(p, n)) => {
                        let g = self.file(&p)?;
                        match top_decl(&g, &n)? {
                            TopDecl::Local(id) => self.decl_class(&g, id),
                            TopDecl::Import(_) => None,
                        }
                    }
                    _ => None,
                }
            }
            "member_expression" => {
                let o = e.child_by_field_name("object")?;
                let p = e.child_by_field_name("property")?;
                let c = self.expr_class(f, o, depth + 1)?;
                self.field_class(&c, text(p, &f.src))
            }
            "parenthesized_expression" | "non_null_expression" => {
                self.expr_class(f, e.named_child(0)?, depth + 1)
            }
            _ => self.value_class(f, e),
        }
    }

    /// The verdict on `obj.m` for method target `t`. A receiver an `if (x instanceof C)`
    /// around it narrows is a `C`.
    fn receiver(&self, f: &TsFile, obj: Node, t: &Target) -> Verdict {
        if let Some(o) = &t.object {
            // `websocket.message(…)`: the object by name, here or through an import.
            return match (obj.kind(), self.expr_sym(f, obj)) {
                (_, Some(s)) if s == *o => Verdict::This,
                ("identifier" | "member_expression", Some(Sym::Top(..))) => Verdict::Other,
                _ => Verdict::Possible,
            };
        }
        let Some(tc) = &t.class else {
            return Verdict::Possible;
        };
        let m = &t.member;
        let of_class = |c: Option<Sym>| match c {
            Some(c) if self.is_class(&c) => self.reaches(&c, tc, m),
            _ => Verdict::Possible,
        };
        match obj.kind() {
            "this" => of_class(self.this_class(f, obj)),
            "super" => match self.this_class(f, obj).and_then(|c| self.superclass(&c)) {
                Some(Some(s)) => self.reaches(&s, tc, m),
                _ => Verdict::Possible,
            },
            "identifier" if narrowed(f, obj).is_some() => of_class(self.expr_class(f, obj, 0)),
            "identifier" => {
                let name = text(obj, &f.src);
                match self.resolve(f, obj, name) {
                    Res::Sym(s) if self.is_class(&s) => {
                        // `C.m`: a static method.
                        if t.is_static && self.reaches(&s, tc, m) == Verdict::This {
                            Verdict::This
                        } else if t.is_static {
                            Verdict::Possible
                        } else {
                            Verdict::Other
                        }
                    }
                    _ if t.is_static => Verdict::Other,
                    _ => of_class(self.expr_class(f, obj, 0)),
                }
            }
            _ if t.is_static => Verdict::Possible,
            _ => of_class(self.expr_class(f, obj, 0)),
        }
    }
}

/// The class `C` of an `x instanceof C` that holds where `obj` (text `x`) is: the
/// condition of an `if` whose consequence holds it, or the left of an `&&` it is right
/// of, up to the function around it.
fn narrowed<'t>(f: &'t TsFile, obj: Node<'t>) -> Option<Node<'t>> {
    let want = text(obj, &f.src);
    let check = |c: Node<'t>| -> Option<Node<'t>> {
        let mut stack = vec![c];
        while let Some(x) = stack.pop() {
            match x.kind() {
                "parenthesized_expression" => stack.extend(x.named_child(0)),
                "binary_expression" => {
                    let op = x.child_by_field_name("operator").map(|o| text(o, &f.src));
                    match op {
                        Some("instanceof")
                            if x.child_by_field_name("left")
                                .is_some_and(|l| text(l, &f.src) == want) =>
                        {
                            return x.child_by_field_name("right");
                        }
                        Some("&&") => {
                            stack.extend(x.child_by_field_name("left"));
                            stack.extend(x.child_by_field_name("right"));
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }
        None
    };
    let mut prev = obj;
    let mut cur = obj.parent();
    while let Some(c) = cur {
        match c.kind() {
            k if FN_KINDS.contains(&k) => return None,
            "if_statement" if c.child_by_field_name("consequence") == Some(prev) => {
                if let Some(r) = c.child_by_field_name("condition").and_then(check) {
                    return Some(r);
                }
            }
            "ternary_expression" if c.child_by_field_name("consequence") == Some(prev) => {
                if let Some(r) = c.child_by_field_name("condition").and_then(check) {
                    return Some(r);
                }
            }
            "binary_expression"
                if c.child_by_field_name("right") == Some(prev)
                    && c.child_by_field_name("operator")
                        .is_some_and(|o| text(o, &f.src) == "&&") =>
            {
                if let Some(r) = c.child_by_field_name("left").and_then(check) {
                    return Some(r);
                }
            }
            _ => {}
        }
        prev = c;
        cur = c.parent();
    }
    None
}

/// The local names file `f` imports the target under another name
/// (`import { run as go }`).
fn aliases(cx: &Cx, f: &TsFile, t: &Target) -> Vec<String> {
    let Some(sym) = &t.sym else { return Vec::new() };
    let src = &f.src;
    let root = f.tree.root_node();
    let mut out = Vec::new();
    let mut c = root.walk();
    for top in root.named_children(&mut c) {
        if top.kind() != "import_statement" {
            continue;
        }
        for local in import_locals(top, src) {
            let l = text(local, src);
            let Sym::Top(_, own) = sym else { break };
            if l == own || out.iter().any(|o| o == l) {
                continue;
            }
            let renamed = local.parent().is_some_and(|p| {
                p.kind() == "import_specifier" && p.child_by_field_name("alias") == Some(local)
            });
            if renamed && cx.import_sym(f, top, l, 0) == Res::Sym(sym.clone()) {
                out.push(l.to_string());
            }
        }
    }
    out
}

/// The target: the function or method named `name` defined at (or around) `at_line`.
struct Target {
    def: Def,
    /// The byte of the declaring name.
    name_byte: usize,
    /// A top-level function: what its name is across files.
    sym: Option<Sym>,
    /// A class member: the class (top-level), else None with `member` set.
    class: Option<Sym>,
    /// A method of a top-level object literal: the object's name.
    object: Option<Sym>,
    /// The member's name (`#x` keeps its `#`); empty for a function.
    member: String,
    is_member: bool,
    is_static: bool,
}

fn is_top(n: Node) -> bool {
    let mut cur = n.parent();
    while let Some(c) = cur {
        match c.kind() {
            "program" => return true,
            "export_statement" | "lexical_declaration" | "variable_declaration" => cur = c.parent(),
            _ => return false,
        }
    }
    false
}

fn find_target(f: &TsFile, name: &str, at_line: usize) -> Option<Target> {
    let src = &f.src;
    let mut hits: Vec<(Target, bool)> = Vec::new();
    let mut stack = vec![f.tree.root_node()];
    let matches = |n: Node| {
        let t = text(n, src);
        t == name || t.strip_prefix('#') == Some(name)
    };
    while let Some(n) = stack.pop() {
        let mut c = n.walk();
        stack.extend(n.named_children(&mut c));
        // (name node, whole node, a function value or a member)
        let (nm, whole, is_fn) = match n.kind() {
            "function_declaration" | "generator_function_declaration" => {
                (n.child_by_field_name("name"), n, true)
            }
            "variable_declarator" => {
                let fnv = n
                    .child_by_field_name("value")
                    .is_some_and(|v| FN_VALUES.contains(&v.kind()));
                let stmt = n.parent().unwrap_or(n);
                (n.child_by_field_name("name"), stmt, fnv)
            }
            "method_definition" => (n.child_by_field_name("name"), n, true),
            "public_field_definition" | "pair" => {
                let fnv = n
                    .child_by_field_name("value")
                    .is_some_and(|v| FN_VALUES.contains(&v.kind()));
                if !fnv {
                    continue;
                }
                let k = if n.kind() == "pair" { "key" } else { "name" };
                (n.child_by_field_name(k), n, true)
            }
            _ => continue,
        };
        let Some(nm) = nm.filter(|x| matches(*x)) else {
            continue;
        };
        let member = matches!(
            n.kind(),
            "method_definition" | "public_field_definition" | "pair"
        );
        let owner = member
            .then(|| n.parent())
            .flatten()
            .filter(|b| b.kind() == "class_body")
            .and_then(|b| b.parent());
        let class = owner.and_then(|cl| {
            let cn = cl.child_by_field_name("name")?;
            is_top(cl).then(|| Sym::Top(f.path.clone(), text(cn, src).to_string()))
        });
        // A method of a top-level object literal: `export const websocket = { message() {} }`.
        let object = member
            .then(|| n.parent())
            .flatten()
            .filter(|o| o.kind() == "object")
            .and_then(|o| o.parent())
            .filter(|d| d.kind() == "variable_declarator" && is_top(*d))
            .and_then(|d| d.child_by_field_name("name"))
            .filter(|x| x.kind() == "identifier")
            .map(|x| Sym::Top(f.path.clone(), text(x, src).to_string()));
        let is_static = member && {
            let head = &src[n.start_byte()..nm.start_byte()];
            head.split_whitespace().any(|w| w == "static")
        };
        let top = !member && is_top(n);
        let def = Def {
            path: f.path.clone(),
            line: nm.start_position().row + 1,
            impl_type: owner
                .and_then(|o| o.child_by_field_name("name"))
                .map(|x| text(x, src).to_string()),
            in_trait: false,
            trait_impl: None,
            has_self: member && !is_static,
            free: !member,
            krate: String::new(),
            module: Vec::new(),
            first_row: whole.start_position().row,
            last_row: whole.end_position().row,
        };
        hits.push((
            Target {
                def,
                name_byte: nm.start_byte(),
                sym: top.then(|| Sym::Top(f.path.clone(), name.to_string())),
                class,
                object,
                member: if member {
                    text(nm, src).to_string()
                } else {
                    String::new()
                },
                is_member: member,
                is_static,
            },
            is_fn,
        ));
    }
    // A function first, then any binding (the walk reaches a top-level `const` through
    // a use in its value); the exact line, else the innermost one around it.
    let pick = |want_fn: bool, hits: &[(Target, bool)]| {
        let exact = hits
            .iter()
            .position(|(t, f)| *f == want_fn && t.def.line == at_line);
        exact.or_else(|| {
            hits.iter()
                .enumerate()
                .filter(|(_, (t, f))| {
                    *f == want_fn && t.def.first_row < at_line && at_line <= t.def.last_row + 1
                })
                .min_by_key(|(_, (t, _))| t.def.last_row - t.def.first_row)
                .map(|(i, _)| i)
        })
    };
    let i = pick(true, &hits).or_else(|| pick(false, &hits))?;
    Some(hits.swap_remove(i).0)
}

/// Parents whose `name` is a declaration, never a use.
const DECL_PARENTS: &[&str] = &[
    "function_declaration",
    "generator_function_declaration",
    "function_signature",
    "function_expression",
    "class_declaration",
    "abstract_class_declaration",
    "method_definition",
    "method_signature",
    "abstract_method_signature",
    "public_field_definition",
    "property_signature",
    "enum_declaration",
    "interface_declaration",
    "type_alias_declaration",
    "variable_declarator",
];

/// The verdict on one occurrence `id` of the target's name in `f`, and whether it is
/// an import or export specifier.
fn occurrence(cx: &Cx, f: &TsFile, id: Node, t: &Target, name: &str) -> (Verdict, bool) {
    let src = &f.src;
    let Some(parent) = id.parent() else {
        return (Verdict::Other, false);
    };
    if DECL_PARENTS.contains(&parent.kind()) && parent.child_by_field_name("name") == Some(id) {
        return (Verdict::Other, false);
    }
    if t.is_member {
        let is_prop = matches!(
            id.kind(),
            "property_identifier" | "private_property_identifier"
        ) && parent.kind() == "member_expression"
            && parent.child_by_field_name("property") == Some(id)
            && text(id, src) == t.member;
        if !is_prop {
            return (Verdict::Other, false);
        }
        let Some(obj) = parent.child_by_field_name("object") else {
            return (Verdict::Other, false);
        };
        return (cx.receiver(f, obj, t), false);
    }
    let is_target = |r: Res| match r {
        Res::Local(b) => f.path == t.def.path && b == t.name_byte,
        Res::Sym(s) => t.sym.as_ref() == Some(&s),
        _ => false,
    };
    let verdict = |b: bool| if b { Verdict::This } else { Verdict::Other };
    match id.kind() {
        "identifier" => match parent.kind() {
            "import_specifier" => {
                let Some(stmt) = ancestor(parent, "import_statement") else {
                    return (Verdict::Other, false);
                };
                let local = parent.child_by_field_name("alias").unwrap_or(id);
                let r = cx.import_sym(f, stmt, text(local, src), 0);
                (verdict(is_target(r)), true)
            }
            "namespace_import" | "import_clause" => (Verdict::Other, false),
            "export_specifier" => {
                let Some(stmt) = ancestor(parent, "export_statement") else {
                    return (Verdict::Other, false);
                };
                let Some(n) = parent.child_by_field_name("name") else {
                    return (Verdict::Other, false);
                };
                let local = string_value(n, src);
                let s = match stmt.child_by_field_name("source") {
                    Some(m) => cx
                        .module(&f.path, &string_value(m, src))
                        .and_then(|m| cx.export_of(&m, &local, 0)),
                    None => cx.top_binding(f, &local, 0),
                };
                (verdict(s.is_some_and(|s| t.sym.as_ref() == Some(&s))), true)
            }
            _ => {
                let r = cx.resolve(f, id, name);
                if r == Res::Local(id.start_byte()) {
                    return (Verdict::Other, false);
                }
                (verdict(is_target(r)), false)
            }
        },
        "shorthand_property_identifier" => (verdict(is_target(cx.resolve(f, id, name))), false),
        "property_identifier"
            if parent.kind() == "member_expression"
                && parent.child_by_field_name("property") == Some(id) =>
        {
            let Some(obj) = parent.child_by_field_name("object") else {
                return (Verdict::Other, false);
            };
            match cx.expr_sym(f, obj) {
                Some(Sym::Ns(m)) => (
                    verdict(
                        cx.export_of(&m, name, 0)
                            .is_some_and(|s| t.sym.as_ref() == Some(&s)),
                    ),
                    false,
                ),
                _ => (Verdict::Other, false),
            }
        }
        _ => (Verdict::Other, false),
    }
}

/// The identifier-like nodes on 1-based `line` whose text is `name` (or `#name`).
fn ids_on_line<'t>(f: &'t TsFile, line: usize, name: &str) -> Vec<Node<'t>> {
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
        let Some(n) = f
            .tree
            .root_node()
            .descendant_for_byte_range(start + s, start + e)
        else {
            continue;
        };
        let begins = n.start_byte() == start + s
            || (n.kind() == "private_property_identifier" && n.start_byte() + 1 == start + s);
        if begins
            && n.end_byte() == start + e
            && matches!(
                n.kind(),
                "identifier"
                    | "property_identifier"
                    | "private_property_identifier"
                    | "shorthand_property_identifier"
                    | "shorthand_property_identifier_pattern"
                    | "type_identifier"
            )
        {
            out.push(n);
        }
    }
    out
}

/// `id` names the function as a value the line does not run: stored in a field or a
/// map entry (`x.f = F`, `m[k] = F`, a class field `f = F`, also through `? :`, `??`
/// and `||`: hono's `this.getPath = strict ? getPath : getPathNoStrict`), or only
/// compared (`app.errorHandler === errorHandler`). Not a call, an argument, a return,
/// a local.
fn stored_value(id: Node) -> bool {
    let mut expr = id
        .parent()
        .filter(|p| {
            p.kind() == "member_expression" && p.child_by_field_name("property") == Some(id)
        })
        .unwrap_or(id);
    while let Some(p) = expr.parent() {
        let op = p.child_by_field_name("operator").map(|o| o.kind());
        match p.kind() {
            "parenthesized_expression" => expr = p,
            "ternary_expression" if p.child_by_field_name("condition") != Some(expr) => expr = p,
            "binary_expression" if matches!(op, Some("??" | "||" | "&&")) => expr = p,
            "binary_expression" => return matches!(op, Some("===" | "!==" | "==" | "!=")),
            _ => break,
        }
    }
    match expr.parent() {
        Some(a) if a.kind() == "assignment_expression" => {
            a.child_by_field_name("right") == Some(expr)
                && a.child_by_field_name("left").is_some_and(|l| {
                    matches!(l.kind(), "member_expression" | "subscript_expression")
                })
        }
        Some(d) if d.kind() == "public_field_definition" => {
            d.child_by_field_name("value") == Some(expr)
        }
        _ => false,
    }
}

/// The top-level `const` / `let` / `var` whose value holds 1-based `line`: (its name,
/// its line). A use there runs when the module loads or when the value is called.
fn top_binding_at(f: &TsFile, line: usize) -> Option<(String, usize)> {
    let root = f.tree.root_node();
    let mut c = root.walk();
    let mut top = root
        .named_children(&mut c)
        .find(|t| t.start_position().row < line && line <= t.end_position().row + 1)?;
    if top.kind() == "export_statement" {
        top = top.child_by_field_name("declaration")?;
    }
    if !matches!(top.kind(), "lexical_declaration" | "variable_declaration") {
        return None;
    }
    let mut k = top.walk();
    let d = top.named_children(&mut k).find(|d| {
        d.kind() == "variable_declarator"
            && d.start_position().row < line
            && line <= d.end_position().row + 1
    })?;
    let v = d.child_by_field_name("value")?;
    if line < v.start_position().row + 1 {
        return None;
    }
    let n = d.child_by_field_name("name")?;
    (n.kind() == "identifier").then(|| (text(n, &f.src).to_string(), n.start_position().row + 1))
}

impl Spec for TsSpec {
    fn language(&self) -> Language {
        self.lang
    }

    fn enclosing_fns(&self, root: &Path, name: &str, lines: &[(String, usize)]) -> Vec<LineFn> {
        self.table.enclosing_fns(root, name, lines)
    }

    fn in_test_code(&self, root: &Path, lines: &[(String, usize)]) -> Vec<bool> {
        self.table.in_test_code(root, lines)
    }

    fn bodies_name(&self, root: &Path, lines: &[(String, usize)], words: &[String]) -> Vec<bool> {
        self.table.bodies_name(root, lines, words)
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

    fn setup_tests(
        &self,
        root: &Path,
        name: &str,
        path: &str,
        line: usize,
    ) -> Vec<(String, usize)> {
        self.table.setup_tests(root, name, path, line)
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
        // A file that imports the target under another name (`import { serveStatic as
        // baseServeStatic }`) calls it on lines that never name it: they are added.
        let mut all: Vec<(String, usize)> = lines.to_vec();
        let mut have: HashSet<(String, usize)> = lines.iter().cloned().collect();
        let mut files: Vec<&String> = lines
            .iter()
            .map(|(p, _)| p)
            .filter(|p| is_script(p))
            .collect();
        files.dedup();
        for p in files {
            let Some(f) = cx.file(p) else { continue };
            for a in aliases(&cx, &f, &target) {
                for (i, row) in f.src.split('\n').enumerate() {
                    if crate::bind::rust::names_word(row, &a) && have.insert((p.clone(), i + 1)) {
                        all.push((p.clone(), i + 1));
                    }
                }
            }
        }
        if all.len() > lines.len() {
            all.sort();
        }
        let lines = &all;
        let scripts: Vec<(String, usize)> = lines
            .iter()
            .filter(|(p, _)| is_script(p))
            .cloned()
            .collect();
        let fns = super::enclosing_fns(root, name, &scripts);
        let fn_of: HashMap<&(String, usize), &LineFn> = scripts.iter().zip(fns.iter()).collect();
        let mut out = Vec::new();
        let mut alias_memo: HashMap<String, Vec<String>> = HashMap::new();
        for l in lines {
            let (p, line) = l;
            if *p == target.def.path && *line == target.def.line {
                continue;
            }
            let f = is_script(p).then(|| cx.file(p)).flatten();
            let mut alias_of = |f: &TsFile| {
                alias_memo
                    .entry(f.path.clone())
                    .or_insert_with(|| aliases(&cx, f, &target))
                    .clone()
            };
            let (mut verdict, mut imports, mut uses) = (Verdict::Other, 0usize, 0usize);
            let mut stores = (0usize, 0usize);
            if let Some(f) = &f {
                let mut ids: Vec<(Node, String)> = ids_on_line(f, *line, name)
                    .into_iter()
                    .map(|id| (id, name.to_string()))
                    .collect();
                for a in alias_of(f) {
                    ids.extend(
                        ids_on_line(f, *line, &a)
                            .into_iter()
                            .map(|id| (id, a.clone())),
                    );
                }
                for (id, as_name) in ids {
                    let (v, imp) = occurrence(&cx, f, id, &target, &as_name);
                    if v == Verdict::This {
                        uses += 1;
                        imports += usize::from(imp);
                        stores.0 += 1;
                        stores.1 += usize::from(stored_value(id));
                    }
                    verdict = verdict.max(v);
                }
            }
            let mut lf = fn_of.get(l).copied().cloned().unwrap_or_default();
            if lf.caller.is_none()
                && let Some((v, vl)) = f.as_ref().and_then(|f| top_binding_at(f, *line))
                && !(v == name && *p == target.def.path)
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
                import: verdict == Verdict::This && uses > 0 && imports == uses,
                dispatch: false,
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

/// A condition without its parentheses.
fn bare(c: Node) -> Node {
    if c.kind() == "parenthesized_expression" {
        c.named_child(0).unwrap_or(c)
    } else {
        c
    }
}

/// The guard of a use (the Go rules in TypeScript's syntax): the innermost `if` /
/// ternary / loop condition, `switch` case or `&&` / `||` / `??` left side around it, the
/// early exits before it in each enclosing block (`if (C) return` → `unless C`), and up
/// to [`OUTER_GUARDS`] conditions around the innermost one. A use that is not a call
/// says how the value is used (`as a value: …`, `passed as a value: …`).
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
    let expr = n
        .parent()
        .filter(|p| p.kind() == "member_expression" && p.child_by_field_name("property") == Some(n))
        .unwrap_or(n);
    let called = expr.parent().is_some_and(|p| {
        (p.kind() == "call_expression" && p.child_by_field_name("function") == Some(expr))
            || (p.kind() == "new_expression" && p.child_by_field_name("constructor") == Some(expr))
            || (matches!(p.kind(), "jsx_opening_element" | "jsx_self_closing_element")
                && p.child_by_field_name("name") == Some(expr))
    });
    let in_import = expr.parent().is_some_and(|p| {
        matches!(
            p.kind(),
            "import_specifier" | "export_specifier" | "import_clause"
        )
    });
    if !called && !in_import {
        let mut up = expr.parent();
        while let Some(u) = up {
            match u.kind() {
                "assignment_expression"
                | "variable_declarator"
                | "pair"
                | "return_statement"
                | "object" => {
                    cond = Some((
                        u.start_position().row + 1,
                        format!("as a value: {}", flat(u, src)),
                    ));
                    break;
                }
                "arguments" => {
                    let call = u.parent().unwrap_or(u);
                    cond = Some((
                        u.start_position().row + 1,
                        format!("passed as a value: {}", flat(call, src)),
                    ));
                    break;
                }
                "statement_block" | "program" => break,
                k if FN_KINDS.contains(&k) => break,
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
            | "generator_function_declaration"
            | "method_definition"
            | "class_body" => break,
            "function_expression" if c.child_by_field_name("name").is_some() => break,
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
                            format!("{els}if {}", flat(bare(cn), src)),
                        ),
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
                            format!("{els}if {}", flat(bare(cn), src)),
                        ),
                        &mut cond,
                        &mut outer,
                    );
                }
            }
            "for_statement" | "for_in_statement" | "while_statement" | "do_statement"
                if !full && c.child_by_field_name("body") == Some(prev) =>
            {
                let (kw, head) = match c.kind() {
                    "for_in_statement" => {
                        let op = c
                            .child_by_field_name("operator")
                            .map_or("of", |o| text(o, src));
                        (format!("for {op}"), c.child_by_field_name("right"))
                    }
                    "for_statement" => ("for".to_string(), c.child_by_field_name("condition")),
                    "while_statement" => ("while".to_string(), c.child_by_field_name("condition")),
                    _ => ("do while".to_string(), c.child_by_field_name("condition")),
                };
                if let Some(h) = head {
                    push(
                        (
                            h.start_position().row + 1,
                            format!("{kw} {}", flat(bare(h), src)),
                        ),
                        &mut cond,
                        &mut outer,
                    );
                }
            }
            "switch_case" | "switch_default" if cond.is_none() => {
                let value = c
                    .parent()
                    .and_then(|b| b.parent())
                    .and_then(|s| s.child_by_field_name("value"))
                    .map(|v| flat(bare(v), src))
                    .unwrap_or_default();
                let pat = match c.child_by_field_name("value") {
                    Some(v) if v == prev => {
                        prev = c;
                        cur = c.parent();
                        continue;
                    }
                    Some(v) => flat(v, src),
                    None => "default".to_string(),
                };
                cond = Some((
                    c.start_position().row + 1,
                    format!("switch {value} => case {pat}"),
                ));
            }
            "binary_expression" if cond.is_none() => {
                let op = c.child_by_field_name("operator").map(|o| text(o, src));
                if let Some(op @ ("&&" | "||" | "??")) = op
                    && c.child_by_field_name("right") == Some(prev)
                    && let Some(left) = c.child_by_field_name("left")
                {
                    cond = Some((
                        left.start_position().row + 1,
                        format!("{} {op}", flat(left, src)),
                    ));
                }
            }
            "statement_block" | "switch_case" | "switch_default" => {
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

/// The guard an early exit before a line sets: `if (C) { …; return }` → `unless C`
/// (`if (!C)` → `if C`). `return`, `throw`, `continue` and `break` exit.
fn exit_guard(x: Node, src: &str) -> Option<Guard> {
    if x.kind() != "if_statement" || x.child_by_field_name("alternative").is_some() {
        return None;
    }
    let body = x.child_by_field_name("consequence")?;
    let last = if body.kind() == "statement_block" {
        let mut k = body.walk();
        body.named_children(&mut k)
            .filter(|c| c.kind() != "comment")
            .last()?
    } else {
        body
    };
    if !matches!(
        last.kind(),
        "return_statement" | "throw_statement" | "continue_statement" | "break_statement"
    ) {
        return None;
    }
    let c = bare(x.child_by_field_name("condition")?);
    let g = match (
        c.kind(),
        c.child_by_field_name("operator").map(|o| text(o, src)),
    ) {
        ("unary_expression", Some("!")) => {
            format!("if {}", flat(bare(c.child_by_field_name("argument")?), src))
        }
        _ => format!("unless {}", flat(c, src)),
    };
    Some((c.start_position().row + 1, g))
}

/// The names the function at 1-based `line` binds: parameters, `const` / `let` /
/// `var`, `for` and `catch` names, nested functions. A guard word that is one is not a
/// setting a test makes.
fn bound_names(f: &TsFile, line: usize) -> HashSet<String> {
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
    let _ = (row, start);
    // The innermost function around the line (its name line, for a caller).
    let r = line - 1;
    let mut best: Option<Node> = None;
    let mut stack = vec![f.tree.root_node()];
    while let Some(n) = stack.pop() {
        if n.start_position().row > r || n.end_position().row < r {
            continue;
        }
        if FN_KINDS.contains(&n.kind())
            && best.is_none_or(|b| n.byte_range().len() < b.byte_range().len())
        {
            best = Some(n);
        }
        let mut c = n.walk();
        stack.extend(n.named_children(&mut c));
    }
    let Some(func) = best else { return out };
    let mut ids = Vec::new();
    param_ids(func, &mut ids);
    let mut stack = vec![func];
    while let Some(n) = stack.pop() {
        match n.kind() {
            "lexical_declaration"
            | "variable_declaration"
            | "function_declaration"
            | "class_declaration" => decl_ids(n, &mut ids),
            "for_in_statement" => {
                if let Some(l) = n.child_by_field_name("left") {
                    pattern_ids(l, &mut ids);
                }
            }
            "catch_clause" => {
                if let Some(p) = n.child_by_field_name("parameter") {
                    pattern_ids(p, &mut ids);
                }
            }
            k if FN_KINDS.contains(&k) && n != func => param_ids(n, &mut ids),
            _ => {}
        }
        let mut c = n.walk();
        stack.extend(n.named_children(&mut c));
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
        let b = TYPESCRIPT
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
        let a = "export function run(x: number) {\n  return x\n}\n\
export const other = () => run(1)\n\
function shadow(run: number) {\n  return run\n}\n\
const o = { run: 1 }\n\
o.run\n";
        let idx = "export { run } from './a'\nexport * from './b'\n";
        let b = "export const run2 = 1\n";
        let c = "import {\n  run,\n} from './index'\nimport * as ns from './a.js'\n\
import { run as go } from './a'\n\
run(2)\nns.run(3)\ngo(4)\n\
function f() {\n  const run = 5\n  return run\n}\n";
        let d = "import { run } from './b'\nrun()\n";
        let v = bind_in(
            &[
                ("src/a.ts", a),
                ("src/index.ts", idx),
                ("src/b.ts", b),
                ("src/c.ts", c),
                ("src/d.ts", d),
            ],
            "src/a.ts:1",
            "run",
        );
        assert_eq!(
            of(&v, Verdict::This),
            [
                at("src/a.ts", 4),
                at("src/c.ts", 6),
                at("src/c.ts", 7),
                at("src/c.ts", 8)
            ]
        );
        assert_eq!(
            imports(&v),
            [at("src/c.ts", 2), at("src/c.ts", 5), at("src/index.ts", 1)]
        );
        assert_eq!(of(&v, Verdict::Possible), Vec::<(String, usize)>::new());
    }

    #[test]
    fn a_method_is_used_through_typed_receivers() {
        let a = "export class Base {\n  go() {\n    return 1\n  }\n  run() {\n    this.go()\n  }\n}\n\
export class Sub extends Base {\n  other() {\n    this.go()\n    super.go()\n  }\n}\n\
export class Over extends Base {\n  go() {\n    return 2\n  }\n  x() {\n    this.go()\n  }\n}\n";
        let b = "import { Base, Sub } from './a'\n\
const s = new Sub()\ns.go()\n\
function f(b: Base, u) {\n  b.go()\n  u.go()\n}\n\
const m = new Map()\nm.go()\n\
function g(e: unknown) {\n  if (e instanceof Sub) e.go()\n}\n";
        let d = "import type { Sub } from './a'\n\
class Ctx {\n  get sub(): Sub {\n    return new Sub()\n  }\n  base!: Sub\n}\n\
export const h = (c: Ctx) => c.sub.go()\nexport const k = (c: Ctx) => c.base.go()\n";
        let c = "import { Sub } from './a'\n\
export const each = (n: number, cb: (s: Sub, i: number) => void) => cb(new Sub(), n)\n\
each(1, (s, i) => s.go())\neach(2, (t) => { t.go() })\n";
        let v = bind_in(
            &[
                ("src/a.ts", a),
                ("src/b.ts", b),
                ("src/c.ts", c),
                ("src/d.ts", d),
            ],
            "src/a.ts:2",
            "go",
        );
        assert_eq!(
            of(&v, Verdict::This),
            [
                at("src/a.ts", 6),
                at("src/a.ts", 11),
                at("src/a.ts", 12),
                at("src/b.ts", 3),
                at("src/b.ts", 5),
                at("src/b.ts", 11),
                at("src/c.ts", 3),
                at("src/c.ts", 4),
                at("src/d.ts", 8),
                at("src/d.ts", 9)
            ]
        );
        assert_eq!(
            of(&v, Verdict::Possible),
            [at("src/b.ts", 6), at("src/b.ts", 9)]
        );
    }

    #[test]
    fn a_method_of_a_top_level_object_is_used_by_its_name() {
        let a = "export const ws = {\n  message(m: string) {\n    return m\n  },\n}\n";
        let b = "import { ws } from './a'\nimport * as n from './a'\n\
ws.message('x')\nn.ws.message('y')\nconst other = { message() {} }\nother.message()\nanyObj.message()\n";
        let v = bind_in(&[("src/a.ts", a), ("src/b.ts", b)], "src/a.ts:2", "message");
        assert_eq!(
            of(&v, Verdict::This),
            [at("src/b.ts", 3), at("src/b.ts", 4)]
        );
        assert_eq!(of(&v, Verdict::Possible), [at("src/b.ts", 7)]);
    }

    #[test]
    fn a_held_value_is_not_run() {
        let src = "export function h() {}\nclass A {\n  f = h\n  g(on: boolean) {\n\
    this.x = on ? h : null\n    if (this.f === h) {}\n    run(h)\n  }\n}\n";
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.ts"), src).unwrap();
        let lines: Vec<(String, usize)> = [3, 5, 6, 7].map(|l| ("a.ts".to_string(), l)).to_vec();
        let b = TYPESCRIPT
            .bind(dir.path(), "a.ts:1", "h", &lines, &|_| Vec::new())
            .unwrap();
        let stored: Vec<(usize, bool)> = b.lines.iter().map(|l| (l.line, l.stored)).collect();
        assert_eq!(stored, [(3, true), (5, true), (6, true), (7, false)]);
    }

    #[test]
    fn a_use_carries_its_guard() {
        let src = "export function leaf() {}\n\
export function f(on: boolean, xs: number[]) {\n\
  if (!on) return\n\
  for (const x of xs) {\n\
    if (x > 1 && ready()) leaf()\n\
  }\n\
  const g = on ? leaf() : 0\n\
  store.fn = leaf\n\
}\n";
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.ts"), src).unwrap();
        let lines: Vec<(String, usize)> = [5, 7, 8].map(|l| ("a.ts".to_string(), l)).to_vec();
        let g = TYPESCRIPT.guard_parts_outer(dir.path(), "leaf", &lines);
        assert_eq!(g[0].0.0, Some((5, "if x > 1 && ready()".to_string())));
        assert_eq!(g[0].1, vec![(4, "for of xs".to_string())]);
        assert_eq!(g[0].0.1, vec![(3, "if on".to_string())]);
        assert_eq!(g[1].0.0, Some((7, "if on".to_string())));
        assert_eq!(
            g[2].0.0,
            Some((8, "as a value: store.fn = leaf".to_string()))
        );
        let b = TYPESCRIPT
            .bind(dir.path(), "a.ts:1", "leaf", &lines, &|_| Vec::new())
            .unwrap();
        let stored: Vec<(usize, bool)> = b.lines.iter().map(|l| (l.line, l.stored)).collect();
        assert_eq!(stored, [(5, false), (7, false), (8, true)]);
        let names = TYPESCRIPT.bound_names(dir.path(), "a.ts", 2);
        assert!(names.contains("on") && names.contains("x") && names.contains("g"));
        assert!(!names.contains("ready"));
    }
}
