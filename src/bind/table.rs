//! L1 for the languages with a grammar and no binder of their own: the function each
//! line is in (`in` / `in_line`) and whether it is a test (`in_test`), from a table of
//! node kinds and one test rule per language (`.context/MULTI_LANGUAGE_PLAN.md`, step 2).
//!
//! A test is what the language's usual runner collects:
//! - Go: `func TestX(t *testing.T)` (and `Benchmark`, `Fuzz`, `Example`) in `_test.go`.
//! - Python: `def test_*` in `test_*.py` / `*_test.py`, at module level or in a class
//!   named `Test*` or one that extends a `TestCase` (pytest, unittest).
//! - TypeScript / JavaScript: a call `it("name", fn)` / `test(…)` / `specify(…)`, with
//!   `.only`, `.skip`, `.each(…)` and the like. Its name is the string, its line is the
//!   call's (vitest, jest, mocha). `describe` is not a test.
//! - Java, Kotlin: an `@Test`-like annotation (JUnit, TestNG). C#: `[Test]`, `[Fact]`,
//!   `[Theory]`, `[TestMethod]`, `[TestCase…]`. PHP: `test*` methods, `#[Test]`, `@test`.
//! - Ruby: `def test_*` (minitest), `it "…" do` / `test "…" do` / `specify` blocks.
//! - C, C++: `TEST(Suite, Name)`, `TEST_F`, `TEST_P`, `TYPED_TEST`, `TEST_CASE`.
//! - Zig: `test "name" { … }`.
//!
//! A function nested in a test (a click command, a React component defined in the
//! test) is part of the test: its lines are `in` the test, with `in_test`.
//!
//! `defines` stays None: the symbol cache already lists these languages' definitions.

use super::up::{Climb, Indexed, ParseIndexed};
use crate::bind::cut::Cut;
use std::collections::HashMap;
use std::path::Path;
use tree_sitter::{Node, Parser};

use super::model::LineFn;
use super::trees::Parsed;
use super::up;
use crate::models::Language;

/// One language's L1 table.
pub(crate) struct Table {
    pub(crate) lang: Language,
    /// The grammar for a file of this language (TypeScript: `.tsx` is TSX).
    grammar: fn(&str) -> tree_sitter::Language,
    /// Function-like node kinds with a name.
    fns: &'static [&'static str],
    /// Function kinds with no name of their own: named by what they are assigned to
    /// (`const f = () => …`), else the line belongs to the function around them.
    anon: &'static [&'static str],
    /// Call kinds that can be a test block (`it("x", () => …)`, `it "x" do … end`).
    calls: &'static [&'static str],
    /// Whether the function node is a test, given its name and the file's path.
    test: fn(Node, &[Node], &str, &str, &str) -> bool,
}

fn has_word_before_name(f: Node, src: &str, name: Node, words: &[&str]) -> bool {
    let head = src.cut(f.start_byte()..name.start_byte());
    let is_word = |c: char| c.is_alphanumeric() || c == '_';
    head.split(|c: char| !is_word(c))
        .any(|w| words.contains(&w))
}

fn file_name(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

fn go_test(_f: Node, _above: &[Node], _src: &str, name: &str, path: &str) -> bool {
    path.ends_with("_test.go")
        && ["Test", "Benchmark", "Fuzz", "Example"].iter().any(|p| {
            name.strip_prefix(p)
                .is_some_and(|rest| !rest.starts_with(|c: char| c.is_lowercase()))
        })
}

fn python_test(_f: Node, above: &[Node], src: &str, name: &str, path: &str) -> bool {
    let file = file_name(path);
    let collected =
        (file.starts_with("test_") || file.ends_with("_test.py")) && file.ends_with(".py");
    if !collected || !name.starts_with("test") {
        return false;
    }
    // In a class: `class TestX` or `class X(unittest.TestCase)`. At module level: yes.
    for n in above {
        match n.kind() {
            "class_definition" => {
                let cname = n
                    .child_by_field_name("name")
                    .map_or("", |c| src.cut(c.byte_range()));
                let bases = n
                    .child_by_field_name("superclasses")
                    .map_or("", |c| src.cut(c.byte_range()));
                return cname.starts_with("Test") || bases.contains("TestCase");
            }
            "function_definition" => return false,
            _ => {}
        }
    }
    true
}

fn annotated_test(f: Node, _above: &[Node], src: &str, _name: &str, _path: &str) -> bool {
    let Some(n) = f.child_by_field_name("name") else {
        return false;
    };
    let head = src.cut(f.start_byte()..n.start_byte());
    (has_word_before_name(f, src, n, &["TestFactory", "TestTemplate"]) && head.contains('@'))
        // `@Test`, `@ParameterizedTest`, and a project's own test annotation that
        // carries one (jsoup's `@MultiLocaleTest`, 2026-11-26).
        || head.split('@').skip(1).any(|a| {
            let w: String = a
                .chars()
                .take_while(|c| c.is_alphanumeric() || *c == '_' || *c == '.')
                .collect();
            w.rsplit('.').next().is_some_and(|w| w.ends_with("Test"))
        })
}

fn csharp_test(f: Node, _above: &[Node], src: &str, _name: &str, _path: &str) -> bool {
    let Some(n) = f.child_by_field_name("name") else {
        return false;
    };
    src.cut(f.start_byte()..n.start_byte()).contains('[')
        && has_word_before_name(
            f,
            src,
            n,
            &[
                "Test",
                "Fact",
                "Theory",
                "TestMethod",
                "TestCase",
                "TestCaseSource",
                "DataTestMethod",
            ],
        )
}

fn php_test(f: Node, _above: &[Node], src: &str, name: &str, _path: &str) -> bool {
    if f.kind() != "method_declaration" {
        return false;
    }
    let doc = f
        .prev_named_sib()
        .filter(|p| p.kind() == "comment")
        .is_some_and(|p| src.cut(p.byte_range()).contains("@test"));
    name.starts_with("test")
        || doc
        || f.child_by_field_name("name")
            .is_some_and(|n| src.cut(f.start_byte()..n.start_byte()).contains("#[Test"))
}

fn ruby_test(f: Node, _above: &[Node], _src: &str, name: &str, path: &str) -> bool {
    f.kind() == "method"
        && name.starts_with("test_")
        && (file_name(path).starts_with("test_") || path.ends_with("_test.rb"))
}

/// C and C++ tests: a gtest / Catch2 / Check / Criterion test macro, or a `test_…` /
/// `test…` function in test code (munit, Unity, CMocka, a hand-written runner list).
fn c_test(f: Node, _above: &[Node], _src: &str, name: &str, path: &str) -> bool {
    // A test macro (`TEST_F(Suite, Name) {`, Criterion's `Test(suite, name) {`) has no
    // return type: `void Harness::Test(Random* rnd)` is a method named `Test`.
    let macro_form = f.kind() != "function_definition" || f.child_by_field_name("type").is_none();
    (macro_form
        && matches!(
            name,
            "TEST"
                | "TEST_F"
                | "TEST_P"
                | "TYPED_TEST"
                | "TYPED_TEST_P"
                | "TEST_CASE"
                | "SCENARIO"
                | "START_TEST"
                | "Test"
                | "ParameterizedTest"
        ))
        || (test_file(path)
            && name.strip_prefix("test").is_some_and(|r| {
                r.starts_with('_') || r.starts_with(|c: char| c.is_ascii_uppercase())
            }))
}

fn zig_test(f: Node, _above: &[Node], _src: &str, _name: &str, _path: &str) -> bool {
    f.kind() == "test_declaration"
}

fn never(_f: Node, _above: &[Node], _src: &str, _name: &str, _path: &str) -> bool {
    false
}

pub(crate) static GO: Table = Table {
    lang: Language::Go,
    grammar: |_| tree_sitter_go::LANGUAGE.into(),
    fns: &["function_declaration", "method_declaration"],
    anon: &["func_literal"],
    calls: &[],
    test: go_test,
};

pub(crate) static PYTHON: Table = Table {
    lang: Language::Python,
    grammar: |_| tree_sitter_python::LANGUAGE.into(),
    fns: &["function_definition"],
    anon: &["lambda"],
    calls: &[],
    test: python_test,
};

pub(crate) static TYPESCRIPT: Table = Table {
    lang: Language::TypeScript,
    grammar: |p| {
        if p.ends_with(".ts") || p.ends_with(".mts") || p.ends_with(".cts") {
            tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into()
        } else {
            tree_sitter_typescript::LANGUAGE_TSX.into()
        }
    },
    fns: &[
        "function_declaration",
        "generator_function_declaration",
        "method_definition",
        "function_expression",
    ],
    anon: &["arrow_function", "function_expression", "function"],
    calls: &["call_expression"],
    test: never,
};

pub(crate) static JAVASCRIPT: Table = Table {
    lang: Language::JavaScript,
    ..TYPESCRIPT
};

pub(crate) static JAVA: Table = Table {
    lang: Language::Java,
    grammar: |_| tree_sitter_java::LANGUAGE.into(),
    fns: &["method_declaration", "constructor_declaration"],
    anon: &[],
    calls: &[],
    test: annotated_test,
};

pub(crate) static KOTLIN: Table = Table {
    lang: Language::Kotlin,
    grammar: |_| tree_sitter_kotlin_ng::LANGUAGE.into(),
    fns: &["function_declaration"],
    anon: &[],
    calls: &[],
    test: annotated_test,
};

pub(crate) static CSHARP: Table = Table {
    lang: Language::CSharp,
    grammar: |_| tree_sitter_c_sharp::LANGUAGE.into(),
    fns: &[
        "method_declaration",
        "constructor_declaration",
        "local_function_statement",
    ],
    anon: &[],
    calls: &[],
    test: csharp_test,
};

pub(crate) static PHP: Table = Table {
    lang: Language::PHP,
    grammar: |_| tree_sitter_php::LANGUAGE_PHP.into(),
    fns: &["function_definition", "method_declaration"],
    anon: &[],
    calls: &[],
    test: php_test,
};

pub(crate) static RUBY: Table = Table {
    lang: Language::Ruby,
    grammar: |_| tree_sitter_ruby::LANGUAGE.into(),
    fns: &["method", "singleton_method"],
    anon: &[],
    calls: &["call"],
    test: ruby_test,
};

pub(crate) static C: Table = Table {
    lang: Language::C,
    grammar: |_| tree_sitter_c::LANGUAGE.into(),
    fns: &["function_definition"],
    anon: &[],
    calls: &[],
    test: c_test,
};

pub(crate) static CPP: Table = Table {
    lang: Language::Cpp,
    grammar: |_| tree_sitter_cpp::LANGUAGE.into(),
    fns: &["function_definition"],
    anon: &["lambda_expression"],
    calls: &[],
    test: c_test,
};

pub(crate) static ZIG: Table = Table {
    lang: Language::Zig,
    grammar: |_| tree_sitter_zig::LANGUAGE.into(),
    fns: &["function_declaration", "test_declaration"],
    anon: &[],
    calls: &[],
    test: zig_test,
};

/// The name node of a function-like node: its `name` field; C and C++: the
/// declarator's innermost name (`ns::Type::run` → `run`); Zig `test "x"`: the string.
fn name_node<'t>(n: Node<'t>) -> Option<Node<'t>> {
    if let Some(x) = n.child_by_field_name("name") {
        return Some(x);
    }
    match n.kind() {
        "function_definition" => {
            let mut d = n.child_by_field_name("declarator")?;
            loop {
                match d.kind() {
                    "identifier" | "field_identifier" | "destructor_name" | "operator_name" => {
                        return Some(d);
                    }
                    "qualified_identifier" => d = d.child_by_field_name("name")?,
                    _ => d = d.child_by_field_name("declarator")?,
                }
            }
        }
        "test_declaration" => {
            let mut c = n.walk();
            n.named_children(&mut c)
                .find(|x| matches!(x.kind(), "string" | "identifier"))
        }
        _ => None,
    }
}

/// A googletest test by the name `--gtest_filter` takes: `TEST_F(EnvTest, ReadWrite)`
/// → `EnvTest.ReadWrite`. `nm` is the macro's name; its arguments parse as two
/// parameters.
fn gtest_name(nm: Node, src: &str) -> Option<String> {
    if !matches!(
        src.cut(nm.byte_range()),
        "TEST" | "TEST_F" | "TEST_P" | "TYPED_TEST" | "TYPED_TEST_P"
    ) {
        return None;
    }
    let params = nm.up()?.child_by_field_name("parameters")?;
    let text = src
        .cut(params.byte_range())
        .trim_start_matches('(')
        .trim_end_matches(')');
    let parts: Vec<&str> = text.split(',').map(str::trim).collect();
    let word = |w: &str| !w.is_empty() && w.chars().all(|c| c == '_' || c.is_ascii_alphanumeric());
    (parts.len() == 2 && parts.iter().all(|w| word(w))).then(|| parts.join("."))
}

/// The name of an anonymous function from what it is assigned to (`p`, its parent).
fn assigned_name(p: Option<Node>) -> Option<Node> {
    let p = p?;
    match p.kind() {
        "variable_declarator" | "public_field_definition" | "field_definition" => {
            p.child_by_field_name("name")
        }
        "pair" => p.child_by_field_name("key"),
        "assignment_expression" | "assignment" => {
            let l = p.child_by_field_name("left")?;
            match l.kind() {
                "member_expression" => l.child_by_field_name("property"),
                "attribute" => l.child_by_field_name("attribute"),
                _ => Some(l),
            }
        }
        _ => None,
    }
}

/// A test call (`it("x", fn)`, `test.each(t)("x", fn)`, Ruby `it "x" do`): the node
/// that holds its name, or the call when it has none.
fn test_call<'t>(n: Node<'t>, src: &str) -> Option<Node<'t>> {
    const TEST_FNS: &[&str] = &["it", "test", "specify", "scenario", "example"];
    match n.kind() {
        "call_expression" => {
            let mut f = n.child_by_field_name("function")?;
            loop {
                match f.kind() {
                    "call_expression" => f = f.child_by_field_name("function")?,
                    "member_expression" => f = f.child_by_field_name("object")?,
                    _ => break,
                }
            }
            if f.kind() != "identifier" || !TEST_FNS.contains(&src.cut(f.byte_range())) {
                return None;
            }
            let args = n.child_by_field_name("arguments")?;
            let mut c = args.walk();
            let kids: Vec<Node> = args.named_children(&mut c).collect();
            let has_fn = kids.iter().any(|k| {
                matches!(
                    k.kind(),
                    "arrow_function" | "function_expression" | "function"
                )
            });
            if !has_fn {
                return None;
            }
            Some(
                kids.into_iter()
                    .find(|k| matches!(k.kind(), "string" | "template_string"))
                    .unwrap_or(n),
            )
        }
        "call" => {
            let m = n.child_by_field_name("method")?;
            if n.child_by_field_name("receiver").is_some()
                || !TEST_FNS.contains(&src.cut(m.byte_range()))
                || n.child_by_field_name("block").is_none()
            {
                return None;
            }
            let args = n.child_by_field_name("arguments");
            let mut c = args.map(|a| a.walk());
            let name = args.and_then(|a| {
                a.named_children(c.as_mut()?)
                    .find(|k| matches!(k.kind(), "string"))
            });
            Some(name.unwrap_or(n))
        }
        _ => None,
    }
}

/// A test's line: where its last call's arguments open, the line vitest reports.
/// `it.each([...])("x %s", fn)` is on the `("x %s"` line, not the `it.each(` line.
fn test_line(c: Node) -> usize {
    c.child_by_field_name("arguments")
        .filter(|_| c.kind() == "call_expression")
        .unwrap_or(c)
        .start_position()
        .row
        + 1
}

/// A test call's name as an agent reads it: the string without its quotes.
fn call_name(n: Node, src: &str) -> String {
    let t = src.cut(n.byte_range());
    match n.kind() {
        "string" | "template_string" => t
            .trim_matches(|c| c == '"' || c == '\'' || c == '`')
            .to_string(),
        _ => t.split('(').next().unwrap_or(t).trim().to_string(),
    }
}

/// The base name of a call chain: `describe` for `describe.each(t)("x", fn)`.
fn call_base<'t>(n: Node<'t>) -> Option<Node<'t>> {
    let mut f = n.child_by_field_name("function")?;
    loop {
        match f.kind() {
            "call_expression" => f = f.child_by_field_name("function")?,
            "member_expression" => f = f.child_by_field_name("object")?,
            _ => return Some(f),
        }
    }
}

impl Table {
    /// [`super::Spec::setup_tests`] for JS / TS and RSpec: a line in a `describe(…)`
    /// callback or a `beforeEach` / `beforeAll` / `afterEach` / `afterAll` hook (RSpec:
    /// a `describe` / `context` block or a `before` / `after` / `around` / `let` block),
    /// in no test and no named function, serves every test of that `describe`; at the
    /// top of a test file, every test of the file. An app built there (`app.use(mw())`)
    /// runs in each test that sends it a request.
    pub(crate) fn setup_tests(
        &self,
        root: &Path,
        name: &str,
        path: &str,
        line: usize,
    ) -> Vec<(String, usize)> {
        const SUITES: &[&str] = &["describe", "suite", "context", "feature"];
        let mut out = Vec::new();
        self.each_line(
            root,
            &[(path.to_string(), line)],
            (),
            |p, src, tree, line| {
                let Some(a) = Self::byte_of(src, line, name) else {
                    return;
                };
                let path = up::up_from_byte(tree, a);
                let base = |c: Node| {
                    if c.kind() == "call" {
                        // Ruby: `describe "x" do`, `RSpec.describe A do`.
                        if c.child_by_field_name("receiver")
                            .is_some_and(|r| src.cut(r.byte_range()) != "RSpec")
                        {
                            return None;
                        }
                        return c
                            .child_by_field_name("method")
                            .map(|m| src.cut(m.byte_range()));
                    }
                    call_base(c)
                        .filter(|b| b.kind() == "identifier")
                        .map(|b| src.cut(b.byte_range()))
                };
                let mut scope = None;
                for (i, &c) in path.iter().enumerate() {
                    if self.calls.contains(&c.kind()) {
                        if test_call(c, src).is_some() {
                            return;
                        }
                        // A hook's callback has no name: it climbs to its `describe`.
                        // `describe.each(table)("x", fn)`: the tests are in the outer call.
                        if base(c).is_some_and(|b| SUITES.contains(&b)) {
                            let mut outer = c;
                            for &p in &path[i + 1..] {
                                if !(p.kind() == "call_expression"
                                    && p.child_by_field_name("function") == Some(outer))
                                {
                                    break;
                                }
                                outer = p;
                            }
                            scope = Some(outer);
                            break;
                        }
                    }
                    if (self.fns.contains(&c.kind()) && name_node(c).is_some())
                        || (self.anon.contains(&c.kind())
                            && assigned_name(path.get(i + 1).copied()).is_some())
                    {
                        return;
                    }
                    if c.kind() == "program" {
                        if !test_file(p) {
                            return;
                        }
                        scope = Some(c);
                        break;
                    }
                }
                let Some(scope) = scope else { return };
                let mut stack = vec![scope];
                while let Some(x) = stack.pop() {
                    if self.calls.contains(&x.kind())
                        && let Some(nm) = test_call(x, src)
                    {
                        out.push((call_name(nm, src), test_line(x)));
                        continue;
                    }
                    let mut k = x.walk();
                    stack.extend(x.named_children(&mut k));
                }
            },
        );
        out.sort_by_key(|t| t.1);
        out
    }

    fn parse(&self, parser: &mut Parser, root: &Path, p: &str) -> Option<Parsed> {
        let src = std::fs::read_to_string(root.join(p)).ok()?;
        super::trees::parsed(super::trees::Kind::Table(self.lang as u8), p, src, |src| {
            parser.set_language(&(self.grammar)(p)).ok()?;
            let tree = if self.lang == Language::Kotlin {
                parser.parse_indexed(crate::parsers::kotlin::grammar_text(&src).as_ref())?
            } else if self.lang == Language::Cpp {
                parser.parse_indexed(crate::parsers::cpp::grammar_text(&src).as_ref())?
            } else {
                parser.parse_indexed(&src)?
            };
            Some((src, tree))
        })
    }

    /// The function a byte is in: (its node, its name, the line of its name, a test).
    fn function_at<'t>(
        &self,
        tree: &'t Indexed,
        src: &str,
        path: &str,
        a: usize,
    ) -> Option<(Node<'t>, String, usize, bool)> {
        let chain = up::up_from_byte(tree, a);
        self.function_on(&chain, src, path)
            .map(|(k, name, line, test)| (chain[k], name, line, test))
    }

    /// [`Table::function_at`] on a chain from [`up::up`] (a node, then each node above
    /// it): the first function on it, as (its index in `chain`, its name, the line of
    /// its name, a test).
    fn function_on(
        &self,
        chain: &[Node],
        src: &str,
        path: &str,
    ) -> Option<(usize, String, usize, bool)> {
        for (k, &c) in chain.iter().enumerate() {
            if self.calls.contains(&c.kind())
                && let Some(nm) = test_call(c, src)
            {
                let line = test_line(c);
                return Some((k, call_name(nm, src), line, true));
            }
            let mut named = None;
            if self.fns.contains(&c.kind()) {
                named = name_node(c);
            }
            if named.is_none() && self.anon.contains(&c.kind()) {
                named = assigned_name(chain.get(k + 1).copied());
            }
            if let Some(nm) = named {
                let name = src.cut(nm.byte_range()).to_string();
                let test = (self.test)(c, &chain[k + 1..], src, &name, path);
                let name = if c.kind() == "test_declaration" {
                    call_name(nm, src)
                } else if test && self.lang == Language::Cpp {
                    gtest_name(nm, src).unwrap_or(name)
                } else {
                    name
                };
                return Some((k, name, nm.start_position().row + 1, test));
            }
        }
        None
    }

    /// Each line's byte to look up: where `name` first appears on it, else where its
    /// text starts.
    fn byte_of(src: &str, line: usize, name: &str) -> Option<usize> {
        let start = match line {
            0 => return None,
            1 => 0,
            _ => src.match_indices('\n').nth(line - 2)?.0 + 1,
        };
        let row = src.cut(start..).split('\n').next()?;
        let col = row.find(name).unwrap_or(row.len() - row.trim_start().len());
        Some(start + col)
    }

    /// [`Spec::enclosing_fns`] for one line of a parsed file (`java.rs` passes its
    /// cached trees: parsing each file again took half of a jsoup walk, 2026-11-26).
    pub(crate) fn enclosing_fn(
        &self,
        p: &str,
        src: &str,
        tree: &Indexed,
        name: &str,
        line: usize,
    ) -> LineFn {
        if line == 0 {
            return LineFn::default();
        }
        let Some(a) = Self::byte_of(src, line, name) else {
            return LineFn::default();
        };
        let mut out = LineFn::default();
        let chain = up::up_from_byte(tree, a);
        // The first function on `chain` past index `from`, its index made absolute.
        let above = |from: usize| {
            self.function_on(chain.get(from..)?, src, p)
                .map(|(k, n, l, t)| (from + k, n, l, t))
        };
        let mut found = above(0);
        // The line that defines a function named `name` is in the function around it.
        if let Some((k, fname, fline, _)) = &found
            && fname == name
            && *fline == line
        {
            found = above(k + 1);
        }
        // A function nested in a test is part of it (a click command or a React
        // component defined inside the test): only the test can call it.
        if let Some((k, _, _, false)) = &found {
            let mut up = above(k + 1);
            while let Some((k, ..)) = &up {
                if up.as_ref().is_some_and(|u| u.3) {
                    found = up;
                    break;
                }
                up = above(k + 1);
            }
        }
        if let Some((_, fname, fline, test)) = found {
            out.caller = Some(fname);
            out.caller_line = Some(fline);
            out.caller_test = test;
        }
        out
    }

    fn each_line<T: Clone>(
        &self,
        root: &Path,
        lines: &[(String, usize)],
        default: T,
        mut f: impl FnMut(&str, &str, &Indexed, usize) -> T,
    ) -> Vec<T> {
        let mut parser = Parser::new();
        let mut parsed: HashMap<String, Option<Parsed>> = HashMap::new();
        lines
            .iter()
            .map(|(p, line)| {
                let entry = parsed
                    .entry(p.clone())
                    .or_insert_with(|| self.parse(&mut parser, root, p));
                match entry.as_deref() {
                    Some((src, tree)) if *line > 0 => f(p, src, tree, *line),
                    _ => default.clone(),
                }
            })
            .collect()
    }
}

/// A file of test code: a test file name (`pulse` roles) or under a test directory.
fn test_file(path: &str) -> bool {
    let parts: Vec<&str> = path.split('/').collect();
    let dirs = &parts[..parts.len().saturating_sub(1)];
    crate::pulse::extract::roles::is_test_file_name(file_name(path))
        || dirs
            .iter()
            .any(|d| matches!(*d, "tests" | "test" | "__tests__" | "spec" | "testing"))
}

impl super::Spec for Table {
    fn language(&self) -> Language {
        self.lang
    }

    fn enclosing_fns(&self, root: &Path, name: &str, lines: &[(String, usize)]) -> Vec<LineFn> {
        self.each_line(root, lines, LineFn::default(), |p, src, tree, line| {
            self.enclosing_fn(p, src, tree, name, line)
        })
    }

    fn in_test_code(&self, _root: &Path, lines: &[(String, usize)]) -> Vec<bool> {
        lines.iter().map(|(p, _)| test_file(p)).collect()
    }

    fn bodies_name(&self, root: &Path, lines: &[(String, usize)], words: &[String]) -> Vec<bool> {
        if words.is_empty() {
            return vec![false; lines.len()];
        }
        self.each_line(root, lines, false, |p, src, tree, line| {
            self.body_on(p, src, tree, line)
                .is_some_and(|body| words.iter().any(|w| names_word_in(body, w)))
        })
    }

    fn bodies_name_groups(
        &self,
        root: &Path,
        lines: &[(String, usize)],
        groups: &[Vec<String>],
    ) -> Vec<u64> {
        self.each_line(root, lines, 0u64, |p, src, tree, line| {
            let Some(body) = self.body_on(p, src, tree, line) else {
                return 0;
            };
            let mut m = 0u64;
            for (g, words) in groups.iter().enumerate() {
                if words.iter().any(|w| names_word_in(body, w)) {
                    m |= 1 << g;
                }
            }
            m
        })
    }
}

impl Table {
    /// The text of the function named on 1-based `line`.
    fn body_on<'s>(&self, p: &str, src: &'s str, tree: &Indexed, line: usize) -> Option<&'s str> {
        let start: usize = src.split('\n').take(line - 1).map(|l| l.len() + 1).sum();
        let row = src.split('\n').nth(line - 1).unwrap_or("");
        let a = start + (row.len() - row.trim_start().len());
        let (node, ..) = self.function_at(tree, src, p, a)?;
        Some(src.cut(node.byte_range()))
    }
}

/// `body` has `w` as a whole identifier.
fn names_word_in(body: &str, w: &str) -> bool {
    let is_word = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let b = body.as_bytes();
    body.match_indices(w).any(|(i, _)| {
        (i == 0 || !is_word(b[i - 1])) && b.get(i + w.len()).is_none_or(|&c| !is_word(c))
    })
}

#[cfg(test)]
mod tests {
    use crate::bind::{enclosing_fns, in_test_code};

    /// `(caller, caller_line, caller_test)` of the line of each `target` call.
    fn callers(path: &str, src: &str) -> Vec<(Option<String>, Option<usize>, bool)> {
        let dir = tempfile::tempdir().unwrap();
        let full = dir.path().join(path);
        std::fs::create_dir_all(full.parent().unwrap()).unwrap();
        std::fs::write(&full, src).unwrap();
        let lines: Vec<(String, usize)> = src
            .lines()
            .enumerate()
            .filter(|(_, l)| l.contains("target"))
            .map(|(i, _)| (path.to_string(), i + 1))
            .collect();
        enclosing_fns(dir.path(), "target", &lines)
            .into_iter()
            .map(|f| (f.caller, f.caller_line, f.caller_test))
            .collect()
    }

    fn c(name: &str, line: usize, test: bool) -> (Option<String>, Option<usize>, bool) {
        (Some(name.to_string()), Some(line), test)
    }

    const NONE: (Option<String>, Option<usize>, bool) = (None, None, false);

    #[test]
    fn go_functions_methods_and_tests() {
        let src = "package a\n\
func target() {}\n\
func (s *S) run() {\n\
\tf := func() { target() }\n\
\tf()\n\
}\n\
func TestRun(t *testing.T) {\n\
\tt.Run(\"sub\", func(t *testing.T) { target() })\n\
}\n\
func Testable() { target() }\n";
        assert_eq!(
            callers("a_test.go", src),
            [
                NONE,
                c("run", 3, false),
                c("TestRun", 7, true),
                c("Testable", 10, false)
            ]
        );
        assert_eq!(
            callers("a.go", "package a\nfunc TestX() { target() }\n"),
            [c("TestX", 2, false)]
        );
    }

    #[test]
    fn python_functions_classes_and_tests() {
        let src = "def target():\n    pass\n\
class TestA:\n    def test_one(self):\n        target()\n    def helper(self):\n        target()\n\
class B(unittest.TestCase):\n    def test_two(self):\n        target()\n\
def test_three():\n    f = lambda: target()\n\
class C:\n    def test_no(self):\n        target()\n";
        assert_eq!(
            callers("tests/test_a.py", src),
            [
                NONE,
                c("test_one", 4, true),
                c("helper", 6, false),
                c("test_two", 9, true),
                c("test_three", 11, true),
                c("test_no", 14, false),
            ]
        );
        assert_eq!(
            callers("src/a.py", "def test_x():\n    target()\n"),
            [c("test_x", 1, false)]
        );
    }

    #[test]
    fn typescript_functions_and_test_calls() {
        let src = "export function target() {}\n\
const run = () => { target() }\n\
class K {\n  go() { return target() }\n}\n\
describe('k', () => {\n  it('runs it', () => {\n    target()\n  })\n\
  test.each([1])('case %s', async (n) => { target() })\n\
  beforeEach(() => { target() })\n})\n\
const o = { key: function () { target() } }\n";
        assert_eq!(
            callers("src/a.test.ts", src),
            [
                NONE,
                c("run", 2, false),
                c("go", 4, false),
                c("runs it", 7, true),
                c("case %s", 10, true),
                NONE,
                c("key", 13, false),
            ]
        );
        assert_eq!(
            callers(
                "src/a.tsx",
                "function A() { return <div>{target()}</div> }\n"
            ),
            [c("A", 1, false)]
        );
        assert_eq!(
            callers("a.js", "it('x', function () { target() })\n"),
            [c("x", 1, true)]
        );
        let nested = "it('renders', () => {\n  const C = () => <b>{target()}</b>\n})\nfunction outer() {\n  const inner = () => target()\n}\n";
        assert_eq!(
            callers("a.test.tsx", nested),
            [c("renders", 1, true), c("inner", 5, false)]
        );
    }

    #[test]
    fn java_kotlin_csharp_php_tests_by_annotation() {
        let java = "class ATest {\n  @Test\n  void runs() { target(); }\n  void helper() { target(); }\n}\n";
        assert_eq!(
            callers("src/test/java/ATest.java", java),
            [c("runs", 3, true), c("helper", 4, false)]
        );
        let kt = "class ATest {\n  @Test fun runs() { target() }\n  fun helper() { target() }\n}\n";
        assert_eq!(
            callers("ATest.kt", kt),
            [c("runs", 2, true), c("helper", 3, false)]
        );
        let cs = "class ATests {\n  [Fact]\n  public void Runs() { target(); }\n  void Helper() { target(); }\n}\n";
        assert_eq!(
            callers("ATests.cs", cs),
            [c("Runs", 3, true), c("Helper", 4, false)]
        );
        let php = "<?php\nclass ATest extends TestCase {\n  public function testRuns() { target(); }\n  private function helper() { target(); }\n}\nfunction free() { target(); }\n";
        assert_eq!(
            callers("tests/ATest.php", php),
            [
                c("testRuns", 3, true),
                c("helper", 4, false),
                c("free", 6, false)
            ]
        );
    }

    #[test]
    fn ruby_c_cpp_zig_tests() {
        let rb = "class ATest < Minitest::Test\n  def test_runs\n    target\n  end\n  def helper\n    target\n  end\nend\ndescribe A do\n  it \"runs\" do\n    target\n  end\nend\n";
        assert_eq!(
            callers("test/a_test.rb", rb),
            [
                c("test_runs", 2, true),
                c("helper", 5, false),
                c("runs", 10, true)
            ]
        );
        let cpp = "void ns::K::run() { target(); }\nTEST(Suite, Runs) {\n  target();\n}\nTEST_F(EnvTest, ReadWrite) {\n  target();\n}\n";
        assert_eq!(
            callers("a_test.cc", cpp),
            [
                c("run", 1, false),
                c("Suite.Runs", 2, true),
                c("EnvTest.ReadWrite", 5, true)
            ]
        );
        assert_eq!(
            callers("a.c", "static int go(void) { return target(); }\n"),
            [c("go", 1, false)]
        );
        let zig = "fn run() void { target(); }\ntest \"runs it\" {\n    target();\n}\n";
        assert_eq!(
            callers("a.zig", zig),
            [c("run", 1, false), c("runs it", 2, true)]
        );
    }

    #[test]
    fn setup_code_serves_the_tests_of_its_describe() {
        let dir = tempfile::tempdir().unwrap();
        let src = "const top = make()\n\
describe('a', () => {\n  app.use(mw())\n  beforeEach(() => {\n    reset()\n  })\n\
  it('one', () => {\n    go()\n  })\n  describe.each([1])('b %s', () => {\n    it('two', () => {})\n  })\n})\n\
describe('c', () => {\n  const helper = () => mw()\n  it('three', () => {})\n})\n\
describe.each([[(a) => a.mw()]])('d', () => {\n  it('four', () => {})\n})\n";
        std::fs::write(dir.path().join("a.test.ts"), src).unwrap();
        std::fs::write(dir.path().join("a.ts"), src).unwrap();
        let t = |p: &str, l: usize| super::TYPESCRIPT.setup_tests(dir.path(), "mw", p, l);
        let s = |v: &[(&str, usize)]| {
            v.iter()
                .map(|(n, l)| (n.to_string(), *l))
                .collect::<Vec<_>>()
        };
        assert_eq!(t("a.test.ts", 3), s(&[("one", 7), ("two", 11)]));
        assert_eq!(
            super::TYPESCRIPT.setup_tests(dir.path(), "reset", "a.test.ts", 5),
            s(&[("one", 7), ("two", 11)])
        );
        let top = |p: &str| super::TYPESCRIPT.setup_tests(dir.path(), "make", p, 1);
        assert_eq!(
            top("a.test.ts"),
            s(&[("one", 7), ("two", 11), ("three", 16), ("four", 19)])
        );
        assert_eq!(t("a.test.ts", 18), s(&[("four", 19)]));
        assert_eq!(
            super::TYPESCRIPT.setup_tests(dir.path(), "go", "a.test.ts", 8),
            s(&[])
        );
        assert_eq!(t("a.test.ts", 15), s(&[]));
        assert_eq!(top("a.ts"), s(&[]));
    }

    #[test]
    fn test_files_are_test_code() {
        let lines: Vec<(String, usize)> = [
            "a_test.go",
            "a.go",
            "tests/test_a.py",
            "src/a.py",
            "src/a.test.ts",
            "src/__tests__/a.ts",
            "src/a.ts",
            "spec/a_spec.rb",
        ]
        .iter()
        .map(|p| (p.to_string(), 1))
        .collect();
        assert_eq!(
            in_test_code(std::path::Path::new("."), &lines),
            [true, false, true, false, true, true, false, true]
        );
    }
}
