//! Python language parser using Tree-sitter
//!
//! Extracts symbols from Python source code:
//! - Functions (def, async def)
//! - Classes (regular, abstract)
//! - Methods (regular, async, static, class methods, properties via @property)
//! - Decorators (tracked in scope)
//! - Lambda expressions assigned to variables
//! - Local variables (inside functions)
//! - Global variables (module-level non-uppercase variables)
//! - Constants (module-level uppercase variables)
//! - Imports/Exports

use crate::bind::up::{Climb, ParseIndexed};
use crate::models::{Language, SearchResult, Span, SymbolKind};
use anyhow::{Context, Result};
use std::borrow::Cow;
use std::collections::BTreeMap;
use streaming_iterator::StreamingIterator;
use tree_sitter::{Parser, QueryCursor};

/// How many indentation widths tree-sitter-python tells apart: its scanner saves each
/// width of its indentation stack in one byte.
const SCANNER_WIDTHS: usize = 256;

/// The text to hand tree-sitter-python for `source`: the same bytes but for
/// indentation, so every node's byte range, row and column is the one in `source`.
///
/// The grammar's scanner saves its stack of indentation widths one byte a width
/// (`tree_sitter_python_external_scanner_serialize`, 0.23.6) and reads it back before
/// each token, so a block indented to column 256 reads as indented to column 0: the
/// whole file became one ERROR node, with no function around a use in it and no
/// symbol for its function. 4-space code gets there 64 blocks deep, tab-indented code
/// 32 (CPython accepts 99 levels). The scanner only compares widths, so each width
/// becomes the smallest one above the width below it that its rows' bytes can spell:
/// form feeds (each sets the count back to 0), then tabs and spaces. A file whose new
/// widths do not all stay under 256 (one with more than 256 widths never does), or
/// with a form feed, a lone carriage return or a backslash where a row's indentation
/// ends (the scanner counts on past those), goes in as it is.
pub fn grammar_text(source: &str) -> Cow<'_, str> {
    // A row's indentation: its bytes, its width as the scanner counts it (a tab is 8),
    // and the byte after it (none: a blank row, whose newline sets the count to 0).
    let indent = |row: &[u8]| {
        let n = row.iter().take_while(|c| matches!(c, b' ' | b'\t')).count();
        let width: usize = row[..n]
            .iter()
            .map(|&c| if c == b'\t' { 8 } else { 1 })
            .sum();
        let next = row
            .get(n)
            .copied()
            .filter(|&c| !(c == b'\r' && n + 1 == row.len()));
        (n, width, next)
    };
    let rows = || source.as_bytes().split(|&c| c == b'\n');
    if rows().all(|r| indent(r).1 < SCANNER_WIDTHS) {
        return Cow::Borrowed(source);
    }
    // Each row with code or a comment: (its first byte, its indentation's bytes, width).
    let mut lines = Vec::new();
    let mut start = 0;
    for row in rows() {
        match indent(row) {
            (_, _, None) => {}
            (_, _, Some(b'\x0c' | b'\r' | b'\\')) => return Cow::Borrowed(source),
            (n, w, Some(_)) => lines.push((start, n, w)),
        }
        start += row.len() + 1;
    }
    // Each width, with the fewest bytes a row spells it in.
    let mut fewest = BTreeMap::from([(0, 0)]);
    for &(_, n, w) in &lines {
        let f = fewest.entry(w).or_insert(n);
        *f = (*f).min(n);
    }
    // Each width's new one, as (tabs, spaces): the smallest above the last that fits in
    // its fewest bytes. The old width fits, so the new one is never wider.
    let mut spelled = BTreeMap::new();
    let mut above: usize = 0;
    for (w, n) in fewest {
        let Some((tabs, spaces)) = (0..=n)
            .map(|t| (t, above.saturating_sub(8 * t)))
            .filter(|&(t, s)| t + s <= n)
            .min_by_key(|&(t, s)| 8 * t + s)
        else {
            return Cow::Borrowed(source);
        };
        if 8 * tabs + spaces >= SCANNER_WIDTHS {
            return Cow::Borrowed(source);
        }
        spelled.insert(w, (tabs, spaces));
        above = 8 * tabs + spaces + 1;
    }
    let mut out = source.as_bytes().to_vec();
    for (start, n, w) in lines {
        let (tabs, spaces) = spelled[&w];
        let new = [(b'\x0c', n - tabs - spaces), (b'\t', tabs), (b' ', spaces)]
            .into_iter()
            .flat_map(|(c, k)| std::iter::repeat_n(c, k));
        for (slot, c) in out[start..start + n].iter_mut().zip(new) {
            *slot = c;
        }
    }
    // Spaces and tabs became form feeds, tabs and spaces: still UTF-8.
    String::from_utf8(out).map_or(Cow::Borrowed(source), Cow::Owned)
}

/// Parse Python source code and extract symbols
pub fn parse(path: &str, source: &str) -> Result<Vec<SearchResult>> {
    let mut parser = Parser::new();
    let language = tree_sitter_python::LANGUAGE;

    parser
        .set_language(&language.into())
        .context("Failed to set Python language")?;

    let tree = parser
        .parse_indexed(grammar_text(source).as_ref())
        .context("Failed to parse Python source")?;

    let root_node = tree.root_node();
    let table = SYMBOL_QUERIES.run(&language.into(), &root_node, source)?;

    let mut symbols = Vec::new();

    // Extract different types of symbols using Tree-sitter queries
    symbols.extend(extract_functions(source, &table)?);
    symbols.extend(extract_classes(source, &table)?);
    symbols.extend(extract_methods(source, &table)?);
    symbols.extend(extract_constants(source, &table)?);
    symbols.extend(extract_global_variables(source, &table)?);
    symbols.extend(extract_local_variables(source, &table)?);
    symbols.extend(extract_lambdas(source, &table)?);

    // Add file path to all symbols
    for symbol in &mut symbols {
        symbol.path = path.to_string();
        symbol.lang = Language::Python;
    }

    Ok(symbols)
}

/// Extract function definitions (including async functions)
fn extract_functions(
    source: &str,
    table: &crate::parsers::MatchTable<'_>,
) -> Result<Vec<SearchResult>> {
    extract_symbols(source, table, 0, SymbolKind::Function, None)
}

/// Extract class definitions
fn extract_classes(
    source: &str,
    table: &crate::parsers::MatchTable<'_>,
) -> Result<Vec<SearchResult>> {
    extract_symbols(source, table, 1, SymbolKind::Class, None)
}

/// Extract method definitions from classes
fn extract_methods(
    source: &str,
    table: &crate::parsers::MatchTable<'_>,
) -> Result<Vec<SearchResult>> {
    let query = table.query();
    let matches = table.sub(2);

    let mut symbols = Vec::new();

    for match_ in matches {
        let mut class_name = None;
        let mut method_name = None;
        let mut method_node = None;

        for capture in &match_.captures {
            let capture_name: &str = query.capture_names()[capture.index as usize];
            match capture_name {
                "class_name" => {
                    class_name = Some(
                        capture
                            .node
                            .utf8_text(source.as_bytes())
                            .unwrap_or("")
                            .to_string(),
                    );
                }
                "method_name" => {
                    method_name = Some(
                        capture
                            .node
                            .utf8_text(source.as_bytes())
                            .unwrap_or("")
                            .to_string(),
                    );
                    // Find the parent function_definition node
                    let mut current = capture.node;
                    while let Some(parent) = current.up() {
                        if parent.kind() == "function_definition" {
                            method_node = Some(parent);
                            break;
                        }
                        current = parent;
                    }
                }
                _ => {}
            }
        }

        if let (Some(class_name), Some(method_name), Some(node)) =
            (class_name, method_name, method_node)
        {
            let scope = format!("class {}", class_name);
            let span = node_to_span(&node);
            let preview = extract_preview(source, &node);

            symbols.push(SearchResult::new(
                String::new(),
                Language::Python,
                SymbolKind::Method,
                Some(method_name),
                span,
                Some(scope),
                preview,
            ));
        }
    }

    Ok(symbols)
}

/// Extract module-level constants (uppercase variable assignments)
fn extract_constants(
    source: &str,
    table: &crate::parsers::MatchTable<'_>,
) -> Result<Vec<SearchResult>> {
    let query = table.query();
    let matches = table.sub(3);

    let mut symbols = Vec::new();

    for match_ in matches {
        let mut name = None;
        let mut const_node = None;

        for capture in &match_.captures {
            let capture_name: &str = query.capture_names()[capture.index as usize];
            if capture_name == "name" {
                let name_text = capture.node.utf8_text(source.as_bytes()).unwrap_or("");
                // Only include if it's all uppercase (Python constant convention)
                if name_text
                    .chars()
                    .all(|c| c.is_uppercase() || c == '_' || c.is_numeric())
                {
                    name = Some(name_text.to_string());
                    // Get the assignment node
                    let mut current = capture.node;
                    while let Some(parent) = current.up() {
                        if parent.kind() == "assignment" {
                            const_node = Some(parent);
                            break;
                        }
                        current = parent;
                    }
                }
            }
        }

        if let (Some(name), Some(node)) = (name, const_node) {
            let span = node_to_span(&node);
            let preview = extract_preview(source, &node);

            symbols.push(SearchResult::new(
                String::new(),
                Language::Python,
                SymbolKind::Constant,
                Some(name),
                span,
                None,
                preview,
            ));
        }
    }

    Ok(symbols)
}

/// Extract module-level global variables (non-uppercase variable assignments)
fn extract_global_variables(
    source: &str,
    table: &crate::parsers::MatchTable<'_>,
) -> Result<Vec<SearchResult>> {
    let query = table.query();
    let matches = table.sub(4);

    let mut symbols = Vec::new();

    for match_ in matches {
        let mut name = None;
        let mut var_node = None;

        for capture in &match_.captures {
            let capture_name: &str = query.capture_names()[capture.index as usize];
            if capture_name == "name" {
                let name_text = capture.node.utf8_text(source.as_bytes()).unwrap_or("");
                // Only include if it's NOT all uppercase (constants are handled separately)
                if !name_text
                    .chars()
                    .all(|c| c.is_uppercase() || c == '_' || c.is_numeric())
                {
                    name = Some(name_text.to_string());
                    // Get the assignment node
                    let mut current = capture.node;
                    while let Some(parent) = current.up() {
                        if parent.kind() == "assignment" {
                            var_node = Some(parent);
                            break;
                        }
                        current = parent;
                    }
                }
            }
        }

        if let (Some(name), Some(node)) = (name, var_node) {
            let span = node_to_span(&node);
            let preview = extract_preview(source, &node);

            symbols.push(SearchResult::new(
                String::new(),
                Language::Python,
                SymbolKind::Variable,
                Some(name),
                span,
                None,
                preview,
            ));
        }
    }

    Ok(symbols)
}

/// Extract local variable assignments inside functions
fn extract_local_variables(
    source: &str,
    table: &crate::parsers::MatchTable<'_>,
) -> Result<Vec<SearchResult>> {
    let query = table.query();
    let matches = table.sub(5);

    let mut symbols = Vec::new();

    for match_ in matches {
        let mut name = None;
        let mut assignment_node = None;

        for capture in &match_.captures {
            let capture_name: &str = query.capture_names()[capture.index as usize];
            match capture_name {
                "name" => {
                    let name_text = capture.node.utf8_text(source.as_bytes()).unwrap_or("");
                    // Skip uppercase constants (handled by extract_constants)
                    if !name_text
                        .chars()
                        .all(|c| c.is_uppercase() || c == '_' || c.is_numeric())
                    {
                        name = Some(name_text.to_string());
                    }
                }
                "assignment" => {
                    assignment_node = Some(capture.node);
                }
                _ => {}
            }
        }

        // Check if this assignment is inside a function definition
        if let (Some(name), Some(node)) = (name, assignment_node) {
            let mut is_in_function = false;
            let mut current = node;

            while let Some(parent) = current.up() {
                if parent.kind() == "function_definition" {
                    is_in_function = true;
                    break;
                }
                // Stop if we hit module level
                if parent.kind() == "module" {
                    break;
                }
                current = parent;
            }

            if is_in_function {
                let span = node_to_span(&node);
                let preview = extract_preview(source, &node);

                symbols.push(SearchResult::new(
                    String::new(),
                    Language::Python,
                    SymbolKind::Variable,
                    Some(name),
                    span,
                    None, // No scope for local variables
                    preview,
                ));
            }
        }
    }

    Ok(symbols)
}

/// Extract lambda expressions assigned to variables
fn extract_lambdas(
    source: &str,
    table: &crate::parsers::MatchTable<'_>,
) -> Result<Vec<SearchResult>> {
    extract_symbols(source, table, 6, SymbolKind::Function, None)
}

/// Generic symbol extraction helper
fn extract_symbols(
    source: &str,
    table: &crate::parsers::MatchTable<'_>,
    sub: usize,
    kind: SymbolKind,
    scope: Option<String>,
) -> Result<Vec<SearchResult>> {
    let query = table.query();
    let matches = table.sub(sub);

    let mut symbols = Vec::new();

    for match_ in matches {
        // Find the name capture and the full node
        let mut name = None;
        let mut full_node = None;

        for capture in &match_.captures {
            let capture_name: &str = query.capture_names()[capture.index as usize];
            if capture_name == "name" {
                name = Some(
                    capture
                        .node
                        .utf8_text(source.as_bytes())
                        .unwrap_or("")
                        .to_string(),
                );
            } else {
                // Assume any other capture is the full node
                full_node = Some(capture.node);
            }
        }

        if let (Some(name), Some(node)) = (name, full_node) {
            let span = node_to_span(&node);
            let preview = extract_preview(source, &node);

            symbols.push(SearchResult::new(
                String::new(),
                Language::Python,
                kind.clone(),
                Some(name),
                span,
                scope.clone(),
                preview,
            ));
        }
    }

    Ok(symbols)
}

/// Convert a Tree-sitter node to a Span
fn node_to_span(node: &tree_sitter::Node) -> Span {
    let start = node.start_position();
    let end = node.end_position();

    Span::new(
        start.row + 1, // Convert 0-indexed to 1-indexed
        start.column,
        end.row + 1,
        end.column,
    )
}

/// Extract a preview (7 lines) around the symbol
fn extract_preview(source: &str, node: &tree_sitter::Node) -> String {
    // Starts at the node, not at byte 0: see `crate::parsers::preview`.
    crate::parsers::preview::extract_preview_for_node(source, node)
}

// ============================================================================
// Dependency Extraction
// ============================================================================

use crate::models::ImportType;
use crate::parsers::{DependencyExtractor, ImportInfo};

const SYMQ_0: &str = r#"
        (function_definition
            name: (identifier) @name) @function
    "#;
const SYMQ_1: &str = r#"
        (class_definition
            name: (identifier) @name) @class
    "#;
const SYMQ_2: &str = r#"
        (class_definition
            name: (identifier) @class_name
            body: (block
                (function_definition
                    name: (identifier) @method_name))) @class

        (class_definition
            name: (identifier) @class_name
            body: (block
                (decorated_definition
                    (function_definition
                        name: (identifier) @method_name)))) @class
    "#;
const SYMQ_3: &str = r#"
        (module
            (expression_statement
                (assignment
                    left: (identifier) @name))) @const
    "#;
const SYMQ_4: &str = r#"
        (module
            (expression_statement
                (assignment
                    left: (identifier) @name))) @var
    "#;
const SYMQ_5: &str = r#"
        (assignment
            left: (identifier) @name) @assignment
    "#;
const SYMQ_6: &str = r#"
        (assignment
            left: (identifier) @name
            right: (lambda)) @lambda
    "#;

/// Every symbol query of this module, run as ONE query per file (see
/// `crate::parsers::LanguageQueries`).
static SYMBOL_QUERIES: crate::parsers::LanguageQueries =
    crate::parsers::LanguageQueries::new(&[SYMQ_0, SYMQ_1, SYMQ_2, SYMQ_3, SYMQ_4, SYMQ_5, SYMQ_6]);

/// Python dependency extractor
pub struct PythonDependencyExtractor;

impl DependencyExtractor for PythonDependencyExtractor {
    fn extract_dependencies(source: &str) -> Result<Vec<ImportInfo>> {
        let mut parser = Parser::new();
        let language = tree_sitter_python::LANGUAGE;

        parser
            .set_language(&language.into())
            .context("Failed to set Python language")?;

        let tree = parser
            .parse_indexed(grammar_text(source).as_ref())
            .context("Failed to parse Python source")?;

        let root_node = tree.root_node();

        let mut imports = Vec::new();

        // Extract import statements (import os, sys)
        imports.extend(extract_import_statements(source, &root_node)?);

        // Extract from-import statements (from os import path)
        imports.extend(extract_from_imports(source, &root_node)?);

        Ok(imports)
    }
}

/// Extract regular import statements: import os, import sys, import numpy as np
fn extract_import_statements(source: &str, root: &tree_sitter::Node) -> Result<Vec<ImportInfo>> {
    let language = tree_sitter_python::LANGUAGE;

    // `import numpy as np` imports `numpy`: its name is inside an `aliased_import`
    let query_str = r#"
        (import_statement
            name: (dotted_name) @import_path)

        (import_statement
            name: (aliased_import
                name: (dotted_name) @import_path))
    "#;

    static QUERY_1: crate::parsers::CachedQuery = crate::parsers::CachedQuery::new();
    let query = crate::parsers::cached_query(&QUERY_1, language, query_str)
        .context("Failed to create import statement query")?;

    let mut cursor = QueryCursor::new();
    let mut matches = cursor.matches(query, *root, source.as_bytes());

    let mut names = Vec::new();

    while let Some(match_) = matches.next() {
        for capture in match_.captures {
            let capture_name: &str = query.capture_names()[capture.index as usize];
            if capture_name == "import_path" {
                names.push(capture.node);
            }
        }
    }
    // In source order: `import a as b, c` matches each pattern once, `c` maybe first
    names.sort_by_key(|name| name.start_byte());

    // `import a, b`: one import per name, on the name's line (a `\` continuation
    // puts `b` on the next line).
    let imports = names
        .into_iter()
        .map(|name| {
            let path = name.utf8_text(source.as_bytes()).unwrap_or("").to_string();
            ImportInfo {
                import_type: classify_python_import(&path),
                imported_path: path,
                line_number: name.start_position().row + 1,
                imported_symbols: None,
            }
        })
        .collect();

    Ok(imports)
}

/// Extract from-import statements: from os import path, from . import module
fn extract_from_imports(source: &str, root: &tree_sitter::Node) -> Result<Vec<ImportInfo>> {
    let language = tree_sitter_python::LANGUAGE;

    let query_str = r#"
        (import_from_statement
            module_name: (dotted_name) @module_path) @import

        (import_from_statement
            module_name: (relative_import) @module_path) @import
    "#;

    static QUERY_2: crate::parsers::CachedQuery = crate::parsers::CachedQuery::new();
    let query = crate::parsers::cached_query(&QUERY_2, language, query_str)
        .context("Failed to create from-import query")?;

    let mut cursor = QueryCursor::new();
    let mut matches = cursor.matches(query, *root, source.as_bytes());

    let mut imports = Vec::new();

    while let Some(match_) = matches.next() {
        let mut module_path = None;
        let mut import_node = None;

        for capture in match_.captures {
            let capture_name: &str = query.capture_names()[capture.index as usize];
            match capture_name {
                "module_path" => {
                    module_path = Some(
                        capture
                            .node
                            .utf8_text(source.as_bytes())
                            .unwrap_or("")
                            .to_string(),
                    );
                }
                "import" => {
                    import_node = Some(capture.node);
                }
                _ => {}
            }
        }

        if let (Some(path), Some(node)) = (module_path, import_node) {
            let import_type = classify_python_import(&path);
            let line_number = node.start_position().row + 1;

            // Extract imported symbols if present
            let imported_symbols = extract_imported_symbols(source, &node);

            imports.push(ImportInfo {
                imported_path: path,
                import_type,
                line_number,
                imported_symbols,
            });
        }
    }

    Ok(imports)
}

/// Extract the list of imported symbols from a from-import statement
fn extract_imported_symbols(source: &str, import_node: &tree_sitter::Node) -> Option<Vec<String>> {
    let mut symbols = Vec::new();

    // Walk children to find aliased_import or dotted_name nodes (not the
    // `module_name`, which is a dotted_name too: `django` of `from django.x import y`)
    let module = import_node
        .child_by_field_name("module_name")
        .map(|m| m.id());
    let mut cursor = import_node.walk();
    for child in import_node.children(&mut cursor) {
        if Some(child.id()) == module {
            continue;
        }
        match child.kind() {
            "aliased_import" | "dotted_name" => {
                // Get the first identifier
                let mut child_cursor = child.walk();
                for grandchild in child.children(&mut child_cursor) {
                    if (grandchild.kind() == "identifier" || grandchild.kind() == "dotted_name")
                        && let Ok(text) = grandchild.utf8_text(source.as_bytes())
                    {
                        symbols.push(text.to_string());
                        break; // Only get the first one for aliased imports
                    }
                }
            }
            _ => {}
        }
    }

    if symbols.is_empty() {
        None
    } else {
        Some(symbols)
    }
}

/// The import name of the package a project directory's config files name:
/// `pyproject.toml` (`[project] name`, else `[tool.poetry] name`), else `setup.py`'s
/// `name=` argument, else `setup.cfg`'s `[metadata] name`. Used to tell internal
/// imports from external ones; the package directories beside the configs count too
/// ([`parse_python_packages_from`]).
pub fn find_python_package_name(root: &std::path::Path) -> Option<String> {
    find_pyproject_package(root)
        .or_else(|| find_setup_py_package(root))
        .or_else(|| find_setup_cfg_package(root))
}

/// A distribution name as code imports it: lowercase, `-` read as `_` (`Acme-Web`
/// is `acme_web`). `None` for what is no package name (`__main__`, an empty or
/// non-identifier value).
fn import_name(dist: &str) -> Option<String> {
    let name = dist.trim().to_lowercase().replace('-', "_");
    let identifier = name
        .split('.')
        .all(|s| !s.is_empty() && s.chars().all(|c| c.is_alphanumeric() || c == '_'));
    (identifier && name != "__main__").then_some(name)
}

/// `pyproject.toml`'s `[project] name` (PEP 621: setuptools, hatch, flit, pdm,
/// poetry 2), else `[tool.poetry] name` (rich).
fn find_pyproject_package(root: &std::path::Path) -> Option<String> {
    let content = std::fs::read_to_string(root.join("pyproject.toml")).ok()?;
    let doc: toml::Table = content.parse().ok()?;
    let name_in = |table: Option<&toml::Value>| table?.get("name")?.as_str().map(str::to_string);
    let tool = doc.get("tool");
    name_in(doc.get("project"))
        .or_else(|| name_in(tool.and_then(|t| t.get("poetry"))))
        .and_then(|name| import_name(&name))
}

/// `setup.py`'s `name="…"` argument. `name` must be the whole word before `=`
/// (not `==`): the first line with `name` and `=` used to be read, and rich's shim
/// has `if __name__ == "__main__":` above its `setup(name="rich")`.
fn find_setup_py_package(root: &std::path::Path) -> Option<String> {
    static NAME_ARG: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(r#"(?:^|[^\w.])name\s*=\s*(?:"([^"\n]*)"|'([^'\n]*)')"#)
            .expect("valid regex")
    });
    let content = std::fs::read_to_string(root.join("setup.py")).ok()?;
    NAME_ARG.captures_iter(&content).find_map(|c| {
        let value = c.get(1).or_else(|| c.get(2))?;
        import_name(value.as_str())
    })
}

/// `setup.cfg`'s `[metadata] name`.
fn find_setup_cfg_package(root: &std::path::Path) -> Option<String> {
    let content = std::fs::read_to_string(root.join("setup.cfg")).ok()?;
    let mut in_metadata = false;
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') {
            in_metadata = trimmed == "[metadata]";
            continue;
        }
        if in_metadata
            && let Some((key, value)) = trimmed.split_once('=')
            && key.trim() == "name"
        {
            return import_name(value);
        }
    }
    None
}

/// Reclassify a Python import using the project's package name
/// Similar to reclassify_go_import() and reclassify_java_import()
pub fn reclassify_python_import(import_path: &str, package_prefix: Option<&str>) -> ImportType {
    // First check if this is an internal import (matches project package)
    if let Some(prefix) = package_prefix {
        // Extract first component: "django.conf.settings" → "django"
        let first_component = import_path.split('.').next().unwrap_or(import_path);

        if first_component == prefix {
            return ImportType::Internal;
        }
    }

    // Then check if it's relative (always internal)
    if import_path.starts_with('.') {
        return ImportType::Internal;
    }

    // Check stdlib
    if is_python_stdlib(import_path) {
        return ImportType::Stdlib;
    }

    // Default to external
    ImportType::External
}

/// The top-level modules of the standard library: `sys.stdlib_module_names` of
/// CPython 3.14.10, private `_x` modules included (no project imports `_thread` as
/// its own). Regenerate with
/// `python3 -c 'import sys; print(sorted(sys.stdlib_module_names))'`; the list must
/// stay sorted (`is_python_stdlib` searches it).
const STDLIB_MODULES: &[&str] = &[
    "__future__",
    "_abc",
    "_aix_support",
    "_android_support",
    "_apple_support",
    "_ast",
    "_ast_unparse",
    "_asyncio",
    "_bisect",
    "_blake2",
    "_bz2",
    "_codecs",
    "_codecs_cn",
    "_codecs_hk",
    "_codecs_iso2022",
    "_codecs_jp",
    "_codecs_kr",
    "_codecs_tw",
    "_collections",
    "_collections_abc",
    "_colorize",
    "_compat_pickle",
    "_contextvars",
    "_csv",
    "_ctypes",
    "_curses",
    "_curses_panel",
    "_datetime",
    "_dbm",
    "_decimal",
    "_elementtree",
    "_frozen_importlib",
    "_frozen_importlib_external",
    "_functools",
    "_gdbm",
    "_hashlib",
    "_heapq",
    "_hmac",
    "_imp",
    "_interpchannels",
    "_interpqueues",
    "_interpreters",
    "_io",
    "_ios_support",
    "_json",
    "_locale",
    "_lsprof",
    "_lzma",
    "_markupbase",
    "_md5",
    "_multibytecodec",
    "_multiprocessing",
    "_opcode",
    "_opcode_metadata",
    "_operator",
    "_osx_support",
    "_overlapped",
    "_pickle",
    "_posixshmem",
    "_posixsubprocess",
    "_py_abc",
    "_py_warnings",
    "_pydatetime",
    "_pydecimal",
    "_pyio",
    "_pylong",
    "_pyrepl",
    "_queue",
    "_random",
    "_remote_debugging",
    "_scproxy",
    "_sha1",
    "_sha2",
    "_sha3",
    "_signal",
    "_sitebuiltins",
    "_socket",
    "_sqlite3",
    "_sre",
    "_ssl",
    "_stat",
    "_statistics",
    "_string",
    "_strptime",
    "_struct",
    "_suggestions",
    "_symtable",
    "_sysconfig",
    "_thread",
    "_threading_local",
    "_tkinter",
    "_tokenize",
    "_tracemalloc",
    "_types",
    "_typing",
    "_uuid",
    "_warnings",
    "_weakref",
    "_weakrefset",
    "_winapi",
    "_wmi",
    "_zoneinfo",
    "_zstd",
    "abc",
    "annotationlib",
    "antigravity",
    "argparse",
    "array",
    "ast",
    "asyncio",
    "atexit",
    "base64",
    "bdb",
    "binascii",
    "bisect",
    "builtins",
    "bz2",
    "cProfile",
    "calendar",
    "cmath",
    "cmd",
    "code",
    "codecs",
    "codeop",
    "collections",
    "colorsys",
    "compileall",
    "compression",
    "concurrent",
    "configparser",
    "contextlib",
    "contextvars",
    "copy",
    "copyreg",
    "csv",
    "ctypes",
    "curses",
    "dataclasses",
    "datetime",
    "dbm",
    "decimal",
    "difflib",
    "dis",
    "doctest",
    "email",
    "encodings",
    "ensurepip",
    "enum",
    "errno",
    "faulthandler",
    "fcntl",
    "filecmp",
    "fileinput",
    "fnmatch",
    "fractions",
    "ftplib",
    "functools",
    "gc",
    "genericpath",
    "getopt",
    "getpass",
    "gettext",
    "glob",
    "graphlib",
    "grp",
    "gzip",
    "hashlib",
    "heapq",
    "hmac",
    "html",
    "http",
    "idlelib",
    "imaplib",
    "importlib",
    "inspect",
    "io",
    "ipaddress",
    "itertools",
    "json",
    "keyword",
    "linecache",
    "locale",
    "logging",
    "lzma",
    "mailbox",
    "marshal",
    "math",
    "mimetypes",
    "mmap",
    "modulefinder",
    "msvcrt",
    "multiprocessing",
    "netrc",
    "nt",
    "ntpath",
    "nturl2path",
    "numbers",
    "opcode",
    "operator",
    "optparse",
    "os",
    "pathlib",
    "pdb",
    "pickle",
    "pickletools",
    "pkgutil",
    "platform",
    "plistlib",
    "poplib",
    "posix",
    "posixpath",
    "pprint",
    "profile",
    "pstats",
    "pty",
    "pwd",
    "py_compile",
    "pyclbr",
    "pydoc",
    "pydoc_data",
    "pyexpat",
    "queue",
    "quopri",
    "random",
    "re",
    "readline",
    "reprlib",
    "resource",
    "rlcompleter",
    "runpy",
    "sched",
    "secrets",
    "select",
    "selectors",
    "shelve",
    "shlex",
    "shutil",
    "signal",
    "site",
    "smtplib",
    "socket",
    "socketserver",
    "sqlite3",
    "sre_compile",
    "sre_constants",
    "sre_parse",
    "ssl",
    "stat",
    "statistics",
    "string",
    "stringprep",
    "struct",
    "subprocess",
    "symtable",
    "sys",
    "sysconfig",
    "syslog",
    "tabnanny",
    "tarfile",
    "tempfile",
    "termios",
    "textwrap",
    "this",
    "threading",
    "time",
    "timeit",
    "tkinter",
    "token",
    "tokenize",
    "tomllib",
    "trace",
    "traceback",
    "tracemalloc",
    "tty",
    "turtle",
    "turtledemo",
    "types",
    "typing",
    "unicodedata",
    "unittest",
    "urllib",
    "uuid",
    "venv",
    "warnings",
    "wave",
    "weakref",
    "webbrowser",
    "winreg",
    "winsound",
    "wsgiref",
    "xml",
    "xmlrpc",
    "zipapp",
    "zipfile",
    "zipimport",
    "zlib",
    "zoneinfo",
];

/// Modules removed from the standard library in 3.12 (`distutils`, `imp`,
/// `asyncore`, ...) and 3.13 (PEP 594, `lib2to3`) that code written for older
/// versions still imports. Sorted.
const REMOVED_STDLIB_MODULES: &[&str] = &[
    "aifc",
    "asynchat",
    "asyncore",
    "audioop",
    "cgi",
    "cgitb",
    "chunk",
    "crypt",
    "distutils",
    "imghdr",
    "imp",
    "lib2to3",
    "mailcap",
    "msilib",
    "nis",
    "nntplib",
    "ossaudiodev",
    "pipes",
    "smtpd",
    "sndhdr",
    "spwd",
    "sunau",
    "telnetlib",
    "uu",
    "xdrlib",
];

/// Whether a Python import path is a module of the standard library (its first
/// component is). A workspace package of the same name is checked first
/// ([`reclassify_python_import`]).
fn is_python_stdlib(path: &str) -> bool {
    let first_component = path.split('.').next().unwrap_or("");
    STDLIB_MODULES.binary_search(&first_component).is_ok()
        || REMOVED_STDLIB_MODULES
            .binary_search(&first_component)
            .is_ok()
}

/// Classify a Python import as internal, external, or stdlib
fn classify_python_import(import_path: &str) -> ImportType {
    // Relative imports (. or ..)
    if import_path.starts_with('.') {
        return ImportType::Internal;
    }
    if is_python_stdlib(import_path) {
        ImportType::Stdlib
    } else {
        // Everything else is external (third-party packages)
        ImportType::External
    }
}

// ============================================================================
// Monorepo Support & Path Resolution
// ============================================================================

/// Represents a Python package configuration with its location
#[derive(Debug, Clone)]
pub struct PythonPackage {
    /// The name code imports it by (e.g., "django", "myapp")
    pub name: String,
    /// The directory the package is in, relative to the index root (e.g.,
    /// "packages/backend"): a config file's directory, or its `src/`
    pub project_root: String,
    /// The same directory, absolute
    pub abs_project_root: std::path::PathBuf,
    /// The directory of the config files that give the package, relative to the
    /// index root: an import from a file in it reaches this package before another
    /// project's of the same name
    pub project: String,
}

/// Whether `path` is in a virtual environment, an installed package or a build
/// directory below `index_root`: a config file there is not the project's.
pub(crate) fn in_skipped_dir(index_root: &std::path::Path, path: &std::path::Path) -> bool {
    crate::index_path::dirs_under(index_root, path).any(|d| {
        [
            "venv",
            ".venv",
            "site-packages",
            "dist",
            "build",
            "__pycache__",
        ]
        .iter()
        .any(|skip| d == *skip)
    })
}

/// Recursively find all Python configuration files (pyproject.toml, setup.py, setup.cfg)
/// in the repository, respecting .gitignore
pub fn find_all_python_configs(index_root: &std::path::Path) -> Result<Vec<std::path::PathBuf>> {
    let mut config_files = Vec::new();

    let walker = crate::walk_order::walk_builder(index_root)
        .follow_links(false)
        .git_ignore(true)
        .build();

    for entry in walker {
        let entry = entry?;
        let path = entry.path();

        if !path.is_file() {
            continue;
        }

        let filename = path.file_name().and_then(|n| n.to_str()).unwrap_or("");

        // Look for Python config files
        if filename == "pyproject.toml" || filename == "setup.py" || filename == "setup.cfg" {
            if in_skipped_dir(index_root, path) {
                log::trace!(
                    "Skipping Python config in vendor/build directory: {:?}",
                    path
                );
                continue;
            }

            config_files.push(path.to_path_buf());
        }
    }

    log::debug!("Found {} Python config files", config_files.len());
    Ok(config_files)
}

/// Parse all Python packages in a monorepo and track their project roots
pub fn parse_all_python_packages(index_root: &std::path::Path) -> Result<Vec<PythonPackage>> {
    let config_files = find_all_python_configs(index_root)?;
    parse_python_packages_from(index_root, &config_files)
}

/// [`parse_all_python_packages`] for config files already found (in walk order).
pub fn parse_python_packages_from(
    index_root: &std::path::Path,
    config_files: &[std::path::PathBuf],
) -> Result<Vec<PythonPackage>> {
    if config_files.is_empty() {
        log::debug!("No Python config files found in {:?}", index_root);
        return Ok(Vec::new());
    }

    let mut packages = Vec::new();
    let config_count = config_files.len();
    // A directory with two config files (rich's pyproject.toml and setup.py) is
    // one project
    let mut projects: Vec<&std::path::Path> = Vec::new();

    for config_path in config_files {
        let project_root = config_path
            .parent()
            .ok_or_else(|| anyhow::anyhow!("Config file has no parent directory"))?;
        if projects.contains(&project_root) {
            continue;
        }
        projects.push(project_root);

        // The package directories, then the configs' name when it is none of them
        // (a single module, a namespace package)
        let mut found = package_dirs(project_root);
        if let Some(name) = find_python_package_name(project_root)
            && !found.iter().any(|(n, _)| *n == name)
        {
            found.push((name, project_root.to_path_buf()));
        }
        let project = crate::index_path::rel_slash(index_root, project_root);
        for (name, import_root) in found {
            let relative = crate::index_path::rel_slash(index_root, &import_root);
            log::debug!("Found Python package '{}' at {:?}", name, relative);
            packages.push(PythonPackage {
                name,
                project_root: relative,
                abs_project_root: import_root,
                project: project.clone(),
            });
        }
    }

    log::info!(
        "Loaded {} Python packages from {} config files",
        packages.len(),
        config_count
    );

    Ok(packages)
}

/// The packages a project directory has by its layout, by name with the directory
/// they are in: each directory beside its config files (flat layout) or in its
/// `src/` (src layout) with an `__init__.py`. They are the project's whatever the
/// distribution is called (`python-dateutil` provides `dateutil`). A directory
/// whose name is no identifier, or a build or virtualenv directory, is none.
fn package_dirs(project: &std::path::Path) -> Vec<(String, std::path::PathBuf)> {
    let mut found = Vec::new();
    for base in [project.to_path_buf(), project.join("src")] {
        for entry in crate::walk_order::read_dir(&base)
            .into_iter()
            .flatten()
            .flatten()
        {
            let name = entry.file_name().to_string_lossy().to_string();
            let identifier = name
                .chars()
                .next()
                .is_some_and(|c| c.is_alphabetic() || c == '_')
                && name.chars().all(|c| c.is_alphanumeric() || c == '_');
            let skipped =
                ["venv", "site-packages", "dist", "build", "__pycache__"].contains(&name.as_str());
            if identifier
                && !skipped
                && entry.file_type().is_ok_and(|t| t.is_dir())
                && entry.path().join("__init__.py").is_file()
            {
                found.push((name, base.clone()));
            }
        }
    }
    found
}

/// The paths a Python import can name, most specific first: `a/b.py`, then
/// `a/b/__init__.py` (a package). Absolute imports need a package of the
/// workspace whose name is the first component; when several projects have one
/// (two `tests` packages), the importing file's own project comes first, the
/// innermost when they nest. Relative ones (`..x`) are taken from
/// `current_file_path`. No candidate starts with `/`: a package at the index root
/// has an empty project root.
pub fn python_import_candidates(
    import_path: &str,
    packages: &[PythonPackage],
    current_file_path: Option<&str>,
) -> Vec<String> {
    let (bases, module) = if import_path.starts_with('.') {
        let Some(dir) = relative_python_base(import_path, current_file_path) else {
            return Vec::new();
        };
        (vec![dir], import_path.trim_start_matches('.'))
    } else {
        // "django.conf.settings" → package "django"
        let first_component = import_path.split('.').next().unwrap_or(import_path);
        let mut named: Vec<&PythonPackage> = packages
            .iter()
            .filter(|p| p.name == first_component)
            .collect();
        // Stable: other projects keep their order
        let holds = |p: &PythonPackage| {
            current_file_path.is_some_and(|f| {
                p.project.is_empty()
                    || f.strip_prefix(p.project.as_str())
                        .is_some_and(|rest| rest.starts_with('/'))
            })
        };
        named.sort_by_key(|p| std::cmp::Reverse(holds(p).then_some(p.project.len())));
        let bases: Vec<String> = named.iter().map(|p| p.project_root.clone()).collect();
        (bases, import_path)
    };
    let mut candidates = Vec::new();
    for base in bases {
        let join = |rel: String| {
            if base.is_empty() {
                rel
            } else {
                format!("{base}/{rel}")
            }
        };
        if module.is_empty() {
            // `from . import x`: the current package
            candidates.push(join("__init__.py".to_string()));
            continue;
        }
        let module_path = module.replace('.', "/");
        candidates.push(join(format!("{module_path}.py")));
        candidates.push(join(format!("{module_path}/__init__.py")));
    }
    candidates
}

/// The directory a relative import starts from: the importing file's directory,
/// one level up per dot after the first.
fn relative_python_base(import_path: &str, current_file_path: Option<&str>) -> Option<String> {
    let dots = import_path.chars().take_while(|&c| c == '.').count();
    let mut dir = std::path::Path::new(current_file_path?).parent()?;
    for _ in 1..dots {
        dir = dir.parent()?;
    }
    Some(crate::index_path::slash(dir))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_function() {
        let source = r#"
def hello_world():
    print("Hello, world!")
    return True
        "#;

        let symbols = parse("test.py", source).unwrap();
        assert_eq!(symbols.len(), 1);
        assert_eq!(symbols[0].symbol.as_deref(), Some("hello_world"));
        assert!(matches!(symbols[0].kind, SymbolKind::Function));
    }

    #[test]
    fn test_parse_async_function() {
        let source = r#"
async def fetch_data(url):
    async with aiohttp.ClientSession() as session:
        async with session.get(url) as response:
            return await response.text()
        "#;

        let symbols = parse("test.py", source).unwrap();
        assert_eq!(symbols.len(), 1);
        assert_eq!(symbols[0].symbol.as_deref(), Some("fetch_data"));
        assert!(matches!(symbols[0].kind, SymbolKind::Function));
    }

    #[test]
    fn test_parse_class() {
        let source = r#"
class User:
    def __init__(self, name, age):
        self.name = name
        self.age = age
        "#;

        let symbols = parse("test.py", source).unwrap();

        let class_symbols: Vec<_> = symbols
            .iter()
            .filter(|s| matches!(s.kind, SymbolKind::Class))
            .collect();

        assert_eq!(class_symbols.len(), 1);
        assert_eq!(class_symbols[0].symbol.as_deref(), Some("User"));
    }

    #[test]
    fn test_parse_class_with_methods() {
        let source = r#"
class Calculator:
    def add(self, a, b):
        return a + b

    def subtract(self, a, b):
        return a - b

    @staticmethod
    def multiply(a, b):
        return a * b
        "#;

        let symbols = parse("test.py", source).unwrap();

        let method_symbols: Vec<_> = symbols
            .iter()
            .filter(|s| matches!(s.kind, SymbolKind::Method))
            .collect();

        assert_eq!(method_symbols.len(), 3);
        assert!(
            method_symbols
                .iter()
                .any(|s| s.symbol.as_deref() == Some("add"))
        );
        assert!(
            method_symbols
                .iter()
                .any(|s| s.symbol.as_deref() == Some("subtract"))
        );
        assert!(
            method_symbols
                .iter()
                .any(|s| s.symbol.as_deref() == Some("multiply"))
        );

        // Check scope
        for _method in method_symbols {
            // Removed: scope field no longer exists: assert_eq!(method.scope.as_ref().unwrap(), "class Calculator");
        }
    }

    #[test]
    fn test_parse_async_method() {
        let source = r#"
class DataFetcher:
    async def get_user(self, user_id):
        return await fetch(f"/users/{user_id}")

    async def get_all_users(self):
        return await fetch("/users")
        "#;

        let symbols = parse("test.py", source).unwrap();

        let method_symbols: Vec<_> = symbols
            .iter()
            .filter(|s| matches!(s.kind, SymbolKind::Method))
            .collect();

        assert_eq!(method_symbols.len(), 2);
        assert!(
            method_symbols
                .iter()
                .any(|s| s.symbol.as_deref() == Some("get_user"))
        );
        assert!(
            method_symbols
                .iter()
                .any(|s| s.symbol.as_deref() == Some("get_all_users"))
        );
    }

    #[test]
    fn test_parse_constants() {
        let source = r#"
MAX_SIZE = 100
DEFAULT_TIMEOUT = 30
API_URL = "https://api.example.com"
        "#;

        let symbols = parse("test.py", source).unwrap();

        let const_symbols: Vec<_> = symbols
            .iter()
            .filter(|s| matches!(s.kind, SymbolKind::Constant))
            .collect();

        assert_eq!(const_symbols.len(), 3);
        assert!(
            const_symbols
                .iter()
                .any(|s| s.symbol.as_deref() == Some("MAX_SIZE"))
        );
        assert!(
            const_symbols
                .iter()
                .any(|s| s.symbol.as_deref() == Some("DEFAULT_TIMEOUT"))
        );
        assert!(
            const_symbols
                .iter()
                .any(|s| s.symbol.as_deref() == Some("API_URL"))
        );
    }

    #[test]
    fn test_parse_lambda() {
        let source = r#"
square = lambda x: x * x
add = lambda a, b: a + b
        "#;

        let symbols = parse("test.py", source).unwrap();

        let lambda_symbols: Vec<_> = symbols
            .iter()
            .filter(|s| matches!(s.kind, SymbolKind::Function))
            .collect();

        assert!(lambda_symbols.len() >= 2);
        assert!(
            lambda_symbols
                .iter()
                .any(|s| s.symbol.as_deref() == Some("square"))
        );
        assert!(
            lambda_symbols
                .iter()
                .any(|s| s.symbol.as_deref() == Some("add"))
        );
    }

    #[test]
    fn test_parse_decorated_method() {
        let source = r#"
class WebService:
    @property
    def url(self):
        return self._url

    @classmethod
    def from_config(cls, config):
        return cls(config['url'])

    @staticmethod
    def validate_url(url):
        return url.startswith('http')
        "#;

        let symbols = parse("test.py", source).unwrap();

        let method_symbols: Vec<_> = symbols
            .iter()
            .filter(|s| matches!(s.kind, SymbolKind::Method))
            .collect();

        assert_eq!(method_symbols.len(), 3);
        assert!(
            method_symbols
                .iter()
                .any(|s| s.symbol.as_deref() == Some("url"))
        );
        assert!(
            method_symbols
                .iter()
                .any(|s| s.symbol.as_deref() == Some("from_config"))
        );
        assert!(
            method_symbols
                .iter()
                .any(|s| s.symbol.as_deref() == Some("validate_url"))
        );
    }

    #[test]
    fn test_parse_mixed_symbols() {
        let source = r#"
API_KEY = "secret123"
MAX_RETRIES = 3

class APIClient:
    def __init__(self, api_key):
        self.api_key = api_key

    async def request(self, endpoint):
        return await self._fetch(endpoint)

    @staticmethod
    def build_url(endpoint):
        return f"https://api.example.com/{endpoint}"

def create_client():
    return APIClient(API_KEY)

process = lambda data: data.strip().lower()
        "#;

        let symbols = parse("test.py", source).unwrap();

        // Should find: 2 constants, 1 class, 3 methods, 1 function, 1 lambda
        assert!(symbols.len() >= 8);

        let kinds: Vec<&SymbolKind> = symbols.iter().map(|s| &s.kind).collect();
        assert!(kinds.contains(&&SymbolKind::Constant));
        assert!(kinds.contains(&&SymbolKind::Class));
        assert!(kinds.contains(&&SymbolKind::Method));
        assert!(kinds.contains(&&SymbolKind::Function));
    }

    #[test]
    fn test_parse_nested_class() {
        let source = r#"
class Outer:
    class Inner:
        def inner_method(self):
            pass

    def outer_method(self):
        pass
        "#;

        let symbols = parse("test.py", source).unwrap();

        let class_symbols: Vec<_> = symbols
            .iter()
            .filter(|s| matches!(s.kind, SymbolKind::Class))
            .collect();

        // Should find both Outer and Inner classes
        assert_eq!(class_symbols.len(), 2);
        assert!(
            class_symbols
                .iter()
                .any(|s| s.symbol.as_deref() == Some("Outer"))
        );
        assert!(
            class_symbols
                .iter()
                .any(|s| s.symbol.as_deref() == Some("Inner"))
        );
    }

    #[test]
    fn test_local_variables_included() {
        let source = r#"
def calculate(input):
    local_var = input * 2
    result = local_var + 10
    return result

class Calculator:
    def compute(self, value):
        temp = value * 3
        final = temp + 5
        return final
        "#;

        let symbols = parse("test.py", source).unwrap();

        // Filter to just variables
        let variables: Vec<_> = symbols
            .iter()
            .filter(|s| matches!(s.kind, SymbolKind::Variable))
            .collect();

        // Check that local variables are captured
        assert!(
            variables
                .iter()
                .any(|v| v.symbol.as_deref() == Some("local_var"))
        );
        assert!(
            variables
                .iter()
                .any(|v| v.symbol.as_deref() == Some("result"))
        );
        assert!(
            variables
                .iter()
                .any(|v| v.symbol.as_deref() == Some("temp"))
        );
        assert!(
            variables
                .iter()
                .any(|v| v.symbol.as_deref() == Some("final"))
        );

        // Verify that local variables have no scope
        for _var in variables {
            // Removed: scope field no longer exists: assert_eq!(var.scope, None);
        }
    }

    #[test]
    fn test_global_variables() {
        let source = r#"
# Global constants (uppercase)
MAX_SIZE = 100
DEFAULT_TIMEOUT = 30

# Global variables (non-uppercase)
database_url = "postgresql://localhost/mydb"
config = {"debug": True}
current_user = None

def get_config():
    return config
        "#;

        let symbols = parse("test.py", source).unwrap();

        // Filter to constants and variables
        let constants: Vec<_> = symbols
            .iter()
            .filter(|s| matches!(s.kind, SymbolKind::Constant))
            .collect();

        let variables: Vec<_> = symbols
            .iter()
            .filter(|s| matches!(s.kind, SymbolKind::Variable))
            .collect();

        // Check that constants are captured (uppercase)
        assert!(
            constants
                .iter()
                .any(|c| c.symbol.as_deref() == Some("MAX_SIZE"))
        );
        assert!(
            constants
                .iter()
                .any(|c| c.symbol.as_deref() == Some("DEFAULT_TIMEOUT"))
        );

        // Check that global variables are captured (non-uppercase)
        assert!(
            variables
                .iter()
                .any(|v| v.symbol.as_deref() == Some("database_url"))
        );
        assert!(
            variables
                .iter()
                .any(|v| v.symbol.as_deref() == Some("config"))
        );
        assert!(
            variables
                .iter()
                .any(|v| v.symbol.as_deref() == Some("current_user"))
        );

        // Verify no scope for both
        for _constant in constants {
            // Removed: scope field no longer exists: assert_eq!(constant.scope, None);
        }
        for _var in variables {
            // Removed: scope field no longer exists: assert_eq!(var.scope, None);
        }
    }

    #[test]
    fn test_find_all_python_configs() {
        use std::fs;
        use tempfile::TempDir;

        let temp = TempDir::new().unwrap();
        let root = temp.path();

        // Create multiple Python projects
        let project1 = root.join("backend");
        fs::create_dir_all(&project1).unwrap();
        fs::write(
            project1.join("pyproject.toml"),
            "[project]\nname = \"backend\"",
        )
        .unwrap();

        let project2 = root.join("frontend/api");
        fs::create_dir_all(&project2).unwrap();
        fs::write(project2.join("setup.py"), "setup(name='api')").unwrap();

        // Create venv directory that should be skipped
        let venv = root.join("venv");
        fs::create_dir_all(&venv).unwrap();
        fs::write(venv.join("setup.py"), "setup(name='should_skip')").unwrap();

        let configs = find_all_python_configs(root).unwrap();

        // Should find 2 configs (skipping venv)
        assert_eq!(configs.len(), 2);
        assert!(
            configs
                .iter()
                .any(|p| p.ends_with("backend/pyproject.toml"))
        );
        assert!(configs.iter().any(|p| p.ends_with("frontend/api/setup.py")));
    }

    #[test]
    fn test_parse_all_python_packages() {
        use std::fs;
        use tempfile::TempDir;

        let temp = TempDir::new().unwrap();
        let root = temp.path();

        // Create multiple Python projects with different config types
        let project1 = root.join("services/auth");
        fs::create_dir_all(&project1).unwrap();
        fs::write(
            project1.join("pyproject.toml"),
            "[project]\nname = \"auth-service\"\n",
        )
        .unwrap();

        let project2 = root.join("services/api");
        fs::create_dir_all(&project2).unwrap();
        fs::write(project2.join("setup.py"), "setup(name=\"api-service\")").unwrap();

        let packages = parse_all_python_packages(root).unwrap();

        // Should find 2 packages
        assert_eq!(packages.len(), 2);

        // Check package names (the import names: lowercase, `-` read as `_`)
        let names: Vec<_> = packages.iter().map(|p| p.name.as_str()).collect();
        assert!(names.contains(&"auth_service"));
        assert!(names.contains(&"api_service"));

        // Check project roots
        for package in &packages {
            assert!(package.project_root.starts_with("services/"));
            assert!(package.abs_project_root.ends_with(&package.project_root));
        }
    }

    #[test]
    fn test_resolve_python_import_absolute() {
        use std::fs;
        use tempfile::TempDir;

        let temp = TempDir::new().unwrap();
        let root = temp.path();

        // Create a Python package structure
        let myapp = root.join("myapp");
        fs::create_dir_all(myapp.join("models")).unwrap();
        fs::write(
            myapp.join("pyproject.toml"),
            "[project]\nname = \"myapp\"\n",
        )
        .unwrap();

        let packages = parse_all_python_packages(root).unwrap();
        assert_eq!(packages.len(), 1);

        // Test absolute import resolution
        // "myapp.models.user" → "myapp/models/user.py"
        let resolved = python_import_candidates("myapp.models.user", &packages, None)
            .into_iter()
            .next();

        assert!(resolved.is_some());
        let path = resolved.unwrap();
        assert!(
            path.contains("myapp/models/user.py") || path.contains("myapp/models/user/__init__.py")
        );
    }

    #[test]
    fn test_resolve_python_import_relative() {
        // Test relative imports: from .models import User
        let current_file = "myapp/views/admin.py";

        // Test single dot (current package)
        let resolved = python_import_candidates(
            ".models",
            &[], // Empty packages array - relative imports don't need it
            Some(current_file),
        )
        .into_iter()
        .next();

        assert!(resolved.is_some());
        let path = resolved.unwrap();
        // from .models → myapp/views/models.py or myapp/views/models/__init__.py
        assert!(path.contains("myapp/views/models"));

        // Test double dot (parent package)
        let resolved = python_import_candidates("..utils", &[], Some(current_file))
            .into_iter()
            .next();

        assert!(resolved.is_some());
        let path = resolved.unwrap();
        // from ..utils → myapp/utils.py or myapp/utils/__init__.py
        assert!(path.contains("myapp/utils"));
    }

    #[test]
    fn test_resolve_python_import_relative_with_module() {
        // Test relative imports with module path: from ..models.user import User
        let current_file = "myapp/views/dashboard/index.py";

        let resolved = python_import_candidates("..models.user", &[], Some(current_file))
            .into_iter()
            .next();

        assert!(resolved.is_some());
        let path = resolved.unwrap();
        // from ..models.user → myapp/views/models/user.py
        assert!(path.contains("models/user"));
    }

    #[test]
    fn test_resolve_python_import_not_found() {
        use std::fs;
        use tempfile::TempDir;

        let temp = TempDir::new().unwrap();
        let root = temp.path();

        let myapp = root.join("myapp");
        fs::create_dir_all(&myapp).unwrap();
        fs::write(
            myapp.join("pyproject.toml"),
            "[project]\nname = \"myapp\"\n",
        )
        .unwrap();

        let packages = parse_all_python_packages(root).unwrap();

        // Try to resolve an import for a different package
        let resolved = python_import_candidates("other_package.module", &packages, None)
            .into_iter()
            .next();

        // Should return None for packages not in the monorepo
        assert!(resolved.is_none());
    }

    #[test]
    fn test_dynamic_imports_filtered() {
        let source = r#"
import os
import sys
from json import loads
from .models import User

# Dynamic imports - should be filtered out
import importlib
mod = importlib.import_module("some_module")
pkg = __import__("package")
exec("import dynamic")
        "#;

        let deps = PythonDependencyExtractor::extract_dependencies(source).unwrap();

        // Should only find static imports (os, sys, json, .models, importlib)
        // importlib.import_module(), __import__(), and exec() are NOT import statements
        assert_eq!(deps.len(), 5, "Should extract 5 static imports only");

        assert!(deps.iter().any(|d| d.imported_path == "os"));
        assert!(deps.iter().any(|d| d.imported_path == "sys"));
        assert!(deps.iter().any(|d| d.imported_path == "json"));
        assert!(deps.iter().any(|d| d.imported_path == ".models"));
        assert!(deps.iter().any(|d| d.imported_path == "importlib"));

        // Verify dynamic imports are NOT captured
        assert!(!deps.iter().any(|d| d.imported_path.contains("some_module")));
        assert!(
            !deps
                .iter()
                .any(|d| d.imported_path.contains("package") && d.imported_path != "json")
        );
        assert!(!deps.iter().any(|d| d.imported_path.contains("dynamic")));
    }

    fn package(name: &str, root: &str) -> PythonPackage {
        PythonPackage {
            name: name.to_string(),
            project_root: root.to_string(),
            abs_project_root: std::path::PathBuf::from("/ws").join(root),
            project: root.to_string(),
        }
    }

    #[test]
    fn empty_root_no_leading_slash() {
        assert_eq!(
            python_import_candidates("django.db", &[package("django", "")], None),
            ["django/db.py", "django/db/__init__.py"]
        );
        assert_eq!(
            python_import_candidates("acme.views", &[package("acme", "backend")], None),
            ["backend/acme/views.py", "backend/acme/views/__init__.py"]
        );
        assert!(python_import_candidates("other.x", &[package("acme", "")], None).is_empty());
    }

    #[test]
    fn relative_candidates_try_module_then_package() {
        assert_eq!(
            python_import_candidates("..db.models", &[], Some("acme/web/views.py")),
            ["acme/db/models.py", "acme/db/models/__init__.py"]
        );
        assert_eq!(
            python_import_candidates(".", &[], Some("acme/views.py")),
            ["acme/__init__.py"]
        );
    }

    /// `import a, b` gives one import per module, each with the line of its name:
    /// after a `\` continuation that is not the line of `import`.
    #[test]
    fn each_module_of_an_import_has_the_line_of_its_name() {
        let deps = PythonDependencyExtractor::extract_dependencies(
            "import os, \\\n    sys\nimport json\n",
        )
        .unwrap();
        let lines: Vec<(&str, usize)> = deps
            .iter()
            .map(|d| (d.imported_path.as_str(), d.line_number))
            .collect();
        assert_eq!(lines, [("os", 1), ("sys", 2), ("json", 3)]);
    }

    /// `import numpy as np` is an import of `numpy`: an aliased module has its row and
    /// the line of its name, beside plain ones (it had no row until 2026-12-14).
    #[test]
    fn aliased_modules_of_an_import_have_their_rows() {
        let deps = PythonDependencyExtractor::extract_dependencies(
            "import numpy as np\n\
             import os.path as osp\n\
             import a as b, c\n\
             import d, \\\n    e.f as g\n\
             from x import y as z\n",
        )
        .unwrap();
        let rows: Vec<(&str, usize, Option<&[String]>)> = deps
            .iter()
            .map(|d| {
                (
                    d.imported_path.as_str(),
                    d.line_number,
                    d.imported_symbols.as_deref(),
                )
            })
            .collect();
        let y = ["y".to_string()];
        assert_eq!(
            rows,
            [
                ("numpy", 1, None),
                ("os.path", 2, None),
                ("a", 3, None),
                ("c", 3, None),
                ("d", 4, None),
                ("e.f", 5, None),
                ("x", 6, Some(&y[..])),
            ]
        );
        assert!(matches!(deps[0].import_type, ImportType::External));
        assert!(matches!(deps[1].import_type, ImportType::Stdlib));
    }

    /// Every module of the standard library is Stdlib, with the removed ones old code
    /// still imports. `inspect`, `getpass` and most others were External until
    /// 2026-12-14 (the list had 57 modules, written twice).
    #[test]
    fn every_standard_library_module_is_stdlib() {
        for path in [
            "inspect",
            "getpass",
            "types",
            "importlib.metadata",
            "concurrent.futures",
            "__future__",
            "tomllib",
            "zoneinfo",
            "_thread",
            "distutils.core",
            "imp",
            "asyncore",
            "os",
        ] {
            assert_eq!(classify_python_import(path), ImportType::Stdlib, "{path}");
            assert_eq!(
                reclassify_python_import(path, None),
                ImportType::Stdlib,
                "{path}"
            );
        }
        for path in [
            "numpy",
            "rich.console",
            "typing_extensions",
            "test",
            "inspector",
        ] {
            assert_eq!(classify_python_import(path), ImportType::External, "{path}");
            assert_eq!(
                reclassify_python_import(path, None),
                ImportType::External,
                "{path}"
            );
        }
    }

    /// `is_python_stdlib` looks names up by binary search.
    #[test]
    fn stdlib_module_names_are_sorted_and_unique() {
        for list in [STDLIB_MODULES, REMOVED_STDLIB_MODULES] {
            for pair in list.windows(2) {
                assert!(pair[0] < pair[1], "{pair:?}");
            }
        }
        assert_eq!(STDLIB_MODULES.len(), 297);
    }

    /// A workspace package named like a stdlib module is the workspace's: the package
    /// check comes first.
    #[test]
    fn a_workspace_package_named_like_a_stdlib_module_is_internal() {
        assert_eq!(
            reclassify_python_import("types.a", Some("types")),
            ImportType::Internal
        );
        assert_eq!(
            reclassify_python_import("types", Some("app")),
            ImportType::Stdlib
        );
    }

    fn write_files(root: &std::path::Path, files: &[(&str, &str)]) {
        for (rel, text) in files {
            let path = root.join(rel);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        }
    }

    /// The name a project directory with these config files gives its package.
    fn package_name_of(files: &[(&str, &str)]) -> Option<String> {
        let tmp = tempfile::TempDir::new().unwrap();
        write_files(tmp.path(), files);
        find_python_package_name(tmp.path())
    }

    /// rich's `setup.py` is a shim: `setup(name="rich")` under
    /// `if __name__ == "__main__":`, and the first line with `name` and `=` was that
    /// `if`, so the package was `__main__` (until 2026-12-16). Only a `name=`
    /// argument or key is read, `__main__` is never a package, a poetry project is
    /// named under `[tool.poetry]` (PEP 621's `[project]` first), and a
    /// distribution's `-` is the import name's `_`.
    #[test]
    fn package_names_come_from_name_arguments_and_keys() {
        for (files, name) in [
            (
                vec![(
                    "setup.py",
                    "import setuptools\n\nif __name__ == \"__main__\":\n    setuptools.setup(name=\"rich\")\n",
                )],
                Some("rich"),
            ),
            (
                vec![("setup.py", "if __name__ == '__main__':\n    main()\n")],
                None,
            ),
            (
                vec![(
                    "setup.py",
                    "setup(\n    version='1',\n    name = 'Acme-Web',\n)\n",
                )],
                Some("acme_web"),
            ),
            (vec![("setup.py", "setup(name='__main__')\n")], None),
            (
                vec![("pyproject.toml", "[tool.poetry]\nname = \"rich\"\n")],
                Some("rich"),
            ),
            (
                vec![(
                    "pyproject.toml",
                    "[tool.poetry]\nname = \"old\"\n\n[project]\nname = \"new\"\n",
                )],
                Some("new"),
            ),
            (
                vec![(
                    "pyproject.toml",
                    "[project]\nnamespace = \"no\"\nname = \"yes\" # comment\n",
                )],
                Some("yes"),
            ),
            (
                vec![
                    ("pyproject.toml", "[tool.black]\nline-length = 88\n"),
                    ("setup.py", "setup(name=\"rich\")\n"),
                ],
                Some("rich"),
            ),
            (
                vec![("setup.cfg", "[metadata]\nname = my-lib\n")],
                Some("my_lib"),
            ),
        ] {
            assert_eq!(package_name_of(&files).as_deref(), name, "{files:?}");
        }
    }

    /// A directory with an `__init__.py` beside a config file, or in its `src/`, is
    /// a package of that project whatever the distribution is called
    /// (`python-thing` provides `thing`, click's is `src/click`): an import of it is
    /// internal. A build or virtualenv directory is not one.
    #[test]
    fn package_directories_beside_a_config_are_its_packages() {
        let tmp = tempfile::TempDir::new().unwrap();
        let root = tmp.path();
        write_files(
            root,
            &[
                ("pyproject.toml", "[project]\nname = \"python-thing\"\n"),
                ("setup.py", "setup(name='python-thing')\n"),
                ("thing/__init__.py", ""),
                ("tests/__init__.py", ""),
                ("docs/conf.py", ""),
                ("build/__init__.py", ""),
                ("sub/pyproject.toml", "[project]\nname = \"sub\"\n"),
                ("sub/src/sub/__init__.py", ""),
                ("sub/tests/__init__.py", ""),
            ],
        );
        let configs = [
            root.join("pyproject.toml"),
            root.join("setup.py"),
            root.join("sub/pyproject.toml"),
        ];
        let packages: Vec<(String, String)> = parse_python_packages_from(root, &configs)
            .unwrap()
            .into_iter()
            .map(|p| (p.name, p.project_root))
            .collect();
        let expected = [
            ("tests", ""),
            ("thing", ""),
            ("python_thing", ""),
            ("tests", "sub"),
            ("sub", "sub/src"),
        ];
        assert_eq!(
            packages,
            expected
                .iter()
                .map(|(n, r)| (n.to_string(), r.to_string()))
                .collect::<Vec<_>>()
        );
    }

    /// Two projects with a `tests` package: an import reaches the importing file's
    /// own project first, the innermost when they nest.
    #[test]
    fn an_import_reaches_its_own_projects_package_first() {
        let packages = [
            package("tests", ""),
            package("tests", "b"),
            package("acme", "a"),
        ];
        assert_eq!(
            python_import_candidates("tests.x", &packages, Some("b/tests/test_y.py")),
            [
                "b/tests/x.py",
                "b/tests/x/__init__.py",
                "tests/x.py",
                "tests/x/__init__.py"
            ]
        );
        assert_eq!(
            python_import_candidates("tests.x", &packages, Some("tests/test_y.py")),
            [
                "tests/x.py",
                "tests/x/__init__.py",
                "b/tests/x.py",
                "b/tests/x/__init__.py"
            ]
        );
        assert_eq!(
            python_import_candidates("acme", &packages, Some("b/x.py")),
            ["a/acme.py", "a/acme/__init__.py"]
        );
    }

    #[test]
    fn from_import_symbols_exclude_the_module() {
        let deps = PythonDependencyExtractor::extract_dependencies(
            "from django.core.management import BaseCommand, call_command as cc\n",
        )
        .unwrap();
        assert_eq!(
            deps[0].imported_symbols.as_deref(),
            Some(&["BaseCommand".to_string(), "call_command".to_string()][..])
        );
    }

    fn tree(src: &str) -> crate::bind::up::Indexed {
        let mut p = Parser::new();
        p.set_language(&tree_sitter_python::LANGUAGE.into())
            .unwrap();
        p.parse_indexed(src).unwrap()
    }

    /// `import os`, then `def f():` with `depth` nested `if x:`, each indented by one
    /// more `unit`, a call in the deepest, and `def h():` after it.
    fn nested_ifs(depth: usize, unit: &str) -> String {
        let mut s = String::from("import os\n\ndef f():\n");
        for k in 1..=depth {
            s += &format!("{}if x:\n", unit.repeat(k));
        }
        s + &format!("{}g()\n\ndef h():\n    pass\n", unit.repeat(depth + 1))
    }

    /// A call at column 256 made the whole file one ERROR: no `f`, no caller for the
    /// call (2.8.0). 98 nested `if`s is the deepest CPython accepts.
    #[test]
    fn a_block_indented_to_column_256_parses_and_keeps_offsets() {
        for (depth, unit) in [(63, "    "), (98, "    "), (31, "\t"), (98, "\t")] {
            let src = nested_ifs(depth, unit);
            assert!(
                tree(&src).root_node().has_error(),
                "the grammar bug is gone: drop grammar_text"
            );
            let t = grammar_text(&src);
            assert!(!tree(&t).root_node().has_error(), "{depth} x {unit:?}");
            assert_eq!(t.len(), src.len());
            for (a, b) in src.bytes().zip(t.bytes()) {
                assert!(a == b || (b" \t".contains(&a) && b" \t\x0c".contains(&b)));
            }
            let names: Vec<_> = parse("a.py", &src)
                .unwrap()
                .into_iter()
                .filter_map(|s| s.symbol)
                .collect();
            assert_eq!(names, ["f", "h"], "{depth} x {unit:?}");
            let deps = PythonDependencyExtractor::extract_dependencies(&src).unwrap();
            assert_eq!(deps.len(), 1);
        }
    }

    /// The scanner only compares widths: indentation 20 times as wide parses to the
    /// same tree, comments, strings, brackets and partial dedents included.
    #[test]
    fn wider_indentation_keeps_the_tree() {
        const SRC: &str = r#"import os

@decorator(
        arg)
class A(Base):
    """Doc.

        indented in the string
    """
    # a comment at the class body's width
    def m(self, x):
        if x:
            for i in range(x):
                while i:
                    try:
                        call(a,
                             b,
                   c)
                    # a comment before the dedent
                    except E:
                        pass
                    finally:
                        g = lambda: 1
                else:
                    with open(p) as f:
                        s = """
            text
"""
              # a comment at no block's width
        elif x > 1:
            return [
    1,
                ]
        return x

    def n(self):
        pass

def top():
    pass
"#;
        let wide: String = SRC
            .split_inclusive('\n')
            .map(|l| {
                let n = l.len() - l.trim_start_matches(' ').len();
                format!("{}{}", " ".repeat(20 * n), &l[n..])
            })
            .collect();
        assert!(
            tree(&wide).root_node().has_error(),
            "the grammar bug is gone"
        );
        let t = grammar_text(&wide);
        assert!(matches!(t, Cow::Owned(_)));
        assert_eq!(
            tree(&t).root_node().to_sexp(),
            tree(SRC).root_node().to_sexp()
        );
        assert!(!tree(SRC).root_node().has_error());
    }

    #[test]
    fn other_text_is_unchanged() {
        for s in [
            "def f():\n    return 1\n".to_string(),
            nested_ifs(62, "    "),
            nested_ifs(30, "\t"),
        ] {
            assert!(matches!(grammar_text(&s), Cow::Borrowed(_)), "{s}");
        }
    }

    /// The scanner counts on past a form feed, a lone carriage return and a backslash
    /// that ends a row's indentation: such a file goes in as it is, as does one with
    /// more widths than the scanner tells apart.
    #[test]
    fn indentation_it_cannot_renumber_goes_in_as_it_is() {
        let deep = nested_ifs(63, "    ");
        for extra in [
            "\x0cy = 1\n",
            "\x0c\n    y = 1\n",
            "\\\ny = 1\n",
            "\ry = 1\n",
        ] {
            let s = format!("{deep}{extra}");
            assert!(matches!(grammar_text(&s), Cow::Borrowed(_)), "{extra:?}");
        }
        assert!(matches!(
            grammar_text(&nested_ifs(300, " ")),
            Cow::Borrowed(_)
        ));
        let crlf = deep.replace('\n', "\r\n");
        let t = grammar_text(&crlf);
        assert!(matches!(t, Cow::Owned(_)));
        assert!(!tree(&t).root_node().has_error());
    }
}
