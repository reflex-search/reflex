//! Rust language parser using Tree-sitter
//!
//! Extracts symbols from Rust source code:
//! - Functions (fn)
//! - Structs
//! - Enums
//! - Traits
//! - Impl blocks
//! - Constants
//! - Static variables
//! - Local variables (let bindings)
//! - Modules
//! - Type aliases
//! - Macros (macro_rules! definitions)

use crate::bind::up::{Climb, ParseIndexed};
use crate::models::{Language, SearchResult, Span, SymbolKind};
use crate::parsers::{DependencyExtractor, ImportInfo};
use anyhow::{Context, Result};
use streaming_iterator::StreamingIterator;
use tree_sitter::{Parser, QueryCursor};

const SYMQ_0: &str = r#"
        (function_item
            name: (identifier) @name) @function
    "#;
const SYMQ_1: &str = r#"
        (struct_item
            name: (type_identifier) @name) @struct
    "#;
const SYMQ_2: &str = r#"
        (enum_item
            name: (type_identifier) @name) @enum
    "#;
const SYMQ_3: &str = r#"
        (trait_item
            name: (type_identifier) @name) @trait
    "#;
const SYMQ_4: &str = r#"
        (impl_item
            type: (type_identifier) @impl_name
            body: (declaration_list
                (function_item
                    name: (identifier) @method_name))) @impl
    "#;
const SYMQ_5: &str = r#"
        (const_item
            name: (identifier) @name) @const
    "#;
const SYMQ_6: &str = r#"
        (static_item
            name: (identifier) @name) @static
    "#;
const SYMQ_7: &str = r#"
        (let_declaration
            pattern: (identifier) @name) @let
    "#;
const SYMQ_8: &str = r#"
        (mod_item
            name: (identifier) @name) @module
    "#;
const SYMQ_9: &str = r#"
        (type_item
            name: (type_identifier) @name) @type
    "#;
const SYMQ_10: &str = r#"
        (macro_definition
            name: (identifier) @name) @macro
    "#;
const SYMQ_11: &str = r#"
        (attribute_item
            (attribute
                (identifier) @attr_name)) @attr
    "#;
const SYMQ_12: &str = r#"
        (function_item
            name: (identifier) @name) @function
    "#;

/// Every symbol query of this module, run as ONE query per file (see
/// `crate::parsers::LanguageQueries`).
static SYMBOL_QUERIES: crate::parsers::LanguageQueries = crate::parsers::LanguageQueries::new(&[
    SYMQ_0, SYMQ_1, SYMQ_2, SYMQ_3, SYMQ_4, SYMQ_5, SYMQ_6, SYMQ_7, SYMQ_8, SYMQ_9, SYMQ_10,
    SYMQ_11, SYMQ_12,
]);

/// Parse Rust source code and extract symbols
pub fn parse(path: &str, source: &str) -> Result<Vec<SearchResult>> {
    let mut parser = Parser::new();
    let language = tree_sitter_rust::LANGUAGE;

    parser
        .set_language(&language.into())
        .context("Failed to set Rust language")?;

    let tree = parser
        .parse_indexed(source)
        .context("Failed to parse Rust source")?;

    let root_node = tree.root_node();
    let table = SYMBOL_QUERIES.run(&language.into(), &root_node, source)?;

    let mut symbols = Vec::new();

    // Extract different types of symbols using Tree-sitter queries
    symbols.extend(extract_functions(source, &table)?);
    symbols.extend(extract_structs(source, &table)?);
    symbols.extend(extract_enums(source, &table)?);
    symbols.extend(extract_traits(source, &table)?);
    symbols.extend(extract_impls(source, &table)?);
    symbols.extend(extract_constants(source, &table)?);
    symbols.extend(extract_statics(source, &table)?);
    symbols.extend(extract_local_variables(source, &table)?);
    symbols.extend(extract_modules(source, &table)?);
    symbols.extend(extract_type_aliases(source, &table)?);
    symbols.extend(extract_macros(source, &table)?);
    symbols.extend(extract_attributes(source, &table)?);

    // Add file path to all symbols
    for symbol in &mut symbols {
        symbol.path = path.to_string();
        symbol.lang = Language::Rust;
    }

    Ok(symbols)
}

/// Extract function definitions
fn extract_functions(
    source: &str,
    table: &crate::parsers::MatchTable<'_>,
) -> Result<Vec<SearchResult>> {
    extract_symbols(source, table, 0, SymbolKind::Function, None)
}

/// Extract struct definitions
fn extract_structs(
    source: &str,
    table: &crate::parsers::MatchTable<'_>,
) -> Result<Vec<SearchResult>> {
    extract_symbols(source, table, 1, SymbolKind::Struct, None)
}

/// Extract enum definitions
fn extract_enums(
    source: &str,
    table: &crate::parsers::MatchTable<'_>,
) -> Result<Vec<SearchResult>> {
    extract_symbols(source, table, 2, SymbolKind::Enum, None)
}

/// Extract trait definitions
fn extract_traits(
    source: &str,
    table: &crate::parsers::MatchTable<'_>,
) -> Result<Vec<SearchResult>> {
    extract_symbols(source, table, 3, SymbolKind::Trait, None)
}

/// Extract impl blocks
fn extract_impls(
    source: &str,
    table: &crate::parsers::MatchTable<'_>,
) -> Result<Vec<SearchResult>> {
    // Extract methods from impl blocks

    let query = table.query();
    let matches = table.sub(4);

    let mut symbols = Vec::new();

    for match_ in matches {
        let mut impl_name = None;
        let mut method_name = None;
        let mut method_node = None;

        for capture in &match_.captures {
            let capture_name: &str = query.capture_names()[capture.index as usize];
            match capture_name {
                "impl_name" => {
                    impl_name = Some(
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
                    // Find the parent function_item node
                    let mut current = capture.node;
                    while let Some(parent) = current.up() {
                        if parent.kind() == "function_item" {
                            method_node = Some(parent);
                            break;
                        }
                        current = parent;
                    }
                }
                _ => {}
            }
        }

        if let (Some(impl_name), Some(method_name), Some(node)) =
            (impl_name, method_name, method_node)
        {
            let scope = format!("impl {}", impl_name);
            let span = node_to_span(&node);
            let preview = extract_preview(source, &node);

            symbols.push(SearchResult::new(
                String::new(), // Path will be filled in later
                Language::Rust,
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

/// Extract constants
fn extract_constants(
    source: &str,
    table: &crate::parsers::MatchTable<'_>,
) -> Result<Vec<SearchResult>> {
    extract_symbols(source, table, 5, SymbolKind::Constant, None)
}

/// Extract static variables
fn extract_statics(
    source: &str,
    table: &crate::parsers::MatchTable<'_>,
) -> Result<Vec<SearchResult>> {
    extract_symbols(source, table, 6, SymbolKind::Variable, None)
}

/// Extract local variable bindings (let statements)
fn extract_local_variables(
    source: &str,
    table: &crate::parsers::MatchTable<'_>,
) -> Result<Vec<SearchResult>> {
    extract_symbols(source, table, 7, SymbolKind::Variable, None)
}

/// Extract module declarations
fn extract_modules(
    source: &str,
    table: &crate::parsers::MatchTable<'_>,
) -> Result<Vec<SearchResult>> {
    extract_symbols(source, table, 8, SymbolKind::Module, None)
}

/// Extract type aliases
fn extract_type_aliases(
    source: &str,
    table: &crate::parsers::MatchTable<'_>,
) -> Result<Vec<SearchResult>> {
    extract_symbols(source, table, 9, SymbolKind::Type, None)
}

/// Extract macro definitions (macro_rules!)
fn extract_macros(
    source: &str,
    table: &crate::parsers::MatchTable<'_>,
) -> Result<Vec<SearchResult>> {
    extract_symbols(source, table, 10, SymbolKind::Macro, None)
}

/// Extract attributes: BOTH definitions and uses
/// Definitions: #[proc_macro_attribute] pub fn route(...)
/// Uses: #[test] fn my_test(), #[derive(Debug)] struct Foo
fn extract_attributes(
    source: &str,
    table: &crate::parsers::MatchTable<'_>,
) -> Result<Vec<SearchResult>> {
    let mut symbols = Vec::new();

    // Part 1: Extract attribute DEFINITIONS (proc macro attributes)

    let func_query = table.query();
    let matches = table.sub(12);

    for match_ in matches {
        let mut name = None;
        let mut func_node = None;

        for capture in &match_.captures {
            let capture_name: &str = func_query.capture_names()[capture.index as usize];
            match capture_name {
                "name" => {
                    name = Some(
                        capture
                            .node
                            .utf8_text(source.as_bytes())
                            .unwrap_or("")
                            .to_string(),
                    );
                }
                "function" => {
                    func_node = Some(capture.node);
                }
                _ => {}
            }
        }

        // Check if this function has #[proc_macro_attribute] attribute
        if let (Some(name), Some(func_node)) = (name, func_node) {
            let mut has_proc_macro_attr = false;

            if let Some(parent) = func_node.up() {
                let mut func_index = None;
                for i in 0..parent.child_count() {
                    if let Some(child) = parent.child(i as u32)
                        && child.id() == func_node.id()
                    {
                        func_index = Some(i);
                        break;
                    }
                }

                if let Some(func_idx) = func_index {
                    for i in (0..func_idx).rev() {
                        if let Some(child) = parent.child(i as u32) {
                            if child.kind() == "attribute_item" {
                                let attr_text = child.utf8_text(source.as_bytes()).unwrap_or("");
                                if attr_text.contains("proc_macro_attribute") {
                                    has_proc_macro_attr = true;
                                }
                            } else if !child.kind().contains("comment")
                                && child.kind() != "line_comment"
                            {
                                break;
                            }
                        }
                    }
                }
            }

            if has_proc_macro_attr {
                let span = node_to_span(&func_node);
                let preview = extract_preview(source, &func_node);

                symbols.push(SearchResult::new(
                    String::new(),
                    Language::Rust,
                    SymbolKind::Attribute,
                    Some(name),
                    span,
                    None,
                    preview,
                ));
            }
        }
    }

    // Part 2: Extract attribute USES (#[test], #[derive(...)], etc.)

    let attr_query = table.query();
    let matches = table.sub(11);

    for match_ in matches {
        let mut attr_name = None;
        let mut attr_node = None;

        for capture in &match_.captures {
            let capture_name: &str = attr_query.capture_names()[capture.index as usize];
            match capture_name {
                "attr_name" => {
                    attr_name = Some(
                        capture
                            .node
                            .utf8_text(source.as_bytes())
                            .unwrap_or("")
                            .to_string(),
                    );
                }
                "attr" => {
                    attr_node = Some(capture.node);
                }
                _ => {}
            }
        }

        if let (Some(name), Some(node)) = (attr_name, attr_node) {
            let span = node_to_span(&node);
            let preview = extract_preview(source, &node);

            symbols.push(SearchResult::new(
                String::new(),
                Language::Rust,
                SymbolKind::Attribute,
                Some(name),
                span,
                None,
                preview,
            ));
        }
    }

    Ok(symbols)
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
                String::new(), // Path will be filled in later
                Language::Rust,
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

/// Extract a preview (5-7 lines) around the symbol
fn extract_preview(source: &str, node: &tree_sitter::Node) -> String {
    // Starts at the node, not at byte 0: see `crate::parsers::preview`.
    crate::parsers::preview::extract_preview_for_node(source, node)
}

/// Rust dependency extractor implementation
pub struct RustDependencyExtractor;

impl DependencyExtractor for RustDependencyExtractor {
    fn extract_dependencies(source: &str) -> Result<Vec<ImportInfo>> {
        let mut parser = Parser::new();
        let language = tree_sitter_rust::LANGUAGE;

        parser
            .set_language(&language.into())
            .context("Failed to set Rust language")?;

        let tree = parser
            .parse_indexed(source)
            .context("Failed to parse Rust source")?;

        let root_node = tree.root_node();

        let mut imports = Vec::new();

        // Extract use declarations
        imports.extend(extract_use_declarations(source, &root_node)?);

        // Extract mod items (module declarations)
        imports.extend(extract_mod_items(source, &root_node)?);

        // Extract extern crate declarations
        imports.extend(extract_extern_crates(source, &root_node)?);

        Ok(imports)
    }
}

/// Extract use declarations (use std::collections::HashMap)
fn extract_use_declarations(source: &str, root: &tree_sitter::Node) -> Result<Vec<ImportInfo>> {
    let language = tree_sitter_rust::LANGUAGE;
    let query_str = r#"
        (use_declaration) @use
    "#;

    static QUERY_12: crate::parsers::CachedQuery = crate::parsers::CachedQuery::new();
    let query = crate::parsers::cached_query(&QUERY_12, language, query_str)
        .context("Failed to create use declaration query")?;

    let mut cursor = QueryCursor::new();
    let mut matches = cursor.matches(query, *root, source.as_bytes());

    let mut imports = Vec::new();

    while let Some(match_) = matches.next() {
        for capture in match_.captures {
            let Some(argument) = capture.node.child_by_field_name("argument") else {
                continue;
            };
            for (path, symbols, line_number) in use_rows(source, argument) {
                imports.push(ImportInfo {
                    import_type: classify_rust_import(&path),
                    imported_path: path,
                    line_number,
                    imported_symbols: symbols,
                });
            }
        }
    }

    Ok(imports)
}

/// The import rows `(path, symbols, line)` of a use declaration's `argument`, each
/// with the line of its path.
///
/// A group gives the rows of the `use` lines it stands for: `use crate::{a::b,
/// c::{d, e}};` is `use crate::a::b; use crate::c::{d, e};`. The names a group lists
/// are the symbols of one row for its path (`use std::collections::{HashMap,
/// HashSet};`: `std::collections`), unless that path names no module (`crate`,
/// `self`, `super`, or none): then each name is a row, as `use crate::a;` is.
/// An alias imports its path (`HashMap as Map`: `HashMap`). A stack, not recursion:
/// groups nest as deep as the file has them.
fn use_rows(
    source: &str,
    argument: tree_sitter::Node,
) -> Vec<(String, Option<Vec<String>>, usize)> {
    let text = |n: tree_sitter::Node| -> String {
        let text = n.utf8_text(source.as_bytes()).unwrap_or("");
        text.split_whitespace().collect()
    };
    let line = |n: tree_sitter::Node| n.start_position().row + 1;
    let join = |prefix: &str, path: String| match (prefix, path.as_str()) {
        ("", _) => path,
        (_, "") => prefix.to_string(),
        _ => format!("{prefix}::{path}"),
    };
    let mut rows = Vec::new();
    // Each clause with the path of the groups around it; popped in source order
    let mut stack = vec![(argument, String::new())];
    while let Some((clause, prefix)) = stack.pop() {
        match clause.kind() {
            "scoped_use_list" | "use_list" => {
                let (group, list) = match clause.child_by_field_name("list") {
                    Some(list) => {
                        let path = clause.child_by_field_name("path").map(text);
                        (join(&prefix, path.unwrap_or_default()), list)
                    }
                    None => (prefix, clause),
                };
                let names_a_module = !group
                    .split("::")
                    .all(|s| matches!(s, "" | "crate" | "self" | "super"));
                let mut symbols = Vec::new();
                let mut nested = Vec::new();
                let mut cursor = list.walk();
                for item in list.named_children(&mut cursor) {
                    // The one name of a one-segment item (`HashMap`, `self`, `a as b`)
                    let name = match item.kind() {
                        "use_as_clause" => item
                            .child_by_field_name("path")
                            .filter(|p| p.kind() != "scoped_identifier"),
                        "identifier" | "self" | "super" | "crate" | "metavariable" => Some(item),
                        _ => None,
                    };
                    match name {
                        Some(name) if names_a_module => symbols.push(text(name)),
                        Some(name) => nested.push(name),
                        None => nested.push(item),
                    }
                }
                if !symbols.is_empty() {
                    rows.push((group.clone(), Some(symbols), line(clause)));
                }
                stack.extend(nested.into_iter().rev().map(|n| (n, group.clone())));
            }
            "use_as_clause" => {
                if let Some(path) = clause.child_by_field_name("path") {
                    stack.push((path, prefix));
                }
            }
            // `use a::*;` is the row `a::*`; a `*` in a group adds nothing
            "use_wildcard" if text(clause) != "*" => {
                rows.push((join(&prefix, text(clause)), None, line(clause)));
            }
            "use_wildcard" | "line_comment" | "block_comment" | "ERROR" => {}
            _ => rows.push((join(&prefix, text(clause)), None, line(clause))),
        }
    }
    rows
}

/// Extract mod items (mod parser;)
fn extract_mod_items(source: &str, root: &tree_sitter::Node) -> Result<Vec<ImportInfo>> {
    let language = tree_sitter_rust::LANGUAGE;
    let query_str = r#"
        (mod_item
            name: (identifier) @name) @mod
    "#;

    static QUERY_13: crate::parsers::CachedQuery = crate::parsers::CachedQuery::new();
    let query = crate::parsers::cached_query(&QUERY_13, language, query_str)
        .context("Failed to create mod item query")?;

    let mut cursor = QueryCursor::new();
    let mut matches = cursor.matches(query, *root, source.as_bytes());

    let mut imports = Vec::new();

    while let Some(match_) = matches.next() {
        let mut name = None;
        let mut mod_node = None;

        for capture in match_.captures {
            let capture_name: &str = query.capture_names()[capture.index as usize];
            match capture_name {
                "name" => {
                    name = Some(
                        capture
                            .node
                            .utf8_text(source.as_bytes())
                            .unwrap_or("")
                            .to_string(),
                    );
                }
                "mod" => {
                    mod_node = Some(capture.node);
                }
                _ => {}
            }
        }

        if let (Some(name), Some(node)) = (name, mod_node) {
            // Check if this is an external module declaration (no body)
            let has_body = node.child_by_field_name("body").is_some();

            if !has_body {
                // This is an external module reference (mod parser;)
                let line_number = node.start_position().row + 1;

                imports.push(ImportInfo {
                    imported_path: name,
                    // ModDecl marks parent→child ownership; excluded from cycle detection (REF-88)
                    import_type: crate::models::ImportType::ModDecl,
                    line_number,
                    imported_symbols: None,
                });
            }
        }
    }

    Ok(imports)
}

/// Extract extern crate declarations (extern crate serde;)
fn extract_extern_crates(source: &str, root: &tree_sitter::Node) -> Result<Vec<ImportInfo>> {
    let language = tree_sitter_rust::LANGUAGE;
    let query_str = r#"
        (extern_crate_declaration
            name: (identifier) @name) @extern
    "#;

    static QUERY_14: crate::parsers::CachedQuery = crate::parsers::CachedQuery::new();
    let query = crate::parsers::cached_query(&QUERY_14, language, query_str)
        .context("Failed to create extern crate query")?;

    let mut cursor = QueryCursor::new();
    let mut matches = cursor.matches(query, *root, source.as_bytes());

    let mut imports = Vec::new();

    while let Some(match_) = matches.next() {
        let mut name = None;
        let mut extern_node = None;

        for capture in match_.captures {
            let capture_name: &str = query.capture_names()[capture.index as usize];
            match capture_name {
                "name" => {
                    name = Some(
                        capture
                            .node
                            .utf8_text(source.as_bytes())
                            .unwrap_or("")
                            .to_string(),
                    );
                }
                "extern" => {
                    extern_node = Some(capture.node);
                }
                _ => {}
            }
        }

        if let (Some(name), Some(node)) = (name, extern_node) {
            let line_number = node.start_position().row + 1;
            let import_type = classify_rust_import(&name);

            imports.push(ImportInfo {
                imported_path: name,
                import_type,
                line_number,
                imported_symbols: None,
            });
        }
    }

    Ok(imports)
}

/// Classify a Rust import path as Internal, External, or Stdlib by its first
/// segment: `std::io` and `std` alone (`use std::{io, fs};`) are Stdlib.
fn classify_rust_import(path: &str) -> crate::models::ImportType {
    use crate::models::ImportType;

    match path.split("::").next() {
        Some("std" | "core" | "alloc") => ImportType::Stdlib,
        Some("crate" | "super" | "self") => ImportType::Internal,
        // External crate
        _ => ImportType::External,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_function() {
        let source = r#"
            fn hello_world() {
                println!("Hello, world!");
            }
        "#;

        let symbols = parse("test.rs", source).unwrap();
        assert_eq!(symbols.len(), 1);
        assert_eq!(symbols[0].symbol.as_deref(), Some("hello_world"));
        assert!(matches!(symbols[0].kind, SymbolKind::Function));
    }

    #[test]
    fn test_parse_struct() {
        let source = r#"
            struct User {
                name: String,
                age: u32,
            }
        "#;

        let symbols = parse("test.rs", source).unwrap();
        assert_eq!(symbols.len(), 1);
        assert_eq!(symbols[0].symbol.as_deref(), Some("User"));
        assert!(matches!(symbols[0].kind, SymbolKind::Struct));
    }

    #[test]
    fn test_parse_impl() {
        let source = r#"
            struct User {
                name: String,
            }

            impl User {
                fn new(name: String) -> Self {
                    User { name }
                }

                fn get_name(&self) -> &str {
                    &self.name
                }
            }
        "#;

        let symbols = parse("test.rs", source).unwrap();

        // Should find: struct User, method new, method get_name
        assert!(symbols.len() >= 3);

        let method_symbols: Vec<_> = symbols
            .iter()
            .filter(|s| matches!(s.kind, SymbolKind::Method))
            .collect();

        assert_eq!(method_symbols.len(), 2);
        assert!(
            method_symbols
                .iter()
                .any(|s| s.symbol.as_deref() == Some("new"))
        );
        assert!(
            method_symbols
                .iter()
                .any(|s| s.symbol.as_deref() == Some("get_name"))
        );

        // Note: scope field was removed from SearchResult for token optimization
        // Methods are identified by SymbolKind::Method
    }

    #[test]
    fn test_parse_enum() {
        let source = r#"
            enum Status {
                Active,
                Inactive,
            }
        "#;

        let symbols = parse("test.rs", source).unwrap();
        assert_eq!(symbols.len(), 1);
        assert_eq!(symbols[0].symbol.as_deref(), Some("Status"));
        assert!(matches!(symbols[0].kind, SymbolKind::Enum));
    }

    #[test]
    fn test_parse_trait() {
        let source = r#"
            trait Drawable {
                fn draw(&self);
            }
        "#;

        let symbols = parse("test.rs", source).unwrap();
        assert_eq!(symbols.len(), 1);
        assert_eq!(symbols[0].symbol.as_deref(), Some("Drawable"));
        assert!(matches!(symbols[0].kind, SymbolKind::Trait));
    }

    #[test]
    fn test_parse_multiple_symbols() {
        let source = r#"
            const MAX_SIZE: usize = 100;

            struct Config {
                size: usize,
            }

            fn create_config() -> Config {
                Config { size: MAX_SIZE }
            }
        "#;

        let symbols = parse("test.rs", source).unwrap();

        // Should find: const, struct, function
        assert_eq!(symbols.len(), 3);

        let kinds: Vec<&SymbolKind> = symbols.iter().map(|s| &s.kind).collect();
        assert!(kinds.contains(&&SymbolKind::Constant));
        assert!(kinds.contains(&&SymbolKind::Struct));
        assert!(kinds.contains(&&SymbolKind::Function));
    }

    #[test]
    fn test_local_variables_included() {
        let source = r#"
            fn calculate(input: i32) -> i32 {
                let local_var = input * 2;
                let result = local_var + 10;
                result
            }

            struct Calculator;

            impl Calculator {
                fn compute(&self, value: i32) -> i32 {
                    let temp = value * 3;
                    let mut final_value = temp + 5;
                    final_value += 1;
                    final_value
                }
            }
        "#;

        let symbols = parse("test.rs", source).unwrap();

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
                .any(|v| v.symbol.as_deref() == Some("final_value"))
        );

        // Note: scope field was removed from SearchResult for token optimization
    }

    #[test]
    fn test_static_variables() {
        let source = r#"
            static GLOBAL_COUNTER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            static mut MUTABLE_GLOBAL: i32 = 0;

            const MAX_SIZE: usize = 100;

            fn increment() {
                GLOBAL_COUNTER.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            }
        "#;

        let symbols = parse("test.rs", source).unwrap();

        // Filter to statics and constants
        let statics: Vec<_> = symbols
            .iter()
            .filter(|s| matches!(s.kind, SymbolKind::Variable))
            .collect();

        let constants: Vec<_> = symbols
            .iter()
            .filter(|s| matches!(s.kind, SymbolKind::Constant))
            .collect();

        // Check that static variables are captured
        assert!(
            statics
                .iter()
                .any(|v| v.symbol.as_deref() == Some("GLOBAL_COUNTER"))
        );
        assert!(
            statics
                .iter()
                .any(|v| v.symbol.as_deref() == Some("MUTABLE_GLOBAL"))
        );

        // Check that constants are still separate
        assert!(
            constants
                .iter()
                .any(|c| c.symbol.as_deref() == Some("MAX_SIZE"))
        );
    }

    #[test]
    fn test_macros() {
        let source = r#"
            macro_rules! say_hello {
                () => {
                    println!("Hello!");
                };
            }

            macro_rules! vec_of_strings {
                ($($x:expr),*) => {
                    vec![$($x.to_string()),*]
                };
            }

            fn main() {
                say_hello!();
            }
        "#;

        let symbols = parse("test.rs", source).unwrap();

        // Filter to macros
        let macros: Vec<_> = symbols
            .iter()
            .filter(|s| matches!(s.kind, SymbolKind::Macro))
            .collect();

        // Check that macros are captured
        assert!(
            macros
                .iter()
                .any(|m| m.symbol.as_deref() == Some("say_hello"))
        );
        assert!(
            macros
                .iter()
                .any(|m| m.symbol.as_deref() == Some("vec_of_strings"))
        );
        assert_eq!(macros.len(), 2);
    }

    #[test]
    fn test_attribute_proc_macros() {
        let source = r#"
            use proc_macro::TokenStream;

            #[proc_macro_attribute]
            pub fn test(attr: TokenStream, item: TokenStream) -> TokenStream {
                item
            }

            #[proc_macro_attribute]
            pub fn route(attr: TokenStream, item: TokenStream) -> TokenStream {
                item
            }

            // Regular function - should NOT be captured
            pub fn helper() {}
        "#;

        let symbols = parse("test.rs", source).unwrap();

        // Filter to attributes
        let attributes: Vec<_> = symbols
            .iter()
            .filter(|s| matches!(s.kind, SymbolKind::Attribute))
            .collect();

        // Check that attribute proc macro DEFINITIONS are captured
        assert!(
            attributes
                .iter()
                .any(|a| a.symbol.as_deref() == Some("test"))
        );
        assert!(
            attributes
                .iter()
                .any(|a| a.symbol.as_deref() == Some("route"))
        );

        // Verify helper function is NOT captured as attribute
        assert!(
            !attributes
                .iter()
                .any(|a| a.symbol.as_deref() == Some("helper"))
        );

        // Should find 2 proc macro definitions + 2 attribute uses (#[proc_macro_attribute])
        assert_eq!(attributes.len(), 4);
    }

    #[test]
    fn test_attribute_uses() {
        let source = r#"
            #[test]
            fn test_something() {
                assert_eq!(1, 1);
            }

            #[test]
            #[should_panic]
            fn test_panic() {
                panic!("expected");
            }

            #[derive(Debug, Clone)]
            struct MyStruct {
                field: i32
            }

            #[cfg(test)]
            mod tests {
                #[test]
                fn nested_test() {}
            }
        "#;

        let symbols = parse("test.rs", source).unwrap();

        // Filter to attributes
        let attributes: Vec<_> = symbols
            .iter()
            .filter(|s| matches!(s.kind, SymbolKind::Attribute))
            .collect();

        // Check that attribute USES are captured
        assert!(
            attributes
                .iter()
                .any(|a| a.symbol.as_deref() == Some("test"))
        );
        assert!(
            attributes
                .iter()
                .any(|a| a.symbol.as_deref() == Some("should_panic"))
        );
        assert!(
            attributes
                .iter()
                .any(|a| a.symbol.as_deref() == Some("derive"))
        );
        assert!(
            attributes
                .iter()
                .any(|a| a.symbol.as_deref() == Some("cfg"))
        );

        // Should find: test (3x), should_panic (1x), derive (1x), cfg (1x) = 6 total
        assert_eq!(attributes.len(), 6);
    }

    #[test]
    fn test_extract_dependencies_use_declarations() {
        let source = r#"
            use std::collections::HashMap;
            use crate::models::{Language, SearchResult};
            use super::utils;
            use anyhow::Result;
        "#;

        let deps = RustDependencyExtractor::extract_dependencies(source).unwrap();

        // Should find 4 imports
        assert_eq!(deps.len(), 4);

        // Check std import
        let std_import = deps
            .iter()
            .find(|d| d.imported_path == "std::collections::HashMap")
            .unwrap();
        assert!(matches!(
            std_import.import_type,
            crate::models::ImportType::Stdlib
        ));

        // Check crate import with symbols
        let crate_import = deps
            .iter()
            .find(|d| d.imported_path == "crate::models")
            .unwrap();
        assert!(matches!(
            crate_import.import_type,
            crate::models::ImportType::Internal
        ));
        assert!(crate_import.imported_symbols.is_some());
        let symbols = crate_import.imported_symbols.as_ref().unwrap();
        assert_eq!(symbols.len(), 2);
        assert!(symbols.contains(&"Language".to_string()));
        assert!(symbols.contains(&"SearchResult".to_string()));

        // Check super import
        let super_import = deps
            .iter()
            .find(|d| d.imported_path == "super::utils")
            .unwrap();
        assert!(matches!(
            super_import.import_type,
            crate::models::ImportType::Internal
        ));

        // Check external import
        let external_import = deps
            .iter()
            .find(|d| d.imported_path == "anyhow::Result")
            .unwrap();
        assert!(matches!(
            external_import.import_type,
            crate::models::ImportType::External
        ));
    }

    #[test]
    fn test_extract_dependencies_mod_declarations() {
        let source = r#"
            mod parser;
            mod utils;

            mod inline {
                fn test() {}
            }
        "#;

        let deps = RustDependencyExtractor::extract_dependencies(source).unwrap();

        // Should find 2 external mod declarations (not the inline one)
        assert_eq!(deps.len(), 2);
        assert!(deps.iter().any(|d| d.imported_path == "parser"));
        assert!(deps.iter().any(|d| d.imported_path == "utils"));
        assert!(
            deps.iter()
                .all(|d| matches!(d.import_type, crate::models::ImportType::ModDecl))
        );
    }

    #[test]
    fn test_extract_dependencies_extern_crate() {
        let source = r#"
            extern crate serde;
            extern crate serde_json;
        "#;

        let deps = RustDependencyExtractor::extract_dependencies(source).unwrap();

        // Should find 2 extern crate declarations
        assert_eq!(deps.len(), 2);
        assert!(deps.iter().any(|d| d.imported_path == "serde"));
        assert!(deps.iter().any(|d| d.imported_path == "serde_json"));
        assert!(
            deps.iter()
                .all(|d| matches!(d.import_type, crate::models::ImportType::External))
        );
    }

    #[test]
    fn test_parse_use_with_aliases() {
        let source = r#"
            use std::io::Result as IoResult;
            use std::collections::{HashMap as Map, HashSet};
        "#;

        let deps = RustDependencyExtractor::extract_dependencies(source).unwrap();

        // Check alias handling - should extract the original name
        let io_import = deps
            .iter()
            .find(|d| d.imported_path == "std::io::Result")
            .unwrap();
        assert!(matches!(
            io_import.import_type,
            crate::models::ImportType::Stdlib
        ));

        let collections_import = deps
            .iter()
            .find(|d| d.imported_path == "std::collections")
            .unwrap();
        let symbols = collections_import.imported_symbols.as_ref().unwrap();
        assert_eq!(symbols.len(), 2);
        assert!(symbols.contains(&"HashMap".to_string()));
        assert!(symbols.contains(&"HashSet".to_string()));
    }

    /// `(path, symbols, line)` of each import row of `source`.
    fn import_rows(source: &str) -> Vec<(String, Option<Vec<String>>, usize)> {
        RustDependencyExtractor::extract_dependencies(source)
            .unwrap()
            .into_iter()
            .map(|d| (d.imported_path, d.imported_symbols, d.line_number))
            .collect()
    }

    fn row(path: &str, symbols: &[&str], line: usize) -> (String, Option<Vec<String>>, usize) {
        let symbols =
            (!symbols.is_empty()).then(|| symbols.iter().map(|s| s.to_string()).collect());
        (path.to_string(), symbols, line)
    }

    /// A group of paths gives the rows of the `use` lines it stands for:
    /// `use crate::{a::b, c::d};` is `use crate::a::b; use crate::c::d;`. It was one
    /// row `crate` with symbols `["a::b", "c::d"]`, external, reaching no file
    /// (until 2026-12-14). Each row has the line of its path. A `pub(crate)` or
    /// `pub(super)` use had the whole declaration as its path.
    #[test]
    fn grouped_paths_have_the_rows_of_their_own_use_lines() {
        let source = "use crate::{a::b, c::d};\n\
                      use crate::{\n    \
                          e::f, // a comment\n    \
                          g::{h, i},\n    \
                          j,\n\
                      };\n\
                      use super::{k::l, m};\n\
                      pub(crate) use self::{n::*, o::P as Q};\n\
                      use std::{io::{self, Read}, fs, env::var};\n\
                      use {r::s, t};\n\
                      pub(super) use crate::x::Y;\n";
        assert_eq!(
            import_rows(source),
            [
                row("crate::a::b", &[], 1),
                row("crate::c::d", &[], 1),
                row("crate::e::f", &[], 3),
                row("crate::g", &["h", "i"], 4),
                row("crate::j", &[], 5),
                row("super::k::l", &[], 7),
                row("super::m", &[], 7),
                row("self::n::*", &[], 8),
                row("self::o::P", &[], 8),
                row("std", &["fs"], 9),
                row("std::io", &["self", "Read"], 9),
                row("std::env::var", &[], 9),
                row("r::s", &[], 10),
                row("t", &[], 10),
                row("crate::x::Y", &[], 11),
            ]
        );
        let types: Vec<_> = RustDependencyExtractor::extract_dependencies(source)
            .unwrap()
            .into_iter()
            .map(|d| d.import_type)
            .collect();
        use crate::models::ImportType::{External, Internal, Stdlib};
        assert_eq!(
            types,
            [
                Internal, Internal, Internal, Internal, Internal, Internal, Internal, Internal,
                Internal, Stdlib, Stdlib, Stdlib, External, External, Internal,
            ]
        );
    }

    /// Groups 20,000 deep are read without a stack per group (`tests/deep_input.rs`).
    #[test]
    fn deeply_nested_groups_are_read() {
        let depth = 20_000;
        let source = format!(
            "use a::{}x{};\n",
            (0..depth).map(|i| format!("m{i}::{{")).collect::<String>(),
            "}".repeat(depth)
        );
        let rows = import_rows(&source);
        let path: Vec<String> = std::iter::once("a".to_string())
            .chain((0..depth).map(|i| format!("m{i}")))
            .collect();
        assert_eq!(rows, [row(&path.join("::"), &["x"], 1)]);
    }

    /// The forms that had their rows before groups of paths did keep them.
    #[test]
    fn single_and_flat_group_uses_keep_their_rows() {
        let source = "use std::collections::HashMap;\n\
                      pub use crate::models::{Language, SearchResult};\n\
                      use std::collections::{\n    HashMap as Map,\n    HashSet,\n};\n\
                      use std::io::Result as IoResult;\n\
                      use crate::a::*;\n\
                      use ::serde::Serialize;\n\
                      use serde::{Deserialize, Serialize};\n\
                      use std::io::{self, Read};\n";
        assert_eq!(
            import_rows(source),
            [
                row("std::collections::HashMap", &[], 1),
                row("crate::models", &["Language", "SearchResult"], 2),
                row("std::collections", &["HashMap", "HashSet"], 3),
                row("std::io::Result", &[], 7),
                row("crate::a::*", &[], 8),
                row("::serde::Serialize", &[], 9),
                row("serde", &["Deserialize", "Serialize"], 10),
                row("std::io", &["self", "Read"], 11),
            ]
        );
    }

    #[test]
    fn test_classify_rust_imports() {
        use crate::models::ImportType;

        // Stdlib
        assert!(matches!(
            classify_rust_import("std::collections::HashMap"),
            ImportType::Stdlib
        ));
        assert!(matches!(
            classify_rust_import("core::ptr"),
            ImportType::Stdlib
        ));
        assert!(matches!(
            classify_rust_import("alloc::vec::Vec"),
            ImportType::Stdlib
        ));

        // Internal
        assert!(matches!(
            classify_rust_import("crate::models::Language"),
            ImportType::Internal
        ));
        assert!(matches!(
            classify_rust_import("super::utils"),
            ImportType::Internal
        ));
        assert!(matches!(
            classify_rust_import("self::helper"),
            ImportType::Internal
        ));

        // External
        assert!(matches!(
            classify_rust_import("serde::Serialize"),
            ImportType::External
        ));
        assert!(matches!(
            classify_rust_import("anyhow::Result"),
            ImportType::External
        ));
        assert!(matches!(
            classify_rust_import("tokio::runtime"),
            ImportType::External
        ));

        // A root alone (`use std::{io, fs}` has the row `std`, `extern crate alloc`)
        for (path, expected) in [
            ("std", ImportType::Stdlib),
            ("core", ImportType::Stdlib),
            ("alloc", ImportType::Stdlib),
            ("crate", ImportType::Internal),
            ("super", ImportType::Internal),
            ("self", ImportType::Internal),
            ("stdx", ImportType::External),
            ("crate_a", ImportType::External),
        ] {
            assert_eq!(classify_rust_import(path), expected, "{path}");
        }
    }
}

// ============================================================================
// Path Resolution
// ============================================================================

/// Find the crate root (directory containing Cargo.toml) by walking up from a given path
fn find_crate_root(start_path: &str) -> Option<String> {
    let path = std::path::Path::new(start_path);
    let mut current = path.parent()?;

    // Walk up until we find Cargo.toml
    loop {
        let cargo_toml = current.join("Cargo.toml");
        if cargo_toml.exists() {
            return Some(crate::index_path::slash(current));
        }

        // For test paths that don't exist, assume standard Rust structure:
        // If we find "/src" in the path, the parent of "src" is likely the crate root
        if current.ends_with("src")
            && let Some(parent) = current.parent()
        {
            return Some(crate::index_path::slash(parent));
        }

        // Move up to parent directory
        current = match current.parent() {
            Some(p) if p.as_os_str().is_empty() => return None,
            Some(p) => p,
            None => return None,
        };
    }
}

/// Resolve a Rust use statement to a file path
///
/// Handles:
/// - `crate::` imports: `crate::models::Language` → `src/models.rs` or `src/models/mod.rs`
/// - `super::` imports: relative to parent module
/// - `self::` imports: relative to current module
/// - `mod parser;`: look for `parser.rs` or `parser/mod.rs`
///
/// Does NOT handle:
/// - External crate imports (would require parsing Cargo.toml dependencies)
/// - Stdlib imports (std::, core::, alloc::)
pub fn resolve_rust_use_to_path(
    import_path: &str,
    current_file_path: Option<&str>,
    project_root: Option<&str>,
) -> Option<String> {
    // Only handle internal imports (crate::, super::, self::, or bare module names)
    if !import_path.starts_with("crate::")
        && !import_path.starts_with("super::")
        && !import_path.starts_with("self::")
    {
        // Check if it's a simple module name (no :: separator at all)
        if import_path.contains("::") {
            return None; // External or stdlib import
        }
        // Fall through for simple module names like "parser"
    }

    let current_file = current_file_path?;

    // Resolve the current file to an absolute path (against project_root when it is
    // relative) so that all `.exists()` checks below are independent of the process's
    // current working directory. The resolved path is converted back to a
    // workspace-relative path before returning (see `relativize_to_project_root`), so it
    // matches the paths stored in the dependency index.
    let abs_current = match project_root {
        Some(root) if !root.is_empty() && std::path::Path::new(current_file).is_relative() => {
            std::path::Path::new(root).join(current_file)
        }
        _ => std::path::PathBuf::from(current_file),
    };
    let current_file = crate::index_path::slash(&abs_current);
    let current_path = abs_current.as_path();

    // Find the crate root
    let crate_root = find_crate_root(&current_file)?;
    let crate_root_path = std::path::Path::new(&crate_root);

    let resolved = if import_path.starts_with("crate::") {
        // Resolve from crate root (typically src/)
        let module_path = import_path.strip_prefix("crate::").unwrap();
        let parts: Vec<&str> = module_path.split("::").collect();

        // Try src/ first (standard Rust project structure)
        let src_root = crate_root_path.join("src");
        // Resolve the longest prefix of `parts` that names a real module file, popping
        // trailing item segments (a type/fn/const/trait is not a module). Fall back to a
        // best-guess path so the indexer can still attempt a lookup.
        resolve_longest_module_prefix(&src_root, &parts)
            .or_else(|| resolve_rust_module_path(&src_root, &parts))
    } else if import_path.starts_with("super::") {
        // Resolve relative to parent module
        let module_path = import_path.strip_prefix("super::").unwrap();
        let parts: Vec<&str> = module_path.split("::").collect();

        // Get parent directory (go up one level)
        let current_dir = if current_path.file_name().unwrap() == "mod.rs" {
            // If current file is mod.rs, go up two levels
            current_path.parent()?.parent()?
        } else {
            // Otherwise, go up one level
            current_path.parent()?
        };

        resolve_longest_module_prefix(current_dir, &parts)
            .or_else(|| resolve_rust_module_path(current_dir, &parts))
    } else if import_path.starts_with("self::") {
        // Resolve relative to current module
        let module_path = import_path.strip_prefix("self::").unwrap();
        let parts: Vec<&str> = module_path.split("::").collect();

        // Get current module directory
        let current_dir = if current_path.file_name().unwrap() == "mod.rs" {
            // If current file is mod.rs, use parent directory
            current_path.parent()?
        } else {
            // Otherwise, use current directory
            current_path.parent()?
        };

        resolve_longest_module_prefix(current_dir, &parts)
            .or_else(|| resolve_rust_module_path(current_dir, &parts))
    } else {
        // Simple module name (e.g., "parser" in "mod parser;")
        // Look for parser.rs or parser/mod.rs in the current directory
        let current_dir = current_path.parent()?;
        let module_file = current_dir.join(format!("{}.rs", import_path));
        let module_dir = current_dir.join(import_path).join("mod.rs");

        if module_file.exists() {
            Some(crate::index_path::slash(&module_file))
        } else if module_dir.exists() {
            Some(crate::index_path::slash(&module_dir))
        } else {
            // Return the most likely candidate even if it doesn't exist
            // The indexer will check if the file is actually in the index
            Some(crate::index_path::slash(&module_file))
        }
    };

    // Convert the resolved absolute path back to a workspace-relative path so it matches
    // the paths stored in the dependency index (see `abs_current` above).
    resolved.map(|path| relativize_to_project_root(&path, project_root))
}

/// Resolve the longest prefix of `parts` that names a real module file under `base_dir`.
///
/// Pops trailing item segments (a type/fn/const/trait is not a module) until a prefix
/// resolves to a file that actually exists. Returns `None` if even the one-segment prefix
/// has no backing file, leaving the caller to fall back to a best guess or cross-crate
/// resolution. Unlike `resolve_rust_module_path`, every returned candidate is checked for
/// existence, so that function's best-guess return is harmless here.
fn resolve_longest_module_prefix(base_dir: &std::path::Path, parts: &[&str]) -> Option<String> {
    let mut k = parts.len();
    while k >= 1 {
        if let Some(path) = resolve_rust_module_path(base_dir, &parts[..k])
            && std::path::Path::new(&path).exists()
        {
            return Some(path);
        }
        k -= 1;
    }
    None
}

/// `path` relative to `project_root` as the index spells it, `/` on every OS
/// ([`crate::index_path::rel_slash`]); with no root, or outside it, the path itself
/// with `/`.
fn relativize_to_project_root(path: &str, project_root: Option<&str>) -> String {
    let path = std::path::Path::new(path);
    match project_root.filter(|r| !r.is_empty()) {
        Some(root) => crate::index_path::rel_slash(std::path::Path::new(root), path),
        None => crate::index_path::slash(path),
    }
}

/// Resolve a Rust module path (list of components) to a file path
///
/// Examples:
/// - `["models"]` → `models.rs` or `models/mod.rs`
/// - `["models", "language"]` → `models/language.rs` or `models/language/mod.rs`
fn resolve_rust_module_path(base_dir: &std::path::Path, parts: &[&str]) -> Option<String> {
    if parts.is_empty() {
        return None;
    }

    // Build the path incrementally
    let mut current_path = base_dir.to_path_buf();

    for (i, part) in parts.iter().enumerate() {
        if i == parts.len() - 1 {
            // Last component - try both .rs file and mod.rs
            let file_path = current_path.join(format!("{}.rs", part));
            let mod_path = current_path.join(part).join("mod.rs");

            log::trace!("Checking Rust module path: {}", file_path.display());
            log::trace!("Checking Rust module path: {}", mod_path.display());

            // Return the first candidate (indexer will validate it exists)
            if file_path.exists() {
                return Some(crate::index_path::slash(&file_path));
            } else if mod_path.exists() {
                return Some(crate::index_path::slash(&mod_path));
            } else {
                // Return most likely candidate even if it doesn't exist
                return Some(crate::index_path::slash(&file_path));
            }
        } else {
            // Intermediate component - must be a directory
            current_path = current_path.join(part);
        }
    }

    None
}

#[cfg(test)]
mod path_resolution_tests {
    use super::*;

    #[test]
    fn test_resolve_crate_import() {
        // crate::models::Language
        let result = resolve_rust_use_to_path(
            "crate::models",
            Some("/home/user/project/src/main.rs"),
            Some("/home/user/project"),
        );

        assert!(result.is_some());
        let path = result.unwrap();
        // Should resolve to src/models.rs or src/models/mod.rs
        assert!(path.contains("models.rs") || path.contains("models/mod.rs"));
    }

    #[test]
    fn test_resolve_super_import() {
        // super::utils from src/commands/index.rs
        let result = resolve_rust_use_to_path(
            "super::utils",
            Some("/home/user/project/src/commands/index.rs"),
            Some("/home/user/project"),
        );

        assert!(result.is_some());
        let path = result.unwrap();
        // Should resolve to src/utils.rs
        assert!(path.contains("src") && path.contains("utils.rs"));
    }

    #[test]
    fn test_resolve_self_import() {
        // self::helper from src/models/mod.rs
        let result = resolve_rust_use_to_path(
            "self::helper",
            Some("/home/user/project/src/models/mod.rs"),
            Some("/home/user/project"),
        );

        assert!(result.is_some());
        let path = result.unwrap();
        // Should resolve to src/models/helper.rs
        assert!(path.contains("models") && path.contains("helper.rs"));
    }

    #[test]
    fn test_resolve_mod_declaration() {
        // mod parser; from src/main.rs
        let result = resolve_rust_use_to_path(
            "parser",
            Some("/home/user/project/src/main.rs"),
            Some("/home/user/project"),
        );

        assert!(result.is_some());
        let path = result.unwrap();
        // Should resolve to src/parser.rs
        assert!(path.contains("parser.rs"));
    }

    #[test]
    fn test_resolve_nested_crate_import() {
        // crate::models::language::Language
        let result = resolve_rust_use_to_path(
            "crate::models::language",
            Some("/home/user/project/src/main.rs"),
            Some("/home/user/project"),
        );

        assert!(result.is_some());
        let path = result.unwrap();
        // Should resolve to src/models/language.rs or src/models/language/mod.rs
        assert!(
            path.contains("models")
                && (path.contains("language.rs") || path.contains("language/mod.rs"))
        );
    }

    #[test]
    fn test_external_import_not_supported() {
        // anyhow::Result (external crate)
        let result = resolve_rust_use_to_path(
            "anyhow::Result",
            Some("/home/user/project/src/main.rs"),
            Some("/home/user/project"),
        );

        // Should return None for external imports
        assert!(result.is_none());
    }

    #[test]
    fn test_stdlib_import_not_supported() {
        // std::collections::HashMap (stdlib)
        let result = resolve_rust_use_to_path(
            "std::collections::HashMap",
            Some("/home/user/project/src/main.rs"),
            Some("/home/user/project"),
        );

        // Should return None for stdlib imports
        assert!(result.is_none());
    }

    #[test]
    fn test_resolve_without_current_file() {
        let result = resolve_rust_use_to_path("crate::models", None, Some("/home/user/project"));

        // Should return None if no current file provided
        assert!(result.is_none());
    }

    // ------------------------------------------------------------------
    // Filesystem-backed tests for trailing-item resolution (P1) and
    // CWD-independence (P2). These build a real temp workspace because the
    // resolver gates candidates on `.exists()`; string-only fixtures (above)
    // cannot exercise the prefix-popping path.
    // ------------------------------------------------------------------

    use std::io::Write;
    use tempfile::TempDir;

    fn write_file(root: &std::path::Path, rel: &str, contents: &str) {
        let path = root.join(rel);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(contents.as_bytes()).unwrap();
    }

    /// Build a single-crate workspace `<tmp>/crates/a` with a few modules.
    fn make_workspace() -> TempDir {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path();
        write_file(root, "crates/a/Cargo.toml", "[package]\nname = \"a\"\n");
        write_file(
            root,
            "crates/a/src/lib.rs",
            "pub mod thing;\npub mod user;\n",
        );
        write_file(root, "crates/a/src/thing.rs", "pub struct Thing;\n");
        write_file(root, "crates/a/src/thing/inner.rs", "pub struct Deep;\n");
        write_file(root, "crates/a/src/user.rs", "use crate::thing::Thing;\n");
        tmp
    }

    #[test]
    fn test_trailing_item_single_module() {
        // crate::thing::Thing  ->  crates/a/src/thing.rs  (Thing is an item, not a module)
        let tmp = make_workspace();
        let root_text = crate::index_path::slash(tmp.path());
        let root = root_text.as_str();
        let result = resolve_rust_use_to_path(
            "crate::thing::Thing",
            Some("crates/a/src/user.rs"), // workspace-RELATIVE, as the indexer passes it
            Some(root),
        );
        assert_eq!(result.as_deref(), Some("crates/a/src/thing.rs"));
    }

    #[test]
    fn test_trailing_item_nested_module() {
        // crate::thing::inner::Deep  ->  crates/a/src/thing/inner.rs
        let tmp = make_workspace();
        let root_text = crate::index_path::slash(tmp.path());
        let root = root_text.as_str();
        let result = resolve_rust_use_to_path(
            "crate::thing::inner::Deep",
            Some("crates/a/src/user.rs"),
            Some(root),
        );
        assert_eq!(result.as_deref(), Some("crates/a/src/thing/inner.rs"));
    }

    #[test]
    fn test_module_only_import_still_resolves() {
        // Regression guard: crate::thing (no trailing item) -> crates/a/src/thing.rs
        let tmp = make_workspace();
        let root_text = crate::index_path::slash(tmp.path());
        let root = root_text.as_str();
        let result =
            resolve_rust_use_to_path("crate::thing", Some("crates/a/src/user.rs"), Some(root));
        assert_eq!(result.as_deref(), Some("crates/a/src/thing.rs"));
    }

    #[test]
    fn test_super_trailing_item() {
        // From crates/a/src/sub/mod.rs, super::thing::Thing -> crates/a/src/thing.rs
        let tmp = make_workspace();
        write_file(
            tmp.path(),
            "crates/a/src/sub/mod.rs",
            "use super::thing::Thing;\n",
        );
        let root_text = crate::index_path::slash(tmp.path());
        let root = root_text.as_str();
        let result = resolve_rust_use_to_path(
            "super::thing::Thing",
            Some("crates/a/src/sub/mod.rs"),
            Some(root),
        );
        assert_eq!(result.as_deref(), Some("crates/a/src/thing.rs"));
    }

    #[test]
    fn test_resolution_is_cwd_independent() {
        // P2: with a relative current_file and an absolute project_root, resolution must
        // not depend on the process CWD. The test process CWD is the repo root, never the
        // temp dir, so a correct result here proves CWD-independence.
        let tmp = make_workspace();
        let root_text = crate::index_path::slash(tmp.path());
        let root = root_text.as_str();
        let result = resolve_rust_use_to_path(
            "crate::thing::Thing",
            Some("crates/a/src/user.rs"),
            Some(root),
        );
        assert_eq!(result.as_deref(), Some("crates/a/src/thing.rs"));
    }
}

// ============================================================================
// Workspace Support
// ============================================================================

/// A Rust crate discovered by scanning for Cargo.toml files.
#[derive(Debug, Clone)]
pub struct RustCrate {
    /// The name code imports it by (`-` in the package name becomes `_`).
    pub name: String,
    pub root_path: std::path::PathBuf,
}

/// Find all Rust crates in the workspace by scanning for Cargo.toml files.
///
/// Only runs if a root Cargo.toml exists (to avoid wasted work on non-Rust projects).
/// Uses the `ignore` crate to respect .gitignore patterns.
pub fn parse_all_rust_crates(root: &std::path::Path) -> anyhow::Result<Vec<RustCrate>> {
    // Gate: only scan if this looks like a Rust project
    if !root.join("Cargo.toml").exists() {
        return Ok(Vec::new());
    }

    let walker = crate::walk_order::walk_builder(root)
        .git_ignore(true)
        .build();
    let mut manifests = Vec::new();
    for entry in walker {
        let entry = entry?;
        if entry.file_name() == "Cargo.toml" {
            manifests.push(entry.path().to_path_buf());
        }
    }
    parse_rust_crates_from(&manifests)
}

/// [`parse_all_rust_crates`] for `Cargo.toml` entries already found (in walk order).
/// The caller applies the root `Cargo.toml` gate.
pub fn parse_rust_crates_from(manifests: &[std::path::PathBuf]) -> anyhow::Result<Vec<RustCrate>> {
    let mut crates = Vec::new();
    for path in manifests {
        let content = std::fs::read_to_string(path)?;
        if let Some(name) = extract_crate_name(&content)
            && let Some(crate_root) = path.parent()
        {
            crates.push(RustCrate {
                // Code names a crate `b-core` as `b_core`
                name: name.replace('-', "_"),
                root_path: crate_root.to_path_buf(),
            });
        }
    }
    Ok(crates)
}

/// Extract the package name from a Cargo.toml file using the `toml` crate.
fn extract_crate_name(content: &str) -> Option<String> {
    let table: toml::Table = content.parse().ok()?;
    table
        .get("package")?
        .get("name")?
        .as_str()
        .map(|s| s.to_string())
}

/// Reclassify an import based on known workspace crates.
///
/// If the import path matches a workspace crate name (e.g., `my_crate` or
/// `my_crate::module`), reclassify it as Internal. Otherwise, fall back to
/// the default Rust import classification.
pub fn reclassify_rust_import(path: &str, crates: &[RustCrate]) -> crate::models::ImportType {
    for krate in crates {
        if path == krate.name || path.starts_with(&format!("{}::", krate.name)) {
            return crate::models::ImportType::Internal;
        }
    }
    classify_rust_import(path)
}

/// Resolve a workspace crate import to a file path.
///
/// Handles imports like `my_crate::config` by finding the matching workspace
/// crate and resolving the module path within its `src/` directory.
pub fn resolve_rust_workspace_path(import_path: &str, crates: &[RustCrate]) -> Option<String> {
    for krate in crates {
        if import_path == krate.name || import_path.starts_with(&format!("{}::", krate.name)) {
            let relative_module = if import_path == krate.name {
                ""
            } else {
                import_path
                    .strip_prefix(&format!("{}::", krate.name))
                    .unwrap_or("")
            };

            let src_root = krate.root_path.join("src");
            let parts: Vec<&str> = if relative_module.is_empty() {
                Vec::new()
            } else {
                relative_module.split("::").collect()
            };

            // The longest module path that is a file (the rest names items in it),
            // else the crate root: `b::thing` is a function in b's lib.rs
            for n in (1..=parts.len()).rev() {
                if let Some(path) = resolve_rust_module_path(&src_root, &parts[..n])
                    && std::path::Path::new(&path).exists()
                {
                    return Some(path);
                }
            }
            for root_file in ["lib.rs", "main.rs"] {
                let path = src_root.join(root_file);
                if path.exists() {
                    return Some(crate::index_path::slash(&path));
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod workspace_tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    fn create_workspace(dir: &std::path::Path) {
        // Root Cargo.toml with workspace
        fs::write(
            dir.join("Cargo.toml"),
            r#"[workspace]
members = ["crate_a", "crate_b"]
"#,
        )
        .unwrap();

        // crate_a
        let crate_a = dir.join("crate_a");
        fs::create_dir_all(crate_a.join("src")).unwrap();
        fs::write(
            crate_a.join("Cargo.toml"),
            r#"[package]
name = "crate_a"
version = "0.1.0"
"#,
        )
        .unwrap();
        fs::write(crate_a.join("src/lib.rs"), "pub mod config;").unwrap();
        fs::write(crate_a.join("src/config.rs"), "pub struct Config;").unwrap();

        // crate_b with inline table syntax
        let crate_b = dir.join("crate_b");
        fs::create_dir_all(crate_b.join("src")).unwrap();
        fs::write(
            crate_b.join("Cargo.toml"),
            r#"[package]
name = "crate_b" # a comment
version = "0.1.0"
"#,
        )
        .unwrap();
        fs::write(crate_b.join("src/lib.rs"), "").unwrap();
    }

    #[test]
    fn test_extract_crate_name_standard() {
        let toml = r#"[package]
name = "my_crate"
version = "0.1.0"
"#;
        assert_eq!(extract_crate_name(toml), Some("my_crate".to_string()));
    }

    #[test]
    fn test_extract_crate_name_inline_table() {
        // The toml crate handles this correctly
        let toml = r#"[package]
name = "inline_crate"
version = "0.1.0"
edition = "2021"
"#;
        assert_eq!(extract_crate_name(toml), Some("inline_crate".to_string()));
    }

    #[test]
    fn test_extract_crate_name_with_comment() {
        let toml = r#"[package]
name = "commented_crate" # my crate
version = "0.1.0"
"#;
        assert_eq!(
            extract_crate_name(toml),
            Some("commented_crate".to_string())
        );
    }

    #[test]
    fn test_extract_crate_name_no_package() {
        let toml = r#"[workspace]
members = ["crate_a"]
"#;
        assert_eq!(extract_crate_name(toml), None);
    }

    #[test]
    fn test_parse_all_rust_crates() {
        let dir = TempDir::new().unwrap();
        create_workspace(dir.path());

        let crates = parse_all_rust_crates(dir.path()).unwrap();
        assert_eq!(crates.len(), 2);

        let names: Vec<&str> = crates.iter().map(|c| c.name.as_str()).collect();
        assert!(names.contains(&"crate_a"));
        assert!(names.contains(&"crate_b"));
    }

    #[test]
    fn test_parse_all_rust_crates_non_rust_project() {
        let dir = TempDir::new().unwrap();
        // No Cargo.toml -> should return empty
        let crates = parse_all_rust_crates(dir.path()).unwrap();
        assert!(crates.is_empty());
    }

    #[test]
    fn test_reclassify_rust_import_workspace_crate() {
        let crates = vec![RustCrate {
            name: "crate_a".to_string(),
            root_path: std::path::PathBuf::from("/workspace/crate_a"),
        }];

        assert!(matches!(
            reclassify_rust_import("crate_a", &crates),
            crate::models::ImportType::Internal
        ));
        assert!(matches!(
            reclassify_rust_import("crate_a::config", &crates),
            crate::models::ImportType::Internal
        ));
        // External crate should stay External
        assert!(matches!(
            reclassify_rust_import("serde::Serialize", &crates),
            crate::models::ImportType::External
        ));
    }

    #[test]
    fn test_resolve_rust_workspace_path() {
        let dir = TempDir::new().unwrap();
        create_workspace(dir.path());

        let crates = parse_all_rust_crates(dir.path()).unwrap();

        // Bare crate import -> lib.rs
        let result = resolve_rust_workspace_path("crate_a", &crates);
        assert!(result.is_some());
        assert!(result.unwrap().ends_with("lib.rs"));

        // Module import -> config.rs
        let result = resolve_rust_workspace_path("crate_a::config", &crates);
        assert!(result.is_some());
        assert!(result.unwrap().ends_with("config.rs"));

        // Item import -> resolves to the module file
        let result = resolve_rust_workspace_path("crate_a::config::Config", &crates);
        assert!(result.is_some());
        assert!(result.unwrap().ends_with("config.rs"));

        // Unknown crate -> None
        let result = resolve_rust_workspace_path("unknown_crate::foo", &crates);
        assert!(result.is_none());
    }
}
