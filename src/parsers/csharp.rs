//! C# language parser using Tree-sitter
//!
//! Extracts symbols from C# source code:
//! - Classes (regular, abstract, sealed, partial, static)
//! - Interfaces
//! - Structs
//! - Enums
//! - Delegates
//! - Records (C# 9+)
//! - Methods (with class scope, visibility)
//! - Properties (class/struct/record members)
//! - Events (class/struct/interface members)
//! - Indexers (this[] accessor)
//! - Local variables (inside methods)
//! - Namespaces
//! - Constructors

use crate::bind::up::{Climb, ParseIndexed};
use crate::models::{Language, SearchResult, Span, SymbolKind};
use anyhow::{Context, Result};
use tree_sitter::Parser;

/// Parse C# source code and extract symbols
pub fn parse(path: &str, source: &str) -> Result<Vec<SearchResult>> {
    let mut parser = Parser::new();
    let language = tree_sitter_c_sharp::LANGUAGE;

    parser
        .set_language(&language.into())
        .context("Failed to set C# language")?;

    let tree = parser
        .parse_indexed(source)
        .context("Failed to parse C# source")?;

    let root_node = tree.root_node();
    let table = SYMBOL_QUERIES.run(&language.into(), &root_node, source)?;

    let mut symbols = Vec::new();

    // Extract different types of symbols using Tree-sitter queries
    symbols.extend(extract_namespaces(source, &table)?);
    symbols.extend(extract_classes(source, &table)?);
    symbols.extend(extract_interfaces(source, &table)?);
    symbols.extend(extract_structs(source, &table)?);
    symbols.extend(extract_enums(source, &table)?);
    symbols.extend(extract_records(source, &table)?);
    symbols.extend(extract_delegates(source, &table)?);
    symbols.extend(extract_attributes(source, &table)?);
    symbols.extend(extract_methods(source, &table)?);
    symbols.extend(extract_properties(source, &table)?);
    symbols.extend(extract_events(source, &table)?);
    symbols.extend(extract_indexers(source, &table)?);
    symbols.extend(extract_local_variables(source, &table)?);

    // Add file path to all symbols
    for symbol in &mut symbols {
        symbol.path = path.to_string();
        symbol.lang = Language::CSharp;
    }

    Ok(symbols)
}

/// Extract namespace declarations
fn extract_namespaces(
    source: &str,
    table: &crate::parsers::MatchTable<'_>,
) -> Result<Vec<SearchResult>> {
    extract_symbols(source, table, 0, SymbolKind::Namespace, None)
}

/// Extract class declarations
fn extract_classes(
    source: &str,
    table: &crate::parsers::MatchTable<'_>,
) -> Result<Vec<SearchResult>> {
    extract_symbols(source, table, 1, SymbolKind::Class, None)
}

/// Extract interface declarations
fn extract_interfaces(
    source: &str,
    table: &crate::parsers::MatchTable<'_>,
) -> Result<Vec<SearchResult>> {
    extract_symbols(source, table, 2, SymbolKind::Interface, None)
}

/// Extract struct declarations
fn extract_structs(
    source: &str,
    table: &crate::parsers::MatchTable<'_>,
) -> Result<Vec<SearchResult>> {
    extract_symbols(source, table, 3, SymbolKind::Struct, None)
}

/// Extract enum declarations
fn extract_enums(
    source: &str,
    table: &crate::parsers::MatchTable<'_>,
) -> Result<Vec<SearchResult>> {
    extract_symbols(source, table, 4, SymbolKind::Enum, None)
}

/// Extract record declarations (C# 9+)
fn extract_records(
    source: &str,
    table: &crate::parsers::MatchTable<'_>,
) -> Result<Vec<SearchResult>> {
    extract_symbols(source, table, 5, SymbolKind::Type, None)
}

/// Extract delegate declarations
fn extract_delegates(
    source: &str,
    table: &crate::parsers::MatchTable<'_>,
) -> Result<Vec<SearchResult>> {
    extract_symbols(source, table, 6, SymbolKind::Type, None)
}

/// Extract attributes: BOTH definitions and uses
/// Definitions: class TestAttribute : Attribute { ... }
/// Uses: [Test] public void TestMethod() { ... }
fn extract_attributes(
    source: &str,
    table: &crate::parsers::MatchTable<'_>,
) -> Result<Vec<SearchResult>> {
    let mut symbols = Vec::new();

    // Part 1: Extract attribute class DEFINITIONS

    let def_query = table.query();
    let matches = table.sub(8);

    for match_ in matches {
        let mut name = None;
        let mut full_node = None;

        for capture in &match_.captures {
            let capture_name: &str = def_query.capture_names()[capture.index as usize];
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
                "class" => {
                    full_node = Some(capture.node);
                }
                _ => {}
            }
        }

        // Extract classes that end with "Attribute" suffix (C# naming convention)
        // or that have Attribute in their base_list
        if let (Some(name), Some(node)) = (name, full_node) {
            let mut is_attribute = name.ends_with("Attribute");

            // Also check if the class inherits from Attribute
            if !is_attribute {
                // Check base_list for inheritance
                for i in 0..node.child_count() {
                    if let Some(child) = node.child(i as u32)
                        && child.kind() == "base_list"
                    {
                        let base_text = child.utf8_text(source.as_bytes()).unwrap_or("");
                        if base_text.contains("Attribute") {
                            is_attribute = true;
                            break;
                        }
                    }
                }
            }

            if is_attribute {
                let span = node_to_span(&node);
                let preview = extract_preview(source, &node);

                symbols.push(SearchResult::new(
                    String::new(),
                    Language::CSharp,
                    SymbolKind::Attribute,
                    Some(name),
                    span,
                    None,
                    preview,
                ));
            }
        }
    }

    // Part 2: Extract attribute USES ([Test], [Obsolete], etc.)

    symbols.extend(extract_symbols(
        source,
        table,
        7,
        SymbolKind::Attribute,
        None,
    )?);

    Ok(symbols)
}

/// Extract method declarations from classes, structs, and interfaces
fn extract_methods(
    source: &str,
    table: &crate::parsers::MatchTable<'_>,
) -> Result<Vec<SearchResult>> {
    let query = table.query();
    let matches = table.sub(9);

    let mut symbols = Vec::new();

    for match_ in matches {
        let mut scope_name = None;
        let mut scope_type = None;
        let mut method_name = None;
        let mut method_node = None;

        for capture in &match_.captures {
            let capture_name: &str = query.capture_names()[capture.index as usize];
            match capture_name {
                "class_name" => {
                    scope_name = Some(
                        capture
                            .node
                            .utf8_text(source.as_bytes())
                            .unwrap_or("")
                            .to_string(),
                    );
                    scope_type = Some("class");
                }
                "struct_name" => {
                    scope_name = Some(
                        capture
                            .node
                            .utf8_text(source.as_bytes())
                            .unwrap_or("")
                            .to_string(),
                    );
                    scope_type = Some("struct");
                }
                "interface_name" => {
                    scope_name = Some(
                        capture
                            .node
                            .utf8_text(source.as_bytes())
                            .unwrap_or("")
                            .to_string(),
                    );
                    scope_type = Some("interface");
                }
                "record_name" => {
                    scope_name = Some(
                        capture
                            .node
                            .utf8_text(source.as_bytes())
                            .unwrap_or("")
                            .to_string(),
                    );
                    scope_type = Some("record");
                }
                "method_name" => {
                    method_name = Some(
                        capture
                            .node
                            .utf8_text(source.as_bytes())
                            .unwrap_or("")
                            .to_string(),
                    );
                    // Find the parent method_declaration node
                    let mut current = capture.node;
                    while let Some(parent) = current.up() {
                        if parent.kind() == "method_declaration" {
                            method_node = Some(parent);
                            break;
                        }
                        current = parent;
                    }
                }
                _ => {}
            }
        }

        if let (Some(scope_name), Some(scope_type), Some(method_name), Some(node)) =
            (scope_name, scope_type, method_name, method_node)
        {
            let scope = format!("{} {}", scope_type, scope_name);
            let span = node_to_span(&node);
            let preview = extract_preview(source, &node);

            symbols.push(SearchResult::new(
                String::new(),
                Language::CSharp,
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

/// Extract property declarations
fn extract_properties(
    source: &str,
    table: &crate::parsers::MatchTable<'_>,
) -> Result<Vec<SearchResult>> {
    let query = table.query();
    let matches = table.sub(10);

    let mut symbols = Vec::new();

    for match_ in matches {
        let mut scope_name = None;
        let mut scope_type = None;
        let mut property_name = None;
        let mut property_node = None;

        for capture in &match_.captures {
            let capture_name: &str = query.capture_names()[capture.index as usize];
            match capture_name {
                "class_name" => {
                    scope_name = Some(
                        capture
                            .node
                            .utf8_text(source.as_bytes())
                            .unwrap_or("")
                            .to_string(),
                    );
                    scope_type = Some("class");
                }
                "struct_name" => {
                    scope_name = Some(
                        capture
                            .node
                            .utf8_text(source.as_bytes())
                            .unwrap_or("")
                            .to_string(),
                    );
                    scope_type = Some("struct");
                }
                "interface_name" => {
                    scope_name = Some(
                        capture
                            .node
                            .utf8_text(source.as_bytes())
                            .unwrap_or("")
                            .to_string(),
                    );
                    scope_type = Some("interface");
                }
                "record_name" => {
                    scope_name = Some(
                        capture
                            .node
                            .utf8_text(source.as_bytes())
                            .unwrap_or("")
                            .to_string(),
                    );
                    scope_type = Some("record");
                }
                "property_name" => {
                    property_name = Some(
                        capture
                            .node
                            .utf8_text(source.as_bytes())
                            .unwrap_or("")
                            .to_string(),
                    );
                    // Find the parent property_declaration node
                    let mut current = capture.node;
                    while let Some(parent) = current.up() {
                        if parent.kind() == "property_declaration" {
                            property_node = Some(parent);
                            break;
                        }
                        current = parent;
                    }
                }
                _ => {}
            }
        }

        if let (Some(scope_name), Some(scope_type), Some(property_name), Some(node)) =
            (scope_name, scope_type, property_name, property_node)
        {
            let scope = format!("{} {}", scope_type, scope_name);
            let span = node_to_span(&node);
            let preview = extract_preview(source, &node);

            symbols.push(SearchResult::new(
                String::new(),
                Language::CSharp,
                SymbolKind::Variable,
                Some(property_name),
                span,
                Some(scope),
                preview,
            ));
        }
    }

    Ok(symbols)
}

/// Extract event declarations from classes, structs, and interfaces
fn extract_events(
    source: &str,
    table: &crate::parsers::MatchTable<'_>,
) -> Result<Vec<SearchResult>> {
    let query = table.query();
    let matches = table.sub(11);

    let mut symbols = Vec::new();

    for match_ in matches {
        let mut scope_name = None;
        let mut scope_type = None;
        let mut event_name = None;
        let mut event_node = None;

        for capture in &match_.captures {
            let capture_name: &str = query.capture_names()[capture.index as usize];
            match capture_name {
                "class_name" => {
                    scope_name = Some(
                        capture
                            .node
                            .utf8_text(source.as_bytes())
                            .unwrap_or("")
                            .to_string(),
                    );
                    scope_type = Some("class");
                }
                "struct_name" => {
                    scope_name = Some(
                        capture
                            .node
                            .utf8_text(source.as_bytes())
                            .unwrap_or("")
                            .to_string(),
                    );
                    scope_type = Some("struct");
                }
                "interface_name" => {
                    scope_name = Some(
                        capture
                            .node
                            .utf8_text(source.as_bytes())
                            .unwrap_or("")
                            .to_string(),
                    );
                    scope_type = Some("interface");
                }
                "event_name" => {
                    event_name = Some(
                        capture
                            .node
                            .utf8_text(source.as_bytes())
                            .unwrap_or("")
                            .to_string(),
                    );
                    // Find the parent event_field_declaration node
                    let mut current = capture.node;
                    while let Some(parent) = current.up() {
                        if parent.kind() == "event_field_declaration" {
                            event_node = Some(parent);
                            break;
                        }
                        current = parent;
                    }
                }
                _ => {}
            }
        }

        if let (Some(scope_name), Some(scope_type), Some(event_name), Some(node)) =
            (scope_name, scope_type, event_name, event_node)
        {
            let scope = format!("{} {}", scope_type, scope_name);
            let span = node_to_span(&node);
            let preview = extract_preview(source, &node);

            symbols.push(SearchResult::new(
                String::new(),
                Language::CSharp,
                SymbolKind::Event,
                Some(event_name),
                span,
                Some(scope),
                preview,
            ));
        }
    }

    Ok(symbols)
}

/// Extract indexer declarations from classes and structs
fn extract_indexers(
    source: &str,
    table: &crate::parsers::MatchTable<'_>,
) -> Result<Vec<SearchResult>> {
    let query = table.query();
    let matches = table.sub(12);

    let mut symbols = Vec::new();

    for match_ in matches {
        let mut scope_name = None;
        let mut scope_type = None;
        let mut indexer_node = None;

        for capture in &match_.captures {
            let capture_name: &str = query.capture_names()[capture.index as usize];
            match capture_name {
                "class_name" => {
                    scope_name = Some(
                        capture
                            .node
                            .utf8_text(source.as_bytes())
                            .unwrap_or("")
                            .to_string(),
                    );
                    scope_type = Some("class");
                }
                "struct_name" => {
                    scope_name = Some(
                        capture
                            .node
                            .utf8_text(source.as_bytes())
                            .unwrap_or("")
                            .to_string(),
                    );
                    scope_type = Some("struct");
                }
                "indexer_name" => {
                    indexer_node = Some(capture.node);
                }
                _ => {}
            }
        }

        if let (Some(scope_name), Some(scope_type), Some(node)) =
            (scope_name, scope_type, indexer_node)
        {
            let scope = format!("{} {}", scope_type, scope_name);
            let span = node_to_span(&node);
            let preview = extract_preview(source, &node);

            // Use "this[]" as the indexer name (C# convention)
            symbols.push(SearchResult::new(
                String::new(),
                Language::CSharp,
                SymbolKind::Property,
                Some("this[]".to_string()),
                span,
                Some(scope),
                preview,
            ));
        }
    }

    Ok(symbols)
}

/// Extract local variable declarations inside methods
fn extract_local_variables(
    source: &str,
    table: &crate::parsers::MatchTable<'_>,
) -> Result<Vec<SearchResult>> {
    extract_symbols(source, table, 13, SymbolKind::Variable, None)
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
                Language::CSharp,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_class() {
        let source = r#"
public class User
{
    private string name;
    private int age;
}
        "#;

        let symbols = parse("test.cs", source).unwrap();

        let class_symbols: Vec<_> = symbols
            .iter()
            .filter(|s| matches!(s.kind, SymbolKind::Class))
            .collect();

        assert_eq!(class_symbols.len(), 1);
        assert_eq!(class_symbols[0].symbol.as_deref(), Some("User"));
    }

    #[test]
    fn test_parse_namespace() {
        let source = r#"
namespace MyApp.Models
{
    public class User { }
}
        "#;

        let symbols = parse("test.cs", source).unwrap();

        let namespace_symbols: Vec<_> = symbols
            .iter()
            .filter(|s| matches!(s.kind, SymbolKind::Namespace))
            .collect();

        assert!(!namespace_symbols.is_empty());
    }

    #[test]
    fn test_parse_file_scoped_namespace() {
        let source = r#"
namespace MyApp.Models;

public class User { }
        "#;

        let symbols = parse("test.cs", source).unwrap();

        let namespace_symbols: Vec<_> = symbols
            .iter()
            .filter(|s| matches!(s.kind, SymbolKind::Namespace))
            .collect();

        assert!(!namespace_symbols.is_empty());
    }

    #[test]
    fn test_parse_interface() {
        let source = r#"
public interface IRepository
{
    void Save();
    void Delete();
}
        "#;

        let symbols = parse("test.cs", source).unwrap();

        let interface_symbols: Vec<_> = symbols
            .iter()
            .filter(|s| matches!(s.kind, SymbolKind::Interface))
            .collect();

        assert_eq!(interface_symbols.len(), 1);
        assert_eq!(interface_symbols[0].symbol.as_deref(), Some("IRepository"));
    }

    #[test]
    fn test_parse_struct() {
        let source = r#"
public struct Point
{
    public int X;
    public int Y;
}
        "#;

        let symbols = parse("test.cs", source).unwrap();

        let struct_symbols: Vec<_> = symbols
            .iter()
            .filter(|s| matches!(s.kind, SymbolKind::Struct))
            .collect();

        assert_eq!(struct_symbols.len(), 1);
        assert_eq!(struct_symbols[0].symbol.as_deref(), Some("Point"));
    }

    #[test]
    fn test_parse_enum() {
        let source = r#"
public enum Status
{
    Active,
    Inactive,
    Pending
}
        "#;

        let symbols = parse("test.cs", source).unwrap();

        let enum_symbols: Vec<_> = symbols
            .iter()
            .filter(|s| matches!(s.kind, SymbolKind::Enum))
            .collect();

        assert_eq!(enum_symbols.len(), 1);
        assert_eq!(enum_symbols[0].symbol.as_deref(), Some("Status"));
    }

    #[test]
    fn test_parse_record() {
        let source = r#"
public record Person(string FirstName, string LastName);
        "#;

        let symbols = parse("test.cs", source).unwrap();

        let record_symbols: Vec<_> = symbols
            .iter()
            .filter(|s| matches!(s.kind, SymbolKind::Type))
            .filter(|s| s.symbol.as_deref() == Some("Person"))
            .collect();

        assert_eq!(record_symbols.len(), 1);
    }

    #[test]
    fn test_parse_methods() {
        let source = r#"
public class Calculator
{
    public int Add(int a, int b)
    {
        return a + b;
    }

    public int Subtract(int a, int b)
    {
        return a - b;
    }
}
        "#;

        let symbols = parse("test.cs", source).unwrap();

        let method_symbols: Vec<_> = symbols
            .iter()
            .filter(|s| matches!(s.kind, SymbolKind::Method))
            .collect();

        assert_eq!(method_symbols.len(), 2);
        assert!(
            method_symbols
                .iter()
                .any(|s| s.symbol.as_deref() == Some("Add"))
        );
        assert!(
            method_symbols
                .iter()
                .any(|s| s.symbol.as_deref() == Some("Subtract"))
        );

        // Check scope
        for _method in method_symbols {
            // Removed: scope field no longer exists: assert_eq!(method.scope.as_ref().unwrap(), "class Calculator");
        }
    }

    #[test]
    fn test_parse_properties() {
        let source = r#"
public class User
{
    public string Name { get; set; }
    public int Age { get; set; }
    public string Email { get; init; }
}
        "#;

        let symbols = parse("test.cs", source).unwrap();

        let property_symbols: Vec<_> = symbols
            .iter()
            .filter(|s| matches!(s.kind, SymbolKind::Variable))
            .collect();

        assert_eq!(property_symbols.len(), 3);
        assert!(
            property_symbols
                .iter()
                .any(|s| s.symbol.as_deref() == Some("Name"))
        );
        assert!(
            property_symbols
                .iter()
                .any(|s| s.symbol.as_deref() == Some("Age"))
        );
        assert!(
            property_symbols
                .iter()
                .any(|s| s.symbol.as_deref() == Some("Email"))
        );
    }

    #[test]
    fn test_parse_delegate() {
        let source = r#"
public delegate void EventHandler(object sender, EventArgs e);
        "#;

        let symbols = parse("test.cs", source).unwrap();

        let delegate_symbols: Vec<_> = symbols
            .iter()
            .filter(|s| matches!(s.kind, SymbolKind::Type))
            .filter(|s| s.symbol.as_deref() == Some("EventHandler"))
            .collect();

        assert_eq!(delegate_symbols.len(), 1);
    }

    #[test]
    fn test_parse_mixed_symbols() {
        let source = r#"
namespace MyApp
{
    public interface IService
    {
        void Execute();
    }

    public class Service : IService
    {
        public void Execute()
        {
            // Implementation
        }
    }

    public enum Priority
    {
        Low, Medium, High
    }
}
        "#;

        let symbols = parse("test.cs", source).unwrap();

        // Should find: namespace, interface, class, enum, method
        assert!(symbols.len() >= 5);

        let kinds: Vec<&SymbolKind> = symbols.iter().map(|s| &s.kind).collect();
        assert!(kinds.contains(&&SymbolKind::Namespace));
        assert!(kinds.contains(&&SymbolKind::Interface));
        assert!(kinds.contains(&&SymbolKind::Class));
        assert!(kinds.contains(&&SymbolKind::Enum));
        assert!(kinds.contains(&&SymbolKind::Method));
    }

    #[test]
    fn test_local_variables_included() {
        let source = r#"
public class Calculator
{
    public int Multiplier { get; set; } = 2;

    public int Compute(int input)
    {
        int localVar = input * Multiplier;
        var result = localVar + 10;
        return result;
    }
}

public class Helper
{
    public static string Format()
    {
        string message = "Hello";
        var count = 5;
        return message;
    }
}
        "#;

        let symbols = parse("test.cs", source).unwrap();

        // Filter to just variables
        let variables: Vec<_> = symbols
            .iter()
            .filter(|s| matches!(s.kind, SymbolKind::Variable))
            .collect();

        // Check that local variables are captured
        assert!(
            variables
                .iter()
                .any(|v| v.symbol.as_deref() == Some("localVar"))
        );
        assert!(
            variables
                .iter()
                .any(|v| v.symbol.as_deref() == Some("result"))
        );
        assert!(
            variables
                .iter()
                .any(|v| v.symbol.as_deref() == Some("message"))
        );
        assert!(
            variables
                .iter()
                .any(|v| v.symbol.as_deref() == Some("count"))
        );

        // Check that class property is also captured
        assert!(
            variables
                .iter()
                .any(|v| v.symbol.as_deref() == Some("Multiplier"))
        );

        // Verify that local variables have no scope
        let local_vars: Vec<_> = variables
            .iter()
            .filter(|v| {
                v.symbol.as_deref() == Some("localVar")
                    || v.symbol.as_deref() == Some("result")
                    || v.symbol.as_deref() == Some("message")
                    || v.symbol.as_deref() == Some("count")
            })
            .collect();

        for _var in local_vars {
            // Removed: scope field no longer exists: assert_eq!(var.scope, None);
        }

        // Verify that class property has scope
        let _property = variables
            .iter()
            .find(|v| v.symbol.as_deref() == Some("Multiplier"))
            .unwrap();
        // Removed: scope field no longer exists: assert_eq!(property.scope.as_ref().unwrap(), "class Calculator");
    }

    #[test]
    fn test_parse_events() {
        let source = r#"
public class Button
{
    public event EventHandler Click;
    public event Action Hover;
}

public interface INotifier
{
    event EventHandler<string> Notify;
}
        "#;

        let symbols = parse("test.cs", source).unwrap();

        let event_symbols: Vec<_> = symbols
            .iter()
            .filter(|s| matches!(s.kind, SymbolKind::Event))
            .collect();

        assert_eq!(event_symbols.len(), 3);
        assert!(
            event_symbols
                .iter()
                .any(|s| s.symbol.as_deref() == Some("Click"))
        );
        assert!(
            event_symbols
                .iter()
                .any(|s| s.symbol.as_deref() == Some("Hover"))
        );
        assert!(
            event_symbols
                .iter()
                .any(|s| s.symbol.as_deref() == Some("Notify"))
        );

        // Check scope
        let _click_event = event_symbols
            .iter()
            .find(|s| s.symbol.as_deref() == Some("Click"))
            .unwrap();
        // Removed: scope field no longer exists: assert_eq!(click_event.scope.as_ref().unwrap(), "class Button");

        let _notify_event = event_symbols
            .iter()
            .find(|s| s.symbol.as_deref() == Some("Notify"))
            .unwrap();
        // Removed: scope field no longer exists: assert_eq!(notify_event.scope.as_ref().unwrap(), "interface INotifier");
    }

    #[test]
    fn test_parse_indexers() {
        let source = r#"
public class StringCollection
{
    private string[] items = new string[100];

    public string this[int index]
    {
        get { return items[index]; }
        set { items[index] = value; }
    }
}

public struct Matrix
{
    public int this[int row, int col]
    {
        get { return 0; }
        set { }
    }
}
        "#;

        let symbols = parse("test.cs", source).unwrap();

        let indexer_symbols: Vec<_> = symbols
            .iter()
            .filter(|s| matches!(s.kind, SymbolKind::Property))
            .filter(|s| s.symbol.as_deref() == Some("this[]"))
            .collect();

        assert_eq!(indexer_symbols.len(), 2);

        // Note: scope field was removed from SearchResult for token optimization
        // Indexers are identified by SymbolKind::Property with symbol name "this[]"
    }

    #[test]
    fn test_parse_attribute_class() {
        let source = r#"
using System;

// Attribute with naming convention (ends with "Attribute")
public class TestAttribute : Attribute
{
    public string Name { get; set; }
    public TestAttribute(string name) { Name = name; }
}

// Attribute without suffix but inherits from Attribute
public class Obsolete : Attribute
{
    public string Message { get; set; }
}

// Not an attribute (regular class without "Attribute" suffix)
public class RegularClass
{
    public void DoSomething() { }
}

// Attribute with only suffix (no explicit inheritance)
public class CustomAttribute
{
    public int Value { get; set; }
}
        "#;

        let symbols = parse("test.cs", source).unwrap();

        let attribute_symbols: Vec<_> = symbols
            .iter()
            .filter(|s| matches!(s.kind, SymbolKind::Attribute))
            .collect();

        // Should find TestAttribute, Obsolete, and CustomAttribute
        assert_eq!(attribute_symbols.len(), 3);
        assert!(
            attribute_symbols
                .iter()
                .any(|s| s.symbol.as_deref() == Some("TestAttribute"))
        );
        assert!(
            attribute_symbols
                .iter()
                .any(|s| s.symbol.as_deref() == Some("Obsolete"))
        );
        assert!(
            attribute_symbols
                .iter()
                .any(|s| s.symbol.as_deref() == Some("CustomAttribute"))
        );

        // Should NOT find RegularClass
        assert!(
            !attribute_symbols
                .iter()
                .any(|s| s.symbol.as_deref() == Some("RegularClass"))
        );
    }

    #[test]
    fn test_parse_attribute_uses() {
        let source = r#"
using System;

public class TestAttribute : Attribute { }
public class ObsoleteAttribute : Attribute { }

[Test]
public class TestClass
{
    [Test]
    public void TestMethod1()
    {
        // Test code
    }

    [Test]
    [Obsolete]
    public void TestMethod2()
    {
        // Another test
    }
}

[Obsolete]
public class LegacyClass
{
    [Test]
    public void OldTest()
    {
        // Legacy test
    }
}
        "#;

        let symbols = parse("test.cs", source).unwrap();

        let attribute_symbols: Vec<_> = symbols
            .iter()
            .filter(|s| matches!(s.kind, SymbolKind::Attribute))
            .collect();

        // Should find attribute class definitions (TestAttribute, ObsoleteAttribute)
        // AND attribute uses (Test appears 4 times, Obsolete appears 2 times)
        // Total expected: 2 definitions + 6 uses = 8
        assert!(attribute_symbols.len() >= 6);

        // Count specific attribute uses
        let test_count = attribute_symbols
            .iter()
            .filter(|s| {
                let symbol = s.symbol.as_deref().unwrap_or("");
                symbol == "Test" || symbol == "TestAttribute"
            })
            .count();

        let obsolete_count = attribute_symbols
            .iter()
            .filter(|s| {
                let symbol = s.symbol.as_deref().unwrap_or("");
                symbol == "Obsolete" || symbol == "ObsoleteAttribute"
            })
            .count();

        // Should find Test/TestAttribute at least 4 times (1 definition + 4 uses)
        assert!(test_count >= 4);

        // Should find Obsolete/ObsoleteAttribute at least 3 times (1 definition + 2 uses)
        assert!(obsolete_count >= 3);
    }

    #[test]
    fn test_extract_csharp_usings() {
        let source = r#"
            using System;
            using System.Collections.Generic;
            using System.Linq;
            using Microsoft.AspNetCore.Mvc;

            namespace MyApp.Controllers
            {
                public class HomeController : Controller
                {
                    public IActionResult Index()
                    {
                        return View();
                    }
                }
            }
        "#;

        use crate::parsers::DependencyExtractor;

        let deps = CSharpDependencyExtractor::extract_dependencies(source).unwrap();

        assert_eq!(deps.len(), 4, "Should extract 4 using directives");
        assert!(deps.iter().any(|d| d.imported_path == "System"));
        assert!(
            deps.iter()
                .any(|d| d.imported_path == "System.Collections.Generic")
        );
        assert!(deps.iter().any(|d| d.imported_path == "System.Linq"));
        assert!(
            deps.iter()
                .any(|d| d.imported_path == "Microsoft.AspNetCore.Mvc")
        );

        for dep in &deps {
            assert!(
                matches!(dep.import_type, ImportType::Stdlib),
                "System and Microsoft namespaces should be classified as Stdlib"
            );
        }
    }
}

// ============================================================================
// Dependency Extraction
// ============================================================================

use crate::models::ImportType;
use crate::parsers::{DependencyExtractor, ImportInfo};

const SYMQ_0: &str = r#"
        (namespace_declaration
            name: (_) @name) @namespace

        (file_scoped_namespace_declaration
            name: (_) @name) @namespace
    "#;
const SYMQ_1: &str = r#"
        (class_declaration
            name: (identifier) @name) @class
    "#;
const SYMQ_2: &str = r#"
        (interface_declaration
            name: (identifier) @name) @interface
    "#;
const SYMQ_3: &str = r#"
        (struct_declaration
            name: (identifier) @name) @struct
    "#;
const SYMQ_4: &str = r#"
        (enum_declaration
            name: (identifier) @name) @enum
    "#;
const SYMQ_5: &str = r#"
        (record_declaration
            name: (identifier) @name) @record
    "#;
const SYMQ_6: &str = r#"
        (delegate_declaration
            name: (identifier) @name) @delegate
    "#;
const SYMQ_7: &str = r#"
        (attribute_list
            (attribute
                name: (_) @name)) @attr
    "#;
const SYMQ_8: &str = r#"
        (class_declaration
            name: (identifier) @name) @class
    "#;
const SYMQ_9: &str = r#"
        (class_declaration
            name: (identifier) @class_name
            body: (declaration_list
                (method_declaration
                    name: (identifier) @method_name))) @class

        (struct_declaration
            name: (identifier) @struct_name
            body: (declaration_list
                (method_declaration
                    name: (identifier) @method_name))) @struct

        (interface_declaration
            name: (identifier) @interface_name
            body: (declaration_list
                (method_declaration
                    name: (identifier) @method_name))) @interface

        (record_declaration
            name: (identifier) @record_name
            body: (declaration_list
                (method_declaration
                    name: (identifier) @method_name))) @record
    "#;
const SYMQ_10: &str = r#"
        (class_declaration
            name: (identifier) @class_name
            body: (declaration_list
                (property_declaration
                    name: (identifier) @property_name))) @class

        (struct_declaration
            name: (identifier) @struct_name
            body: (declaration_list
                (property_declaration
                    name: (identifier) @property_name))) @struct

        (interface_declaration
            name: (identifier) @interface_name
            body: (declaration_list
                (property_declaration
                    name: (identifier) @property_name))) @interface

        (record_declaration
            name: (identifier) @record_name
            body: (declaration_list
                (property_declaration
                    name: (identifier) @property_name))) @record
    "#;
const SYMQ_11: &str = r#"
        (class_declaration
            name: (identifier) @class_name
            body: (declaration_list
                (event_field_declaration
                    (variable_declaration
                        (variable_declarator
                            (identifier) @event_name))))) @class

        (struct_declaration
            name: (identifier) @struct_name
            body: (declaration_list
                (event_field_declaration
                    (variable_declaration
                        (variable_declarator
                            (identifier) @event_name))))) @struct

        (interface_declaration
            name: (identifier) @interface_name
            body: (declaration_list
                (event_field_declaration
                    (variable_declaration
                        (variable_declarator
                            (identifier) @event_name))))) @interface
    "#;
const SYMQ_12: &str = r#"
        (class_declaration
            name: (identifier) @class_name
            body: (declaration_list
                (indexer_declaration) @indexer_name)) @class

        (struct_declaration
            name: (identifier) @struct_name
            body: (declaration_list
                (indexer_declaration) @indexer_name)) @struct
    "#;
const SYMQ_13: &str = r#"
        (local_declaration_statement
            (variable_declaration
                (variable_declarator
                    (identifier) @name))) @var
    "#;

/// Every symbol query of this module, run as ONE query per file (see
/// `crate::parsers::LanguageQueries`).
static SYMBOL_QUERIES: crate::parsers::LanguageQueries = crate::parsers::LanguageQueries::new(&[
    SYMQ_0, SYMQ_1, SYMQ_2, SYMQ_3, SYMQ_4, SYMQ_5, SYMQ_6, SYMQ_7, SYMQ_8, SYMQ_9, SYMQ_10,
    SYMQ_11, SYMQ_12, SYMQ_13,
]);

/// C# dependency extractor
pub struct CSharpDependencyExtractor;

impl DependencyExtractor for CSharpDependencyExtractor {
    fn extract_dependencies(source: &str) -> Result<Vec<ImportInfo>> {
        let mut parser = Parser::new();
        let language = tree_sitter_c_sharp::LANGUAGE;

        parser
            .set_language(&language.into())
            .context("Failed to set C# language")?;

        let tree = parser
            .parse_indexed(source)
            .context("Failed to parse C# source")?;

        let root_node = tree.root_node();

        let mut imports = Vec::new();

        // Extract using directives
        imports.extend(extract_csharp_usings(source, &root_node)?);

        Ok(imports)
    }
}

impl CSharpDependencyExtractor {
    /// The using directives and the namespaces the file declares (block,
    /// nested and file-scoped), from one parse. A `using` names a namespace, so the
    /// declared namespaces are what makes this file reachable from one.
    pub fn extract_dependencies_and_namespaces(
        source: &str,
    ) -> Result<(Vec<ImportInfo>, Vec<String>)> {
        let mut parser = Parser::new();
        parser
            .set_language(&tree_sitter_c_sharp::LANGUAGE.into())
            .context("Failed to set C# language")?;
        let tree = parser
            .parse_indexed(source)
            .context("Failed to parse C# source")?;
        let root = tree.root_node();
        let usings = extract_csharp_usings(source, &root)?;
        let mut namespaces = Vec::new();
        collect_namespaces(source, root, "", &mut namespaces);
        Ok((usings, namespaces))
    }

    /// The usings of `source` and its `package_members` rows: `(cs:N, "")` for
    /// each namespace `N` it declares, `(cs:P, "C")` for each declared namespace
    /// `P.C` (a sub-namespace is a member of its parent) and for each type `C`
    /// declared directly in `P`. `using static P.C` and `using X = P.C` reach
    /// member `C` of `cs:P`, whether `C` is a type or a namespace.
    pub fn extract_dependencies_and_members(source: &str) -> Result<UsingsAndMembers> {
        let mut parser = Parser::new();
        parser
            .set_language(&tree_sitter_c_sharp::LANGUAGE.into())
            .context("Failed to set C# language")?;
        let tree = parser
            .parse_indexed(source)
            .context("Failed to parse C# source")?;
        let root = tree.root_node();
        let usings = extract_csharp_usings(source, &root)?;
        let mut members = Vec::new();
        collect_members(source, root, "", &mut members);
        let mut seen = std::collections::HashSet::new();
        members.retain(|m| seen.insert(m.clone()));
        Ok((usings, members))
    }
}

/// A C# file's usings and its `package_members` rows `(key, member)`.
pub type UsingsAndMembers = (Vec<ImportInfo>, Vec<(String, String)>);

/// Type declarations whose name is a member of the enclosing namespace.
const CSHARP_TYPE_KINDS: [&str; 7] = [
    "class_declaration",
    "struct_declaration",
    "interface_declaration",
    "enum_declaration",
    "record_declaration",
    "record_struct_declaration",
    "delegate_declaration",
];

/// See [`CSharpDependencyExtractor::extract_dependencies_and_members`]. `prefix`
/// is the enclosing namespace (`""` for the global one).
fn collect_members(
    source: &str,
    node: tree_sitter::Node,
    prefix: &str,
    out: &mut Vec<(String, String)>,
) {
    let text = |n: tree_sitter::Node| -> Option<String> {
        let t = n.utf8_text(source.as_bytes()).ok()?;
        Some(t.chars().filter(|c| !c.is_whitespace()).collect())
    };
    // A file-scoped namespace holds the declarations that follow it
    let mut current = prefix.to_string();
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        let kind = child.kind();
        if kind == "namespace_declaration" || kind == "file_scoped_namespace_declaration" {
            let Some(name) = child.child_by_field_name("name").and_then(text) else {
                continue;
            };
            let full = if prefix.is_empty() {
                name
            } else {
                format!("{prefix}.{name}")
            };
            out.push((format!("cs:{full}"), String::new()));
            // `A.B.C` is member `C` of `A.B`, and `B` of `A`
            let mut ns = full.as_str();
            while let Some((parent, last)) = ns.rsplit_once('.') {
                out.push((format!("cs:{parent}"), last.to_string()));
                ns = parent;
            }
            if let Some(body) = child.child_by_field_name("body") {
                collect_members(source, body, &full, out);
            }
            if kind == "file_scoped_namespace_declaration" {
                current = full;
            }
        } else if CSHARP_TYPE_KINDS.contains(&kind) && !current.is_empty() {
            if let Some(name) = child
                .child_by_field_name("name")
                .and_then(|n| n.utf8_text(source.as_bytes()).ok())
            {
                out.push((format!("cs:{current}"), name.to_string()));
            }
        } else if kind == "declaration_list" || kind.starts_with("preproc_") {
            // A namespace body, or an `#if` block around declarations
            collect_members(source, child, &current, out);
        }
    }
}

/// Every namespace declared under `node`, fully qualified, in source order.
fn collect_namespaces(source: &str, node: tree_sitter::Node, prefix: &str, out: &mut Vec<String>) {
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        if !matches!(
            child.kind(),
            "namespace_declaration" | "file_scoped_namespace_declaration"
        ) {
            continue;
        }
        let Some(name) = child
            .child_by_field_name("name")
            .and_then(|n| n.utf8_text(source.as_bytes()).ok())
        else {
            continue;
        };
        let name: String = name.chars().filter(|c| !c.is_whitespace()).collect();
        let full = if prefix.is_empty() {
            name
        } else {
            format!("{prefix}.{name}")
        };
        if !out.contains(&full) {
            out.push(full.clone());
        }
        if let Some(body) = child.child_by_field_name("body") {
            collect_namespaces(source, body, &full, out);
        }
    }
}

/// Extract C# using directives
fn extract_csharp_usings(source: &str, root: &tree_sitter::Node) -> Result<Vec<ImportInfo>> {
    let mut imports = Vec::new();
    let mut stack = vec![*root];
    while let Some(node) = stack.pop() {
        let mut cursor = node.walk();
        let children: Vec<tree_sitter::Node> = node.named_children(&mut cursor).collect();
        // Source order: the stack pops the last pushed first
        for child in children.iter().rev() {
            if child.kind() == "using_directive" {
                if let Some(import) = csharp_using(source, *child) {
                    imports.push(import);
                }
            } else if matches!(
                child.kind(),
                "namespace_declaration" | "file_scoped_namespace_declaration" | "declaration_list"
            ) || child.kind().starts_with("preproc_")
            {
                // Usings sit at file or namespace level, also inside `#if` blocks
                stack.push(*child);
            }
        }
    }
    imports.sort_by_key(|i| i.line_number);
    Ok(imports)
}

/// One `using` directive. `using A.B;` imports namespace `A.B`. `using static
/// A.B.C;` and `using X = A.B.C;` name `C` in `A.B`: the import is `A.B.C` with
/// `C` as its one imported symbol (generic arguments dropped). The alias `X` is
/// not an import.
fn csharp_using(source: &str, node: tree_sitter::Node) -> Option<ImportInfo> {
    let alias = node.child_by_field_name("name");
    let mut cursor = node.walk();
    let is_static = node.children(&mut cursor).any(|c| c.kind() == "static");
    let mut cursor = node.walk();
    let target = node
        .named_children(&mut cursor)
        .find(|c| Some(*c) != alias && c.kind() != "comment")?;
    let raw = target.utf8_text(source.as_bytes()).ok()?;
    // `Acme.Util.Log<int>` → `Acme.Util.Log`
    let path: String = raw
        .split('<')
        .next()
        .unwrap_or(raw)
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    let path = path.trim_start_matches("global::").to_string();
    if path.is_empty() {
        return None;
    }
    let imported_symbols = (alias.is_some() || is_static)
        .then(|| {
            path.rsplit_once('.')
                .map(|(_, last)| vec![last.to_string()])
        })
        .flatten();
    Some(ImportInfo {
        import_type: classify_csharp_using(&path),
        imported_path: path,
        line_number: node.start_position().row + 1,
        imported_symbols,
    })
}

/// Classify a C# using directive as internal, external, or stdlib
fn classify_csharp_using(using_path: &str) -> ImportType {
    // C# standard library namespaces (Microsoft-provided)
    const CSHARP_STDLIB_NAMESPACES: &[&str] = &[
        // Core system namespaces
        "System",
        "System.Collections",
        "System.Collections.Generic",
        "System.Collections.Concurrent",
        "System.Collections.Immutable",
        "System.Collections.ObjectModel",
        "System.Collections.Specialized",
        "System.ComponentModel",
        "System.ComponentModel.DataAnnotations",
        "System.Configuration",
        "System.Data",
        "System.Data.Common",
        "System.Data.SqlClient",
        "System.Diagnostics",
        "System.Diagnostics.CodeAnalysis",
        "System.Diagnostics.Contracts",
        "System.Drawing",
        "System.Globalization",
        "System.IO",
        "System.IO.Compression",
        "System.IO.Pipes",
        "System.Linq",
        "System.Linq.Expressions",
        "System.Net",
        "System.Net.Http",
        "System.Net.Mail",
        "System.Net.Sockets",
        "System.Numerics",
        "System.Reflection",
        "System.Reflection.Emit",
        "System.Resources",
        "System.Runtime",
        "System.Runtime.CompilerServices",
        "System.Runtime.InteropServices",
        "System.Runtime.Serialization",
        "System.Security",
        "System.Security.Cryptography",
        "System.Security.Principal",
        "System.Text",
        "System.Text.Json",
        "System.Text.RegularExpressions",
        "System.Threading",
        "System.Threading.Tasks",
        "System.Timers",
        "System.Xml",
        "System.Xml.Linq",
        "System.Xml.Serialization",
        // ASP.NET namespaces
        "Microsoft.AspNetCore",
        "Microsoft.AspNetCore.Builder",
        "Microsoft.AspNetCore.Hosting",
        "Microsoft.AspNetCore.Http",
        "Microsoft.AspNetCore.Mvc",
        "Microsoft.AspNetCore.Routing",
        "Microsoft.AspNetCore.Authentication",
        "Microsoft.AspNetCore.Authorization",
        // Entity Framework
        "Microsoft.EntityFrameworkCore",
        "Microsoft.EntityFrameworkCore.Design",
        "Microsoft.EntityFrameworkCore.Migrations",
        // Extensions
        "Microsoft.Extensions.Configuration",
        "Microsoft.Extensions.DependencyInjection",
        "Microsoft.Extensions.Hosting",
        "Microsoft.Extensions.Logging",
        "Microsoft.Extensions.Options",
        // Windows-specific
        "Microsoft.Win32",
        "System.Windows",
        "System.Windows.Forms",
        "System.Windows.Controls",
        "System.Windows.Data",
        "System.Windows.Input",
        "System.Windows.Media",
        // WPF
        "System.Xaml",
        // Older frameworks
        "System.Web",
        "System.Web.Mvc",
        "System.Web.Http",
    ];

    // Check if it's a standard library namespace or starts with one
    for stdlib_ns in CSHARP_STDLIB_NAMESPACES {
        if using_path == *stdlib_ns || using_path.starts_with(&format!("{}.", stdlib_ns)) {
            return ImportType::Stdlib;
        }
    }

    // Internal: anything that doesn't match stdlib patterns
    // In C#, project namespaces are typically named after the project/company
    // External packages usually have their own top-level namespace (e.g., Newtonsoft.Json)
    // We'll classify non-System/Microsoft namespaces as internal by default
    // (This means third-party packages will initially appear as internal,
    // but will be filtered out at indexing time if they're not in the project)
    ImportType::Internal
}

// ============================================================================
// Path Resolution
// ============================================================================

// ============================================================================
// Tests for Path Resolution
// ============================================================================

#[cfg(test)]
mod resolution_tests {
    use super::*;

    #[test]
    fn declared_namespaces() {
        let (_, namespaces) = CSharpDependencyExtractor::extract_dependencies_and_namespaces(
            "using System;\nnamespace A.B\n{\n    namespace C { class X {} }\n    class Y {}\n}\nnamespace D { }\n",
        )
        .unwrap();
        assert_eq!(namespaces, ["A.B", "A.B.C", "D"]);

        let (usings, namespaces) = CSharpDependencyExtractor::extract_dependencies_and_namespaces(
            "using Acme.Util;\nnamespace Acme.App;\n\nclass Program {}\n",
        )
        .unwrap();
        assert_eq!(namespaces, ["Acme.App"]);
        assert_eq!(usings[0].imported_path, "Acme.Util");

        let (_, namespaces) =
            CSharpDependencyExtractor::extract_dependencies_and_namespaces("class Global {}\n")
                .unwrap();
        assert!(namespaces.is_empty());
    }
}
