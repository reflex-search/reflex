# Language support

Generated from `src/parity.rs` by
`cargo test --lib parity::tests::write_language_support_doc -- --ignored`.
Do not edit: change the table, then run that command.

- **yes**: built, and a test in `src/parity.rs` holds it to the code.
- **gap**: the language has the construct, and Reflex does not read it yet.
- **n/a**: the language has no such construct, or another column covers it.

## Features

| Language | Symbols | Imports | `find_references` (caller, `at`, tests walk) |
| --- | --- | --- | --- |
| Rust | yes | yes | yes |
| Go | yes | yes | yes |
| TypeScript | yes | yes | yes |
| JavaScript | yes | yes | yes |
| Python | yes | yes | yes |
| Java | yes | yes | yes |
| Kotlin | yes | yes | yes |
| C# | yes | yes | yes |
| PHP | yes | yes | yes |
| Ruby | yes | yes | yes |
| C | yes | yes | yes |
| C++ | yes | yes | yes |
| Zig | yes | yes | yes |
| Vue | yes | yes | **gap** |
| Svelte | yes | yes | **gap** |
| Swift | **gap** | yes | **gap** |

## Import forms

Each is held to `get_dependencies` by `tests/import_probes.rs`.

| Language | internal imports | aliases | groups | split lines | stdlib | package roots |
| --- | --- | --- | --- | --- | --- | --- |
| Rust | yes | yes | yes | yes | yes | yes |
| Go | yes | yes | yes | n/a | yes | n/a |
| TypeScript | yes | yes | n/a | yes | yes | yes |
| JavaScript | yes | yes | n/a | yes | yes | yes |
| Python | yes | yes | yes | yes | yes | yes |
| Java | yes | n/a | n/a | n/a | yes | n/a |
| Kotlin | yes | yes | n/a | n/a | yes | n/a |
| C# | yes | yes | n/a | n/a | yes | n/a |
| PHP | yes | yes | yes | **gap** | yes | n/a |
| Ruby | **gap** | n/a | n/a | yes | yes | n/a |
| C | yes | n/a | n/a | n/a | yes | n/a |
| C++ | yes | n/a | n/a | n/a | yes | n/a |
| Zig | yes | n/a | n/a | yes | yes | n/a |
| Vue | yes | yes | n/a | yes | yes | yes |
| Svelte | yes | yes | n/a | yes | yes | yes |
| Swift | yes | n/a | n/a | n/a | yes | n/a |

## What the tests walk reads

| Language | guards | bound names | settings | hooks | setup blocks | setup code | dispatch | implicit calls | string uses | class hops |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Rust | yes | yes | yes | n/a | n/a | n/a | **gap** | **gap** | n/a | n/a |
| Go | yes | yes | **gap** | **gap** | n/a | n/a | **gap** | n/a | n/a | **gap** |
| TypeScript | yes | yes | **gap** | n/a | yes | n/a | **gap** | **gap** | **gap** | **gap** |
| JavaScript | yes | yes | **gap** | n/a | yes | n/a | **gap** | **gap** | **gap** | **gap** |
| Python | yes | yes | **gap** | **gap** | n/a | n/a | **gap** | yes | **gap** | yes |
| Java | yes | yes | **gap** | yes | n/a | **gap** | **gap** | **gap** | n/a | **gap** |
| Kotlin | yes | yes | **gap** | yes | n/a | **gap** | **gap** | **gap** | n/a | **gap** |
| C# | yes | yes | **gap** | yes | n/a | yes | yes | yes | n/a | **gap** |
| PHP | yes | yes | **gap** | yes | n/a | yes | yes | yes | yes | **gap** |
| Ruby | **gap** | **gap** | **gap** | yes | yes | yes | yes | yes | yes | **gap** |
| C | yes | yes | **gap** | **gap** | n/a | n/a | n/a | n/a | n/a | n/a |
| C++ | yes | yes | **gap** | yes | n/a | n/a | **gap** | **gap** | n/a | **gap** |
| Zig | yes | yes | **gap** | n/a | n/a | n/a | n/a | n/a | n/a | **gap** |

## Gaps

- **Rust, dispatch:** a call through `dyn Trait` or a generic bound
- **Rust, implicit calls:** `for` runs `into_iter` and `next`, `?` runs `from`; operators, `Drop`, `Deref`
- **Go, settings:** the setting check reads Rust source only
- **Go, hooks:** `TestMain` runs around every test of its package
- **Go, dispatch:** a call through an interface
- **Go, class hops:** a method the standard library calls through an interface: `String`, `ServeHTTP`
- **TypeScript, settings:** the setting check reads Rust source only
- **TypeScript, dispatch:** a call through an interface or base class
- **TypeScript, implicit calls:** `for…of` runs `[Symbol.iterator]`; getters and setters run on property access
- **TypeScript, string uses:** `obj["name"]()`
- **TypeScript, class hops:** a method called on an untyped value or by a library
- **JavaScript, settings:** the setting check reads Rust source only
- **JavaScript, dispatch:** a call through an interface or base class
- **JavaScript, implicit calls:** `for…of` runs `[Symbol.iterator]`; getters and setters run on property access
- **JavaScript, string uses:** `obj["name"]()`
- **JavaScript, class hops:** a method called on an untyped value or by a library
- **Python, settings:** the setting check reads Rust source only
- **Python, hooks:** unittest `setUp` and pytest `autouse` fixtures
- **Python, dispatch:** a call through a base class
- **Python, string uses:** `getattr(obj, "name")`
- **Java, settings:** the setting check reads Rust source only
- **Java, setup code:** JUnit makes an instance per test: field initializers and constructors run before each
- **Java, dispatch:** a call through an interface or base class
- **Java, implicit calls:** for-each runs `iterator()`; string concatenation runs `toString()`
- **Java, class hops:** a method the JDK or a framework calls: `toString`, `compareTo`, `run`
- **Kotlin, settings:** the setting check reads Rust source only
- **Kotlin, setup code:** property initializers and `init` blocks run before each JUnit test
- **Kotlin, dispatch:** a call through an interface or open class
- **Kotlin, implicit calls:** operator functions; `for` runs `iterator()`; property getters
- **Kotlin, class hops:** a method the JDK or a framework calls: `toString`, `compareTo`, `run`
- **C#, settings:** the setting check reads Rust source only
- **C#, class hops:** a method the runtime or a framework calls: `ToString`, `CompareTo`, `Dispose`
- **PHP, split lines:** a group `use App\{` over several lines adds a row for its prefix, `App\`
- **PHP, settings:** the setting check reads Rust source only
- **PHP, class hops:** a method called on an untyped value or by a framework
- **Ruby, internal imports:** `require_relative` reaches its file only in a gem (a `.gemspec`); an app with only a `Gemfile` gets no edge
- **Ruby, guards:** tried and reverted on 2026-12-01: no gain on liquid (MULTI_LANGUAGE_PLAN.md)
- **Ruby, bound names:** comes with the guards
- **Ruby, settings:** the setting check reads Rust source only
- **Ruby, class hops:** a method called on an untyped value or by a library
- **C, settings:** the setting check reads Rust source only
- **C, hooks:** Unity `setUp` and CMocka setup functions
- **C++, settings:** the setting check reads Rust source only
- **C++, dispatch:** a virtual call
- **C++, implicit calls:** operators, constructors and destructors; range-for runs `begin` and `end`
- **C++, class hops:** a virtual method a library calls
- **Zig, settings:** the setting check reads Rust source only
- **Zig, class hops:** `std.fmt` calls a type's `format`
- **Vue, refs:** no spec reads its `<script>` blocks
- **Svelte, refs:** no spec reads its `<script>` blocks
- **Swift, symbols:** the symbol queries are out of date with tree-sitter-swift 0.7.x
- **Swift, refs:** no Swift grammar in this build

## Not applicable

- **Rust, hooks:** cargo test has no setup hooks
- **Rust, setup blocks:** setup is code a test runs or calls
- **Rust, setup code:** no test classes
- **Rust, string uses:** no lookup of a function by its name at run time
- **Rust, class hops:** calls are typed; a method of `impl Trait for Type` hops by its trait
- **Go, split lines:** an import over several lines is a group: groups
- **Go, package roots:** an import names a package directory: every file in it
- **Go, setup blocks:** setup is code a test runs or calls
- **Go, setup code:** no test classes
- **Go, implicit calls:** no syntax runs a method without naming it
- **Go, string uses:** only through reflection
- **TypeScript, groups:** one module per statement; `{ a, b }` are names in it
- **TypeScript, hooks:** hooks are closures given to `beforeEach`: setup blocks
- **TypeScript, setup code:** tests set up in hooks, not in class fields
- **JavaScript, groups:** one module per statement; `{ a, b }` are names in it
- **JavaScript, hooks:** hooks are closures given to `beforeEach`: setup blocks
- **JavaScript, setup code:** tests set up in hooks, not in class fields
- **Python, setup blocks:** setup is named functions: hooks
- **Python, setup code:** a class body runs once, at import
- **Java, aliases:** no import aliases
- **Java, groups:** one import per statement
- **Java, split lines:** an import is one line
- **Java, package roots:** an import names a class or a package
- **Java, setup blocks:** setup is named methods: hooks
- **Java, string uses:** only through reflection
- **Kotlin, groups:** one import per statement
- **Kotlin, split lines:** an import is one line
- **Kotlin, package roots:** an import names a class or a package
- **Kotlin, setup blocks:** setup is named methods: hooks
- **Kotlin, string uses:** only through reflection
- **C#, groups:** one import per statement
- **C#, split lines:** an import is one line
- **C#, package roots:** a `using` names a namespace
- **C#, setup blocks:** setup is named methods: hooks
- **C#, string uses:** only through reflection
- **PHP, package roots:** a `use` names a class (PSR-4)
- **PHP, setup blocks:** setup is named methods: hooks
- **Ruby, aliases:** `require` binds no name
- **Ruby, groups:** one file per `require`
- **Ruby, package roots:** the import names a file
- **C, aliases:** `#include` binds no name
- **C, groups:** one file per `#include`
- **C, split lines:** a directive ends at its line
- **C, package roots:** the import names a file
- **C, setup blocks:** setup is code a test runs or calls
- **C, setup code:** no test classes
- **C, dispatch:** no interfaces or base types
- **C, implicit calls:** no methods
- **C, string uses:** no lookup of a function by its name at run time
- **C, class hops:** no methods
- **C++, aliases:** `#include` binds no name
- **C++, groups:** one file per `#include`
- **C++, split lines:** a directive ends at its line
- **C++, package roots:** the import names a file
- **C++, setup blocks:** setup is fixture methods: hooks
- **C++, setup code:** a gtest fixture's constructor and fields are hooks
- **C++, string uses:** no lookup of a function by its name at run time
- **Zig, aliases:** every `@import` is bound to a name: the plain form
- **Zig, groups:** one file per `@import`
- **Zig, package roots:** the import names a file
- **Zig, hooks:** zig test has no setup hooks
- **Zig, setup blocks:** setup is code a test runs or calls
- **Zig, setup code:** no test classes
- **Zig, dispatch:** no interfaces or base types
- **Zig, implicit calls:** no operator overloading
- **Zig, string uses:** no lookup of a function by its name at run time
- **Vue, groups:** one module per statement; `{ a, b }` are names in it
- **Svelte, groups:** one module per statement; `{ a, b }` are names in it
- **Swift, aliases:** no import aliases
- **Swift, groups:** one import per statement
- **Swift, split lines:** an import is one line
- **Swift, package roots:** an import names a target: every file in it
