//! Groups: several modules in one statement, each its own row.

use super::{CARGO, COMPOSER, GO_MOD, PYPROJECT, Probe};
use reflex::models::Language;

pub fn probe(lang: Language) -> Option<Probe> {
    Some(match lang {
        // #123: `use crate::{a::b, c::d};` was one row, `crate`, reaching no file.
        Language::Rust => Probe {
            files: vec![
                CARGO,
                ("src/lib.rs", "pub mod a;\npub mod b;\npub mod c;\n"),
                ("src/a.rs", ""),
                ("src/b.rs", ""),
                ("src/c.rs", "use crate::{a, b};\n"),
            ],
            importer: "src/c.rs",
            rows: vec![
                ("crate::a", "internal", vec!["src/a.rs"]),
                ("crate::b", "internal", vec!["src/b.rs"]),
            ],
        },
        Language::Go => Probe {
            files: vec![
                GO_MOD,
                ("a/a.go", "package a\n"),
                ("b/b.go", "package b\n"),
                (
                    "c/c.go",
                    "package c\n\nimport (\n\t\"example.com/m/a\"\n\t\"example.com/m/b\"\n)\n",
                ),
            ],
            importer: "c/c.go",
            rows: vec![
                ("example.com/m/a", "internal", vec!["a/a.go"]),
                ("example.com/m/b", "internal", vec!["b/b.go"]),
            ],
        },
        Language::Python => Probe {
            files: vec![
                PYPROJECT,
                ("pkg/__init__.py", ""),
                ("pkg/a.py", ""),
                ("pkg/b.py", ""),
                ("c.py", "import pkg.a, pkg.b\n"),
            ],
            importer: "c.py",
            rows: vec![
                ("pkg.a", "internal", vec!["pkg/a.py"]),
                ("pkg.b", "internal", vec!["pkg/b.py"]),
            ],
        },
        Language::PHP => Probe {
            files: vec![
                COMPOSER,
                ("src/A.php", "<?php\nnamespace App;\nclass A {}\n"),
                ("src/B.php", "<?php\nnamespace App;\nclass B {}\n"),
                ("src/C.php", "<?php\nnamespace App;\nuse App\\{A, B};\n"),
            ],
            importer: "src/C.php",
            rows: vec![
                ("App\\A", "internal", vec!["src/A.php"]),
                ("App\\B", "internal", vec!["src/B.php"]),
            ],
        },
        _ => return None,
    })
}
