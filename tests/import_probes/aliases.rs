//! Aliases: an import under another name reaches the same file as the plain import.

use super::{CARGO, COMPOSER, GO_MOD, GRADLE, PYPROJECT, Probe};
use reflex::models::Language;

/// TypeScript, JavaScript, Vue and Svelte: `import * as other from './a'`.
fn js(target: &'static str, importer: &'static str, text: &'static str) -> Probe {
    Probe {
        files: vec![(target, "export const x = 1;\n"), (importer, text)],
        importer,
        rows: vec![("./a", "internal", vec![target])],
    }
}

pub fn probe(lang: Language) -> Option<Probe> {
    Some(match lang {
        Language::Rust => Probe {
            files: vec![
                CARGO,
                ("src/lib.rs", "pub mod a;\npub mod b;\n"),
                ("src/a.rs", "pub fn f() {}\n"),
                ("src/b.rs", "use crate::a as other;\n"),
            ],
            importer: "src/b.rs",
            rows: vec![("crate::a", "internal", vec!["src/a.rs"])],
        },
        Language::Go => Probe {
            files: vec![
                GO_MOD,
                ("a/a.go", "package a\n\nfunc F() {}\n"),
                (
                    "b/b.go",
                    "package b\n\nimport other \"example.com/m/a\"\n\nvar _ = other.F\n",
                ),
            ],
            importer: "b/b.go",
            rows: vec![("example.com/m/a", "internal", vec!["a/a.go"])],
        },
        Language::TypeScript => js("a.ts", "b.ts", "import * as other from './a';\n"),
        Language::JavaScript => js("a.js", "b.js", "import * as other from './a';\n"),
        Language::Vue => js(
            "a.ts",
            "b.vue",
            "<script>\nimport * as other from './a'\n</script>\n",
        ),
        Language::Svelte => js(
            "a.ts",
            "b.svelte",
            "<script>\nimport * as other from './a'\n</script>\n",
        ),
        // #123: `import numpy as np` had no row.
        Language::Python => Probe {
            files: vec![
                PYPROJECT,
                ("pkg/__init__.py", ""),
                ("pkg/a.py", "x = 1\n"),
                ("b.py", "import pkg.a as other\n"),
            ],
            importer: "b.py",
            rows: vec![("pkg.a", "internal", vec!["pkg/a.py"])],
        },
        Language::Kotlin => Probe {
            files: vec![
                GRADLE,
                (
                    "src/main/kotlin/org/acme/p/A.kt",
                    "package org.acme.p\n\nclass A\n",
                ),
                (
                    "src/main/kotlin/org/acme/q/B.kt",
                    "package org.acme.q\n\nimport org.acme.p.A as Other\n",
                ),
            ],
            importer: "src/main/kotlin/org/acme/q/B.kt",
            rows: vec![(
                "org.acme.p.A",
                "internal",
                vec!["src/main/kotlin/org/acme/p/A.kt"],
            )],
        },
        Language::CSharp => Probe {
            files: vec![
                ("A.cs", "namespace Acme.P { class A {} }\n"),
                (
                    "B.cs",
                    "using Other = Acme.P.A;\nnamespace Acme.Q { class B {} }\n",
                ),
            ],
            importer: "B.cs",
            rows: vec![("Acme.P.A", "internal", vec!["A.cs"])],
        },
        Language::PHP => Probe {
            files: vec![
                COMPOSER,
                ("src/A.php", "<?php\nnamespace App;\nclass A {}\n"),
                ("src/B.php", "<?php\nnamespace App;\nuse App\\A as Other;\n"),
            ],
            importer: "src/B.php",
            rows: vec![("App\\A", "internal", vec!["src/A.php"])],
        },
        _ => return None,
    })
}

/// A path alias of `tsconfig.json`. The importer is in a folder and the config at the
/// root, the usual layout: the config was used only for files beside it (round 8).
pub fn spellings(lang: Language) -> Vec<(&'static str, Probe)> {
    const ROOT: (&str, &str) = (
        "tsconfig.json",
        "{\"compilerOptions\": {\"paths\": {\"@/*\": [\"./src/*\"]}}}\n",
    );
    let at_root = |importer, text| {
        let probe = Probe {
            files: vec![
                ROOT,
                ("src/lib/a.ts", "export const x = 1;\n"),
                (importer, text),
            ],
            importer,
            rows: vec![("@/lib/a", "internal", vec!["src/lib/a.ts"])],
        };
        ("a path alias, tsconfig.json at the root", probe)
    };
    let script = "<script>\nimport { x } from '@/lib/a'\n</script>\n";
    match lang {
        Language::TypeScript => vec![
            at_root("src/app/b.ts", "import { x } from '@/lib/a';\n"),
            (
                "a path alias, the nearest tsconfig.json",
                Probe {
                    files: vec![
                        ROOT,
                        ("src/a.ts", "export const x = 1;\n"),
                        ("web/tsconfig.json", ROOT.1),
                        ("web/src/a.ts", "export const x = 1;\n"),
                        ("web/src/app/b.ts", "import { x } from '@/a';\n"),
                    ],
                    importer: "web/src/app/b.ts",
                    rows: vec![("@/a", "internal", vec!["web/src/a.ts"])],
                },
            ),
        ],
        Language::JavaScript => vec![at_root("src/app/b.js", "import { x } from '@/lib/a';\n")],
        Language::Vue => vec![at_root("src/app/b.vue", script)],
        Language::Svelte => vec![at_root("src/app/b.svelte", script)],
        _ => Vec::new(),
    }
}
