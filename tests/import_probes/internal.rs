//! Internal imports: an import of a project file, in a project with its usual build file,
//! reaches that file.

use super::{CARGO, COMPOSER, GEMFILE, GO_MOD, GRADLE, PACKAGE_SWIFT, POM, PYPROJECT, Probe};
use reflex::models::Language;

/// TypeScript, JavaScript, Vue and Svelte: `import { x } from './a'` reaches `a.ts`.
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
                ("src/b.rs", "use crate::a;\n"),
            ],
            importer: "src/b.rs",
            rows: vec![("crate::a", "internal", vec!["src/a.rs"])],
        },
        Language::Go => Probe {
            files: vec![
                GO_MOD,
                ("a/a.go", "package a\n"),
                ("b/b.go", "package b\n\nimport \"example.com/m/a\"\n"),
            ],
            importer: "b/b.go",
            rows: vec![("example.com/m/a", "internal", vec!["a/a.go"])],
        },
        Language::TypeScript => js("a.ts", "b.ts", "import { x } from './a';\n"),
        Language::JavaScript => js("a.js", "b.js", "import { x } from './a';\n"),
        Language::Vue => js(
            "a.ts",
            "b.vue",
            "<script>\nimport { x } from './a'\n</script>\n",
        ),
        Language::Svelte => js(
            "a.ts",
            "b.svelte",
            "<script>\nimport { x } from './a'\n</script>\n",
        ),
        Language::Python => Probe {
            files: vec![
                PYPROJECT,
                ("pkg/__init__.py", ""),
                ("pkg/a.py", "x = 1\n"),
                ("b.py", "import pkg.a\n"),
            ],
            importer: "b.py",
            rows: vec![("pkg.a", "internal", vec!["pkg/a.py"])],
        },
        Language::Java => Probe {
            files: vec![
                POM,
                (
                    "src/main/java/org/acme/p/A.java",
                    "package org.acme.p;\npublic class A {}\n",
                ),
                (
                    "src/main/java/org/acme/q/B.java",
                    "package org.acme.q;\nimport org.acme.p.A;\nclass B {}\n",
                ),
            ],
            importer: "src/main/java/org/acme/q/B.java",
            rows: vec![(
                "org.acme.p.A",
                "internal",
                vec!["src/main/java/org/acme/p/A.java"],
            )],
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
                    "package org.acme.q\n\nimport org.acme.p.A\n",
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
                ("B.cs", "using Acme.P;\nnamespace Acme.Q { class B {} }\n"),
            ],
            importer: "B.cs",
            rows: vec![("Acme.P", "internal", vec!["A.cs"])],
        },
        Language::PHP => Probe {
            files: vec![
                COMPOSER,
                ("src/A.php", "<?php\nnamespace App;\nclass A {}\n"),
                ("src/B.php", "<?php\nnamespace App;\nuse App\\A;\n"),
            ],
            importer: "src/B.php",
            rows: vec![("App\\A", "internal", vec!["src/A.php"])],
        },
        // A Rails app: a Gemfile, no .gemspec.
        Language::Ruby => Probe {
            files: vec![
                GEMFILE,
                ("app/models/a.rb", "class A; end\n"),
                ("app/models/b.rb", "require_relative 'a'\n"),
            ],
            importer: "app/models/b.rb",
            rows: vec![("./a", "internal", vec!["app/models/a.rb"])],
        },
        Language::C => Probe {
            files: vec![
                ("src/util.h", "int f(void);\n"),
                ("src/a.c", "#include \"util.h\"\n"),
            ],
            importer: "src/a.c",
            rows: vec![("util.h", "internal", vec!["src/util.h"])],
        },
        Language::Cpp => Probe {
            files: vec![
                ("src/util.hpp", "int f();\n"),
                ("src/a.cpp", "#include \"util.hpp\"\n"),
            ],
            importer: "src/a.cpp",
            rows: vec![("util.hpp", "internal", vec!["src/util.hpp"])],
        },
        Language::Zig => Probe {
            files: vec![
                ("src/a.zig", "pub const x = 1;\n"),
                ("src/b.zig", "const a = @import(\"a.zig\");\n"),
            ],
            importer: "src/b.zig",
            rows: vec![("a.zig", "internal", vec!["src/a.zig"])],
        },
        Language::Swift => Probe {
            files: vec![
                PACKAGE_SWIFT,
                ("Sources/Core/a.swift", "public let x = 1\n"),
                ("Sources/App/b.swift", "import Core\n"),
            ],
            importer: "Sources/App/b.swift",
            rows: vec![("Core", "internal", vec!["Sources/Core/a.swift"])],
        },
        _ => return None,
    })
}

/// How TypeScript and its relatives write an import of a project file: the text, the path
/// in it, and the file it names (`None`: outside the project). `src/both.ts` stands beside
/// its compiled `src/both.js`: TypeScript takes the source. `src/plain.d.ts` only describes
/// `src/plain.js`: the code is wanted.
const TS_FORMS: &[(&str, &str, Option<&str>)] = &[
    ("export * from './a';\n", "./a", Some("src/a.ts")),
    ("export * as ns from './a';\n", "./a", Some("src/a.ts")),
    ("export { x as y } from './a';\n", "./a", Some("src/a.ts")),
    ("export type { x } from './a';\n", "./a", Some("src/a.ts")),
    ("export { q } from 'react';\n", "react", None),
    ("import a = require('./a');\n", "./a", Some("src/a.ts")),
    ("import { x } from './a.js';\n", "./a.js", Some("src/a.ts")),
    ("import { x } from './t.js';\n", "./t.js", Some("src/t.tsx")),
    (
        "import { x } from './t.jsx';\n",
        "./t.jsx",
        Some("src/t.tsx"),
    ),
    (
        "import { x } from './m.mjs';\n",
        "./m.mjs",
        Some("src/m.mts"),
    ),
    (
        "import { x } from './m.mts';\n",
        "./m.mts",
        Some("src/m.mts"),
    ),
    (
        "import { x } from './c.cjs';\n",
        "./c.cjs",
        Some("src/c.cts"),
    ),
    ("import { x } from './d';\n", "./d", Some("src/d.d.ts")),
    (
        "import { x } from './d.js';\n",
        "./d.js",
        Some("src/d.d.ts"),
    ),
    (
        "import { x } from './both.js';\n",
        "./both.js",
        Some("src/both.ts"),
    ),
    (
        "import { x } from './plain.js';\n",
        "./plain.js",
        Some("src/plain.js"),
    ),
    (
        "import { x } from './plain';\n",
        "./plain",
        Some("src/plain.js"),
    ),
    (
        "import { x } from './v.service';\n",
        "./v.service",
        Some("src/v.service.ts"),
    ),
    ("import { x } from '.';\n", ".", Some("src/index.ts")),
    ("import { x } from '..';\n", "..", Some("index.ts")),
    ("export * from '@/a';\n", "@/a", Some("src/a.ts")),
    ("import { x } from '@/a.js';\n", "@/a.js", Some("src/a.ts")),
];

fn ts_form(
    importer: &'static str,
    text: &'static str,
    path: &'static str,
    target: Option<&'static str>,
) -> Probe {
    let one = "export const x = 1;\n";
    let mut files: Vec<_> = [
        "index.ts",
        "src/index.ts",
        "src/a.ts",
        "src/t.tsx",
        "src/m.mts",
        "src/c.cts",
        "src/d.d.ts",
        "src/both.ts",
        "src/both.js",
        "src/plain.js",
        "src/plain.d.ts",
        "src/v.service.ts",
    ]
    .map(|p| (p, one))
    .to_vec();
    files.push((
        "tsconfig.json",
        "{\"compilerOptions\": {\"paths\": {\"@/*\": [\"./src/*\"]}}}\n",
    ));
    files.push((importer, text));
    let kind = if target.is_some() {
        "internal"
    } else {
        "external"
    };
    Probe {
        files,
        importer,
        rows: vec![(path, kind, target.into_iter().collect())],
    }
}

/// Rust's `mod a;` (#131), Go's raw-string import path (#123), [`TS_FORMS`].
pub fn spellings(lang: Language) -> Vec<(&'static str, Probe)> {
    match lang {
        Language::TypeScript => TS_FORMS
            .iter()
            .map(|&(text, path, target)| (text, ts_form("src/z.ts", text, path, target)))
            .collect(),
        Language::JavaScript => vec![
            (
                "export … from",
                ts_form(
                    "src/z.js",
                    "export * from './a';\n",
                    "./a",
                    Some("src/a.ts"),
                ),
            ),
            (
                "a source beside its compiled file",
                ts_form(
                    "src/z.js",
                    "import { x } from './both.js';\n",
                    "./both.js",
                    Some("src/both.js"),
                ),
            ),
        ],
        Language::Vue => vec![(
            "export … from",
            ts_form(
                "src/z.vue",
                "<script lang=\"ts\">\nexport { x } from './a.js'\n</script>\n",
                "./a.js",
                Some("src/a.ts"),
            ),
        )],
        Language::Svelte => vec![(
            "export … from",
            ts_form(
                "src/z.svelte",
                "<script context=\"module\">\nexport { x } from './a.js'\n</script>\n",
                "./a.js",
                Some("src/a.ts"),
            ),
        )],
        Language::Rust => vec![(
            "mod a;",
            Probe {
                files: vec![CARGO, ("src/lib.rs", "mod a;\n"), ("src/a.rs", "")],
                importer: "src/lib.rs",
                rows: vec![("a", "mod_decl", vec!["src/a.rs"])],
            },
        )],
        Language::Go => vec![(
            "a raw string",
            Probe {
                files: vec![
                    GO_MOD,
                    ("a/a.go", "package a\n"),
                    ("b/b.go", "package b\n\nimport `example.com/m/a`\n"),
                ],
                importer: "b/b.go",
                rows: vec![("example.com/m/a", "internal", vec!["a/a.go"])],
            },
        )],
        _ => Vec::new(),
    }
}
