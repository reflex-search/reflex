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

/// One way a TypeScript project gives its files other names: what it is, the config
/// files, the import, and the file it reaches (`None`: not a project file).
type Setup = (
    &'static str,
    &'static [(&'static str, &'static str)],
    &'static str,
    Option<&'static str>,
);

const PATHS: &str = r#"{"compilerOptions": {"paths": {"@/*": ["./src/*"]}}}"#;

/// The importer is `app/src/deep/b.ts`. Each setup stands beside the files of
/// [`FILES`]; `react` is an installed package in each one.
const SETUPS: &[Setup] = &[
    (
        "extends, `paths` read from the folder of the config that has them",
        &[
            (
                "tsconfig.base.json",
                r#"{"compilerOptions": {"paths": {"@ui/*": ["packages/ui/src/*"]}}}"#,
            ),
            (
                "app/tsconfig.json",
                r#"{"extends": "../tsconfig.base.json"}"#,
            ),
        ],
        "@ui/button",
        Some("packages/ui/src/button.ts"),
    ),
    (
        "extends, without the .json, and twice",
        &[
            (
                "config/base.json",
                r#"{"compilerOptions": {"baseUrl": "../app/src"}}"#,
            ),
            (
                "app/mid.json",
                r#"{"extends": "../config/base", "compilerOptions": {"strict": true}}"#,
            ),
            ("app/tsconfig.json", r#"{"extends": ["./mid.json"]}"#),
        ],
        "lib/a",
        Some("app/src/lib/a.ts"),
    ),
    (
        "extends, the config's own `paths` win",
        &[
            (
                "tsconfig.base.json",
                r#"{"compilerOptions": {"paths": {"@/*": ["packages/ui/src/*"]}}}"#,
            ),
            (
                "app/tsconfig.json",
                r#"{"extends": "../tsconfig.base.json", "compilerOptions": {"paths": {"@/*": ["./src/lib/*"]}}}"#,
            ),
        ],
        "@/a",
        Some("app/src/lib/a.ts"),
    ),
    (
        "extends, a package of the workspace",
        &[
            ("package.json", r#"{"workspaces": ["packages/*"]}"#),
            (
                "packages/config/package.json",
                r#"{"name": "@acme/config"}"#,
            ),
            (
                "packages/config/base.json",
                r#"{"compilerOptions": {"paths": {"@/*": ["${configDir}/src/*"]}}}"#,
            ),
            (
                "app/tsconfig.json",
                r#"{"extends": "@acme/config/base.json"}"#,
            ),
        ],
        "@/lib/a",
        Some("app/src/lib/a.ts"),
    ),
    (
        "extends, a config that extends itself",
        &[(
            "app/tsconfig.json",
            r#"{"extends": "./tsconfig.json", "compilerOptions": {"paths": {"@/*": ["./src/*"]}}}"#,
        )],
        "@/lib/a",
        Some("app/src/lib/a.ts"),
    ),
    (
        "references",
        &[
            (
                "app/tsconfig.json",
                r#"{"files": [], "references": [{"path": "./tsconfig.node.json"}, {"path": "./tsconfig.app.json"}]}"#,
            ),
            ("app/tsconfig.node.json", "{}"),
            ("app/tsconfig.app.json", PATHS),
        ],
        "@/lib/a",
        Some("app/src/lib/a.ts"),
    ),
    (
        "references, another project's config is not this one's",
        &[
            (
                "app/tsconfig.json",
                r#"{"files": [], "references": [{"path": "../packages/ui"}, {"path": "../packages/ui/tsconfig.json"}]}"#,
            ),
            ("packages/ui/tsconfig.json", PATHS),
        ],
        "@/button",
        None,
    ),
    (
        "baseUrl without paths",
        &[(
            "app/tsconfig.json",
            r#"{"compilerOptions": {"baseUrl": "src"}}"#,
        )],
        "lib/a",
        Some("app/src/lib/a.ts"),
    ),
    (
        "baseUrl, an installed package",
        &[(
            "app/tsconfig.json",
            r#"{"compilerOptions": {"baseUrl": "src"}}"#,
        )],
        "react",
        None,
    ),
    (
        "an alias for every name, a project file",
        &[(
            "app/tsconfig.json",
            r#"{"compilerOptions": {"paths": {"*": ["./node_modules/*", "./src/*"]}}}"#,
        )],
        "lib/a",
        Some("app/src/lib/a.ts"),
    ),
    (
        "an alias for every name, an installed package",
        &[(
            "app/tsconfig.json",
            r#"{"compilerOptions": {"paths": {"*": ["./node_modules/*", "./src/*"]}}}"#,
        )],
        "react",
        None,
    ),
    (
        "an alias for every name, a relative import",
        &[(
            "app/tsconfig.json",
            r#"{"compilerOptions": {"paths": {"*": ["./*"]}}}"#,
        )],
        "../lib/a",
        Some("app/src/lib/a.ts"),
    ),
    (
        "an alias to an installed package",
        &[(
            "app/tsconfig.json",
            r#"{"compilerOptions": {"paths": {"react": ["./node_modules/@types/react"]}}}"#,
        )],
        "react",
        None,
    ),
    (
        "the second target of an alias",
        &[(
            "app/tsconfig.json",
            r#"{"compilerOptions": {"paths": {"@/*": ["./gen/*", "./src/*"]}}}"#,
        )],
        "@/lib/a",
        Some("app/src/lib/a.ts"),
    ),
    (
        "jsconfig.json",
        &[("app/jsconfig.json", PATHS)],
        "@/lib/a",
        Some("app/src/lib/a.ts"),
    ),
    (
        "tsconfig.json before jsconfig.json",
        &[
            (
                "app/jsconfig.json",
                r#"{"compilerOptions": {"paths": {"@/*": ["../packages/ui/src/*"]}}}"#,
            ),
            (
                "app/tsconfig.json",
                r#"{"compilerOptions": {"paths": {"@/*": ["./src/lib/*"]}}}"#,
            ),
        ],
        "@/a",
        Some("app/src/lib/a.ts"),
    ),
    (
        "a workspace package, its entry is a built file",
        &[
            ("package.json", r#"{"workspaces": ["packages/*"]}"#),
            (
                "packages/ui/package.json",
                r#"{"name": "@acme/ui", "main": "./dist/index.js"}"#,
            ),
        ],
        "@acme/ui",
        Some("packages/ui/src/index.ts"),
    ),
    (
        "a workspace package, its exports are built files",
        &[
            (
                "package.json",
                r#"{"workspaces": {"packages": ["./packages/**"]}}"#,
            ),
            (
                "packages/ui/package.json",
                r#"{"name": "@acme/ui", "exports": {"./*": {"types": "./dist/esm/*.d.ts", "default": "./dist/esm/*.js"}}}"#,
            ),
        ],
        "@acme/ui/button",
        Some("packages/ui/src/button.ts"),
    ),
    (
        "a workspace package, no entry named",
        &[
            ("pnpm-workspace.yaml", "packages:\n  - 'packages/*'\n"),
            ("packages/ui/package.json", r#"{"name": "@acme/ui"}"#),
        ],
        "@acme/ui/src/button",
        Some("packages/ui/src/button.ts"),
    ),
    (
        "a package no workspace holds is not the project's",
        &[
            (
                "package.json",
                r#"{"workspaces": ["packages/*", "!packages/ui"]}"#,
            ),
            ("packages/ui/package.json", r#"{"name": "@acme/ui"}"#),
        ],
        "@acme/ui",
        None,
    ),
    (
        "a package imports itself by name",
        &[(
            "app/package.json",
            r#"{"name": "app", "exports": {".": "./src/lib/a.ts"}}"#,
        )],
        "app",
        Some("app/src/lib/a.ts"),
    ),
    (
        "a name of \"imports\"",
        &[(
            "app/package.json",
            r##"{"imports": {"#lib/*": "./dist/lib/*.js"}}"##,
        )],
        "#lib/a",
        Some("app/src/lib/a.ts"),
    ),
    (
        "a name of \"imports\" for an installed package",
        &[("app/package.json", r##"{"imports": {"#view": "react"}}"##)],
        "#view",
        None,
    ),
];

const FILES: &[&str] = &[
    "app/src/lib/a.ts",
    "packages/ui/src/index.ts",
    "packages/ui/src/button.ts",
];

fn set_up(importer: &'static str, text: String, setup: &Setup) -> Probe {
    let &(_, configs, import, target) = setup;
    let mut files: Vec<(&str, &str)> = FILES
        .iter()
        .map(|f| (*f, "export const x = 1;\n"))
        .collect();
    files.extend(configs);
    files.push((importer, Box::leak(text.into_boxed_str())));
    let kind = if target.is_some() {
        "internal"
    } else {
        "external"
    };
    Probe {
        files,
        importer,
        rows: vec![(import, kind, target.into_iter().collect())],
    }
}

/// [`SETUPS`], and the aliases of `tsconfig.json`. The importer is in a folder and the
/// config at the root, the usual layout: the config was used only for files beside it
/// (round 8).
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
    // Every setup for TypeScript; one of each reader for the languages that share it
    let mut setups: Vec<(&'static str, Probe)> = SETUPS
        .iter()
        .filter_map(|setup| {
            let line = format!("export {{ x }} from '{}'\n", setup.2);
            let (importer, text) = match lang {
                Language::TypeScript => ("app/src/deep/b.ts", line),
                _ if !setup.0.starts_with("jsconfig") && !setup.0.ends_with("built file") => {
                    return None;
                }
                Language::JavaScript => ("app/src/deep/b.js", line),
                Language::Vue => ("app/src/deep/b.vue", format!("<script>\n{line}</script>\n")),
                Language::Svelte => (
                    "app/src/deep/b.svelte",
                    format!("<script>\n{line}</script>\n"),
                ),
                _ => return None,
            };
            Some((setup.0, set_up(importer, text, setup)))
        })
        .collect();
    setups.extend(match lang {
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
    });
    setups
}
