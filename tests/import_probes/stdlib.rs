//! The standard library: a module of it is `stdlib` and reaches no file. Each probe names
//! a module off the common path (#126: 57 of CPython's 297 modules were listed).

use super::{GO_MOD, Probe};
use reflex::models::Language;

fn stdlib(
    files: Vec<(&'static str, &'static str)>,
    importer: &'static str,
    modules: &[&'static str],
) -> Probe {
    Probe {
        files,
        importer,
        rows: modules.iter().map(|m| (*m, "stdlib", vec![])).collect(),
    }
}

pub fn probe(lang: Language) -> Option<Probe> {
    let script = |file, text| stdlib(vec![(file, text)], file, &["node:fs", "path"]);
    Some(match lang {
        Language::Rust => stdlib(
            vec![("src/lib.rs", "use core::fmt;\nuse alloc::vec::Vec;\n")],
            "src/lib.rs",
            &["core::fmt", "alloc::vec::Vec"],
        ),
        Language::Go => stdlib(
            vec![GO_MOD, ("a.go", "package p\n\nimport \"encoding/json\"\n")],
            "a.go",
            &["encoding/json"],
        ),
        Language::TypeScript => script(
            "a.ts",
            "import fs from 'node:fs';\nimport path from 'path';\n",
        ),
        Language::JavaScript => script(
            "a.js",
            "import fs from 'node:fs';\nimport path from 'path';\n",
        ),
        Language::Vue => script(
            "a.vue",
            "<script>\nimport fs from 'node:fs'\nimport path from 'path'\n</script>\n",
        ),
        Language::Svelte => script(
            "a.svelte",
            "<script>\nimport fs from 'node:fs'\nimport path from 'path'\n</script>\n",
        ),
        Language::Python => stdlib(
            vec![("a.py", "import inspect\nimport tomllib\n")],
            "a.py",
            &["inspect", "tomllib"],
        ),
        Language::Java => stdlib(
            vec![(
                "A.java",
                "import javax.swing.JFrame;\nimport java.util.List;\nclass A {}\n",
            )],
            "A.java",
            &["javax.swing.JFrame", "java.util.List"],
        ),
        Language::Kotlin => stdlib(
            vec![(
                "a.kt",
                "import kotlin.collections.List\nimport java.util.UUID\n",
            )],
            "a.kt",
            &["kotlin.collections.List", "java.util.UUID"],
        ),
        Language::CSharp => stdlib(
            vec![(
                "A.cs",
                "using System.Text;\nusing Microsoft.Win32;\nclass A {}\n",
            )],
            "A.cs",
            &["System.Text", "Microsoft.Win32"],
        ),
        Language::PHP => stdlib(
            vec![("a.php", "<?php\nuse DateTime;\n")],
            "a.php",
            &["DateTime"],
        ),
        Language::Ruby => stdlib(
            vec![("a.rb", "require 'set'\nrequire 'json'\n")],
            "a.rb",
            &["set", "json"],
        ),
        Language::C => stdlib(
            vec![("a.c", "#include <stdint.h>\n#include <threads.h>\n")],
            "a.c",
            &["stdint.h", "threads.h"],
        ),
        Language::Cpp => stdlib(
            vec![("a.cpp", "#include <unordered_map>\n#include <cstdio>\n")],
            "a.cpp",
            &["unordered_map", "cstdio"],
        ),
        Language::Zig => stdlib(
            vec![("a.zig", "const builtin = @import(\"builtin\");\n")],
            "a.zig",
            &["builtin"],
        ),
        Language::Swift => stdlib(
            vec![("a.swift", "import Foundation\nimport Dispatch\n")],
            "a.swift",
            &["Foundation", "Dispatch"],
        ),
        _ => return None,
    })
}
