//! Split lines: one import statement over several lines gives the rows of the same
//! statement on one line.

use super::{CARGO, COMPOSER, GEMSPEC, PYPROJECT, Probe};
use reflex::models::Language;

/// TypeScript, JavaScript, Vue and Svelte: `import {\n  x,\n  y,\n} from './a'`.
fn js(target: &'static str, importer: &'static str, text: &'static str) -> Probe {
    Probe {
        files: vec![
            (target, "export const x = 1;\nexport const y = 2;\n"),
            (importer, text),
        ],
        importer,
        rows: vec![("./a", "internal", vec![target])],
    }
}

pub fn probe(lang: Language) -> Option<Probe> {
    Some(match lang {
        Language::Rust => Probe {
            files: vec![
                CARGO,
                ("src/lib.rs", "pub mod a;\npub mod b;\npub mod c;\n"),
                ("src/a.rs", ""),
                ("src/b.rs", ""),
                ("src/c.rs", "use crate::{\n    a,\n    b,\n};\n"),
            ],
            importer: "src/c.rs",
            rows: vec![
                ("crate::a", "internal", vec!["src/a.rs"]),
                ("crate::b", "internal", vec!["src/b.rs"]),
            ],
        },
        Language::TypeScript => js("a.ts", "b.ts", "import {\n  x,\n  y,\n} from './a';\n"),
        Language::JavaScript => js("a.js", "b.js", "import {\n  x,\n  y,\n} from './a';\n"),
        Language::Vue => js(
            "a.ts",
            "b.vue",
            "<script>\nimport {\n  x,\n  y,\n} from './a'\n</script>\n",
        ),
        Language::Svelte => js(
            "a.ts",
            "b.svelte",
            "<script>\nimport {\n  x,\n  y,\n} from './a'\n</script>\n",
        ),
        Language::Python => Probe {
            files: vec![
                PYPROJECT,
                ("pkg/__init__.py", ""),
                ("pkg/a.py", ""),
                ("pkg/b.py", ""),
                ("c.py", "from pkg import (\n    a,\n    b,\n)\n"),
            ],
            importer: "c.py",
            rows: vec![(
                "pkg",
                "internal",
                vec!["pkg/__init__.py", "pkg/a.py", "pkg/b.py"],
            )],
        },
        // The trailing comma adds an empty clause to the tree: it gives no row `App\`.
        Language::PHP => Probe {
            files: vec![
                COMPOSER,
                ("src/A.php", "<?php\nnamespace App;\nclass A {}\n"),
                ("src/B.php", "<?php\nnamespace App;\nclass B {}\n"),
                (
                    "src/C.php",
                    "<?php\nnamespace App;\nuse App\\{\n    A,\n    B,\n};\n",
                ),
            ],
            importer: "src/C.php",
            rows: vec![
                ("App\\A", "internal", vec!["src/A.php"]),
                ("App\\B", "internal", vec!["src/B.php"]),
            ],
        },
        Language::Ruby => Probe {
            files: vec![
                GEMSPEC,
                ("lib/a.rb", "X = 1\n"),
                ("lib/b.rb", "require_relative(\n  'a'\n)\n"),
            ],
            importer: "lib/b.rb",
            rows: vec![("./a", "internal", vec!["lib/a.rb"])],
        },
        // #123: `zig fmt` with a trailing comma puts the path on the next line.
        Language::Zig => Probe {
            files: vec![
                ("a.zig", "pub const x = 1;\n"),
                ("b.zig", "const a = @import(\n    \"a.zig\",\n);\n"),
            ],
            importer: "b.zig",
            rows: vec![("a.zig", "internal", vec!["a.zig"])],
        },
        _ => return None,
    })
}
