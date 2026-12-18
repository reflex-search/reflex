//! Package roots: an import of a name the package's root file defines reaches that file.

use super::{CARGO, PYPROJECT, Probe};
use reflex::models::Language;

/// TypeScript, JavaScript, Vue and Svelte: `from './dir'` reaches `dir/index.*`.
fn js(target: &'static str, importer: &'static str, text: &'static str) -> Probe {
    Probe {
        files: vec![(target, "export const x = 1;\n"), (importer, text)],
        importer,
        rows: vec![("./dir", "internal", vec![target])],
    }
}

pub fn probe(lang: Language) -> Option<Probe> {
    Some(match lang {
        // #126: `use crate::Stream;` was internal and reached no file.
        Language::Rust => Probe {
            files: vec![
                CARGO,
                ("src/lib.rs", "pub mod a;\npub struct Item;\n"),
                ("src/a.rs", "use crate::Item;\n"),
            ],
            importer: "src/a.rs",
            rows: vec![("crate::Item", "internal", vec!["src/lib.rs"])],
        },
        Language::TypeScript => js("dir/index.ts", "b.ts", "import { x } from './dir';\n"),
        Language::JavaScript => js("dir/index.js", "b.js", "import { x } from './dir';\n"),
        Language::Vue => js(
            "dir/index.ts",
            "b.vue",
            "<script>\nimport { x } from './dir'\n</script>\n",
        ),
        Language::Svelte => js(
            "dir/index.ts",
            "b.svelte",
            "<script>\nimport { x } from './dir'\n</script>\n",
        ),
        Language::Python => Probe {
            files: vec![
                PYPROJECT,
                ("pkg/__init__.py", "name = 1\n"),
                ("b.py", "from pkg import name\n"),
            ],
            importer: "b.py",
            rows: vec![("pkg", "internal", vec!["pkg/__init__.py"])],
        },
        _ => return None,
    })
}
