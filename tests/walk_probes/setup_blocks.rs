//! Setup blocks: a use of the target that no function holds, in setup code that runs for
//! each test it serves (a `describe` body's `beforeEach` callback, a Ruby test class's
//! body). Two tests next to it do not call the target, and a test outside it does not
//! either. The walk must list the two tests it serves, and only them: without the
//! construct the use has no caller and the walk lists no test.

use super::{Probe, test_names};
use reflex::models::Language;
use serde_json::Value;

fn shows(walk: &Value) -> Result<(), String> {
    let names = test_names(walk);
    let one = names.iter().any(|n| n.ends_with("one"));
    let two = names.iter().any(|n| n.ends_with("two"));
    let other = names.iter().any(|n| n.ends_with("other"));
    if one && two && !other {
        Ok(())
    } else {
        Err(format!(
            "the walk lists the tests {names:?}, not the two the setup serves (one, two)"
        ))
    }
}

pub fn probe(lang: Language) -> Option<Probe> {
    let (files, target, at): (Vec<(&'static str, &str)>, _, _) = match lang {
        Language::TypeScript => (
            vec![
                ("a.ts", "export function reset(): void {}\n"),
                (
                    "a.test.ts",
                    "import { reset } from \"./a\";\n\
                     describe(\"a\", () => {\n\
                     \x20 beforeEach(() => {\n\
                     \x20   reset();\n\
                     \x20 });\n\
                     \x20 it(\"one\", () => {});\n\
                     \x20 it(\"two\", () => {});\n\
                     });\n\
                     describe(\"b\", () => {\n\
                     \x20 it(\"other\", () => {});\n\
                     });\n",
                ),
            ],
            "reset",
            ("a.ts", "export function reset"),
        ),
        Language::JavaScript => (
            vec![
                ("a.js", "export function reset() {}\n"),
                (
                    "a.test.js",
                    "import { reset } from \"./a\";\n\
                     describe(\"a\", () => {\n\
                     \x20 beforeEach(() => {\n\
                     \x20   reset();\n\
                     \x20 });\n\
                     \x20 it(\"one\", () => {});\n\
                     \x20 it(\"two\", () => {});\n\
                     });\n\
                     describe(\"b\", () => {\n\
                     \x20 it(\"other\", () => {});\n\
                     });\n",
                ),
            ],
            "reset",
            ("a.js", "export function reset"),
        ),
        Language::Ruby => (
            vec![
                (
                    "lib/a.rb",
                    "class A\n\
                     \x20 def self.register\n\
                     \x20   1\n\
                     \x20 end\n\
                     end\n",
                ),
                (
                    "test/test_a.rb",
                    "require \"minitest/autorun\"\n\n\
                     class ATest < Minitest::Test\n\
                     \x20 A.register\n\n\
                     \x20 def test_one\n\
                     \x20   assert true\n\
                     \x20 end\n\n\
                     \x20 def test_two\n\
                     \x20   assert true\n\
                     \x20 end\n\
                     end\n\n\
                     class OtherTest < Minitest::Test\n\
                     \x20 def test_other\n\
                     \x20   assert true\n\
                     \x20 end\n\
                     end\n",
                ),
            ],
            "register",
            ("lib/a.rb", "def self.register"),
        ),
        _ => return None,
    };
    Some(Probe {
        files: files.into_iter().map(|(p, t)| (p, t.to_string())).collect(),
        target,
        at,
        shows,
    })
}

/// RSpec's `before do … end`, beside a minitest class body.
pub fn spellings(lang: Language) -> Vec<(&'static str, Probe)> {
    if lang != Language::Ruby {
        return Vec::new();
    }
    let a = "class A\n\
             \x20 def self.register\n\
             \x20   1\n\
             \x20 end\n\
             end\n";
    let spec = "require \"a\"\n\n\
                RSpec.describe A do\n\
                \x20 before do\n\
                \x20   A.register\n\
                \x20 end\n\n\
                \x20 it \"does one\" do\n\
                \x20   expect(1).to eq(1)\n\
                \x20 end\n\n\
                \x20 context \"nested\" do\n\
                \x20   it \"does two\" do\n\
                \x20     expect(2).to eq(2)\n\
                \x20   end\n\
                \x20 end\n\
                end\n\n\
                RSpec.describe \"other\" do\n\
                \x20 it \"does other\" do\n\
                \x20   expect(3).to eq(3)\n\
                \x20 end\n\
                end\n";
    vec![(
        "RSpec",
        Probe {
            files: vec![
                ("lib/a.rb", a.to_string()),
                ("spec/a_spec.rb", spec.to_string()),
            ],
            target: "register",
            at: ("lib/a.rb", "def self.register"),
            shows,
        },
    )]
}
