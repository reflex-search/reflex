//! String uses: code names the target only in a string (PHP's `[$l, 'onEvent']`), and a
//! test runs that code. The only line that spells the name outside its definition is a
//! string, so the walk lists the test only when it follows strings. A hop from the
//! target's class (`via`: the method has no typed caller, so the walk goes on from the
//! code that makes an `L`) is not the string, and does not count.

use super::{Probe, test_names};
use reflex::models::Language;
use serde_json::Value;

fn shows(walk: &Value) -> Result<(), String> {
    if let Some(f) = walk["functions"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|f| !f["via"].is_null())
    {
        return Err(format!(
            "the walk reaches {} by a hop from the class (via {}), not by the string",
            f["fn"], f["via"]
        ));
    }
    let tests = test_names(walk);
    if tests
        .iter()
        .any(|t| t.to_lowercase().replace('_', "").contains("byname"))
    {
        Ok(())
    } else {
        Err(format!("the walk lists the tests {tests:?}, not `by_name`"))
    }
}

pub fn probe(lang: Language) -> Option<Probe> {
    let (files, target, at): (Vec<(&'static str, &str)>, _, _) = match lang {
        // Gap: `obj["name"]()`.
        Language::TypeScript => (
            vec![
                (
                    "a.ts",
                    "export class L {\n\
                     \x20 onEvent(): number { return 1; }\n\
                     }\n\
                     export function mid(l: L): number {\n\
                     \x20 return l[\"onEvent\"]();\n\
                     }\n",
                ),
                (
                    "a.test.ts",
                    "import { L, mid } from \"./a\";\n\
                     it(\"by_name\", () => { mid(new L()); });\n",
                ),
            ],
            "onEvent",
            ("a.ts", "onEvent(): number"),
        ),
        // Gap: `getattr(obj, "name")`.
        Language::Python => (
            vec![
                (
                    "a.py",
                    "class L:\n\
                     \x20   def on_event(self):\n\
                     \x20       return 1\n\n\n\
                     def mid(l: L):\n\
                     \x20   return getattr(l, \"on_event\")()\n",
                ),
                (
                    "test_a.py",
                    "from a import L, mid\n\n\n\
                     def test_by_name():\n\
                     \x20   mid(L())\n",
                ),
            ],
            "on_event",
            ("a.py", "def on_event"),
        ),
        // A callable array `[$l, 'onEvent']` that `register` hands to a dispatcher.
        Language::PHP => (
            vec![
                (
                    "src/A.php",
                    "<?php\n\n\
                     namespace P;\n\n\
                     class L\n{\n\
                     \x20   public function onEvent(): void {}\n\
                     }\n\n\
                     class Bus\n{\n\
                     \x20   public function listen(callable $f): void { $f(); }\n\
                     }\n\n\
                     class Ext\n{\n\
                     \x20   public function register(L $l, Bus $b): void\n\
                     \x20   {\n\
                     \x20       $b->listen([$l, 'onEvent']);\n\
                     \x20   }\n\
                     }\n",
                ),
                (
                    "tests/ExtTest.php",
                    "<?php\n\n\
                     use P\\Bus;\n\
                     use P\\Ext;\n\
                     use P\\L;\n\
                     use PHPUnit\\Framework\\TestCase;\n\n\
                     class ExtTest extends TestCase\n{\n\
                     \x20   public function testByName(): void { (new Ext())->register(new L(), new Bus()); }\n\
                     }\n",
                ),
            ],
            "onEvent",
            ("src/A.php", "function onEvent"),
        ),
        // A string in a test names the method (a filter in a template); the library
        // runs it with `send`, by a name it is given.
        Language::Ruby => (
            vec![
                (
                    "lib/filters.rb",
                    "module Filters\n\
                     \x20 def self.shout(x)\n\
                     \x20   x.upcase\n\
                     \x20 end\n\n\
                     \x20 def self.apply(name, x)\n\
                     \x20   public_send(name, x)\n\
                     \x20 end\n\
                     end\n",
                ),
                (
                    "test/test_filters.rb",
                    "require \"minitest/autorun\"\n\n\
                     class FiltersTest < Minitest::Test\n\
                     \x20 def test_by_name\n\
                     \x20   assert_equal \"HI\", Filters.apply(\"shout\", \"hi\")\n\
                     \x20 end\n\
                     end\n",
                ),
            ],
            "shout",
            ("lib/filters.rb", "def self.shout"),
        ),
        // JavaScript (gap) is TypeScript's case without the types: one probe is enough.
        _ => return None,
    };
    Some(Probe {
        files: files.into_iter().map(|(p, t)| (p, t.to_string())).collect(),
        target,
        at,
        shows,
    })
}
