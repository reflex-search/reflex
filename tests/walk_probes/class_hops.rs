//! Class hops: `Handler.emit` (the target) has no caller in the project: a library calls
//! it on a `Handler` that the project made. `make_handler` makes one, and a test calls
//! `make_handler`. The walk must go on from `make_handler`, the function that names the
//! class, with `via` "emit has no typed caller: it runs on a Handler", up to the test.
//! Without the construct the walk finds no caller and no test.

use super::{Probe, test_names};
use reflex::models::Language;
use serde_json::Value;

fn shows(walk: &Value) -> Result<(), String> {
    let hop = walk["functions"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|f| {
            f["via"]
                .as_str()
                .is_some_and(|v| v.contains("no typed caller") && v.contains("Handler"))
        })
        .ok_or("no function on the walk is reached through Handler (`via`)")?;
    let name = hop["fn"].as_str().unwrap_or_default().to_lowercase();
    if !name.replace('_', "").contains("makehandler") {
        return Err(format!("the hop reaches {name}, not make_handler"));
    }
    let tests = test_names(walk);
    if !tests.iter().any(|t| t.to_lowercase().contains("builds")) {
        return Err(format!("the walk does not list the test: tests {tests:?}"));
    }
    Ok(())
}

pub fn probe(lang: Language) -> Option<Probe> {
    let (files, target, at): (Vec<(&'static str, &str)>, _, _) = match lang {
        Language::Go => (
            vec![
                (
                    "a.go",
                    "package p\n\n\
                     type Handler struct{ n int }\n\n\
                     func (h Handler) Emit(r int) int { return r + h.n }\n\n\
                     func MakeHandler() Handler { return Handler{n: 1} }\n",
                ),
                (
                    "a_test.go",
                    "package p\n\n\
                     import \"testing\"\n\n\
                     func TestBuilds(t *testing.T) { MakeHandler() }\n",
                ),
            ],
            "Emit",
            ("a.go", "func (h Handler) Emit"),
        ),
        Language::TypeScript => (
            vec![
                (
                    "a.ts",
                    "export class Handler {\n\
                     \x20 emit(r: number): number { return r; }\n\
                     }\n\
                     export function makeHandler(): Handler { return new Handler(); }\n",
                ),
                (
                    "a.test.ts",
                    "import { makeHandler } from \"./a\";\n\
                     it(\"builds\", () => { makeHandler(); });\n",
                ),
            ],
            "emit",
            ("a.ts", "emit(r"),
        ),
        Language::JavaScript => (
            vec![
                (
                    "a.js",
                    "export class Handler {\n\
                     \x20 emit(r) { return r; }\n\
                     }\n\
                     export function makeHandler() { return new Handler(); }\n",
                ),
                (
                    "a.test.js",
                    "import { makeHandler } from \"./a\";\n\
                     it(\"builds\", () => { makeHandler(); });\n",
                ),
            ],
            "emit",
            ("a.js", "emit(r"),
        ),
        Language::Python => (
            vec![
                (
                    "a.py",
                    "class Handler:\n\
                     \x20   def emit(self, record):\n\
                     \x20       return record\n\n\n\
                     def make_handler():\n\
                     \x20   return Handler()\n",
                ),
                (
                    "test_a.py",
                    "from a import make_handler\n\n\n\
                     def test_builds():\n\
                     \x20   make_handler()\n",
                ),
            ],
            "emit",
            ("a.py", "def emit"),
        ),
        Language::Java => (
            vec![
                (
                    "src/main/java/p/A.java",
                    "package p;\n\n\
                     class Handler {\n\
                     \x20   int emit(int r) { return r; }\n\
                     }\n\n\
                     public class A {\n\
                     \x20   public static Handler makeHandler() { return new Handler(); }\n\
                     }\n",
                ),
                (
                    "src/test/java/p/ATest.java",
                    "package p;\n\n\
                     import org.junit.jupiter.api.Test;\n\n\
                     class ATest {\n\
                     \x20   @Test\n\
                     \x20   void builds() { A.makeHandler(); }\n\
                     }\n",
                ),
            ],
            "emit",
            ("src/main/java/p/A.java", "int emit"),
        ),
        Language::Kotlin => (
            vec![
                (
                    "src/main/kotlin/p/A.kt",
                    "package p\n\n\
                     class Handler {\n\
                     \x20   fun emit(r: Int): Int = r\n\
                     }\n\n\
                     fun makeHandler(): Handler = Handler()\n",
                ),
                (
                    "src/test/kotlin/p/ATest.kt",
                    "package p\n\n\
                     import org.junit.jupiter.api.Test\n\n\
                     class ATest {\n\
                     \x20   @Test\n\
                     \x20   fun builds() { makeHandler() }\n\
                     }\n",
                ),
            ],
            "emit",
            ("src/main/kotlin/p/A.kt", "fun emit"),
        ),
        Language::CSharp => (
            vec![
                (
                    "src/A.cs",
                    "namespace P\n{\n\
                     \x20   public class Handler\n\
                     \x20   {\n\
                     \x20       public int Emit(int r) { return r; }\n\
                     \x20   }\n\n\
                     \x20   public static class A\n\
                     \x20   {\n\
                     \x20       public static Handler MakeHandler() { return new Handler(); }\n\
                     \x20   }\n\
                     }\n",
                ),
                (
                    "tests/ATest.cs",
                    "using Xunit;\n\n\
                     namespace P\n{\n\
                     \x20   public class ATest\n\
                     \x20   {\n\
                     \x20       [Fact]\n\
                     \x20       public void Builds() { A.MakeHandler(); }\n\
                     \x20   }\n\
                     }\n",
                ),
            ],
            "Emit",
            ("src/A.cs", "int Emit"),
        ),
        Language::PHP => (
            vec![
                (
                    "src/A.php",
                    "<?php\n\n\
                     namespace P;\n\n\
                     class Handler\n{\n\
                     \x20   public function emit(int $r): int { return $r; }\n\
                     }\n\n\
                     class A\n{\n\
                     \x20   public static function makeHandler(): Handler { return new Handler(); }\n\
                     }\n",
                ),
                (
                    "tests/ATest.php",
                    "<?php\n\n\
                     use P\\A;\n\
                     use PHPUnit\\Framework\\TestCase;\n\n\
                     class ATest extends TestCase\n{\n\
                     \x20   public function testBuilds(): void { A::makeHandler(); }\n\
                     }\n",
                ),
            ],
            "emit",
            ("src/A.php", "function emit"),
        ),
        Language::Ruby => (
            vec![
                (
                    "lib/a.rb",
                    "class Handler\n\
                     \x20 def emit(r)\n\
                     \x20   r\n\
                     \x20 end\n\
                     end\n\n\
                     class A\n\
                     \x20 def self.make_handler\n\
                     \x20   Handler.new\n\
                     \x20 end\n\
                     end\n",
                ),
                (
                    "test/test_a.rb",
                    "require \"minitest/autorun\"\n\n\
                     class ATest < Minitest::Test\n\
                     \x20 def test_builds\n\
                     \x20   A.make_handler\n\
                     \x20 end\n\
                     end\n",
                ),
            ],
            "emit",
            ("lib/a.rb", "def emit"),
        ),
        Language::Cpp => (
            vec![
                (
                    "src/a.cpp",
                    "struct Handler {\n\
                     \x20   virtual int emit(int r) { return r; }\n\
                     };\n\n\
                     Handler make_handler() { return Handler{}; }\n",
                ),
                (
                    "tests/a_test.cpp",
                    "#include <gtest/gtest.h>\n\n\
                     struct Handler { virtual int emit(int r); };\n\
                     Handler make_handler();\n\n\
                     TEST(A, Builds) {\n\
                     \x20   make_handler();\n\
                     }\n",
                ),
            ],
            "emit",
            ("src/a.cpp", "int emit"),
        ),
        Language::Zig => (
            vec![(
                "src/a.zig",
                "const Handler = struct {\n\
                 \x20   n: u32,\n\n\
                 \x20   pub fn format(self: Handler) u32 {\n\
                 \x20       return self.n;\n\
                 \x20   }\n\
                 };\n\n\
                 pub fn makeHandler() Handler {\n\
                 \x20   return Handler{ .n = 1 };\n\
                 }\n\n\
                 test \"builds\" {\n\
                 \x20   _ = makeHandler();\n\
                 }\n",
            )],
            "format",
            ("src/a.zig", "pub fn format"),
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
