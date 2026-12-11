//! Guards: `mid` calls the target only under `if c.quit`, and a test calls `mid`. The
//! walk must give `mid` a guard that names `quit`.

use super::{Probe, function};
use reflex::models::Language;
use serde_json::Value;

fn shows(walk: &Value) -> Result<(), String> {
    let f = ["mid", "Mid"]
        .iter()
        .find_map(|n| function(walk, n))
        .ok_or("the walk does not reach mid")?;
    let guard = f["guard"].as_str().unwrap_or_default();
    if guard.to_lowercase().contains("quit") {
        Ok(())
    } else {
        Err(format!("mid's guard is {guard:?}, not the `quit` check"))
    }
}

pub fn probe(lang: Language) -> Option<Probe> {
    let (files, target, at): (Vec<(&'static str, &str)>, _, _) = match lang {
        Language::Rust => (
            vec![
                ("src/lib.rs", "pub mod a;\n"),
                (
                    "src/a.rs",
                    "pub struct Cfg { pub quit: bool }\n\
                     pub fn leaf() -> u32 { 1 }\n\
                     pub fn mid(c: &Cfg) -> u32 {\n\
                     \x20   if c.quit {\n\
                     \x20       return leaf();\n\
                     \x20   }\n\
                     \x20   0\n\
                     }\n\
                     #[cfg(test)]\n\
                     mod tests {\n\
                     \x20   use super::*;\n\
                     \x20   #[test]\n\
                     \x20   fn quits() { mid(&Cfg { quit: true }); }\n\
                     }\n",
                ),
            ],
            "leaf",
            ("src/a.rs", "pub fn leaf"),
        ),
        Language::Go => (
            vec![
                (
                    "a.go",
                    "package p\n\n\
                     type Cfg struct{ Quit bool }\n\n\
                     func Leaf() int { return 1 }\n\n\
                     func Mid(c Cfg) int {\n\
                     \tif c.Quit {\n\
                     \t\treturn Leaf()\n\
                     \t}\n\
                     \treturn 0\n\
                     }\n",
                ),
                (
                    "a_test.go",
                    "package p\n\n\
                     import \"testing\"\n\n\
                     func TestQuits(t *testing.T) { Mid(Cfg{Quit: true}) }\n",
                ),
            ],
            "Leaf",
            ("a.go", "func Leaf"),
        ),
        Language::TypeScript => (
            vec![
                (
                    "a.ts",
                    "export interface Cfg { quit: boolean }\n\
                     export function leaf(): number { return 1; }\n\
                     export function mid(c: Cfg): number {\n\
                     \x20 if (c.quit) {\n\
                     \x20   return leaf();\n\
                     \x20 }\n\
                     \x20 return 0;\n\
                     }\n",
                ),
                (
                    "a.test.ts",
                    "import { mid } from \"./a\";\n\
                     it(\"quits\", () => { mid({ quit: true }); });\n",
                ),
            ],
            "leaf",
            ("a.ts", "export function leaf"),
        ),
        Language::JavaScript => (
            vec![
                (
                    "a.js",
                    "export function leaf() { return 1; }\n\
                     export function mid(c) {\n\
                     \x20 if (c.quit) {\n\
                     \x20   return leaf();\n\
                     \x20 }\n\
                     \x20 return 0;\n\
                     }\n",
                ),
                (
                    "a.test.js",
                    "import { mid } from \"./a\";\n\
                     it(\"quits\", () => { mid({ quit: true }); });\n",
                ),
            ],
            "leaf",
            ("a.js", "export function leaf"),
        ),
        Language::Python => (
            vec![
                (
                    "a.py",
                    "def leaf():\n\
                     \x20   return 1\n\n\n\
                     def mid(c):\n\
                     \x20   if c.quit:\n\
                     \x20       return leaf()\n\
                     \x20   return 0\n",
                ),
                (
                    "test_a.py",
                    "from a import mid\n\n\n\
                     def test_quits():\n\
                     \x20   mid(type(\"C\", (), {\"quit\": True}))\n",
                ),
            ],
            "leaf",
            ("a.py", "def leaf"),
        ),
        Language::Java => (
            vec![
                (
                    "src/main/java/p/A.java",
                    "package p;\n\n\
                     public class A {\n\
                     \x20   public static int leaf() { return 1; }\n\
                     \x20   public static int mid(Cfg c) {\n\
                     \x20       if (c.quit) {\n\
                     \x20           return leaf();\n\
                     \x20       }\n\
                     \x20       return 0;\n\
                     \x20   }\n\
                     }\n\n\
                     class Cfg { boolean quit; }\n",
                ),
                (
                    "src/test/java/p/ATest.java",
                    "package p;\n\n\
                     import org.junit.jupiter.api.Test;\n\n\
                     class ATest {\n\
                     \x20   @Test\n\
                     \x20   void quits() { A.mid(new Cfg()); }\n\
                     }\n",
                ),
            ],
            "leaf",
            ("src/main/java/p/A.java", "static int leaf"),
        ),
        Language::Kotlin => (
            vec![
                (
                    "src/main/kotlin/p/A.kt",
                    "package p\n\n\
                     class Cfg(val quit: Boolean)\n\n\
                     fun leaf(): Int = 1\n\n\
                     fun mid(c: Cfg): Int {\n\
                     \x20   if (c.quit) {\n\
                     \x20       return leaf()\n\
                     \x20   }\n\
                     \x20   return 0\n\
                     }\n",
                ),
                (
                    "src/test/kotlin/p/ATest.kt",
                    "package p\n\n\
                     import org.junit.jupiter.api.Test\n\n\
                     class ATest {\n\
                     \x20   @Test\n\
                     \x20   fun quits() { mid(Cfg(true)) }\n\
                     }\n",
                ),
            ],
            "leaf",
            ("src/main/kotlin/p/A.kt", "fun leaf"),
        ),
        Language::CSharp => (
            vec![
                (
                    "src/A.cs",
                    "namespace P\n{\n\
                     \x20   public class Cfg { public bool Quit; }\n\n\
                     \x20   public static class A\n\
                     \x20   {\n\
                     \x20       public static int Leaf() { return 1; }\n\
                     \x20       public static int Mid(Cfg c)\n\
                     \x20       {\n\
                     \x20           if (c.Quit)\n\
                     \x20           {\n\
                     \x20               return Leaf();\n\
                     \x20           }\n\
                     \x20           return 0;\n\
                     \x20       }\n\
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
                     \x20       public void Quits() { A.Mid(new Cfg { Quit = true }); }\n\
                     \x20   }\n\
                     }\n",
                ),
            ],
            "Leaf",
            ("src/A.cs", "static int Leaf"),
        ),
        Language::PHP => (
            vec![
                (
                    "src/A.php",
                    "<?php\n\n\
                     namespace P;\n\n\
                     class Cfg { public bool $quit = false; }\n\n\
                     class A\n{\n\
                     \x20   public static function leaf(): int { return 1; }\n\n\
                     \x20   public static function mid(Cfg $c): int\n\
                     \x20   {\n\
                     \x20       if ($c->quit) {\n\
                     \x20           return self::leaf();\n\
                     \x20       }\n\
                     \x20       return 0;\n\
                     \x20   }\n\
                     }\n",
                ),
                (
                    "tests/ATest.php",
                    "<?php\n\n\
                     use P\\A;\n\
                     use P\\Cfg;\n\
                     use PHPUnit\\Framework\\TestCase;\n\n\
                     class ATest extends TestCase\n{\n\
                     \x20   public function testQuits(): void { A::mid(new Cfg()); }\n\
                     }\n",
                ),
            ],
            "leaf",
            ("src/A.php", "function leaf"),
        ),
        Language::Ruby => (
            vec![
                (
                    "lib/a.rb",
                    "class A\n\
                     \x20 def self.leaf\n\
                     \x20   1\n\
                     \x20 end\n\n\
                     \x20 def self.mid(c)\n\
                     \x20   if c.quit\n\
                     \x20     return leaf\n\
                     \x20   end\n\
                     \x20   0\n\
                     \x20 end\n\
                     end\n",
                ),
                (
                    "test/test_a.rb",
                    "require \"minitest/autorun\"\n\n\
                     class ATest < Minitest::Test\n\
                     \x20 def test_quits\n\
                     \x20   A.mid(Struct.new(:quit).new(true))\n\
                     \x20 end\n\
                     end\n",
                ),
            ],
            "leaf",
            ("lib/a.rb", "def self.leaf"),
        ),
        Language::C => (
            vec![
                (
                    "src/a.c",
                    "struct cfg { int quit; };\n\n\
                     int leaf(void) { return 1; }\n\n\
                     int mid(struct cfg *c) {\n\
                     \x20   if (c->quit) {\n\
                     \x20       return leaf();\n\
                     \x20   }\n\
                     \x20   return 0;\n\
                     }\n",
                ),
                (
                    "tests/test_a.c",
                    "struct cfg { int quit; };\n\
                     int mid(struct cfg *c);\n\n\
                     void test_quits(void) {\n\
                     \x20   struct cfg c = {1};\n\
                     \x20   mid(&c);\n\
                     }\n",
                ),
            ],
            "leaf",
            ("src/a.c", "int leaf"),
        ),
        Language::Cpp => (
            vec![
                (
                    "src/a.cpp",
                    "struct Cfg { bool quit; };\n\n\
                     int leaf() { return 1; }\n\n\
                     int mid(const Cfg& c) {\n\
                     \x20   if (c.quit) {\n\
                     \x20       return leaf();\n\
                     \x20   }\n\
                     \x20   return 0;\n\
                     }\n",
                ),
                (
                    "tests/a_test.cpp",
                    "#include <gtest/gtest.h>\n\n\
                     struct Cfg { bool quit; };\n\
                     int mid(const Cfg& c);\n\n\
                     TEST(A, Quits) {\n\
                     \x20   Cfg c{true};\n\
                     \x20   mid(c);\n\
                     }\n",
                ),
            ],
            "leaf",
            ("src/a.cpp", "int leaf"),
        ),
        Language::Zig => (
            vec![(
                "src/a.zig",
                "const Cfg = struct { quit: bool };\n\n\
                 pub fn leaf() u32 {\n\
                 \x20   return 1;\n\
                 }\n\n\
                 pub fn mid(c: Cfg) u32 {\n\
                 \x20   if (c.quit) {\n\
                 \x20       return leaf();\n\
                 \x20   }\n\
                 \x20   return 0;\n\
                 }\n\n\
                 test \"quits\" {\n\
                 \x20   _ = mid(.{ .quit = true });\n\
                 }\n",
            )],
            "leaf",
            ("src/a.zig", "pub fn leaf"),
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
