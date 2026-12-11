//! Implicit calls: the target is a method that syntax runs without naming it (Python's
//! `for x in b` runs `__iter__`), `mid` uses that syntax, and a test calls `mid`. Nothing
//! names the target but its definition, so the walk reaches `mid` and the test only
//! through the syntax. A hop from the target's type (`via`, `calls: "Bag"`: Rust's trait
//! methods go on from the code that names `Bag`) is not the syntax, and does not count.

use super::{Probe, function, test_names};
use reflex::models::Language;
use serde_json::Value;

fn shows(walk: &Value) -> Result<(), String> {
    let f = ["mid", "Mid"]
        .iter()
        .find_map(|n| function(walk, n))
        .ok_or("the walk does not reach mid")?;
    if !f["via"].is_null() || f["calls"] == "Bag" {
        return Err(format!(
            "the walk reaches mid by a hop from the type (calls {}, via {}), not by the syntax",
            f["calls"], f["via"]
        ));
    }
    let tests = test_names(walk);
    if tests.iter().any(|t| t.to_lowercase().contains("uses")) {
        Ok(())
    } else {
        Err(format!(
            "the walk reaches mid and lists the tests {tests:?}, not `uses`"
        ))
    }
}

pub fn probe(lang: Language) -> Option<Probe> {
    let (files, target, at): (Vec<(&'static str, &str)>, _, _) = match lang {
        // Gap: `for` runs `into_iter` / `next`.
        Language::Rust => (
            vec![
                ("src/lib.rs", "pub mod a;\n"),
                (
                    "src/a.rs",
                    "pub struct Bag { pub n: u32 }\n\
                     impl Iterator for Bag {\n\
                     \x20   type Item = u32;\n\
                     \x20   fn next(&mut self) -> Option<u32> { None }\n\
                     }\n\
                     pub fn mid(b: Bag) -> u32 {\n\
                     \x20   let mut t = 0;\n\
                     \x20   for x in b {\n\
                     \x20       t += x;\n\
                     \x20   }\n\
                     \x20   t\n\
                     }\n\
                     #[cfg(test)]\n\
                     mod tests {\n\
                     \x20   use super::*;\n\
                     \x20   #[test]\n\
                     \x20   fn uses() { mid(Bag { n: 1 }); }\n\
                     }\n",
                ),
            ],
            "next",
            ("src/a.rs", "fn next"),
        ),
        Language::Python => (
            vec![
                (
                    "a.py",
                    "class Bag:\n\
                     \x20   def __iter__(self):\n\
                     \x20       return iter([1])\n\n\n\
                     def mid(b: Bag):\n\
                     \x20   t = 0\n\
                     \x20   for x in b:\n\
                     \x20       t += x\n\
                     \x20   return t\n",
                ),
                (
                    "test_a.py",
                    "from a import Bag, mid\n\n\n\
                     def test_uses():\n\
                     \x20   mid(Bag())\n",
                ),
            ],
            "__iter__",
            ("a.py", "def __iter__"),
        ),
        // Gap: a for-each runs `iterator()`.
        Language::Java => (
            vec![
                (
                    "src/main/java/p/A.java",
                    "package p;\n\n\
                     import java.util.Iterator;\n\
                     import java.util.List;\n\n\
                     public class A {\n\
                     \x20   public static int mid(Bag b) {\n\
                     \x20       int t = 0;\n\
                     \x20       for (int x : b) {\n\
                     \x20           t += x;\n\
                     \x20       }\n\
                     \x20       return t;\n\
                     \x20   }\n\
                     }\n\n\
                     class Bag implements Iterable<Integer> {\n\
                     \x20   public Iterator<Integer> iterator() { return List.of(1).iterator(); }\n\
                     }\n",
                ),
                (
                    "src/test/java/p/ATest.java",
                    "package p;\n\n\
                     import org.junit.jupiter.api.Test;\n\n\
                     class ATest {\n\
                     \x20   @Test\n\
                     \x20   void uses() { A.mid(new Bag()); }\n\
                     }\n",
                ),
            ],
            "iterator",
            ("src/main/java/p/A.java", "Iterator<Integer> iterator()"),
        ),
        // Gap: `for` runs `iterator()`.
        Language::Kotlin => (
            vec![
                (
                    "src/main/kotlin/p/A.kt",
                    "package p\n\n\
                     class Bag {\n\
                     \x20   operator fun iterator(): Iterator<Int> = listOf(1).iterator()\n\
                     }\n\n\
                     fun mid(b: Bag): Int {\n\
                     \x20   var t = 0\n\
                     \x20   for (x in b) {\n\
                     \x20       t += x\n\
                     \x20   }\n\
                     \x20   return t\n\
                     }\n",
                ),
                (
                    "src/test/kotlin/p/ATest.kt",
                    "package p\n\n\
                     import org.junit.jupiter.api.Test\n\n\
                     class ATest {\n\
                     \x20   @Test\n\
                     \x20   fun uses() { mid(Bag()) }\n\
                     }\n",
                ),
            ],
            "iterator",
            ("src/main/kotlin/p/A.kt", "operator fun iterator"),
        ),
        // A collection initializer runs `Add` once per element.
        Language::CSharp => (
            vec![
                (
                    "src/A.cs",
                    "using System.Collections;\n\
                     using System.Collections.Generic;\n\n\
                     namespace P\n{\n\
                     \x20   public class Bag : IEnumerable<int>\n\
                     \x20   {\n\
                     \x20       private readonly List<int> items = new List<int>();\n\
                     \x20       public void Add(int x) { items.Add(x); }\n\
                     \x20       public IEnumerator<int> GetEnumerator() { return items.GetEnumerator(); }\n\
                     \x20       IEnumerator IEnumerable.GetEnumerator() { return GetEnumerator(); }\n\
                     \x20   }\n\n\
                     \x20   public static class A\n\
                     \x20   {\n\
                     \x20       public static Bag Mid()\n\
                     \x20       {\n\
                     \x20           return new Bag { 1, 2 };\n\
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
                     \x20       public void Uses() { A.Mid(); }\n\
                     \x20   }\n\
                     }\n",
                ),
            ],
            "Add",
            ("src/A.cs", "public void Add"),
        ),
        // `foreach` runs `getIterator`.
        Language::PHP => (
            vec![
                (
                    "src/A.php",
                    "<?php\n\n\
                     namespace P;\n\n\
                     class Bag implements \\IteratorAggregate\n{\n\
                     \x20   public function getIterator(): \\Iterator { return new \\ArrayIterator([1]); }\n\
                     }\n\n\
                     class A\n{\n\
                     \x20   public static function mid(Bag $b): int\n\
                     \x20   {\n\
                     \x20       $t = 0;\n\
                     \x20       foreach ($b as $x) {\n\
                     \x20           $t += $x;\n\
                     \x20       }\n\
                     \x20       return $t;\n\
                     \x20   }\n\
                     }\n",
                ),
                (
                    "tests/ATest.php",
                    "<?php\n\n\
                     use P\\A;\n\
                     use P\\Bag;\n\
                     use PHPUnit\\Framework\\TestCase;\n\n\
                     class ATest extends TestCase\n{\n\
                     \x20   public function testUses(): void { A::mid(new Bag()); }\n\
                     }\n",
                ),
            ],
            "getIterator",
            ("src/A.php", "function getIterator"),
        ),
        // `Bag.new` runs `initialize`.
        Language::Ruby => (
            vec![
                (
                    "lib/a.rb",
                    "class Bag\n\
                     \x20 def initialize(n)\n\
                     \x20   @n = n\n\
                     \x20 end\n\
                     end\n\n\
                     class A\n\
                     \x20 def self.mid\n\
                     \x20   Bag.new(1)\n\
                     \x20 end\n\
                     end\n",
                ),
                (
                    "test/test_a.rb",
                    "require \"minitest/autorun\"\n\n\
                     class ATest < Minitest::Test\n\
                     \x20 def test_uses\n\
                     \x20   A.mid\n\
                     \x20 end\n\
                     end\n",
                ),
            ],
            "initialize",
            ("lib/a.rb", "def initialize"),
        ),
        // Gap: a range-for runs `begin()` / `end()`.
        Language::Cpp => (
            vec![
                (
                    "src/a.cpp",
                    "struct Bag {\n\
                     \x20   int v[1] = {1};\n\
                     \x20   const int* begin() const { return v; }\n\
                     \x20   const int* end() const { return v + 1; }\n\
                     };\n\n\
                     int mid(const Bag& b) {\n\
                     \x20   int t = 0;\n\
                     \x20   for (int x : b) {\n\
                     \x20       t += x;\n\
                     \x20   }\n\
                     \x20   return t;\n\
                     }\n",
                ),
                (
                    "tests/a_test.cpp",
                    "#include <gtest/gtest.h>\n\n\
                     struct Bag;\n\
                     int mid(const Bag& b);\n\
                     Bag make();\n\n\
                     TEST(A, Uses) {\n\
                     \x20   mid(make());\n\
                     }\n",
                ),
            ],
            "begin",
            ("src/a.cpp", "begin() const"),
        ),
        // TypeScript / JavaScript (gap): `for…of` runs `[Symbol.iterator]`, whose name is
        // no identifier a pattern can start from; a getter is named where it runs. No probe.
        _ => return None,
    };
    Some(Probe {
        files: files.into_iter().map(|(p, t)| (p, t.to_string())).collect(),
        target,
        at,
        shows,
    })
}
